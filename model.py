"""
Self-contained 1-stage HNet for trajectory compression.

Replicates the architecture from Hwang et al. "Dynamic Chunking for
End-to-End Hierarchical Sequence Modeling" (arXiv:2507.07955) using only
PyTorch primitives (no flash_attn, mamba_ssm, or HuggingFace).
"""

import math
from collections import namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from discrete_continuous_embed_readout import Readout


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos = None
        self._sin = None
        self._cached_len = 0

    def _build(self, seq_len, device, dtype):
        if seq_len <= self._cached_len:
            return
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos = emb.cos().to(dtype)
        self._sin = emb.sin().to(dtype)
        self._cached_len = seq_len

    def forward(self, q, k):
        T = q.shape[1]
        self._build(T, q.device, q.dtype)
        cos = self._cos[:T, None, :]  # (T, 1, D)
        sin = self._sin[:T, None, :]
        return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)


def _rotate_half(x):
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


# ---------------------------------------------------------------------------
# Transformer components
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        qkv = self.qkv_proj(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)          # each (B, T, H, hd)
        q, k = self.rope(q, k)
        q = q.transpose(1, 2)            # (B, H, T, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if mask is not None:
            attn_mask = _make_attn_mask(T, mask, x.device, q.dtype)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        return self.out_proj(out.transpose(1, 2).reshape(B, T, D))


def _make_attn_mask(T, mask, device, dtype):
    """Causal + key-padding mask → additive float mask for SDPA."""
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    key_valid = mask[:, None, None, :]               # (B, 1, 1, T)
    combined = causal[None, None] & key_valid         # (B, 1, T, T)
    out = torch.zeros_like(combined, dtype=dtype)
    out.masked_fill_(~combined, float("-inf"))
    return out


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_intermediate=None):
        super().__init__()
        if d_intermediate is None:
            d_intermediate = int(8 * d_model / 3)
            d_intermediate = ((d_intermediate + 127) // 128) * 128
        self.fc1 = nn.Linear(d_model, 2 * d_intermediate, bias=False)
        self.fc2 = nn.Linear(d_intermediate, d_model, bias=False)

    def forward(self, x):
        gate, y = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * y)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_intermediate=None):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_intermediate)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask=mask)
        x = x + self.mlp(self.norm2(x))
        return x


class CausalTransformer(nn.Module):
    def __init__(self, d_model, depth, n_heads, d_intermediate=None):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_intermediate) for _ in range(depth)]
        )
        self.norm = RMSNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.norm(x)


# ---------------------------------------------------------------------------
# HNet-specific modules (Hwang et al. 2025)
# ---------------------------------------------------------------------------

class RoutingModule(nn.Module):
    """Eq 4: boundary prediction via cosine similarity of adjacent tokens."""

    def __init__(self, d_model):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)
        self.q_proj.weight._no_reinit = True
        self.k_proj.weight._no_reinit = True

    def forward(self, x, mask=None):
        q = F.normalize(self.q_proj(x[:, :-1]), dim=-1)
        k = F.normalize(self.k_proj(x[:, 1:]), dim=-1)
        cos_sim = (q * k).sum(-1)
        boundary_prob = torch.clamp((1.0 - cos_sim) / 2.0, min=0.0, max=1.0)
        boundary_prob = F.pad(boundary_prob, (1, 0), value=1.0)

        boundary_mask = boundary_prob >= 0.5
        if mask is not None:
            boundary_mask = boundary_mask & mask

        # Eq 6: confidence of the decision
        selected_probs = torch.where(boundary_mask, boundary_prob, 1.0 - boundary_prob)
        return boundary_prob, boundary_mask, selected_probs


class ChunkLayer(nn.Module):
    """Downsampler: keep only boundary-marked tokens."""

    def forward(self, x, boundary_mask):
        B, T, D = x.shape
        num_sel = boundary_mask.sum(dim=1)
        max_sel = int(num_sel.max().item())
        if max_sel == 0:
            max_sel = 1
            boundary_mask = boundary_mask.clone()
            boundary_mask[:, 0] = True
            num_sel = boundary_mask.sum(dim=1)

        idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1).clone()
        idx[~boundary_mask] += T
        sorted_idx = idx.argsort(dim=1)

        gather_idx = sorted_idx[:, :max_sel, None].expand(-1, -1, D)
        compressed = torch.gather(x, 1, gather_idx)
        compressed_mask = torch.arange(max_sel, device=x.device).unsqueeze(0) < num_sel.unsqueeze(1)
        return compressed, compressed_mask


class DeChunkLayer(nn.Module):
    """Eq 5: EMA smoothing on compressed tokens, then plug-back to original length."""

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

    def forward(self, compressed, boundary_mask, boundary_prob, compressed_mask):
        B, T = boundary_mask.shape
        M = compressed.shape[1]
        D = self.d_model

        # Reorder boundary_prob to match compressed ordering
        idx = torch.arange(T, device=compressed.device).unsqueeze(0).expand(B, -1).clone()
        idx[~boundary_mask] += T
        sorted_idx = idx.argsort(dim=1)
        p = torch.gather(boundary_prob, 1, sorted_idx[:, :M])
        p = p.clamp(min=1e-4, max=1.0 - 1e-4)

        # Sequential EMA: h_t = p_t * x_t + (1 - p_t) * h_{t-1}
        h = torch.zeros(B, D, device=compressed.device, dtype=compressed.dtype)
        smoothed = torch.zeros_like(compressed)
        for t in range(M):
            gate = p[:, t : t + 1]
            valid = compressed_mask[:, t : t + 1].float()
            h = valid * (gate * compressed[:, t] + (1.0 - gate) * h) + (1.0 - valid) * h
            smoothed[:, t] = h

        # Plug-back: map each original position to its segment boundary
        plug_idx = boundary_mask.long().cumsum(dim=1) - 1
        plug_idx = plug_idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, D)
        return torch.gather(smoothed, 1, plug_idx)


class _STE(torch.autograd.Function):
    """Straight-through estimator: forward → 1, backward → pass gradient of input."""

    @staticmethod
    def forward(ctx, x):
        return torch.ones_like(x)

    @staticmethod
    def backward(ctx, g):
        return g


def ste(x):
    return _STE.apply(x)


# ---------------------------------------------------------------------------
# Ratio loss (Eq 10)
# ---------------------------------------------------------------------------

def ratio_loss(target_n, boundary_prob, boundary_mask, mask=None):
    if isinstance(target_n, (int, float)) and target_n <= 1:
        return boundary_prob.new_tensor(0.0)
    N = target_n
    if mask is not None:
        denom = mask.float().sum(dim=-1).clamp(min=1.0)
        G = (boundary_prob * mask.float()).sum(dim=-1) / denom
        F_val = (boundary_mask.float() * mask.float()).sum(dim=-1) / denom
    else:
        G = boundary_prob.mean(dim=-1)
        F_val = boundary_mask.float().mean(dim=-1)
    loss = (N / (N - 1.0)) * ((N - 1.0) * F_val * G + (1.0 - F_val) * (1.0 - G))
    return loss.mean()


# ---------------------------------------------------------------------------
# HNet (1-stage)
# ---------------------------------------------------------------------------

HNetOutput = namedtuple("HNetOutput", ["output", "ratio_loss", "compression_rate", "current_n", "level_stats"])


class HNet(nn.Module):
    """HNet: encoder → route → chunk → main → dechunk → decoder.

    When n_levels > 1 the main_network is itself an HNet (recursive nesting).
    Per-level ratio_n is initialized to ratio_n^(1/n_levels) so total
    compression ≈ ratio_n.
    """

    def __init__(
        self,
        d_model=512,
        encoder_depth=2,
        main_depth=8,
        decoder_depth=2,
        n_heads=8,
        ratio_n=4,
        learnable_ratio_n=False,
        n_levels=1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_levels = n_levels
        self.learnable_ratio_n = learnable_ratio_n

        per_level_n = ratio_n ** (1.0 / n_levels)
        self._fixed_ratio_n = per_level_n
        self.use_chunking = True if learnable_ratio_n else (per_level_n > 1)

        if learnable_ratio_n:
            init_val = max(float(per_level_n), 2.0)
            raw = math.log(math.exp(init_val - 1.0) - 1.0)
            self.raw_n = nn.Parameter(torch.tensor(raw))

        self.encoder = CausalTransformer(d_model, encoder_depth, n_heads)

        if n_levels > 1:
            self.main_network = HNet(
                d_model=d_model,
                encoder_depth=encoder_depth,
                main_depth=main_depth,
                decoder_depth=decoder_depth,
                n_heads=n_heads,
                ratio_n=ratio_n,
                learnable_ratio_n=learnable_ratio_n,
                n_levels=n_levels - 1,
            )
            self._main_is_hnet = True
        else:
            self.main_network = CausalTransformer(d_model, main_depth, n_heads)
            self._main_is_hnet = False

        self.decoder = CausalTransformer(d_model, decoder_depth, n_heads)

        if self.use_chunking:
            self.routing_module = RoutingModule(d_model)
            self.chunk_layer = ChunkLayer()
            self.dechunk_layer = DeChunkLayer(d_model)
            self.residual_proj = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.residual_proj.weight)
            nn.init.zeros_(self.residual_proj.bias)
            self.residual_proj.weight._no_reinit = True

    @property
    def current_n(self):
        if self.learnable_ratio_n:
            return 1.0 + F.softplus(self.raw_n)
        return self._fixed_ratio_n

    def forward(self, x, mask=None):
        encoded = self.encoder(x, mask=mask)

        if not self.use_chunking:
            if self._main_is_hnet:
                inner_out = self.main_network(encoded, mask=mask)
                out = self.decoder(inner_out.output, mask=mask)
                return HNetOutput(out, inner_out.ratio_loss, inner_out.compression_rate, inner_out.current_n, inner_out.level_stats)
            out = self.main_network(encoded, mask=mask)
            out = self.decoder(out, mask=mask)
            zero = x.new_tensor(0.0)
            return HNetOutput(out, zero, x.new_tensor(1.0), self._fixed_ratio_n, [])

        boundary_prob, boundary_mask, selected_probs = self.routing_module(encoded, mask=mask)
        residual = self.residual_proj(encoded)
        compressed, compressed_mask = self.chunk_layer(encoded, boundary_mask)

        if self._main_is_hnet:
            inner_out = self.main_network(compressed, mask=compressed_mask)
            main_out = inner_out.output
        else:
            main_out = self.main_network(compressed, mask=compressed_mask)

        dechunked = self.dechunk_layer(main_out, boundary_mask, boundary_prob, compressed_mask)

        combined = dechunked * ste(selected_probs.unsqueeze(-1)) + residual
        decoded = self.decoder(combined, mask=mask)

        n = self.current_n
        r_loss = ratio_loss(n, boundary_prob, boundary_mask, mask=mask)

        if mask is not None:
            rate = boundary_mask.float().sum() / mask.float().sum().clamp(min=1.0)
        else:
            rate = boundary_mask.float().mean()

        n_val = n.item() if isinstance(n, torch.Tensor) else float(n)
        rate_val = rate.item() if isinstance(rate, torch.Tensor) else float(rate)
        this_level = {"compression_rate": rate_val, "ratio_loss": r_loss.item(), "current_n": n_val}

        total_r_loss = r_loss
        total_rate = rate
        if self._main_is_hnet:
            total_r_loss = r_loss + inner_out.ratio_loss
            total_rate = rate * inner_out.compression_rate
            level_stats = [this_level] + inner_out.level_stats
        else:
            level_stats = [this_level]

        return HNetOutput(decoded, total_r_loss, total_rate, n_val, level_stats)


# ---------------------------------------------------------------------------
# HNet Language Model
# ---------------------------------------------------------------------------


class HNetLM(nn.Module):
    """Wraps HNet with trajectory embeddings and prediction heads."""

    def __init__(
        self,
        state_dim,
        num_actions,
        d_model=512,
        encoder_depth=2,
        main_depth=8,
        decoder_depth=2,
        n_heads=8,
        ratio_n=4,
        learnable_ratio_n=False,
        ratio_loss_weight=0.03,
        state_loss_weight=1e-3,
        action_loss_weight=1.0,
        n_levels=1,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.ratio_loss_weight = ratio_loss_weight
        self.state_loss_weight = state_loss_weight
        self.action_loss_weight = action_loss_weight

        self.state_embed = nn.Linear(state_dim, d_model)
        self.action_embed = nn.Embedding(num_actions, d_model)

        self.hnet = HNet(
            d_model=d_model,
            encoder_depth=encoder_depth,
            main_depth=main_depth,
            decoder_depth=decoder_depth,
            n_heads=n_heads,
            ratio_n=ratio_n,
            learnable_ratio_n=learnable_ratio_n,
            n_levels=n_levels,
        )

        self.state_readout = Readout(dim=d_model, num_continuous=state_dim)
        self.action_readout = Readout(dim=d_model, num_discrete=num_actions)

        self._init_weights()

    # ------ init ------

    @staticmethod
    def _count_transformer_layers(module):
        count = 0
        for m in module.modules():
            if isinstance(m, TransformerBlock):
                count += 1
        return count

    def _init_weights(self):
        n_res = 2 * self._count_transformer_layers(self.hnet)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and not getattr(m.weight, "_no_reinit", False):
                if "out_proj" in name or "fc2" in name:
                    nn.init.normal_(m.weight, std=0.02 / math.sqrt(n_res))
                else:
                    nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    # ------ forward ------

    def forward(self, states, actions, episode_lens=None):
        """
        Args:
            states:  (B, T, state_dim) float
            actions: (B, T) long  (1-indexed; 0 = padding/no-action)
            episode_lens: (B,) long
        Returns:
            total_loss, log_dict
        """
        B, T, _ = states.shape
        device = states.device

        mask = None
        if episode_lens is not None:
            mask = torch.arange(T, device=device).unsqueeze(0) < episode_lens.unsqueeze(1)

        # Embed: state_t + action_{t-1}
        se = self.state_embed(states)
        action_input = F.pad(actions[:, :-1], (1, 0), value=0)
        ae = self.action_embed(action_input)
        embed = se + ae

        # HNet
        hnet_out = self.hnet(embed, mask=mask)
        output = hnet_out.output

        # Targets
        target_states = states[:, 1:]                       # (B, T-1, D_s)
        target_actions = actions                            # (B, T)

        # State prediction loss — Gaussian NLL (positions 0..T-2 predict states 1..T-1)
        state_params = self.state_readout(output[:, :-1])   # (B, T-1, D_s, 2)
        state_mu, state_log_var = state_params.unbind(dim=-1)
        state_std = (0.5 * state_log_var).exp()
        per_pos_state = -Normal(state_mu, state_std).log_prob(target_states).mean(-1)

        # Action prediction loss (all T positions)
        action_logits = self.action_readout(output)         # (B, T, A)
        per_pos_action = F.cross_entropy(
            action_logits.reshape(-1, self.num_actions),
            target_actions.reshape(-1),
            reduction="none",
        ).reshape(B, T)

        # Masked reduction
        if mask is not None:
            state_mask = mask[:, :-1].float()
            action_mask = mask.float()
            state_loss = (per_pos_state * state_mask).sum() / state_mask.sum().clamp(min=1)
            action_loss = (per_pos_action * action_mask).sum() / action_mask.sum().clamp(min=1)
        else:
            state_loss = per_pos_state.mean()
            action_loss = per_pos_action.mean()

        total_loss = (
            state_loss * self.state_loss_weight
            + action_loss * self.action_loss_weight
            + hnet_out.ratio_loss * self.ratio_loss_weight
        )

        log = dict(
            state_loss=state_loss.item(),
            action_loss=action_loss.item(),
            ratio_loss=hnet_out.ratio_loss.item(),
            compression_rate=hnet_out.compression_rate.item() if isinstance(hnet_out.compression_rate, torch.Tensor) else hnet_out.compression_rate,
            current_n=hnet_out.current_n,
            total_loss=total_loss.item(),
        )
        for i, ls in enumerate(hnet_out.level_stats):
            log[f"level{i}_compression_rate"] = ls["compression_rate"]
            log[f"level{i}_ratio_loss"] = ls["ratio_loss"]
            log[f"level{i}_current_n"] = ls["current_n"]
        return total_loss, log
