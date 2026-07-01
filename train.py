import os
import math
import random
import re
import glob as glob_mod

local_rank = int(os.environ.get("LOCAL_RANK", 0))
if "LOCAL_RANK" not in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

import fire
from tqdm import tqdm
from einops import rearrange

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

import wandb

from model import HNetLM


# ---------------------------------------------------------------------------
# Online trajectory generator
# ---------------------------------------------------------------------------


class OnlineTrajectoryGenerator:
    """Generates trajectories on-the-fly with a dedicated RNG for determinism.

    Given the same ``data_seed``, the generator produces the exact same
    sequence of trajectories regardless of the model or training config,
    so experiments are comparable.
    """

    def __init__(self, env_config, mode, data_seed=42, max_seed=10_000_000, min_trajectory_len=10):
        from minigrid.wrappers import SymbolicObsWrapper
        from environments.ngoals import NGoalsEnv

        inner = NGoalsEnv(seed=1, config=env_config, mode=mode)
        temp_env = SymbolicObsWrapper(inner)
        self.state_shape = temp_env.observation_space["image"].shape
        self.num_steps = inner.max_steps
        self.num_actions = int(inner.action_space.n) + 1
        temp_env.close()

        self.env_config = env_config
        self.mode = mode
        self.max_seed = max_seed
        self.min_trajectory_len = min_trajectory_len

        self._rng = random.Random(data_seed)
        self._env = SymbolicObsWrapper(NGoalsEnv(seed=1, config=env_config, mode=mode))

    def sample_batch(self, batch_size):
        from generate_dataset import collect_trajectory

        trajs = []
        for _ in range(batch_size):
            while True:
                seed = self._rng.randint(1, self.max_seed)
                traj = collect_trajectory(self._env, seed, self.num_steps, self.state_shape)
                if traj is not None and traj["length"] >= self.min_trajectory_len:
                    trajs.append(traj)
                    break

        max_len = max(t["length"] for t in trajs)
        states = np.zeros((batch_size, max_len, *self.state_shape), dtype=np.uint8)
        actions = np.zeros((batch_size, max_len), dtype=np.int64)
        lens = np.zeros(batch_size, dtype=np.int64)

        for i, t in enumerate(trajs):
            L = t["length"]
            states[i, :L] = t["state"]
            actions[i, :L] = t["action"]
            lens[i] = L

        return {
            "state": torch.from_numpy(states),
            "action": torch.from_numpy(actions),
            "_lens": torch.from_numpy(lens),
        }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(
    env_config="configs/env.yml",
    data_seed=42,
    ratio_n=4,
    learnable_ratio_n=False,
    run_seed=42,
    batch_size=256,
    total_steps=39062,
    lr=6e-4,
    weight_decay=0.01,
    d_model=512,
    encoder_depth=2,
    main_depth=8,
    decoder_depth=2,
    n_heads=8,
    ratio_loss_weight=0.03,
    state_loss_weight=1e-3,
    action_loss_weight=1.0,
    n_levels=1,
    max_grad_norm=1.0,
    warmup_steps=1000,
    lr_min_ratio=0.1,
    use_wandb=False,
    wandb_project="hnet_trajectory",
    wandb_group=None,
    checkpoint_dir=".",
    save_steps=2000,
    eval_steps=500,
    eval_batch_size=128,
    restart_wandb=False,
):
    torch.manual_seed(run_seed)
    random.seed(run_seed)
    np.random.seed(run_seed)

    # ---- online data generators (deterministic via data_seed) ----
    train_ds = OnlineTrajectoryGenerator(env_config, mode="train", data_seed=data_seed)
    eval_ds = OnlineTrajectoryGenerator(env_config, mode="test", data_seed=data_seed + 1)

    state_shape = train_ds.state_shape
    state_dim = int(np.prod(state_shape))
    num_actions = train_ds.num_actions

    # ---- accelerator ----
    accelerator = Accelerator(
        log_with="wandb" if use_wandb else None,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)],
    )
    device = accelerator.device
    accelerator.print(
        f"ratio_n={ratio_n} | n_levels={n_levels} | state_dim={state_dim} | "
        f"num_actions={num_actions} | total_steps={total_steps} | data_seed={data_seed}"
    )

    # ---- model ----
    model = HNetLM(
        state_dim=state_dim,
        num_actions=num_actions,
        d_model=d_model,
        encoder_depth=encoder_depth,
        main_depth=main_depth,
        decoder_depth=decoder_depth,
        n_heads=n_heads,
        ratio_n=ratio_n,
        learnable_ratio_n=learnable_ratio_n,
        ratio_loss_weight=ratio_loss_weight,
        state_loss_weight=state_loss_weight,
        action_loss_weight=action_loss_weight,
        n_levels=n_levels,
    )
    n_params = sum(p.numel() for p in model.parameters())
    accelerator.print(f"Model parameters: {n_params:,}")

    # ---- optimizer & scheduler ----
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    def lr_lambda(step):
        if step < warmup_steps:
            return max(step, 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- prepare ----
    model, optimizer = accelerator.prepare(model, optimizer)

    # ---- wandb ----
    wandb_run_id = None
    if use_wandb:
        if not restart_wandb:
            ckpts = sorted(glob_mod.glob(os.path.join(checkpoint_dir, "checkpoint_step_*.pt")))
            for ckpt_path in reversed(ckpts):
                meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if "wandb_run_id" in meta:
                    wandb_run_id = meta["wandb_run_id"]
                    break

        wandb_config = dict(
            ratio_n=ratio_n, learnable_ratio_n=learnable_ratio_n, n_levels=n_levels,
            run_seed=run_seed, data_seed=data_seed, total_steps=total_steps,
            batch_size=batch_size, lr=lr, d_model=d_model, encoder_depth=encoder_depth,
            main_depth=main_depth, decoder_depth=decoder_depth, n_heads=n_heads,
            ratio_loss_weight=ratio_loss_weight, state_loss_weight=state_loss_weight,
            action_loss_weight=action_loss_weight, n_params=n_params,
        )
        init_kwargs = {}
        wandb_init = {}
        if wandb_run_id:
            wandb_init["id"] = wandb_run_id
            wandb_init["resume"] = "must"
        if wandb_group:
            wandb_init["group"] = wandb_group
            n_tag = f"learnable(init={ratio_n})" if learnable_ratio_n else str(ratio_n)
            lvl_tag = f"_{n_levels}lvl" if n_levels > 1 else ""
            wandb_init["name"] = f"ratio_n={n_tag}{lvl_tag}"
        if wandb_init:
            init_kwargs["wandb"] = wandb_init

        try:
            accelerator.init_trackers(wandb_project, config=wandb_config, init_kwargs=init_kwargs)
            if accelerator.is_main_process:
                wandb_run_id = wandb.run.id
        except Exception as e:
            if wandb_run_id:
                accelerator.print(f"Failed resume ({e}), starting new run")
                wandb_init.pop("id", None)
                wandb_init.pop("resume", None)
                init_kwargs = {"wandb": wandb_init} if wandb_init else {}
                accelerator.init_trackers(wandb_project, config=wandb_config, init_kwargs=init_kwargs)
                if accelerator.is_main_process:
                    wandb_run_id = wandb.run.id
            else:
                raise

    # ---- auto-resume from checkpoint ----
    resume_step = 0
    ckpts = sorted(glob_mod.glob(os.path.join(checkpoint_dir, "checkpoint_step_*.pt")))
    if ckpts:
        steps_and_paths = []
        for p in ckpts:
            m = re.search(r"checkpoint_step_(\d+)\.pt$", p)
            if m:
                steps_and_paths.append((int(m.group(1)), p))
        if steps_and_paths:
            steps_and_paths.sort()
            resume_step, latest_path = steps_and_paths[-1]
            ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
            accelerator.unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if ckpt.get("scheduler_state_dict"):
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if ckpt.get("train_rng_state"):
                train_ds._rng.setstate(ckpt["train_rng_state"])
            if ckpt.get("eval_rng_state"):
                eval_ds._rng.setstate(ckpt["eval_rng_state"])
            accelerator.print(f"Resumed from {latest_path} (step {resume_step})")

    # ---- checkpoint helper ----
    def save_checkpoint(step):
        if not accelerator.is_main_process:
            return
        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, f"checkpoint_step_{step}.pt")
        torch.save(
            dict(
                model_state_dict=accelerator.unwrap_model(model).state_dict(),
                optimizer_state_dict=optimizer.state_dict(),
                scheduler_state_dict=scheduler.state_dict(),
                step=step,
                wandb_run_id=wandb_run_id,
                train_rng_state=train_ds._rng.getstate(),
                eval_rng_state=eval_ds._rng.getstate(),
                config=dict(
                    ratio_n=ratio_n, learnable_ratio_n=learnable_ratio_n, n_levels=n_levels,
                    d_model=d_model, encoder_depth=encoder_depth,
                    main_depth=main_depth, decoder_depth=decoder_depth, n_heads=n_heads,
                    state_dim=state_dim, num_actions=num_actions, data_seed=data_seed,
                ),
            ),
            path,
        )
        accelerator.print(f"Saved checkpoint: {path}")

    # ---- training loop ----
    n_tag = "learnable" if learnable_ratio_n else str(ratio_n)
    lvl_tag = f" {n_levels}lvl" if n_levels > 1 else ""
    desc = f"HNet N={n_tag}{lvl_tag}"
    progress = tqdm(range(total_steps), desc=desc, disable=not accelerator.is_local_main_process)

    local_bs = batch_size // accelerator.num_processes

    for step in progress:
        if step < resume_step:
            scheduler.step()
            continue

        model.train()
        batch = train_ds.sample_batch(local_bs)
        batch = {k: v.to(device) for k, v in batch.items()}

        states = rearrange(batch["state"].float(), "b t ... -> b t (...)")
        actions = batch["action"].long()
        episode_lens = batch["_lens"]

        loss, log = model(states, actions, episode_lens=episode_lens)

        accelerator.backward(loss)
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

        # ---- logging ----
        log["grad_norm"] = grad_norm.item()
        log["lr"] = scheduler.get_last_lr()[0]
        cur_n = log.get("current_n", ratio_n)
        log["target_rate"] = 1.0 / cur_n if cur_n > 0 else 1.0

        if use_wandb and accelerator.is_main_process:
            accelerator.log({f"train/{k}": v for k, v in log.items()}, step=step)

        postfix = dict(
            loss=f"{log['total_loss']:.4f}",
            act=f"{log['action_loss']:.3f}",
            cr=f"{log['compression_rate']:.3f}",
        )
        if learnable_ratio_n:
            postfix["N"] = f"{log['current_n']:.2f}"
        progress.set_postfix(**postfix)

        # ---- eval ----
        if (step + 1) % eval_steps == 0 and accelerator.is_main_process:
            model.eval()
            with torch.no_grad():
                eval_batch = eval_ds.sample_batch(min(local_bs, eval_batch_size))
                eval_batch = {k: v.to(device) for k, v in eval_batch.items()}
                eval_states = rearrange(eval_batch["state"].float(), "b t ... -> b t (...)")
                eval_actions = eval_batch["action"].long()
                eval_lens = eval_batch["_lens"]
                _, eval_log = model(eval_states, eval_actions, episode_lens=eval_lens)

            if use_wandb:
                accelerator.log({f"eval/{k}": v for k, v in eval_log.items()}, step=step)
            accelerator.print(
                f"  [eval step {step+1}] action_loss={eval_log['action_loss']:.4f} "
                f"state_loss={eval_log['state_loss']:.4f} cr={eval_log['compression_rate']:.3f}"
            )

        # ---- checkpoint ----
        if (step + 1) % save_steps == 0:
            accelerator.wait_for_everyone()
            save_checkpoint(step + 1)

    # ---- cleanup ----
    accelerator.wait_for_everyone()
    save_checkpoint(total_steps)
    if use_wandb:
        accelerator.end_training()
    accelerator.print("Training complete.")


if __name__ == "__main__":
    fire.Fire(train)
