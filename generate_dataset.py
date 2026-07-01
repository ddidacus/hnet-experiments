"""Generate an offline trajectory dataset from NGoalsEnv using the BabyAI expert bot.

Usage:
    python generate_dataset.py --output_dir data/train --mode train --num_trajectories 100000 --num_workers 6
    python generate_dataset.py --output_dir data/test  --mode test  --num_trajectories 10000  --num_workers 6
"""

import os
import random
import numpy as np
import torch
import fire
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import minigrid


def _resolve_bot_cardinal(bot, env, last_action):
    from minigrid.core.actions import Actions

    for _ in range(10):
        try:
            action = bot.replan(last_action)
        except Exception:
            return None, last_action
        if action == Actions.left:
            env.unwrapped.agent_dir = (env.unwrapped.agent_dir - 1) % 4
        elif action == Actions.right:
            env.unwrapped.agent_dir = (env.unwrapped.agent_dir + 1) % 4
        elif action == Actions.forward:
            return env.unwrapped.agent_dir, action
        last_action = action
    return None, last_action


def collect_trajectory(env, seed, num_steps, state_shape):
    from minigrid.utils.baby_ai_bot import BabyAIBot

    state_obs = env.reset(seed=seed)[0]
    episode_state = np.zeros((num_steps, *state_shape), dtype=np.uint8)
    episode_action = np.zeros(num_steps, dtype=np.uint8)

    bot = BabyAIBot(env.unwrapped)
    last_action = None
    cumulative_reward = 0

    for step_idx in range(num_steps):
        cardinal, last_action = _resolve_bot_cardinal(bot, env, last_action)
        if cardinal is None:
            return None
        episode_state[step_idx] = state_obs["image"]
        episode_action[step_idx] = cardinal + 1
        state_obs, reward, terminated, truncated, _ = env.step(cardinal)
        cumulative_reward += reward
        if terminated:
            if cumulative_reward <= 0.0:
                return None
            length = step_idx + 1
            return dict(state=episode_state[:length], action=episode_action[:length], length=length)
    return None


def _collect_one(env_config, mode, num_steps, state_shape, max_seed, min_len):
    from minigrid.wrappers import SymbolicObsWrapper
    from environments.ngoals import NGoalsEnv

    env = SymbolicObsWrapper(NGoalsEnv(seed=random.randint(1, max_seed), config=env_config, mode=mode))
    while True:
        seed = random.randint(1, max_seed)
        traj = collect_trajectory(env, seed, num_steps, state_shape)
        if traj is not None and traj["length"] >= min_len:
            env.close()
            return traj


def generate(
    output_dir="data/train",
    env_config="configs/env.yml",
    mode="train",
    num_trajectories=100_000,
    num_workers=6,
    max_seed=10_000_000,
    min_trajectory_len=10,
    chunk_size=10_000,
    seed=42,
):
    random.seed(seed)
    np.random.seed(seed)

    from minigrid.wrappers import SymbolicObsWrapper
    from environments.ngoals import NGoalsEnv

    inner = NGoalsEnv(seed=1, config=env_config, mode=mode)
    temp_env = SymbolicObsWrapper(inner)
    state_shape = temp_env.observation_space["image"].shape
    num_steps = inner.max_steps
    num_actions = int(inner.action_space.n) + 1
    temp_env.close()

    os.makedirs(output_dir, exist_ok=True)
    print(f"Generating {num_trajectories} trajectories | mode={mode} | state_shape={state_shape} | max_steps={num_steps}")

    ctx = mp.get_context("spawn")
    executor = ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) if num_workers > 1 else None
    args = (env_config, mode, num_steps, state_shape, max_seed, min_trajectory_len)

    all_states, all_actions, all_lens = [], [], []
    collected = 0
    chunk_idx = 0

    pbar = tqdm(total=num_trajectories, desc=f"Collecting ({mode})")
    while collected < num_trajectories:
        batch_n = min(chunk_size, num_trajectories - collected)
        if executor is not None:
            futures = [executor.submit(_collect_one, *args) for _ in range(batch_n)]
            trajs = [f.result() for f in futures]
        else:
            trajs = [_collect_one(*args) for _ in range(batch_n)]

        max_len = max(t["length"] for t in trajs)
        states = np.zeros((batch_n, max_len, *state_shape), dtype=np.uint8)
        actions = np.zeros((batch_n, max_len), dtype=np.uint8)
        lens = np.zeros(batch_n, dtype=np.int32)
        for i, t in enumerate(trajs):
            L = t["length"]
            states[i, :L] = t["state"]
            actions[i, :L] = t["action"]
            lens[i] = L

        path = os.path.join(output_dir, f"chunk_{chunk_idx:04d}.pt")
        torch.save({"states": torch.from_numpy(states), "actions": torch.from_numpy(actions), "lens": torch.from_numpy(lens)}, path)

        collected += batch_n
        chunk_idx += 1
        pbar.update(batch_n)

    pbar.close()
    if executor is not None:
        executor.shutdown(wait=False)

    meta = dict(
        num_trajectories=collected,
        num_chunks=chunk_idx,
        chunk_size=chunk_size,
        state_shape=list(state_shape),
        num_actions=num_actions,
        max_steps=num_steps,
        mode=mode,
        env_config=env_config,
    )
    torch.save(meta, os.path.join(output_dir, "meta.pt"))
    print(f"Done. {collected} trajectories in {chunk_idx} chunks at {output_dir}/")


if __name__ == "__main__":
    fire.Fire(generate)
