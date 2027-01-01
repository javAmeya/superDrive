"""Train Dreamer V1: world model, then actor and value in imagination."""
import argparse
import os
import time

import numpy as np
import torch

from collect import add_step
from models import Actor, ValueModel, WorldModel
from replay_buffer import ReplayBuffer
from storage import load_checkpoint, save_checkpoint, save_episode


def to_tensors(batch, device):
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


def update(optimizer, loss, model, clip=100.0):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()


def imagine(world, actor, feat, horizon):
    """Roll out the actor from (N, feat) states. Returns (horizon + 1, N, feat)."""
    h, z = feat.split([world.rssm.deter, world.rssm.stoch], -1)
    feats = [feat]
    for _ in range(horizon):
        action = actor(feats[-1].detach())
        h, z, _ = world.rssm.imagine_step(h, z, action)
        feats.append(torch.cat([h, z], -1))
    return torch.stack(feats)


def lambda_returns(reward, value, discount, lam=0.95):
    """All inputs are (H, N) for states s1..sH. Returns targets for s0..s(H-1)."""
    ret = value[-1]
    returns = []
    for t in reversed(range(len(reward))):
        ret = reward[t] + discount[t] * ((1 - lam) * value[t] + lam * ret)
        returns.append(ret)
    return torch.stack(returns[::-1])


def train_behaviour(world, actor, value, actor_opt, value_opt, start, terminated,
                    horizon=15, gamma=0.99):
    # freeze weights only: gradients must still flow THROUGH them to the actor
    world.requires_grad_(False)
    value.requires_grad_(False)
    feats = imagine(world, actor, start, horizon)
    reward = world.reward_head(feats[1:]).squeeze(-1)
    discount = gamma * torch.sigmoid(world.continue_head(feats[1:]).squeeze(-1))
    returns = lambda_returns(reward, value(feats[1:]), discount)
    # chance that each path is still alive; zero if it started on a crash
    alive = 1.0 - terminated[None]
    weight = torch.cumprod(torch.cat([alive, discount[:-1]]), 0).detach()
    actor_loss = -(weight * returns).mean()
    update(actor_opt, actor_loss, actor)
    world.requires_grad_(True)
    value.requires_grad_(True)

    error = value(feats[:-1].detach()) - returns.detach()
    value_loss = 0.5 * (weight * error.pow(2)).mean()
    update(value_opt, value_loss, value)
    return {"actor": actor_loss.item(), "value": value_loss.item()}


@torch.no_grad()
def collect_episode(env, world, actor, device, noise=0.3):
    """Drive one episode with the learned policy plus exploration noise."""
    obs, _ = env.reset()
    h, z = world.rssm.initial(1, device)
    action = torch.zeros(1, env.action_dim, device=device)
    episode = {}
    add_step(episode, obs, np.zeros(env.action_dim, np.float32), 0.0, False, False)
    terminated = truncated = False
    while not (terminated or truncated):
        image = torch.as_tensor(obs["image"], device=device).float()[None] / 255.0
        vector = torch.as_tensor(obs["vector"], device=device)[None]
        embed = torch.cat([world.encoder(image), vector], -1)
        h, z, _, _ = world.rssm.observe_step(h, z, action, embed)
        action = actor(torch.cat([h, z], -1))
        action = (action + noise * torch.randn_like(action)).clamp(-1.0, 1.0)
        command = action[0].cpu().numpy()
        obs, reward, terminated, truncated, _ = env.step(command)
        add_step(episode, obs, command, reward, terminated, truncated)
    return episode


@torch.no_grad()
def save_preview(world, buffer, device, path):
    """Top rows: real frames. Bottom rows: imagined from actions only."""
    import imageio
    batch = to_tensors(buffer.sample(4, validation=bool(buffer.val)), device)
    imagined = world.open_loop(batch, context=5, horizon=15).clamp(0, 1)
    real = batch["image"][:, 5:20]
    rows = torch.cat([real, imagined], 0)  # (8, 15, 3, 64, 64)
    grid = rows.permute(0, 3, 1, 4, 2).reshape(8 * 64, 15 * 64, 3)
    imageio.imwrite(path, (grid * 255).byte().cpu().numpy())


def main():
    parser = argparse.ArgumentParser()
    root = "/content/drive/MyDrive/dreamer-carla"
    parser.add_argument("--data", default=root + "/replay")
    parser.add_argument("--out", default=root + "/checkpoints")
    parser.add_argument("--steps", type=int, default=100000, help="total updates")
    parser.add_argument("--pretrain", type=int, default=5000,
                        help="updates before the actor starts driving")
    parser.add_argument("--collect-every", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--length", type=int, default=50)
    parser.add_argument("--offline", action="store_true", help="never use CARLA")
    parser.add_argument("--save-every", type=int, default=1000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    buffer = ReplayBuffer(args.data, args.length)
    if not buffer.train:
        raise SystemExit(f"No usable episodes in {args.data}; run collect.py first")

    world = WorldModel().to(device)
    actor = Actor().to(device)
    value = ValueModel().to(device)
    models = {"world": world, "actor": actor, "value": value}
    optimizers = {
        "world": torch.optim.Adam(world.parameters(), lr=6e-4),
        "actor": torch.optim.Adam(actor.parameters(), lr=8e-5),
        "value": torch.optim.Adam(value.parameters(), lr=8e-5),
    }
    path = os.path.join(args.out, "latest.pt")
    step = load_checkpoint(path, models, optimizers, device)
    print("starting at update", step)
    os.makedirs(args.out, exist_ok=True)

    env = None
    start_time = time.time()
    try:
        while step < args.steps:
            batch = to_tensors(buffer.sample(args.batch), device)
            loss, parts, feat = world.loss(batch)
            update(optimizers["world"], loss, world)
            parts.update(train_behaviour(
                world, actor, value, optimizers["actor"], optimizers["value"],
                feat.flatten(0, 1), batch["terminated"].flatten()))
            step += 1

            if step % 100 == 0:
                text = " ".join(f"{k} {v:.3f}" for k, v in parts.items())
                print(f"update {step} {text} ({time.time() - start_time:.0f}s)")

            if (not args.offline and step >= args.pretrain
                    and step % args.collect_every == 0):
                if env is None:
                    from carla_env import CarlaDriveEnv
                    env = CarlaDriveEnv(seed=int(time.time()))
                episode = collect_episode(env, world, actor, device)
                save_episode(args.data, episode)
                buffer.add_episode(episode)
                print(f"drove {len(episode['reward']) - 1} steps, "
                      f"return {sum(episode['reward']):.1f}")

            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(path, step, models, optimizers)
                save_preview(world, buffer, device,
                             os.path.join(args.out, "preview.png"))
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()