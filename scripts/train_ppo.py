"""PPO (CleanRL-style, single file) for HERA-DualArm-PlateClean-v0, state-only actor + asymmetric critic.

Actor input : proprioception + contact            (real sensors only)
Critic input: actor input + info["privileged"]    (plate pose/vel, sponge-vs-plate, per-region cleanliness c_i)

  python scripts/train_ppo.py --total-timesteps 2000000 --num-envs 8 --curriculum plate_fixed
CPU smoke test (proves it runs, says nothing about learning):
  python scripts/train_ppo.py --total-timesteps 4096 --num-envs 2 --num-steps 256
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hera  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", default="ppo_state_asym")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--curriculum", default="plate_fixed", choices=["plate_fixed", "plate_free", "plate_randomized"])
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--num-steps", type=int, default=256, help="rollout length per env per update")
    p.add_argument("--async-envs", action="store_true")
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--anneal-lr", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--save-dir", default="runs")
    p.add_argument("--torch-threads", type=int, default=2)
    a = p.parse_args()
    a.batch_size = a.num_envs * a.num_steps
    a.minibatch_size = a.batch_size // a.num_minibatches
    a.num_iterations = max(1, a.total_timesteps // a.batch_size)
    return a


class RunningMeanStd:
    def __init__(self, shape, eps=1e-4):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), eps

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


def layer(i, o, std=np.sqrt(2), bias=0.0):
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.constant_(lin.bias, bias)
    return lin


class AsymmetricAgent(nn.Module):
    def __init__(self, actor_dim, critic_dim, act_dim, hidden=128):
        super().__init__()
        self.actor_mean = nn.Sequential(layer(actor_dim, hidden), nn.ReLU(), layer(hidden, hidden), nn.ReLU(),
                                        layer(hidden, act_dim, std=0.01))
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.5))
        self.critic = nn.Sequential(layer(critic_dim, hidden), nn.ReLU(), layer(hidden, hidden), nn.ReLU(),
                                    layer(hidden, 1, std=1.0))

    def value(self, critic_x):
        return self.critic(critic_x)

    def act(self, actor_x, action=None):
        mean = self.actor_mean(actor_x)
        dist = Normal(mean, self.actor_logstd.expand_as(mean).exp())
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1)


def actor_input(obs):
    return np.concatenate([obs["proprioception"], obs["contact"]], axis=-1)


def main():
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    run_dir = Path(args.save_dir) / f"{args.exp_name}_{args.curriculum}_s{args.seed}_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    make = lambda: gym.make(hera.ENV_ID, observation_mode="state", curriculum=args.curriculum)
    Vec = gym.vector.AsyncVectorEnv if args.async_envs else gym.vector.SyncVectorEnv
    envs = Vec([make for _ in range(args.num_envs)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    obs, info = envs.reset(seed=args.seed)
    a_dim = actor_input(obs).shape[1]
    c_dim = a_dim + info["privileged"].shape[1]
    act_dim = envs.single_action_space.shape[0]
    print(f"actor_dim={a_dim} critic_dim={c_dim} act_dim={act_dim} (privileged={c_dim - a_dim})")

    agent = AsymmetricAgent(a_dim, c_dim, act_dim, args.hidden)
    n_params = sum(p.numel() for p in agent.parameters())
    print(f"params: total={n_params} actor={sum(p.numel() for p in agent.actor_mean.parameters()) + act_dim}")
    opt = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    a_rms, c_rms = RunningMeanStd(a_dim), RunningMeanStd(c_dim)

    N, T = args.num_envs, args.num_steps
    buf_a = np.zeros((T, N, a_dim), np.float32); buf_c = np.zeros((T, N, c_dim), np.float32)
    buf_act = np.zeros((T, N, act_dim), np.float32); buf_logp = np.zeros((T, N), np.float32)
    buf_rew = np.zeros((T, N), np.float32); buf_done = np.zeros((T, N), np.float32)
    buf_val = np.zeros((T, N), np.float32)

    raw_a = actor_input(obs); raw_c = np.concatenate([raw_a, info["privileged"]], 1)
    ep_ret, ep_len = np.zeros(N), np.zeros(N, int)
    finished = []
    global_step, t0 = 0, time.time()

    for it in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            opt.param_groups[0]["lr"] = args.learning_rate * (1 - (it - 1) / args.num_iterations)
        a_rms.update(raw_a); c_rms.update(raw_c)
        for t in range(T):
            global_step += N
            xa, xc = a_rms(raw_a), c_rms(raw_c)
            with torch.no_grad():
                act, logp, _ = agent.act(torch.from_numpy(xa))
                val = agent.value(torch.from_numpy(xc)).squeeze(1)
            act_np = act.numpy()
            obs, rew, term, trunc, info = envs.step(np.clip(act_np, -1, 1))
            rew = rew.astype(np.float32).copy()
            ep_ret += rew; ep_len += 1
            done = term | trunc
            # bootstrap truncated episodes from the critic's value of the true final state
            if trunc.any():
                fi = info["final_info"]
                for i in np.where(trunc & ~term)[0]:
                    fo = info["final_obs"][i]
                    fc = np.concatenate([actor_input(fo), fi["privileged"][i]])[None]
                    with torch.no_grad():
                        rew[i] += args.gamma * agent.value(torch.from_numpy(c_rms(fc))).item()
            for i in np.where(done)[0]:
                fi = info["final_info"]
                finished.append(dict(ret=ep_ret[i], len=int(ep_len[i]), cov=float(fi["coverage"][i]),
                                     success=bool(fi["is_success"][i]), viol=str(fi["safety_violation"][i])))
                ep_ret[i], ep_len[i] = 0, 0
            buf_a[t], buf_c[t], buf_act[t], buf_logp[t] = xa, xc, act_np, logp.numpy()
            buf_rew[t], buf_done[t], buf_val[t] = rew, done, val.numpy()
            raw_a = actor_input(obs); raw_c = np.concatenate([raw_a, info["privileged"]], 1)

        with torch.no_grad():
            next_val = agent.value(torch.from_numpy(c_rms(raw_c))).squeeze(1).numpy()
        adv = np.zeros_like(buf_rew); last = 0
        for t in reversed(range(T)):
            nv = next_val if t == T - 1 else buf_val[t + 1]
            nonterm = 1.0 - buf_done[t]
            delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
            adv[t] = last = delta + args.gamma * args.gae_lambda * nonterm * last
        ret = adv + buf_val

        b = lambda x: torch.from_numpy(x.reshape(T * N, *x.shape[2:]))
        ba, bc, bact, blogp, badv, bret, bval = map(b, (buf_a, buf_c, buf_act, buf_logp, adv, ret, buf_val))
        idx = np.arange(args.batch_size)
        clipfracs = []
        for _ in range(args.update_epochs):
            np.random.shuffle(idx)
            for s in range(0, args.batch_size, args.minibatch_size):
                mb = idx[s:s + args.minibatch_size]
                _, newlogp, ent = agent.act(ba[mb], bact[mb])
                ratio = (newlogp - blogp[mb]).exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (newlogp - blogp[mb])).mean()
                    clipfracs.append(((ratio - 1).abs() > args.clip_coef).float().mean().item())
                madv = (badv[mb] - badv[mb].mean()) / (badv[mb].std() + 1e-8)
                pg_loss = torch.max(-madv * ratio, -madv * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                v = agent.value(bc[mb]).squeeze(1)
                v_clip = bval[mb] + (v - bval[mb]).clamp(-args.clip_coef, args.clip_coef)
                v_loss = 0.5 * torch.max((v - bret[mb]) ** 2, (v_clip - bret[mb]) ** 2).mean()
                loss = pg_loss - args.ent_coef * ent.mean() + args.vf_coef * v_loss
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        recent = finished[-20:]
        log = dict(iter=it, step=global_step, sps=int(global_step / (time.time() - t0)),
                   pg_loss=round(pg_loss.item(), 4), v_loss=round(v_loss.item(), 4),
                   approx_kl=round(approx_kl.item(), 5), clipfrac=round(float(np.mean(clipfracs)), 3),
                   episodes=len(finished))
        if recent:
            log.update(ep_return=round(float(np.mean([e["ret"] for e in recent])), 3),
                       ep_len=round(float(np.mean([e["len"] for e in recent])), 1),
                       coverage=round(float(np.mean([e["cov"] for e in recent])), 3),
                       success=round(float(np.mean([e["success"] for e in recent])), 2),
                       safety_term=round(float(np.mean([e["viol"] != "" for e in recent])), 2))
        print(json.dumps(log), flush=True)
        with open(run_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")

    torch.save(dict(agent=agent.state_dict(), a_rms=vars(a_rms), c_rms=vars(c_rms), args=vars(args)),
               run_dir / "agent.pt")
    print(f"saved {run_dir / 'agent.pt'}")
    envs.close()


if __name__ == "__main__":
    main()
