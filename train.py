"""Train the stage-1 player with PPO.

    python train.py                     # train, log to runs/<name>/log.csv
    python train.py --random            # measure what a random player scores (the baseline)
"""
import argparse
import csv
import os
import time

import torch

from football.env import FootballEnv
from football.model import ActorCritic
from football import ppo
from football.dashboard import Dashboard


def layer_changes(before, model):
    """Mean |change| per weight matrix since `before` (a dict of copies). Shows WHERE learning happens."""
    out = {}
    for name, p in model.named_parameters():
        if name.endswith("weight"):
            out["dw_" + name.replace(".weight", "").replace(".", "_")] = (p.detach() - before[name]).abs().mean().item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="stage1")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--n-envs", type=int, default=4096)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=16384)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--random", action="store_true", help="only measure the random-player baseline")
    ap.add_argument("--port", type=int, default=8800, help="dashboard port")
    ap.add_argument("--no-dashboard", action="store_true", help="train without the live web page")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device

    if args.random:
        rate, steps = ppo.evaluate(FootballEnv, lambda o: torch.randn(o.shape[0], 4, device=dev),
                                   n=8192, device=dev)
        print(f"random player: goal rate {rate:.4f}, mean steps to goal {steps:.0f}")
        return

    env = FootballEnv(args.n_envs, device=dev, seed=args.seed)
    model = ActorCritic().to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    obs = env.reset()

    dash = None
    if not args.no_dashboard:
        baseline, _ = ppo.evaluate(FootballEnv, lambda o: torch.randn(o.shape[0], 4, device=dev),
                                   n=8192, device=dev)
        dash = Dashboard(model, port=args.port, baseline=baseline,
                         steps_per_iter=args.n_envs * args.horizon)
        print(f"dashboard: http://127.0.0.1:{args.port}/   (random-player goal rate {baseline:.2%})")

    run_dir = os.path.join("runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    log_file = open(os.path.join(run_dir, "log.csv"), "w", newline="")
    writer = None

    print(f"device={dev}  games={args.n_envs}  steps/iter={args.n_envs * args.horizon:,}")
    t_start = time.time()
    total_steps = 0
    goal_rate = steps_to_goal = float("nan")
    for it in range(1, args.iters + 1):
        t0 = time.time()
        batch, obs = ppo.collect(env, model, obs, args.horizon)
        with torch.no_grad():
            last_value = model.value(obs)
        adv, ret = ppo.compute_gae(batch["rew"], batch["val"], batch["done"], last_value,
                                   args.gamma, args.lam)
        before = {n: p.detach().clone() for n, p in model.named_parameters() if n.endswith("weight")}
        stats = ppo.update(model, optimizer, batch, adv, ret, epochs=args.epochs,
                           minibatch=args.minibatch, ent_coef=args.ent_coef)
        total_steps += args.n_envs * args.horizon

        if it % args.eval_every == 0 or it == 1:
            goal_rate, steps_to_goal = ppo.evaluate(
                FootballEnv, lambda o: model.act(o)[0], n=2048, device=dev)

        row = {"iter": it, "total_steps": total_steps,
               "mean_reward": batch["rew"].mean().item(),
               "goal_rate": goal_rate, "steps_to_goal": steps_to_goal,
               "std": model.log_std.exp().mean().item(),
               "secs": time.time() - t0, **stats, **layer_changes(before, model)}
        row["steps_per_sec"] = args.n_envs * args.horizon / row["secs"]
        if writer is None:
            writer = csv.DictWriter(log_file, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        log_file.flush()
        if dash:
            dash.publish(model, row, before)

        if it % 10 == 0 or it == 1:
            print(f"it {it:4d} | goal {goal_rate:6.1%} | steps-to-goal {steps_to_goal:5.0f} | "
                  f"reward/step {row['mean_reward']:+.4f} | entropy {stats['entropy']:.2f} | "
                  f"kl {stats['approx_kl']:.4f} | {row['secs']:.2f}s")
        if it % 25 == 0 or it == args.iters:
            torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
            torch.save(model.state_dict(), os.path.join(run_dir, f"model_{it:04d}.pt"))

    print(f"done in {time.time() - t_start:.0f}s -> {run_dir}")
    if dash:
        print("dashboard still running with the final weights. Ctrl+C to quit.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
