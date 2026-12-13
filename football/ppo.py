"""PPO (Proximal Policy Optimization), written out in full.

One training iteration:
    1. collect():     play `horizon` steps in every game with the current actor.
    2. compute_gae(): score every action: was it better or worse than the critic expected?
    3. update():      change the weights a little so good actions become more likely
                      and the critic predicts better. Repeat on the same data a few times.
"""
import torch


def collect(env, model, obs, horizon):
    """Play `horizon` steps in all games. Returns the experience and the new current obs.

    Every tensor is shaped (horizon, n_games, ...): time first, then game.
    """
    n = env.n
    o = torch.zeros(horizon, n, env.obs_dim, device=env.device)
    a = torch.zeros(horizon, n, env.act_dim, device=env.device)
    logp = torch.zeros(horizon, n, device=env.device)
    val = torch.zeros(horizon, n, device=env.device)
    rew = torch.zeros(horizon, n, device=env.device)
    done = torch.zeros(horizon, n, dtype=torch.bool, device=env.device)

    for t in range(horizon):
        action, lp, v = model.act(obs)               # actor samples; critic judges
        next_obs, r, d, _ = env.step(action)         # the world moves
        o[t], a[t], logp[t], val[t], rew[t], done[t] = obs, action, lp, v, r, d
        obs = next_obs
    return {"obs": o, "act": a, "logp": logp, "val": val, "rew": rew, "done": done}, obs


def compute_gae(rew, val, done, last_value, gamma=0.99, lam=0.95):
    """Generalized Advantage Estimation.

    delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)       "how much better than expected was this step?"
    A_t     = delta_t + gamma*lam * A_{t+1}           "...adding up the next steps' surprises too"

    lam=0 trusts only the one-step surprise (low noise, biased by the critic's errors);
    lam=1 adds up every future surprise (unbiased, noisy). 0.95 is the usual middle.
    A game that ended (done) has no future, so the chain is cut there.

    Returns advantages and "returns" (= advantage + value: the target for the critic).
    """
    horizon = rew.shape[0]
    adv = torch.zeros_like(rew)
    running = torch.zeros_like(last_value)
    for t in reversed(range(horizon)):
        next_value = last_value if t == horizon - 1 else val[t + 1]
        alive = (~done[t]).float()                   # 0 if the game ended at this step
        delta = rew[t] + gamma * next_value * alive - val[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
    return adv, adv + val


def update(model, optimizer, batch, adv, ret,
           epochs=4, minibatch=16384, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5):
    """Learn from one batch of experience. Returns averaged diagnostics."""
    obs = batch["obs"].flatten(0, 1)                 # (horizon*n_games, ...)
    act = batch["act"].flatten(0, 1)
    old_logp = batch["logp"].flatten()
    adv = adv.flatten()
    ret = ret.flatten()
    # Only the sign and relative size of advantages matter, so rescale to mean 0, std 1.
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
    n_updates = 0
    size = obs.shape[0]
    for _ in range(epochs):
        order = torch.randperm(size, device=obs.device)       # shuffle, then take chunks
        for start in range(0, size, minibatch):
            i = order[start:start + minibatch]
            new_logp, entropy, value = model.evaluate(obs[i], act[i])

            # ratio = how much more (>1) or less (<1) likely the NEW weights make the old action
            ratio = (new_logp - old_logp[i]).exp()
            # Good action (adv>0): want ratio up, but stop rewarding it past 1+clip.
            # Bad action (adv<0): want ratio down, but stop past 1-clip.
            # Taking the worse (max of the two losses) is the "clip": no huge, risky steps.
            loss1 = -adv[i] * ratio
            loss2 = -adv[i] * ratio.clamp(1 - clip, 1 + clip)
            policy_loss = torch.max(loss1, loss2).mean()

            value_loss = 0.5 * ((value - ret[i]) ** 2).mean()   # critic: predict the return
            # Entropy bonus: a little reward for staying random, so it keeps exploring.
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy.mean()

            optimizer.zero_grad()
            loss.backward()                                    # backprop: gradient of loss for every weight
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()                                   # Adam moves each weight a little

            with torch.no_grad():
                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.mean().item()
                stats["approx_kl"] += ((ratio - 1) - (ratio.log())).mean().item()
                stats["clip_frac"] += ((ratio - 1).abs() > clip).float().mean().item()
            n_updates += 1
    return {k: v / n_updates for k, v in stats.items()}


@torch.no_grad()
def evaluate(env_cls, policy, n=2048, seed=12345, device="cpu"):
    """Fair test: fresh games, each played until its FIRST episode ends.

    Counting finished episodes during training favours fast goals (they finish more
    often), so we use this cleaner measure for the headline numbers.
    policy: function obs -> action.
    Returns goal rate and mean steps-to-goal (goal games only).
    """
    env = env_cls(n, device=device, seed=seed)
    obs = env.reset()
    first_done = torch.zeros(n, dtype=torch.bool, device=env.device)
    scored = torch.zeros(n, dtype=torch.bool, device=env.device)
    steps = torch.zeros(n, device=env.device)
    for _ in range(env.max_steps):
        obs, _, d, info = env.step(policy(obs))
        newly = d & ~first_done
        scored |= newly & info["goal"]
        steps[newly & info["goal"]] = info["ep_len"][newly & info["goal"]].float()
        first_done |= d
        if first_done.all():
            break
    goal_rate = scored.float().mean().item()
    mean_steps = steps[scored].mean().item() if scored.any() else float("nan")
    return goal_rate, mean_steps
