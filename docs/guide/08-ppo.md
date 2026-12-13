# Chapter 8: PPO, the whole training loop

Code: `football/ppo.py` (the algorithm) and `train.py` (the loop around it). This chapter ties chapters 1–7 together and shows a real training run.

## The loop, one iteration

```
1. collect     4096 games × 32 steps = 131,072 steps, actor plays (sampling), critic judges
2. GAE         turn rewards + critic values into an advantage for every step     (chapter 6)
3. update      4 epochs over the same data, 8 minibatches each = 32 gradient steps (chapters 7 + below)
4. repeat
```

Each iteration is about 0.9 seconds on the RTX 5090. A 300-iteration run is about 5 minutes (39 million game-steps).

## Why not just "raise the probability of good actions"?

The simple way (policy gradient) takes one step, then must throw the data away, because the policy changed and the data no longer describes it. That wastes the experience.

Worse, one big step can wreck a good policy: the network changes, plays worse, collects worse data, learns from it, and spirals down.

**PPO's idea: reuse the data a few times, but forbid big changes.** That is the "proximal" (nearby) in the name.

## The ratio and the clip

For each stored action, compare the probability the *current* weights give it with the probability when it was played:

```
ratio = new_probability / old_probability
```

- `ratio = 1`: nothing changed yet. After a few gradient steps, `ratio > 1` means the action got more likely.

The loss (in `ppo.update`):

```python
loss1 = -adv * ratio
loss2 = -adv * ratio.clamp(1 - 0.2, 1 + 0.2)
policy_loss = max(loss1, loss2).mean()
```

Read it with an example. An action with `adv = +2` (good):
- Raising its ratio lowers the loss → gradient pushes the ratio up. ✔
- But once `ratio > 1.2`, `loss2` stops getting better (clamped), `max()` picks it, and the gradient is zero. **The push stops.** The action is already 20% more likely; enough for one iteration.

An action with `adv = −2` (bad): the same in mirror image; pushing its ratio down stops at 0.8.

So no single action's probability can change more than about 20% per iteration, however large its advantage. That is the safety rail.

`approx_kl` and `clip_frac` in the log measure how far the policy moved. Healthy: `approx_kl` around 0.001–0.01, `clip_frac` a few percent.

## The full loss

```
loss = policy_loss + 0.5 × value_loss − 0.01 × entropy
```

(0.5 and 0.01 are the `vf_coef` and `ent_coef` weights.)

## A real run

`python train.py --name stage1 --iters 300` on this machine (seed 0, defaults). Goal rate is measured on 2048 fresh games, one episode each, using the same sampled actions as training.

| iteration | goal rate | steps to goal | mean std |
|---|---|---|---|
| 1 | 0.1% | – | 0.61 |
| 50 | 0.5% | – | 0.68 |
| 100 | 1.2% | 108 | 0.82 |
| 160 | 4.5% | 163 | 1.12 |
| 190 | 11.7% | 150 | 1.31 |
| 220 | 19.3% | 162 | 1.51 |
| 235 | 63.8% | 176 | 1.56 |
| **250** | **99.0%** | 110 | 1.53 |
| 265 | 100% | 81 | 1.48 |
| 300 | 100% | 74 | 1.44 |

Final check on 16,384 new games (different seed):

| player | goal rate | steps to goal |
|---|---|---|
| random | 0.23% | 211 |
| trained, sampled actions | **100.00%** | 74.7 |
| trained, mean actions (no noise) | **100.00%** | 72.1 |

### Things worth noticing in the curve

1. **A long plateau, then a sudden jump.** Nothing visible for ~170 iterations, then 4% → 99% in 80. A likely explanation (a hypothesis, not tested here): the first phase learns the *hints* (move toward the ball, push it toward the goal), and only once the player reliably gets the ball moving toward goal can it find the goal bonus and learn to finish. The "no hints" experiment in Try it 3 would test this; the earlier goal-only attempt never got past the equivalent of the first phase.
2. **The critic loss rises while learning gets going** (0.0003 → 0.004). That is not failure: as goals appear, returns get bigger and more varied, and the critic has more to predict.
3. **Exploration spread grew instead of shrinking** (0.61 → 1.5), and stays high. Normally it narrows as the player gets confident. Two likely reasons: the entropy bonus rewards spread, and the policy-gradient signal for the spread is weak when advantages are small. With actions clipped to −1..1, a spread of 1.5 means many actions saturate at ±1. It still scores 100%, but it is not tidy: a good next experiment is `--ent-coef 0.001` (try it).
4. **The mean actions do as well as the sampled ones**, so the learned behaviour is in the mean, not luck from noise.

### What was *not* tested

- Only one seed. A single run could be lucky or unlucky; the plateau length will vary with the seed.
- We did not run the "no hints" experiment (chapter 2, try-it 1) or tune any hyperparameter. The defaults worked first try.
- "100%" is for random starts in this simple world with no opponents.

## The files a run produces

`runs/<name>/log.csv`: one row per iteration: `goal_rate, steps_to_goal, mean_reward, std, policy_loss, value_loss, entropy, approx_kl, clip_frac, secs, dw_*`.
`runs/<name>/model_0025.pt, model_0050.pt, ...` and `model.pt` (latest): saved networks, a few KB each. Load one with `model.load_state_dict(torch.load(path))`.

## Try it

1. Run `python train.py --name seed1 --seed 1` and compare when the goal rate jumps. Is the plateau the same length?
2. Run with `--ent-coef 0.0` and then `0.03`. Predict first: does `std` still grow? Which reaches 90% first?
3. Edit `W_BALL_APPROACH` and `W_BALL_TO_GOAL` in `football/env.py` to 0 and run 300 iterations. This is the goal-only experiment from the first attempt.
4. Print `ratio.min()` and `ratio.max()` inside `ppo.update`. How far does it stray from [0.8, 1.2]? Why does it stray at all?
