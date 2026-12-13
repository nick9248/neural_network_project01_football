# Chapter 6: Advantage and GAE

Code: `football/ppo.py::compute_gae`. Tests: `tests/test_ppo.py`.

## Advantage: was this action better than usual?

Chapter 5 gave us the critic's value `V(s)`. After the player acts, the world gives a reward `r` and a new situation `s'`. One step of evidence about the action:

```
delta = r + γ·V(s') − V(s)
        └──── what we got ────┘   └ what we expected ┘
```

- `delta > 0`: better than the critic expected. Make that action more likely.
- `delta < 0`: worse. Make it less likely.
- `delta ≈ 0`: no news.

This one-step `delta` is a noisy, short-sighted judgement. A pass whose payoff comes 30 steps later shows up as `delta ≈ 0` now.

## GAE: add up the next steps' surprises too

**Generalized Advantage Estimation** takes the action's `delta` and adds a fading share of the next step's, and the one after:

```
A_t = delta_t + (γλ)·delta_{t+1} + (γλ)²·delta_{t+2} + ...
```

Computed backwards in one pass: `A_t = delta_t + γλ · A_{t+1}`. That is the loop in `compute_gae`.

`λ` (lambda) is a dial:
- `λ = 0`: only the one-step `delta`. Low noise, but it trusts the critic completely, so a wrong critic misleads.
- `λ = 1`: add up all future surprises. No trust in the critic, but very noisy.
- `λ = 0.95` (ours): the usual middle.

## Worked example, 5 steps

γ = 0.9, λ = 0.8 (round numbers for hand-work; the code uses 0.99 and 0.95). The game ends by a goal at step 4. Critic values and rewards:

| step | reward r | V(s) | V(next) | delta = r + 0.9·V(next) − V |
|---|---|---|---|---|
| 0 | 0 | 0.3 | 0.4 | 0 + 0.36 − 0.3 = **0.06** |
| 1 | 0.1 | 0.4 | 0.5 | 0.1 + 0.45 − 0.4 = **0.15** |
| 2 | 0 | 0.5 | 0.6 | 0 + 0.54 − 0.5 = **0.04** |
| 3 | 0 | 0.6 | 0.7 | 0 + 0.63 − 0.6 = **0.03** |
| 4 | 1 | 0.7 | (game over: 0) | 1 + 0 − 0.7 = **0.30** |

Now backwards with `γλ = 0.72`:

| step | A = delta + 0.72 · A(next) |
|---|---|
| 4 | 0.300 |
| 3 | 0.03 + 0.72 × 0.300 = 0.246 |
| 2 | 0.04 + 0.72 × 0.246 = 0.217 |
| 1 | 0.15 + 0.72 × 0.217 = 0.306 |
| 0 | 0.06 + 0.72 × 0.306 = 0.281 |

Look: the goal's surprise (0.30 at step 4) reaches back and gives credit to all earlier steps, fading with distance. Step 1 has the most credit because it *also* had a big surprise of its own (0.15).

`tests/test_ppo.py` checks this logic: with `λ=1` and a zero critic, GAE gives the plain discounted returns from chapter 5; and the chain is cut where a game ends.

## What GAE hands to the critic

`return = advantage + V`. This is the target the critic is trained to predict (chapter 5, "how the critic learns").

## Normalising advantages

Before learning we rescale all advantages to mean 0 and standard deviation 1. Only the sign and relative size matter, and this makes learning insensitive to how big our reward numbers are (our hints are ~100× smaller than a goal).

## One shortcut to know about

When a game ends by **timeout** (400 steps), the code treats it like a goal ending: no future value. In truth the game was cut short, and the critic could have estimated what was still to come. This slightly biases values near the time limit. It is a known simplification; if the curves look odd near the end of episodes, this is the first suspect.

## Try it

1. Rerun the table with `λ = 0`. Which steps now get no credit from the goal?
2. Change the rewards so the goal comes with `r = 0` (no reward). What are the advantages? (Predict: positive or negative?)
3. In `train.py`, run `--lam 0` and `--lam 1` for 100 iterations each. Which is more stable? Check `log.csv`.
