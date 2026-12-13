# Chapter 2: The reinforcement-learning problem

Reinforcement learning (RL) is learning by trial and reward. Nobody tells the player *what to do*. It tries actions, sees what happens, and the reward says how good that was.

## The loop

Every step, over and over:

```
observation  →  [player's network]  →  action  →  [environment]  →  new observation + reward
```

One run from a random start until a goal or the time limit is an **episode**. In our game an episode is at most 400 steps (20 seconds of game time).

## Observation: the inputs

12 numbers (`FootballEnv.observe`, labels in `OBS_LABELS`):

| # | Label | Meaning |
|---|---|---|
| 0–1 | me x, me y | my position |
| 2–3 | me vx, vy | my velocity (divided by top speed 0.6) |
| 4–5 | ball dx, dy | ball position **relative to me** |
| 6–7 | ball vx, vy | ball velocity (divided by 1.2) |
| 8–9 | goal dx, dy | goal position relative to me |
| 10–11 | ball>goal dx, dy | goal position relative to the ball |

Why *relative* positions? "The ball is 0.3 to my right" is true wherever I stand. The network can learn "if the ball is to my right, run right" once, instead of once per spot on the pitch. Inputs are also kept to roughly the same size (about −2 to 2), because networks learn badly when one input is 100× larger than another.

## Action: the outputs

4 numbers, each clipped to −1..1: `run x, run y, kick x, kick y`. Running and kicking happen at the same time every step. (Kicking only has an effect when the ball is within reach.)

## Reward: the score

```
reward = 1.0  × (scored a goal)
       + 0.01 × (how much closer the player got to the ball this step)
       + 0.05 × (how much closer the ball got to the goal this step)
```

The reward is **not** an input and **not** inside the network. It is only used during training to decide which actions to encourage.

### Why the two small terms exist

A random player scores in **0.4% of games** (measured: 17 goals in 4108 games). If the goal were the only reward, 99.6% of all experience would say "reward 0, no information". The earlier attempt starved exactly like that.

The small terms are **hints**: moving toward the ball and moving the ball toward the goal give a little reward on every step. They tell the player "warmer / colder" long before it has ever scored.

### The danger of hints

Hints can teach the wrong thing. If we rewarded *only* "get close to the ball", the player might learn to hug the ball and never kick it. Two reasons ours works:

- The hints are **differences** (distance *before* minus distance *after*). They add up to the start-to-end change, so a hint cannot be farmed by circling forever. (This is called potential-based shaping.)
- The "ball toward goal" hint (0.05) is bigger than the "player toward ball" hint (0.01). Kicking the ball away makes the player-to-ball distance grow (a small penalty), but moving the ball toward the goal pays more. If the weights were the other way round, kicking would cost more than it earns.

We will check this in the dashboard rather than trust the argument.

## Episodes and discounting

Rewards that come sooner should count more than rewards that come later; otherwise "score now" and "score in 19 seconds" look the same. We multiply a reward `k` steps in the future by `γ^k`, with `γ = 0.99`. That is the **discount**. Chapter 5 uses it. Worked example: a goal 100 steps away is worth `0.99^100 = 0.37` of a goal right now.

## Try it

1. Predict: if you set both hint weights to 0 and trained, what would the learning curve look like? (We will test this in chapter 8.)
2. In `tests/test_env.py`, `test_moving_ball_toward_goal_gives_positive_shaping` has the ball at (0, 0) moving right and the player at (-0.5, -0.5). By hand: the ball moves `1.0 × 0.97 × 0.05 = 0.0485` closer to the goal, so that hint pays `0.05 × 0.0485 = 0.0024`. But the ball also moves away from the player (distance 0.707 → 0.742, so +0.035), which costs `0.01 × 0.035 = 0.0004`. Total ≈ 0.0021. Print `r` in the test and check.
