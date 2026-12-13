# Chapter 1: The environment

The environment is the world the player lives in. It is **not** a neural network. It is ordinary code that answers one question: *"given the current state and an action, what is the next state?"*

Code: `football/env.py`. Tests: `tests/test_env.py`.

## State

Four things change over time, for each game:

| Name | Meaning |
|---|---|
| `p_pos`, `p_vel` | player position and velocity (x, y) |
| `b_pos`, `b_vel` | ball position and velocity |
| `t` | steps played so far in this game |

The pitch is `x ∈ [-1, 1]`, `y ∈ [-0.65, 0.65]` (the real 105 × 68 m ratio). The goal is on the right end line, a mouth of width 0.24 centred on `y = 0`.

## One step of physics

Every step is `DT = 0.05` seconds of game time. `step()` does these in order:

1. **Run.** `velocity = velocity × 0.85 + run × 1.8 × 0.05`. The 0.85 is friction. Holding full run, speed settles where friction cancels acceleration: `1.8 × 0.05 / (1 − 0.85) = 0.6` units per second. Try it: this is `test_top_speed_is_about_0_6`.
2. **Kick.** If the player is within `0.06` of the ball *and* the kick vector is longer than `0.1`, the ball's velocity is set to the kick vector × `1.2`. Otherwise nothing happens. Kick length (up to 1) is power. There is no "possession": anyone close enough can kick. That is the decision from our discussion. Tackling, intercepting and passing all come from this one rule in later stages.
3. **Ball moves.** `velocity × 0.97` (friction), then position changes.
4. **Goal check.** The ball must cross `x = 1` *and* be inside the mouth at the crossing point (we interpolate between the old and new position, so a fast ball cannot skip through the post).
5. **Out of play.** If the ball is over any other line, it is put back `0.02` inside the line where it left, and stopped. (Like a throw-in. In stage 2 the other team gets it.)
6. **Reward**, then **end-of-episode check**.

## Worked example: a kick

Player at (0, 0), ball at (0.03, 0), action kick = (1, 0).

- Distance 0.03 < reach 0.06, kick length 1 > 0.1 → the kick happens.
- Ball velocity = (1, 0) × 1.2 = (1.2, 0), then friction × 0.97 → (1.164, 0).
- Ball moves 1.164 × 0.05 = 0.058 → x = 0.088.

If the ball had been at (0.5, 0): distance 0.5 > 0.06, so nothing. (`test_kick_out_of_reach_does_nothing`.)

## Why many games at once

`FootballEnv(4096)` holds 4096 games. Each state is one tensor of shape `(4096, 2)`. One line like

```python
self.b_pos = prev_b + self.b_vel * DT
```

moves all 4096 balls at once. There is no `for` loop over games or players. That is **vectorization**.

Measured on this machine (4096 games, random actions): **3.2 million game-steps per second**, on CPU and GPU alike. The GPU does not win here because each operation is small and the cost is launching it. The GPU will matter more once networks get bigger and games get more players. The earlier Python-loop attempt managed about 0.03 generations per second.

When a game ends it is reset immediately (new random positions), so all 4096 slots always hold a live game.

## Things this environment gets wrong on purpose

- The player can stand on the ball. There is no body collision.
- A kick gives the ball the same speed whatever its previous speed (it is *set*, not *added*).
- Ball "out" is judged by its position at the end of the step, not a perfect line crossing (only the goal check interpolates).

These are simplifications, not bugs. We will fix the ones that start to matter.

## Try it

1. Change `KICK_REACH` to `0.2` and run `pytest tests`. Which test fails? Why?
2. Change `PLAYER_DAMP` from `0.85` to `0.95`. Before running, predict the new top speed using the formula above. Then check with `test_top_speed_is_about_0_6` (it should fail; read the number).
3. Write a 5-line script that runs one game with random actions and prints the ball position every step. Where does it spend its time?
