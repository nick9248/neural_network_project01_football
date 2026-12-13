# Chapter 5: The value (the critic) and why there are two networks

Code: `ActorCritic.critic`, `ActorCritic.value`.

## The problem the critic solves

You make a great move at step 50. You score at step 200. The only strong reward arrives at step 200. Which of the 200 actions deserved the credit? Training cannot tell, so all 200 get nudged. That is **credit assignment**, and it is why goal-only learning is so slow.

## Return: the total future reward

At any moment, add up all the rewards still to come, with later ones worth a bit less (discount γ = 0.99):

```
return G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...
```

Tiny example: 4 steps, rewards `[0, 0, 0, 1]` (a goal at the last step).

| step | reward | return G |
|---|---|---|
| 3 | 1 | 1.000 |
| 2 | 0 | 0.99 × 1.000 = 0.990 |
| 1 | 0 | 0.99 × 0.990 = 0.980 |
| 0 | 0 | 0.99 × 0.980 = 0.970 |

(Each return = this reward + γ × next return. Compute backwards.) A goal 100 steps away is worth `0.99^100 = 0.37` today.

## Value: the expected return

The **value** of a situation is the *average* return you can expect from it with the current policy:

> V(situation) ≈ average of G over many plays that started there

"Ball at my feet, 5 m from an empty goal" → V ≈ high. "Ball behind me in the corner" → V ≈ low.

The **critic** is a second network that learns to predict V from the observation. Same 12 inputs, 1 output.

## Why this fixes credit assignment

After each action, compare what happened to what the critic expected:

> advantage = (reward + γ·V(next situation)) − V(current situation)

- **Positive:** the action led somewhere better than expected. Make it more likely.
- **Negative:** worse than expected. Make it less likely.

The critic gives a judgement at **every** step, so a good move at step 50 gets credit at step 50 (the situation improved), not 150 steps later. Chapter 6 refines this into GAE.

## How the critic learns

It is trained like any prediction problem: its guess `V(s)` is pushed toward the actual return seen in the games. Loss = mean of `(V(s) − G)²`. When the critic is right on average, advantages are small and mean "this action was better or worse than usual".

## Why separate networks

The actor answers "what do I do?", the critic answers "how good is this?". They have different jobs and different output sizes, and keeping them separate means a bad critic cannot directly corrupt the actor's weights. (Many implementations share the first layers to save compute. We keep them separate because it is easier to read and to draw on the dashboard: toggle between "actor" and "critic".)

**The critic exists only for training.** When the finished player plays a match, only the actor runs. On the dashboard the critic's value is shown as a number above the player: watch it rise as the player gets near a scoring chance.

## Try it

1. Compute the returns for rewards `[0.01, 0.01, 0, 1]` by hand, then in code.
2. On a fresh network `m.value(obs)` is about 0 ± 0.56 for random inputs. After training, what should it be near the moment the ball is a short kick from goal? (Hint: what is the largest return in this game?)
3. Why would a critic that always outputs the same number (say 0.2) be useless for crediting actions?
