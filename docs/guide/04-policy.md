# Chapter 4: The policy (the actor)

A **policy** is a rule for acting: "given what I observe, what do I do?". The **actor** is the neural network that implements it. The two words mean the same thing in this project.

Code: `ActorCritic.actor`, `ActorCritic.distribution`, `ActorCritic.act`.

## The actor does not output an action, it outputs a *mean*

Suppose the actor always output one fixed action for a given observation. The player could never try anything new, and RL needs trying new things (exploration).

So the actor's 4 outputs are the **centres of 4 bell curves** (Gaussian distributions). The actual action is a random draw from each curve.

```
actor output (mean) = 0.3        spread (std) = 0.61
        sample the action  →  maybe 0.5, maybe 0.0, maybe -0.2 ...
```

- The **mean** is where the actor "thinks" the best action is. Learned by the network.
- The **std** (spread) is how adventurous it is. Learned too: `log_std`, 4 numbers, one per action. We store the *log* so the std can never go negative (`std = exp(log_std)`). It starts at `exp(−0.5) = 0.61`.

As the player gets good, training shrinks the spread: it stops experimenting where it is sure.

## Log-probability: how likely was this action?

The bell curve gives each action a probability density. For the curve above (mean 0.3, std 0.61), the action 0.5 has `log-probability = −0.473`. The action at the mean has density 0.658 (log −0.419). Values near the mean are more likely.

We use the **log** because probabilities of 4 independent actions *multiply*, and the log turns products into sums: `logp = logp_run_x + logp_run_y + logp_kick_x + logp_kick_y` (the `.sum(-1)` in `act()`).

Training works by nudging log-probabilities: "make the actions that turned out well more likely (raise their logp); make the bad ones less likely". That is chapter 7 and 8.

## Entropy: how random is the policy

**Entropy** measures how spread out the bell curves are. For one Gaussian with std 0.61 it is 0.919; for our 4 actions, 3.68. High entropy = adventurous; low = decided.

We will log it every iteration. Healthy training: entropy falls slowly. If it crashes to near zero early, the player stopped exploring before it found good behaviour. We also add a small entropy bonus to the training objective to keep exploring (chapter 8).

## Two ways to run the actor

`act(obs)`:
- **Training:** *sample* from the bell curve (explore).
- **Showing off:** `deterministic=True` uses the mean directly (the best guess, no noise). The dashboard's showcase game will use the sampled version by default so you see what training sees, with a toggle.

## Try it

1. Run `m.act(obs)` twice with the same `obs`. Then run it with `deterministic=True` twice. What differs?
2. Set `init_log_std=-3` in `ActorCritic`. What does an untrained player do now? (Predict first. Hint: the actor's mean outputs start near zero.)
3. Why does the env clip actions to −1..1 but the network does not? What does `Normal` sampling do with a mean of 0.9 and std 0.6?
