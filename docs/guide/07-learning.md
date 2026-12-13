# Chapter 7: How a network learns

Everything so far produced numbers: advantages for the actor, returns for the critic. This chapter is how those numbers turn into **changed weights**. It is the same in every neural network, not just football.

## Loss: one number that says how wrong you are

A **loss** is a number that is small when the network is doing well and large when it is not. Training = make the loss smaller.

Critic loss, example: it predicted `V = 0.4`, the real return was `0.9`. Loss = `½ (0.4 − 0.9)² = 0.125`. Perfect prediction → 0.

## Gradient: which way to nudge each weight

The loss depends on every weight. The **gradient** of the loss with respect to one weight answers: *"if I raise this weight a tiny bit, does the loss go up or down, and how fast?"*

- Gradient positive → raising the weight makes things worse → lower it.
- Gradient negative → raise it.
- Large gradient → this weight matters a lot right now.

Smallest possible example: one weight `w`, one input `x = 2`, target `y = 1`, prediction `w·x`, loss = `(w·x − y)²`. Start `w = 0.8`:

| | value |
|---|---|
| prediction | 0.8 × 2 = 1.6 |
| error | 0.6 |
| loss | 0.36 |
| gradient d(loss)/dw | 2 × error × x = 2 × 0.6 × 2 = **2.4** (positive: lower w) |
| step with learning rate 0.1 | w = 0.8 − 0.1 × 2.4 = **0.56** |
| new prediction | 0.56 × 2 = 1.12, loss = 0.0144 |

One step cut the loss 25-fold. This move, "subtract learning-rate × gradient", is **gradient descent**.

## Backpropagation: gradients for every weight, cheaply

Our actor has 1604 weights. Backpropagation ("backprop") computes the gradient for *all* of them in one backward sweep through the network, using the chain rule from calculus: the last layer's gradient first, then pushing it back layer by layer. You never write this yourself: PyTorch records every operation during the forward pass, and

```python
loss.backward()
```

fills in `weight.grad` for every weight. (`tests/test_model.py::test_gradients_reach_every_actor_and_critic_weight` checks that none are missing.)

## The optimizer: Adam

Plain gradient descent uses one learning rate for every weight. **Adam** (`torch.optim.Adam`) is smarter: for each weight it keeps a running average of recent gradients and their sizes, and scales that weight's step so that:
- weights with steady, consistent gradients move at a steady pace,
- weights with noisy, jumping gradients move more cautiously.

You still choose the **learning rate** (`--lr`, default `3e-4`). Too big and the network lurches and forgets; too small and it learns nothing in your lifetime.

`optimizer.step()` applies the change to all weights. `optimizer.zero_grad()` clears the old gradients first (otherwise they would add up).

## One learning step in our code (`ppo.update`)

```python
loss = policy_loss + 0.5 * value_loss - 0.01 * entropy   # combine the three goals
optimizer.zero_grad()                                    # forget old gradients
loss.backward()                                          # backprop
clip_grad_norm_(model.parameters(), 0.5)                 # cap the size of the total step
optimizer.step()                                         # Adam moves every weight
```

The three parts of the loss:
- `policy_loss`: make advantageous actions more likely (chapter 8).
- `value_loss`: make the critic's predictions match the returns (above).
- `entropy` (subtracted, so *more* entropy lowers the loss): a nudge to stay adventurous.

## What this looks like on the dashboard

After every iteration, `train.py` records how much each weight matrix changed: `dw_actor_0`, `dw_actor_2`, `dw_actor_4`, `dw_critic_0`, ... in `log.csv` (mean absolute change per weight).

- A **weight Δ heatmap**: bright cells = weights that moved a lot this iteration. In the first iterations everything moves; later, only the weights tied to what is still being learned.
- Early layers (near the inputs) usually change least: their gradients are the product of many small numbers.

## Try it

1. By hand, take the second step of the example above: new `w = 0.56`. Gradient? New `w`? (Answer: gradient = 2 × 0.12 × 2 = 0.48; w = 0.512.)
2. Plot `dw_actor_0` vs `dw_actor_4` from `runs/stage1/log.csv`. Which layer changes more? Is that the same every iteration?
3. Run `train.py --lr 3e-2 --iters 50` (100× larger). What happens to the goal rate? Why?
