# Chapter 3: The neural network

A neural network is a function with adjustable numbers inside. You give it numbers; it gives you numbers back. **Learning means changing the adjustable numbers until the function does something useful.**

Code: `football/model.py`.

## One neuron

A neuron does three things:

1. Multiply each input by its own **weight**.
2. Add them all up, plus one extra number, the **bias**.
3. Squash the result through an **activation function** (we use `tanh`).

Worked example, 3 inputs:

| | input x | weight w | x × w |
|---|---|---|---|
| 1 | 0.5 | 0.4 | 0.20 |
| 2 | −1.0 | 0.3 | −0.30 |
| 3 | 2.0 | −0.1 | −0.20 |
| | | bias | +0.10 |
| | | **sum z** | **−0.20** |

Output = `tanh(−0.20) = −0.197`.

What the numbers mean:
- A **positive weight** says "when this input goes up, push my output up". A negative weight pushes it down. A weight near zero means "ignore this input".
- The **bias** is the neuron's default lean when all inputs are zero.

### Why the squash?

`tanh` maps any number into −1..1 (big positive → near 1, big negative → near −1, near zero stays near zero). Without it, stacking layers would be pointless: a sum of sums is still just one sum, and the network could only draw straight lines. The bend in `tanh` is what lets layers build on each other and learn curved, "if this then that" behaviour.

## A layer, and the whole network

A **layer** is many neurons that all read the same inputs, each with its own weights. 32 neurons reading 12 inputs need `12 × 32` weights plus 32 biases.

Our actor:

```
12 inputs  →  32 neurons (tanh)  →  32 neurons (tanh)  →  4 outputs
             "hidden layer 1"       "hidden layer 2"
```

(Called *hidden* because we never see or set their values directly.) The last layer has no `tanh`: the outputs are plain numbers.

Counting the adjustable numbers (the **parameters**):

| layer | weights | biases | total |
|---|---|---|---|
| 12 → 32 | 384 | 32 | 416 |
| 32 → 32 | 1024 | 32 | 1056 |
| 32 → 4 | 128 | 4 | 132 |
| **actor** | | | **1604** |

The critic is the same shape but ends in 1 output: 1505 parameters. Plus 4 numbers for exploration (chapter 4). `tests/test_model.py::test_parameter_counts` checks these.

## What each layer might learn to do

Nobody programs this, and we cannot read it off directly, but roughly:
- Hidden layer 1 neurons tend to learn simple features: "ball is to my right", "ball is close".
- Hidden layer 2 neurons combine them: "ball is close AND goal is ahead".
- The output layer turns that into "run right, kick right".

You will see this on the dashboard: neurons that light up for particular situations.

## Starting values

Before training, the weights are random (`nn.init.orthogonal_` in `mlp()`, a standard recipe that keeps signal sizes stable from layer to layer). The actor's *output* weights are scaled down to 1% so the first actions are small and gentle. Measured on a fresh network: the actor's average output size is 0.004. So at the start the player does close to nothing except random noise from exploration.

## Try it

1. Do the neuron example above in 4 lines of Python and check the answer.
2. Run `ActorCritic().actor` in a Python shell and print `list(m.actor.parameters())[0].shape`. Why is it `[32, 12]` and not `[12, 32]`?
3. In the dashboard (chapter 9), find a hidden neuron that stays near 0 for every input. Why might it be useless? (Hint: what does a weight of 0 mean?)
