# Chapter 0: Overview

## The goal

Learn neural networks by building something you can watch: football players whose behaviour is learned, not programmed. The long-term goal is 11 vs 11 on a 2D pitch, where we can see formations and styles of play develop.

We will not jump straight there. An earlier attempt did exactly that (22 players, goals as the only score) and learned nothing: goals almost never happen by chance, so the players got almost no feedback. The fix is a **curriculum**: small stages, each one has to visibly work before the next starts.

| Stage | Setup | What you learn |
|---|---|---|
| **1 (now)** | 1 player, ball, empty goal | neural networks, reward, PPO |
| 2 | 1 vs 1 | opponents, self-play |
| 3 | 2v2, then 3v3 | roles, passing, first formations |
| 4 | 5v5, then 11v11 | formation analysis |

## The five parts of the problem

Every chapter hangs on this table.

| Part | In football | In the code |
|---|---|---|
| **Environment** | pitch, ball physics, goals, restarts | `football/env.py` (not a network) |
| **Observation** | what one player senses | the network's **inputs** |
| **Action** | how to run, how to kick | the network's **outputs** |
| **Reward** | the score that says "that was good" | outside the network; used only for training |
| **Learning rule** | how weights change | PPO, in `football/ppo.py` |

## Setup (already done on this machine)

Python 3.13 in `.venv`. PyTorch is installed from the CUDA wheel, not the plain one:

```
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install numpy pytest
```

Check that the GPU is used:

```python
import torch
print(torch.__version__, torch.cuda.is_available())   # 2.15.0+cu132 True
```

On this machine it prints the RTX 5090. If `is_available()` is `False`, the plain CPU wheel was installed, and training will be much slower.

## Why a GPU

We will simulate thousands of games at once, stored as tensors (grids of numbers). A GPU does the same arithmetic on all of them in parallel. The old attempt looped over players one by one in Python and ran at 0.03 generations per second.

## Try it

1. Run the check above. Then change `device='cuda'` to `device='cpu'` in a 4096×4096 matrix multiply and time both (`time.time()` around it). Predict the ratio first.

## Chapters

0. Overview (this one)
1. Environment
2. The RL problem
3. Neural network
4. Policy
5. Value
6. Advantage
7. Learning
8. PPO
9. Reading the dashboard
