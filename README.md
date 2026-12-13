# Neural Network Football

Learn neural networks by building football players whose behaviour is learned, not programmed.
The long-term goal is 11 vs 11 on a 2D pitch, where teams develop formations and styles.
We get there in stages; each one must visibly learn before the next begins.

| Stage | Setup | Status |
|---|---|---|
| 1 | 1 player, ball, empty goal | **done**: 100% goals vs 0.3% for a random player |
| 2 | 1 vs 1, self-play | next |
| 3 | 2v2 → 3v3, roles | |
| 4 | 5v5 → 11v11, formations | |

Learning method: reinforcement learning with PPO, written out in plain PyTorch so every step is readable.

## Start here

Read the step-by-step guide in `docs/guide/` in order, starting with `00-overview.md`.

## Run

```
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA build, see chapter 0
pip install numpy pytest
python -m pytest tests            # 27 tests
python train.py --random          # what a random player scores (baseline)
python train.py --name live       # train + live dashboard at http://127.0.0.1:8800/
```

`python train.py --help` lists the options. Runs are saved in `runs/<name>/` (log and checkpoints; not in git).

## Layout

| path | what |
|---|---|
| `football/env.py` | the world: pitch, physics, reward (many games at once, as tensors) |
| `football/model.py` | actor and critic networks |
| `football/ppo.py` | rollout, advantages (GAE), PPO update, evaluation |
| `football/dashboard.py`, `web/` | live visualisation: match, neurons, weights, charts |
| `train.py` | training loop |
| `tests/` | environment, model, PPO and dashboard tests |
| `docs/guide/` | the learning guide |
