# Chapter 9: Reading the dashboard

Start it:

```
python train.py --name live
```

Open http://127.0.0.1:8800/. Training runs in the background and the page updates as it goes. When training ends the page keeps showing the final player; press Ctrl+C to quit. Use `--no-dashboard` for a run without the page.

You can open a specific view with the URL, e.g. `http://127.0.0.1:8800/#critic,dw` (critic network, "change" heatmaps).

## The four panels

### 1. The match
One game played live at real speed (20 steps per second) with the **newest** weights, so you watch the player change as it learns.
- Blue = player, white = ball. Fading lines = recent path.
- **Green arrow** = run action. **Orange arrow** = kick vector; it turns bright, with a ring around the ball, when the kick actually lands (ball in reach).
- "critic expects": the critic's value for this moment. Watch it climb as the player gets the ball near the goal.
- "showcase goals": goals / games in this showcase (this is a small sample; the real number is the goal-rate chart).
- The checkbox switches off exploration noise so you see the mean action only.

### 2. The network
Every neuron, drawn live. Left to right: the 12 inputs, hidden layer 1 (32), hidden layer 2 (32), the outputs.
- **Neuron colour** = its current value for the current step: blue below 0, orange above 0, dark near 0. This changes every frame.
- **Edge colour** = weight sign (teal positive, red negative); thickness and brightness = size. Edges change only after each training iteration. The faintest 12% are hidden.
- Output labels show the numbers: the actor's *mean* action for each of 4 outputs, or the critic's value.
- Switch actor / critic with the buttons at the top.

Things to try: pause on a frame when the ball is just to the right of the player and find which input neurons (`ball dx`) are bright and which output (`run x`) they feed.

### 3. The weights
One small image per layer. Each cell is one weight (rows = receiving neuron, columns = sending neuron). Two modes:
- **weights:** the values. Random-looking at the start; structure appears as it learns.
- **change in last iteration:** how far each weight moved in the last iteration (32 gradient steps). Bright = it moved a lot. This is chapter 7's gradient descent, visible.

Each image is scaled to its own largest value, printed under it.

### 4. Training results
One point per iteration:

| chart | what it is | healthy |
|---|---|---|
| Goal rate | share of fresh games that end in a goal; dashed line = random player | rises; ours jumps at about iteration 170–250 |
| Reward per step | average reward the player collected | rises with the goal rate |
| Steps to score | game steps needed when it does score | falls as the player gets efficient |
| Policy loss | the actor's clipped PPO objective | small and noisy; a trend is not expected |
| Value loss | the critic's squared error | spikes when behaviour changes (new situations) then settles |
| Entropy | how random the actions are | usually falls; ours rose first (see below) |
| Exploration spread (std) | the width of the bell curves | usually falls |
| Weight change | mean change per weight per iteration, per layer (A = actor, C = critic, 1–3 = layer, log scale) | drops as learning settles |

## What a real run looks like

From the run in chapter 8, seen on this dashboard:

1. **Iterations 1–150: nothing visible.** Goal rate under 2%. The player wanders. The critic's value hovers near 0. The weights are moving steadily the whole time (weight-change chart), but not yet in a way that scores.
2. **Iterations 160–240: the takeoff.** Goal rate goes 4% → 64% → 99%. Value loss spikes (the critic is catching up with a world where goals now happen).
3. **After 250: polishing.** Goal rate stays at 100%. Steps-to-score keeps falling for a while. Weight changes shrink.

## Oddities worth knowing about (found by looking at the dashboard)

- **The actor's output means are far outside ±1** (e.g. `kick x +5.16`). The environment clips actions to −1..1, so a mean of 5 and a mean of 1 act identically; the network got no signal to stop pushing. It is harmless here, and it explains why the exploration spread can be large without the player behaving randomly: with a mean of +5, a spread of 1.4 rarely changes the sign of the action. It does mean "entropy" overstates how random the behaviour is.
- **Exploration spread rose, then fell a little** (0.6 → 1.6 → 1.4) instead of falling steadily. See chapter 8.
- **Run and kick outputs looked saturated** in the frames we inspected (means above 1 in size), so the player behaves like a bang-bang controller: full speed, full-power kicks. This was seen in a few frames, not measured over many games; checking it properly is a good exercise.

## When something looks wrong

| you see | likely cause | try |
|---|---|---|
| Goal rate stays at the dashed line for ever | hints too weak, or too few iterations | more iterations; larger hint weights in `football/env.py` |
| Goal rate rises then collapses | learning rate too high, or the policy moved too far | `--lr 1e-4` |
| Entropy → 0 very early | the player stopped exploring | `--ent-coef 0.03` |
| Value loss growing without bound | returns exploding; check reward scale | look at `mean_reward` |
| Charts empty, "waiting for data" | training has not finished its first iteration (about 4 s) | wait |

## Where we are, and what comes next

Stage 1 is done: one player scores in an empty goal 100% of the time, against 0.3% for a random player.

**Stage 2: 1 vs 1.** New things to learn:
- An opponent that is itself learning, so the world keeps changing ("non-stationary").
- Self-play: train against copies of past versions of itself.
- Out-of-play restarts that favour the other side (throw-ins, goal kicks).
- A defending reward: conceding must cost something.
- No possession flag: tackling must emerge from the kick rule (our decision to keep it physics-only; we will see whether it is enough).
