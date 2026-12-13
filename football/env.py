"""Stage 1 environment: one player, one ball, one empty goal.

Many independent games run at once. Every quantity is a tensor whose first
dimension is the game index, so one line of code updates all games together
(this is "vectorization"; it is why this runs thousands of times faster than a
Python loop over players).

Units: the pitch is x in [-1, 1], y in [-0.65, 0.65] (the 105 x 68 m ratio).
The goal mouth is on the right end line (x = 1), centred on y = 0.
"""
import torch

# ---- pitch -----------------------------------------------------------------
PITCH_X = 1.0
PITCH_Y = 0.65
GOAL_HALF = 0.12          # half the width of the goal mouth
RESTART_MARGIN = 0.02     # an out-of-play ball is put this far inside the line

# ---- physics (one step = DT seconds of game time) ---------------------------
DT = 0.05
PLAYER_ACCEL = 1.8        # full run action = this acceleration
PLAYER_DAMP = 0.85        # velocity kept each step; top speed = 1.8*0.05/0.15 = 0.6
BALL_DAMP = 0.97          # ball friction per step
KICK_SPEED = 1.2          # ball speed after a full-power kick
KICK_REACH = 0.06         # player must be this close to the ball to kick it
KICK_DEADZONE = 0.1       # kick vectors shorter than this mean "no kick"

# ---- reward ----------------------------------------------------------------
GOAL_REWARD = 1.0
W_BALL_APPROACH = 0.01    # per unit the player gets closer to the ball
W_BALL_TO_GOAL = 0.05     # per unit the ball gets closer to the goal

MAX_STEPS = 400           # 400 steps * 0.05 s = 20 s of game time

OBS_LABELS = ["me x", "me y", "me vx", "me vy",
              "ball dx", "ball dy", "ball vx", "ball vy",
              "goal dx", "goal dy", "ball>goal dx", "ball>goal dy"]
ACT_LABELS = ["run x", "run y", "kick x", "kick y"]


class FootballEnv:
    obs_dim = len(OBS_LABELS)   # 12
    act_dim = len(ACT_LABELS)   # 4

    def __init__(self, n_envs, device="cpu", seed=0, max_steps=MAX_STEPS):
        self.n = n_envs
        self.device = torch.device(device)
        self.max_steps = max_steps
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)

        self.p_pos = torch.zeros(n_envs, 2, device=self.device)   # player position
        self.p_vel = torch.zeros(n_envs, 2, device=self.device)   # player velocity
        self.b_pos = torch.zeros(n_envs, 2, device=self.device)   # ball position
        self.b_vel = torch.zeros(n_envs, 2, device=self.device)   # ball velocity
        self.t = torch.zeros(n_envs, dtype=torch.long, device=self.device)  # steps so far
        self.goal_pos = torch.tensor([PITCH_X, 0.0], device=self.device)
        self._start_hi = torch.tensor([0.9, 0.55], device=self.device)

        self._reset_where(torch.ones(n_envs, dtype=torch.bool, device=self.device))

    # ------------------------------------------------------------------ reset
    def _random_points(self, k):
        """k random points inside the pitch (a little away from the lines)."""
        u = torch.rand(k, 2, generator=self.gen, device=self.device)   # 0..1
        return (2 * u - 1) * self._start_hi                            # -hi..hi

    def _reset_where(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        self.p_pos[mask] = self._random_points(k)
        self.b_pos[mask] = self._random_points(k)
        self.p_vel[mask] = 0.0
        self.b_vel[mask] = 0.0
        self.t[mask] = 0

    def reset(self):
        self._reset_where(torch.ones(self.n, dtype=torch.bool, device=self.device))
        return self.observe()

    # ------------------------------------------------------------ observation
    def observe(self):
        """What the player senses: 12 numbers, roughly in the range -2..2."""
        return torch.cat([
            self.p_pos,                                # where I am
            self.p_vel / 0.6,                          # how fast I move (0.6 = top speed)
            self.b_pos - self.p_pos,                   # where the ball is, relative to me
            self.b_vel / KICK_SPEED,                   # how fast the ball moves
            self.goal_pos - self.p_pos,                # where the goal is, relative to me
            self.goal_pos - self.b_pos,                # where the goal is, relative to the ball
        ], dim=1)

    # ------------------------------------------------------------------- step
    def step(self, action):
        """Advance every game one step.

        action: (n, 4) tensor = [run x, run y, kick x, kick y], each clipped to -1..1.
        Returns obs, reward, done, info.  Games that finish are reset at once, so
        obs is already the first observation of the next episode for those games.
        """
        a = action.clamp(-1, 1)
        run, kick = a[:, :2], a[:, 2:4]

        dist_pb_before = (self.b_pos - self.p_pos).norm(dim=1)
        dist_bg_before = (self.goal_pos - self.b_pos).norm(dim=1)

        # --- player: accelerate, apply friction, move, stay on the pitch
        self.p_vel = self.p_vel * PLAYER_DAMP + run * PLAYER_ACCEL * DT
        new_pos = self.p_pos + self.p_vel * DT
        lim = torch.tensor([PITCH_X, PITCH_Y], device=self.device)
        clamped = torch.maximum(torch.minimum(new_pos, lim), -lim)
        self.p_vel = torch.where(clamped != new_pos, torch.zeros_like(self.p_vel), self.p_vel)
        self.p_pos = clamped

        # --- kick: only if the ball is within reach and the kick vector is not tiny
        reach = (self.b_pos - self.p_pos).norm(dim=1) < KICK_REACH
        kick_len = kick.norm(dim=1)
        do_kick = reach & (kick_len > KICK_DEADZONE)
        kick_dir = kick / kick_len.clamp(min=1.0).unsqueeze(1)   # length <= 1 (= power)
        self.b_vel = torch.where(do_kick.unsqueeze(1), kick_dir * KICK_SPEED, self.b_vel)

        # --- ball: friction, move
        prev_b = self.b_pos
        self.b_vel = self.b_vel * BALL_DAMP
        self.b_pos = prev_b + self.b_vel * DT

        # --- goal? the ball must cross x = 1 and, at the crossing, be inside the mouth
        dx = self.b_pos[:, 0] - prev_b[:, 0]
        frac = (PITCH_X - prev_b[:, 0]) / dx.clamp(min=1e-8)
        y_cross = prev_b[:, 1] + frac * (self.b_pos[:, 1] - prev_b[:, 1])
        crossed = (self.b_pos[:, 0] > PITCH_X) & (prev_b[:, 0] <= PITCH_X)
        goal = crossed & (y_cross.abs() <= GOAL_HALF)

        # --- out of play: restart just inside the line it crossed, ball stopped
        out = ((self.b_pos[:, 0].abs() > PITCH_X) | (self.b_pos[:, 1].abs() > PITCH_Y)) & ~goal
        in_lim = lim - RESTART_MARGIN
        restart = torch.maximum(torch.minimum(self.b_pos, in_lim), -in_lim)
        self.b_pos = torch.where(out.unsqueeze(1), restart, self.b_pos)
        self.b_vel = torch.where(out.unsqueeze(1), torch.zeros_like(self.b_vel), self.b_vel)

        # --- reward: goal, plus two small hints (distance decreased = positive)
        dist_pb_after = (self.b_pos - self.p_pos).norm(dim=1)
        dist_bg_after = (self.goal_pos - self.b_pos).norm(dim=1)
        reward = (GOAL_REWARD * goal.float()
                  + W_BALL_APPROACH * (dist_pb_before - dist_pb_after)
                  + W_BALL_TO_GOAL * (dist_bg_before - dist_bg_after))

        # --- episode end: goal, or out of time
        self.t += 1
        done = goal | (self.t >= self.max_steps)
        info = {"goal": goal, "ep_len": self.t.clone(), "out": out}
        self._reset_where(done)
        return self.observe(), reward, done, info
