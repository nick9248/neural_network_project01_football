import torch

from football import env as E
from football.env import FootballEnv


def make(player=(0.0, 0.0), ball=(0.0, 0.0), ball_vel=(0.0, 0.0), n=1):
    """One game with the state set by hand, so each test controls the situation."""
    e = FootballEnv(n, seed=1)
    e.p_pos[:] = torch.tensor(player)
    e.b_pos[:] = torch.tensor(ball)
    e.b_vel[:] = torch.tensor(ball_vel)
    e.p_vel[:] = 0
    return e


def act(run=(0.0, 0.0), kick=(0.0, 0.0)):
    return torch.tensor([[*run, *kick]])


def test_shapes():
    e = FootballEnv(8)
    obs = e.reset()
    assert obs.shape == (8, E.FootballEnv.obs_dim) == (8, 12)
    obs, r, done, info = e.step(torch.zeros(8, 4))
    assert obs.shape == (8, 12) and r.shape == (8,) and done.shape == (8,)


def test_goal_inside_mouth_gives_reward_and_ends_episode():
    e = make(player=(-0.5, 0.0), ball=(0.99, 0.0), ball_vel=(1.0, 0.0))
    _, r, done, info = e.step(act())
    assert info["goal"].item() and done.item()
    assert r.item() > 0.9


def test_ball_over_end_line_outside_mouth_restarts_inside_stopped():
    e = make(player=(-0.5, 0.0), ball=(0.99, 0.5), ball_vel=(1.0, 0.0))
    _, r, done, info = e.step(act())
    assert not info["goal"].item() and not done.item()
    assert info["out"].item()
    assert abs(e.b_pos[0, 0].item() - (1.0 - E.RESTART_MARGIN)) < 1e-6   # just inside the line
    assert abs(e.b_pos[0, 1].item() - 0.5) < 0.02                         # same place along the line
    assert e.b_vel.abs().sum().item() == 0.0                              # stopped


def test_ball_over_touchline_restarts_inside_stopped():
    e = make(player=(-0.5, 0.0), ball=(0.0, 0.64), ball_vel=(0.0, 1.0))
    e.step(act())
    assert abs(e.b_pos[0, 1].item() - (E.PITCH_Y - E.RESTART_MARGIN)) < 1e-6
    assert e.b_vel.abs().sum().item() == 0.0


def test_ball_over_left_end_line_is_not_a_goal():
    e = make(player=(0.5, 0.0), ball=(-0.99, 0.0), ball_vel=(-1.0, 0.0))
    _, _, done, info = e.step(act())
    assert not info["goal"].item() and not done.item()
    assert e.b_pos[0, 0].item() > -1.0


def test_kick_out_of_reach_does_nothing():
    e = make(player=(-0.5, 0.0), ball=(0.5, 0.0))
    e.step(act(kick=(1.0, 0.0)))
    assert e.b_vel.abs().sum().item() == 0.0


def test_kick_in_reach_moves_ball_in_kick_direction():
    e = make(player=(0.0, 0.0), ball=(0.03, 0.0))
    e.step(act(kick=(1.0, 0.0)))
    assert e.b_vel[0, 0].item() > 1.0          # ~ KICK_SPEED * friction
    assert abs(e.b_vel[0, 1].item()) < 1e-6


def test_tiny_kick_is_ignored():
    e = make(player=(0.0, 0.0), ball=(0.03, 0.0))
    e.step(act(kick=(0.05, 0.0)))
    assert e.b_vel.abs().sum().item() == 0.0


def test_half_power_kick_is_slower_than_full_power():
    full, half = make(ball=(0.03, 0.0)), make(ball=(0.03, 0.0))
    full.step(act(kick=(1.0, 0.0)))
    half.step(act(kick=(0.5, 0.0)))
    assert half.b_vel[0, 0] < full.b_vel[0, 0]


def test_running_accelerates_player_toward_the_action_direction():
    e = make(player=(0.0, 0.0), ball=(0.5, 0.5))
    for _ in range(10):
        e.step(act(run=(1.0, 0.0)))
    assert e.p_pos[0, 0].item() > 0.05
    assert abs(e.p_pos[0, 1].item()) < 1e-6


def test_top_speed_is_about_0_6():
    e = make(player=(-0.9, 0.0), ball=(0.5, 0.5))
    for _ in range(60):
        e.step(act(run=(1.0, 0.0)))
        if e.p_pos[0, 0] > 0.8:
            break
    assert 0.5 < e.p_vel[0, 0].item() < 0.65


def test_players_and_ball_stay_in_bounds_under_random_play():
    e = FootballEnv(256, seed=3)
    for _ in range(300):
        e.step(torch.randn(256, 4) * 2)
        assert e.p_pos[:, 0].abs().max() <= E.PITCH_X + 1e-6
        assert e.p_pos[:, 1].abs().max() <= E.PITCH_Y + 1e-6
        assert e.b_pos[:, 0].abs().max() <= E.PITCH_X + 0.1   # may sit just past the line only on a goal frame
        assert e.b_pos[:, 1].abs().max() <= E.PITCH_Y + 1e-6


def test_timeout_ends_episode_and_resets():
    e = make(player=(-0.5, -0.5), ball=(-0.5, 0.5))
    e.max_steps = 5
    for i in range(5):
        _, _, done, _ = e.step(act())
    assert done.item() and e.t.item() == 0


def test_moving_ball_toward_goal_gives_positive_shaping():
    e = make(player=(-0.5, -0.5), ball=(0.0, 0.0), ball_vel=(1.0, 0.0))
    _, r, _, _ = e.step(act())
    assert 0 < r.item() < 0.1
