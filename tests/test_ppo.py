import torch

from football import ppo


def col(xs):
    """A (time, 1 game) tensor from a list."""
    return torch.tensor(xs, dtype=torch.float32).unsqueeze(1)


def test_gae_with_lambda_1_and_zero_critic_equals_discounted_return():
    """Chapter 5's table: rewards [0,0,0,1], gamma 0.99 -> returns [0.970, 0.980, 0.990, 1.0]."""
    rew = col([0, 0, 0, 1])
    val = torch.zeros(4, 1)
    done = torch.tensor([False, False, False, True]).unsqueeze(1)
    adv, ret = ppo.compute_gae(rew, val, done, torch.zeros(1), gamma=0.99, lam=1.0)
    expected = [0.99 ** 3, 0.99 ** 2, 0.99, 1.0]
    assert torch.allclose(adv.squeeze(), torch.tensor(expected), atol=1e-6)
    assert torch.allclose(ret, adv)            # critic predicted 0, so return = advantage


def test_gae_chain_is_cut_when_the_game_ends():
    """Reward of 1 at step 1 (game ends). Steps after the reset must not leak back."""
    rew = col([0, 1, 0, 0])
    val = torch.zeros(4, 1)
    done = torch.tensor([False, True, False, False]).unsqueeze(1)
    adv, _ = ppo.compute_gae(rew, val, done, torch.zeros(1), gamma=0.99, lam=1.0)
    assert abs(adv[0].item() - 0.99) < 1e-6
    assert abs(adv[1].item() - 1.0) < 1e-6
    assert adv[2].item() == 0.0 and adv[3].item() == 0.0


def test_gae_perfect_critic_gives_zero_advantage():
    """If V already equals the true return, nothing was a surprise."""
    rew = col([0, 0, 0, 1])
    val = col([0.99 ** 3, 0.99 ** 2, 0.99, 1.0])
    done = torch.tensor([False, False, False, True]).unsqueeze(1)
    adv, _ = ppo.compute_gae(rew, val, done, torch.zeros(1), gamma=0.99, lam=0.95)
    assert adv.abs().max().item() < 1e-6


def test_gae_bootstraps_from_last_value_when_game_continues():
    rew = col([0, 0])
    val = col([0.5, 0.5])
    done = torch.tensor([False, False]).unsqueeze(1)
    adv, _ = ppo.compute_gae(rew, val, done, torch.tensor([2.0]), gamma=0.9, lam=0.0)
    # lam=0: adv_t = r + gamma*V(next) - V(t)
    assert abs(adv[0].item() - (0 + 0.9 * 0.5 - 0.5)) < 1e-6
    assert abs(adv[1].item() - (0 + 0.9 * 2.0 - 0.5)) < 1e-6
