import torch

from football.model import ActorCritic


def count(module):
    return sum(p.numel() for p in module.parameters())


def test_parameter_counts():
    m = ActorCritic()
    assert count(m.actor) == 12 * 32 + 32 + 32 * 32 + 32 + 32 * 4 + 4 == 1604
    assert count(m.critic) == 12 * 32 + 32 + 32 * 32 + 32 + 32 * 1 + 1 == 1505
    assert count(m) == 1604 + 1505 + 4


def test_act_shapes():
    m = ActorCritic()
    a, logp, v = m.act(torch.randn(10, 12))
    assert a.shape == (10, 4) and logp.shape == (10,) and v.shape == (10,)


def test_evaluate_matches_act():
    """The log-probability recorded while playing equals the one recomputed while learning
    (before any weight update). PPO depends on this."""
    m = ActorCritic()
    obs = torch.randn(64, 12)
    a, logp, v = m.act(obs)
    logp2, entropy, v2 = m.evaluate(obs, a)
    assert torch.allclose(logp, logp2, atol=1e-5)
    assert torch.allclose(v, v2)
    assert entropy.shape == (64,)


def test_deterministic_action_is_repeatable_and_sampling_is_not():
    m = ActorCritic()
    obs = torch.randn(5, 12)
    a1, _, _ = m.act(obs, deterministic=True)
    a2, _, _ = m.act(obs, deterministic=True)
    assert torch.equal(a1, a2)
    s1, _, _ = m.act(obs)
    s2, _, _ = m.act(obs)
    assert not torch.equal(s1, s2)


def test_activation_trace_has_the_right_layer_sizes():
    m = ActorCritic()
    trace = m.activations(torch.randn(12))
    assert [len(x) for x in trace["actor"]] == [12, 32, 32, 4]
    assert [len(x) for x in trace["critic"]] == [12, 32, 32, 1]
    assert all(-1 <= v <= 1 for v in trace["actor"][1] + trace["actor"][2])   # tanh range


def test_gradients_reach_every_actor_and_critic_weight():
    m = ActorCritic()
    obs = torch.randn(32, 12)
    a, _, _ = m.act(obs)
    logp, ent, v = m.evaluate(obs, a)
    (logp.mean() + v.mean()).backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
