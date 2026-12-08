"""Offline unit tests for PPO algorithm, networks, and memory."""

import numpy as np
import pytest
import torch

from PPO.PPO import PPO


def _make_dict_obs(rng: np.random.Generator, use_vision: bool = False) -> dict:
    return {
        "framestack": rng.random((4, 3, 84, 84), dtype=np.float32),
        "telemetry": rng.normal(0.0, 1.0, size=(18,)).astype(np.float32),
    }


def test_epoch_zero_ratio_is_one_without_dropout_or_batchnorm_drift():
    """Verify act() and evaluate() match deterministically at epoch 0 (ratio == 1.0)."""
    agent = PPO(
        action_dim=2,
        batch_size=8,
        buffer_size=16,
        num_of_epochs=1,
        use_vision=True,
        telemetry_dim=18,
        device="cpu",
    )
    rng = np.random.default_rng(42)
    for _ in range(8):
        obs = _make_dict_obs(rng, use_vision=True)
        agent.select_action(obs)
        agent.record_transition(1.0, False, False, next_state=obs)

    batch = agent.buffer.snapshot_and_clear()
    old_actions = torch.stack(batch["actions"], dim=0)
    old_logprobs = torch.stack(batch["logprobs"], dim=0)
    states = {
        "framestack": torch.stack([s["framestack"] for s in batch["states"]], dim=0),
        "telemetry": torch.stack([s["telemetry"] for s in batch["states"]], dim=0),
    }

    agent.policy.train()
    with torch.no_grad():
        new_logprobs, _, _ = agent.policy.evaluate(states, old_actions)
        ratios = torch.exp(new_logprobs - old_logprobs)

    assert torch.allclose(ratios, torch.ones_like(ratios), atol=1e-6)


def test_log_std_receives_nonzero_gradient_from_entropy():
    """Verify ent_coef * dist_entropy produces a non-zero gradient on log_std."""
    agent = PPO(
        action_dim=2,
        batch_size=4,
        buffer_size=4,
        num_of_epochs=1,
        ent_coef=0.1,
        vf_coef=0.0,
        use_vision=False,
        telemetry_dim=18,
        device="cpu",
    )
    states = {"telemetry": torch.randn(4, 18)}
    actions = torch.randn(4, 2)
    _, _, dist_entropy = agent.policy.evaluate(states, actions)
    loss = -agent.ent_coef * dist_entropy.mean()
    agent.optimizer.zero_grad()
    loss.backward()

    assert agent.policy.log_std.grad is not None
    assert torch.all(agent.policy.log_std.grad.abs() > 0.0)


def test_gae_distinguishes_terminated_vs_truncated():
    """Verify terminated=True zeros next value while truncated=True bootstraps V(next_state)."""

    def _run_case(terminated: bool, truncated: bool) -> float:
        agent = PPO(
            action_dim=2,
            batch_size=4,
            buffer_size=4,
            gamma=0.99,
            gae_lambda=0.95,
            num_of_epochs=1,
            use_vision=False,
            telemetry_dim=18,
            device="cpu",
        )
        # Force critic output to a positive constant so bootstrap signal is clear.
        with torch.no_grad():
            for p in agent.policy.critic.parameters():
                p.zero_()
            agent.policy.critic.network[-1].bias.fill_(5.0)
            agent.sync_old_policy()

        obs = {"telemetry": np.zeros(18, dtype=np.float32)}
        next_obs = {"telemetry": np.ones(18, dtype=np.float32)}
        agent.select_action(obs)
        agent.record_transition(
            reward=1.0,
            terminated=terminated,
            truncated=truncated,
            next_state=next_obs,
        )
        batch = agent.buffer.snapshot_and_clear()

        # Check GAE directly via critic loss target: with V(s)=5.0, reward=1.0,
        # terminated -> return = 1.0 (V_next=0), truncated -> return = 1.0 + 0.99*5.0 = 5.95
        dones = batch["dones"]
        truncateds = batch["truncateds"]
        boot = batch["bootstrap_values"]
        assert dones[0] is terminated
        assert truncateds[0] is truncated
        return float(boot[0])

    boot_term = _run_case(terminated=True, truncated=False)
    boot_trunc = _run_case(terminated=False, truncated=True)

    assert boot_term == pytest.approx(0.0)
    assert boot_trunc == pytest.approx(5.0)


def test_ppo_update_minibatches_async_batch_and_save_load(tmp_path):
    """Verify shuffled minibatch update, async batch update, and weights_only save/load."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    agent = PPO(
        action_dim=2,
        batch_size=8,
        buffer_size=16,
        num_of_epochs=3,
        use_vision=False,
        telemetry_dim=18,
        device=device,
    )
    rng = np.random.default_rng(7)
    for step in range(16):
        obs = _make_dict_obs(rng, use_vision=False)
        action = agent.select_action(obs)
        assert action.shape == (2,)
        assert action.dtype == np.float32
        # Verify framestack is NOT stored in buffer when use_vision=False
        assert "framestack" not in agent.buffer.states[-1]
        next_obs = _make_dict_obs(rng, use_vision=False)
        agent.record_transition(
            reward=0.5,
            terminated=(step == 10),
            truncated=(step == 15),
            next_state=next_obs,
        )

    assert len(agent.buffer) == 16
    batch = agent.buffer.snapshot_and_clear()
    assert len(agent.buffer) == 0

    metrics = agent.update_from_batch(batch, last_value=0.0)
    agent.sync_old_policy()
    assert set(metrics) == {
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
    }
    assert all(np.isfinite(v) for v in metrics.values())

    ckpt = tmp_path / "model.pth"
    agent.save(str(ckpt))
    agent.load(str(ckpt))

    weights_ckpt = tmp_path / "weights.pth"
    agent.save_weights(str(weights_ckpt))
    agent.load_weights(str(weights_ckpt))


def test_ppo_vision_forward_and_update():
    """Verify CNN + telemetry vision pipeline updates cleanly on available device."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    agent = PPO(
        action_dim=2,
        batch_size=4,
        buffer_size=8,
        num_of_epochs=2,
        use_vision=True,
        telemetry_dim=18,
        device=device,
    )
    rng = np.random.default_rng(123)
    obs = _make_dict_obs(rng, use_vision=True)
    for i in range(8):
        agent.select_action(obs)
        next_obs = _make_dict_obs(rng, use_vision=True)
        agent.record_transition(0.25, terminated=(i == 7), truncated=False, next_state=next_obs)
        obs = next_obs

    metrics = agent.update(last_state=obs)
    assert all(np.isfinite(v) for v in metrics.values())
