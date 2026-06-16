"""Sanity checks for the Gymnasium-style FeSi-SAF control environment."""
import numpy as np

from src.policies import ExpertPolicy, run_expert_episode
from src.rl_env import ACTION_DIM, OBS_DIM, EnvConfig, FurnaceEnv


def test_reset_obs_shape_and_info():
    env = FurnaceEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert np.all(np.isfinite(obs))
    assert isinstance(info, dict)


def test_step_signature_and_finiteness():
    env = FurnaceEnv()
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(np.zeros(ACTION_DIM))
    assert obs.shape == (OBS_DIM,)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)


def test_episode_terminates_after_horizon():
    env = FurnaceEnv()
    env.reset(seed=0)
    steps, done = 0, False
    while not done and steps < 10_000:
        _, _, term, trunc, _ = env.step(np.zeros(ACTION_DIM))
        done = term or trunc
        steps += 1
    assert steps == env.n_steps


def test_action_bounds_are_respected():
    """Out-of-range actions are clipped, not crashing the dynamics."""
    env = FurnaceEnv()
    env.reset(seed=0)
    for _ in range(env.n_steps):
        _, r, term, _, _ = env.step(np.array([10.0, -10.0, 5.0]))
        assert np.isfinite(r)
        if term:
            break


def test_expert_meets_spec_in_regime():
    env = FurnaceEnv()
    expert = ExpertPolicy(env.cfg)
    _, _, info = run_expert_episode(env, expert, seed=3)
    assert info["purity_si_pct"] >= env.cfg.purity_target
    assert 7500.0 <= info["specific_energy_kwh_per_ton"] <= 10500.0


def test_do_nothing_is_offspec_and_penalised():
    """Zero-power heat fails the purity spec and returns a finite reward."""
    env = FurnaceEnv()
    env.reset(seed=0)
    info = {}
    total = 0.0
    for _ in range(env.n_steps):
        # minimum power, minimum carbon, shallow electrode
        _, r, term, _, info = env.step(np.array([-1.0, -1.0, -1.0]))
        total += r
        if term:
            break
    assert np.isfinite(total)
    assert info["purity_si_pct"] < env.cfg.purity_target


def test_reset_seed_is_reproducible():
    env = FurnaceEnv()
    o1, _ = env.reset(seed=42)
    o2, _ = env.reset(seed=42)
    assert np.allclose(o1, o2)
