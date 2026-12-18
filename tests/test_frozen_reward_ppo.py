"""Integration test for experiments/frozen_reward_ppo.py -- real NanoGoal-RL env,
tiny budgets. Checks the wiring (frozen reward, fixed scale, CSV/checkpoint/model
outputs, resume, no-op when finished), NOT that a policy learns anything.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

NANOGOAL_PATH = str(Path(__file__).resolve().parents[1] / "external" / "NanoGoal-RL")

pytest.importorskip("stable_baselines3")
pytest.importorskip("torch")
pytest.importorskip("imitation")

if not (Path(NANOGOAL_PATH) / "models" / "ppo_nanogoal_easy.zip").exists():
    pytest.skip("NanoGoal-RL submodule/models not available", allow_module_level=True)

import torch
from imitation.rewards.reward_nets import BasicShapedRewardNet

from experiments import frozen_reward_ppo as F
from irl.airl_wrapper import FlattenedNanoGoalEnv
from sim.nanogoal_adapter import create_env


def _random_reward_net(path):
    env = FlattenedNanoGoalEnv(create_env(NANOGOAL_PATH))
    net = BasicShapedRewardNet(env.observation_space, env.action_space, use_action=False)
    # give the input RunningNorm non-trivial statistics, as a trained net would have
    net.train()
    net.base(torch.randn(256, 15) * 3 + 1, torch.zeros(256, 2), torch.zeros(256, 15), torch.zeros(256))
    torch.save(net.state_dict(), path)
    return env


def test_loaded_reward_is_frozen(tmp_path):
    p = tmp_path / "r.pt"
    env = _random_reward_net(p)
    base = F.load_base_reward(str(p), env.observation_space, env.action_space)
    before = [b.clone() for b in base.state_dict().values()]
    S = np.random.default_rng(0).normal(size=(64, 15)).astype(np.float32) * 5
    r1 = base.predict(S, np.zeros((64, 2), np.float32), S, np.zeros(64, bool))
    r2 = base.predict(S, np.zeros((64, 2), np.float32), S, np.zeros(64, bool))
    assert r1.shape == (64,) and np.allclose(r1, r2)  # deterministic: running stats not updated
    assert all(torch.equal(a, b) for a, b in zip(before, base.state_dict().values()))
    assert not any(p.requires_grad for p in base.parameters())


def test_run_arm_outputs_resume_and_noop(tmp_path):
    rp = tmp_path / "r.pt"
    _random_reward_net(rp)
    kw = dict(arm="custom", eval_every=2048, n_envs=1, seed=0, n_eval_seeds=2, reward_net_path=str(rp),
              results_dir=str(tmp_path / "res"), checkpoint_root=str(tmp_path / "ck"),
              models_dir=str(tmp_path / "m"), n_ref_seeds=4)

    F.run_arm(steps=2048, **kw)  # first chunk only
    csv_path = tmp_path / "res" / "phase0b_frozen_reward_custom.csv"
    rows = list(csv.DictReader(open(csv_path)))
    assert [int(r["label_timesteps"]) for r in rows] == [2048]
    assert set(F.FIELDS) == set(rows[0])
    state = json.load(open(tmp_path / "ck" / "frozen_custom" / "state_ts2048.json"))
    assert state["scale"] > 0 and np.isfinite(state["expert_mean_scaled_reward"])
    assert (tmp_path / "ck" / "frozen_custom" / "ppo_ts2048.zip").exists()

    F.run_arm(steps=4096, **kw)  # resumes from 2048, adds one chunk, keeps the scale
    rows = list(csv.DictReader(open(csv_path)))
    assert [int(r["label_timesteps"]) for r in rows] == [2048, 4096]
    state2 = json.load(open(tmp_path / "ck" / "frozen_custom" / "state_ts4096.json"))
    assert state2["scale"] == state["scale"]
    assert (tmp_path / "m" / "phase0b_frozen_custom_policy.zip").exists()

    mtime = csv_path.stat().st_mtime_ns
    F.run_arm(steps=4096, **kw)  # finished: no-op
    assert csv_path.stat().st_mtime_ns == mtime


def test_true_reward_arm_and_unknown_arm(tmp_path, monkeypatch):
    F.run_arm("true", steps=2048, eval_every=2048, n_envs=1, seed=0, n_eval_seeds=2,
              results_dir=str(tmp_path / "res"), checkpoint_root=str(tmp_path / "ck"),
              models_dir=str(tmp_path / "m"), n_ref_seeds=4)
    assert (tmp_path / "res" / "phase0b_frozen_reward_true.csv").exists()
    kw = dict(steps=2048, eval_every=2048, n_envs=1, seed=0, results_dir=str(tmp_path / "res2"),
              checkpoint_root=str(tmp_path / "ck2"), models_dir=str(tmp_path / "m2"))
    with pytest.raises(ValueError):
        F.run_arm("nope", **kw)
    monkeypatch.setitem(F.ARM_REWARD_NETS, "missing", str(tmp_path / "does_not_exist.pt"))
    with pytest.raises(FileNotFoundError):
        F.run_arm("missing", **kw)
