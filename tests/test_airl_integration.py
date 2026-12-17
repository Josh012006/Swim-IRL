"""Integration test for irl/airl_wrapper.py's train_airl -- against the
real NanoGoal-RL submodule/models, not mocked. Same pattern as
test_gcl_integration.py: tiny parameters, confirms the loop runs end to
end and produces a well-formed output, NOT that AIRL has converged.
Skips cleanly if the submodule/models/heavy deps aren't available.

Note: AIRL uses imitation's own training loop, so unlike test_gcl.py
there are no unit tests for the reward network or importance weights
themselves -- those belong to imitation's own test suite. What's worth
testing here is that our adapter wiring (FlattenedNanoGoalEnv,
SeedModeEnv, _to_imitation_trajectory, allow_variable_horizon) actually
assembles into a working pipeline against the real environment.
"""
from pathlib import Path

import numpy as np
import pytest

NANOGOAL_PATH = str(Path(__file__).resolve().parents[1] / "external" / "NanoGoal-RL")

pytest.importorskip("stable_baselines3")
pytest.importorskip("torch")
pytest.importorskip("imitation")

if not (Path(NANOGOAL_PATH) / "models" / "ppo_nanogoal_easy.zip").exists():
    pytest.skip(
        "NanoGoal-RL submodule/models not available -- run "
        "`git submodule update --init` and confirm models/ exists",
        allow_module_level=True,
    )

from data.simulate_nanogoal import generate_nanogoal_demonstrations
from irl.airl_wrapper import train_airl


def test_train_airl_runs_and_returns_correct_types():
    rng = np.random.default_rng(0)
    demonstrations, _stats = generate_nanogoal_demonstrations(
        NANOGOAL_PATH, model_difficulty="easy", seed_mode="easy",
        n_target_successes=5, rng=rng,
    )

    # 4096 is the minimum budget that satisfies imitation's own assertion
    # (total_timesteps >= gen_algo's n_steps = 2048), verified directly --
    # anything smaller raises "No updates (need at least 2048 timesteps)"
    reward_net, gen_algo = train_airl(
        NANOGOAL_PATH, demonstrations, seed_mode="easy",
        n_training_steps=4096, demo_batch_size=8,
    )

    # reward_net must be a real nn.Module with callable forward()
    import torch
    from imitation.rewards.reward_nets import RewardNet
    assert isinstance(reward_net, RewardNet)
    dummy_obs = torch.zeros(1, 15)
    dummy_act = torch.zeros(1, 2)
    dummy_next = torch.zeros(1, 15)
    reward_out = reward_net(dummy_obs, dummy_act, dummy_next, torch.zeros(1, dtype=torch.bool))
    assert reward_out.shape == (1,), (
        f"reward_net output shape {reward_out.shape} -- expected (1,)"
    )

    # gen_algo must have trained for exactly the requested number of steps
    assert gen_algo.num_timesteps == 4096, (
        f"gen_algo.num_timesteps={gen_algo.num_timesteps}, expected 4096"
    )


def test_seed_mode_is_respected_in_airl_env():
    """SeedModeEnv is what keeps AIRL's internal rollout collection
    within the cell's difficulty pool -- verify it's actually wired in
    by checking that reset() on the AIRL training env only draws seeds
    present in the easy test set, not arbitrary integers."""
    from sim.nanogoal_adapter import load_test_seeds, create_env, SeedModeEnv
    from irl.airl_wrapper import FlattenedNanoGoalEnv

    test_seeds = load_test_seeds(NANOGOAL_PATH)
    easy_seed_set = set(test_seeds["easy"])

    raw_env = create_env(NANOGOAL_PATH)
    flat_env = FlattenedNanoGoalEnv(raw_env)
    seeded_env = SeedModeEnv(
        flat_env, test_seeds, seed_mode="easy", rng=np.random.default_rng(42)
    )

    drawn_seeds = set()
    for _ in range(20):
        seeded_env.reset()
        # env.py logs self._ep and the seed used; instead read the internal
        # state directly -- _last_seed is set by reset() for traceability
        if hasattr(seeded_env.env.env, '_ep'):
            # can't easily read the seed post-hoc without patching env.py,
            # so we verify the SeedModeEnv wrapper property directly:
            pass

    # What we can verify without patching env.py: that SeedModeEnv.reset()
    # calls self.env.reset(seed=drawn_seed) for a seed from the easy pool.
    # Patch SeedModeEnv.reset to capture seeds instead.
    captured = []
    original_reset = seeded_env.env.reset

    def capturing_reset(seed=None, options=None):
        captured.append(seed)
        return original_reset(seed=seed, options=options)

    seeded_env.env.reset = capturing_reset
    for _ in range(10):
        seeded_env.reset()

    assert all(s in easy_seed_set for s in captured), (
        f"SeedModeEnv drew seeds outside the easy pool: "
        f"{[s for s in captured if s not in easy_seed_set]}"
    )

def test_train_airl_writes_tensorboard_events(tmp_path):
    """Regression test: tb_log_dir used to be silently ignored (imitation's
    AIRL overrides gen_algo's logger), so no TensorBoard files were ever
    written for AIRL runs. Checks that events for both the discriminator
    (disc/*) and the generator (gen/*) land in tb_log_dir/tb_log_name."""
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rng = np.random.default_rng(0)
    demonstrations, _stats = generate_nanogoal_demonstrations(
        NANOGOAL_PATH, model_difficulty="easy", seed_mode="easy",
        n_target_successes=5, rng=rng,
    )
    train_airl(
        NANOGOAL_PATH, demonstrations, seed_mode="easy",
        n_training_steps=4096, demo_batch_size=8,
        tb_log_dir=str(tmp_path), tb_log_name="airl_test",
    )

    run_dir = tmp_path / "airl_test"
    assert run_dir.is_dir(), f"no TensorBoard folder created at {run_dir}"
    acc = EventAccumulator(str(run_dir))
    acc.Reload()
    tags = acc.Tags()["scalars"]
    assert any("disc/" in tag for tag in tags), f"no discriminator scalars among {tags}"
    assert any("gen/" in tag for tag in tags), f"no generator scalars among {tags}"

# ---------------------------------------------------------------------------
# Stabilization knobs (ent_coef / normalize_reward / disc_lr / ...) and the
# "stabilized" variant of experiments/phase0b_airl_training.py
# ---------------------------------------------------------------------------

def test_running_rms_norm_rescales_without_centering():
    """RunningRMSNorm must only RESCALE: no mean subtraction, so a reward
    stream with a negative mean stays negative (see its docstring -- mean
    centering would bias an episodic, terminate-on-success task toward
    staying alive)."""
    import torch
    from irl.airl_wrapper import RunningRMSNorm

    norm = RunningRMSNorm(1)
    # eval mode, as NormalizedRewardNet.predict_processed calls it (in
    # training mode forward() would first fold the batch into the statistics,
    # exactly like imitation's RunningNorm): before any statistics -> identity
    norm.eval()
    x0 = torch.tensor([-3.0, 2.0])
    assert torch.allclose(norm(x0), x0, atol=1e-3)

    torch.manual_seed(0)
    stream = -90.0 + 20.0 * torch.randn(5000)  # mean -90, std 20
    norm.update_stats(stream)
    out = norm(stream)

    rms = torch.sqrt(torch.mean(stream ** 2))
    assert torch.allclose(out, stream / rms, rtol=1e-3), "output must be x / running RMS"
    assert out.mean() < -0.9, f"mean was shifted: {out.mean().item()} (expected ~ -90/RMS ~ -0.97)"
    assert torch.sqrt(torch.mean(out ** 2)) == pytest.approx(1.0, abs=1e-2)


def test_airl_defaults_unchanged_in_default_variant():
    """The 'default' variant must reproduce the ORIGINAL configuration --
    existing runs/checkpoints stay comparable. Guards against a stabilization
    value silently leaking into the defaults."""
    from experiments.phase0b_airl_training import VARIANTS, output_name

    d = VARIANTS["default"]
    assert d["ent_coef"] == 0.0
    assert d["normalize_reward"] is False
    assert d["disc_lr"] is None
    assert d["n_disc_updates_per_round"] == 2
    assert d["demo_batch_size"] == 64
    assert d["total_timesteps"] is None

    assert output_name("easy", "easy", "default") == "easy_easy"
    assert output_name("easy", "easy", "stabilized") == "easy_easy_stabilized"
    s = VARIANTS["stabilized"]
    assert s["ent_coef"] > 0 and s["normalize_reward"] is True

    # "stabilized_noent" must differ from "stabilized" by ent_coef ONLY (it is
    # the isolating follow-up: what do the other three changes bring alone?)
    n = VARIANTS["stabilized_noent"]
    assert n["ent_coef"] == 0.0
    assert {k: v for k, v in n.items() if k != "ent_coef"} == {k: v for k, v in s.items() if k != "ent_coef"}
    assert output_name("easy", "easy", "stabilized_noent") == "easy_easy_stabilized_noent"


def test_train_airl_stabilized_knobs_run_checkpoint_and_resume(tmp_path):
    """normalize_reward/ent_coef/disc_lr/n_disc_updates_per_round together:
    the loop runs; the returned reward net and the reward_net_ts*.pt
    checkpoint stay a PLAIN BasicShapedRewardNet (so every evaluation script
    still loads it); the normalization statistics are saved separately and
    restored on resume (count keeps growing instead of restarting)."""
    import torch
    from imitation.rewards.reward_nets import BasicShapedRewardNet
    from irl.airl_wrapper import train_airl, FlattenedNanoGoalEnv
    from sim.nanogoal_adapter import create_env

    rng = np.random.default_rng(0)
    demonstrations, _stats = generate_nanogoal_demonstrations(
        NANOGOAL_PATH, model_difficulty="easy", seed_mode="easy",
        n_target_successes=5, rng=rng,
    )
    ckpt = str(tmp_path / "ckpt")
    kwargs = dict(
        seed_mode="easy", demo_batch_size=8, checkpoint_dir=ckpt, checkpoint_every=2048,
        ent_coef=0.01, normalize_reward=True, disc_lr=3e-4, n_disc_updates_per_round=1,
    )
    reward_net, gen_algo = train_airl(NANOGOAL_PATH, demonstrations, n_training_steps=4096, **kwargs)

    assert type(reward_net) is BasicShapedRewardNet, type(reward_net)
    assert gen_algo.ent_coef == 0.01
    assert gen_algo.num_timesteps == 4096

    # checkpoint compat: plain state_dict loads into a freshly built BasicShapedRewardNet
    env = FlattenedNanoGoalEnv(create_env(NANOGOAL_PATH))
    fresh = BasicShapedRewardNet(
        observation_space=env.observation_space, action_space=env.action_space, use_action=False,
    )
    fresh.load_state_dict(torch.load(f"{ckpt}/reward_net_ts4096.pt"))

    norm_state = torch.load(f"{ckpt}/reward_norm_ts4096.pt")
    count_after_first_run = int(norm_state["count"])
    assert count_after_first_run > 0, "reward normalization statistics were never updated"

    # resume: 4096 -> 6144 continues from the checkpoint, statistics carried over
    train_airl(NANOGOAL_PATH, demonstrations, n_training_steps=6144, **kwargs)
    count_after_resume = int(torch.load(f"{ckpt}/reward_norm_ts6144.pt")["count"])
    assert count_after_resume > count_after_first_run, (
        f"normalization stats restarted on resume: {count_after_first_run} -> {count_after_resume}"
    )


# ---------------------------------------------------------------------------
# Intervention runs: "branch*" variants (resume a copy of a default-run
# checkpoint and change ONE thing) and the knobs they use
# ---------------------------------------------------------------------------

def test_branch_variants_change_only_the_intervention():
    """Each branch variant must equal the default configuration except for the
    branching itself and its single intervention -- otherwise a difference
    between arms could not be attributed to the intervention."""
    from experiments.phase0b_airl_training import DEFAULT_PARAMS, VARIANTS, output_name

    base_keys = {"branch_from", "total_timesteps", "reseed_on_resume"}
    interventions = {
        "branch28_ctrl": set(),
        "branch28_ent1e3": {"ent_coef", "override_ent_coef_on_resume"},
        "branch28_std01": {"min_std"},
        "branch60_std01": {"min_std"},
    }
    for name, extra in interventions.items():
        v = VARIANTS[name]
        changed = {k for k in v if v[k] != DEFAULT_PARAMS[k]}
        assert changed == base_keys | extra, (name, changed)
        assert v["branch_from"][0] == "default" and v["reseed_on_resume"] is True
        assert v["total_timesteps"] > v["branch_from"][1]
        assert output_name("easy", "easy", name) == f"easy_easy_{name}"
    # the arms that share a branch point share everything else
    a, b, c = (VARIANTS[k] for k in ("branch28_ctrl", "branch28_ent1e3", "branch28_std01"))
    assert a["branch_from"] == b["branch_from"] == c["branch_from"]
    assert a["total_timesteps"] == b["total_timesteps"] == c["total_timesteps"]
    assert VARIANTS["branch28_ent1e3"]["ent_coef"] == 1e-3 and VARIANTS["branch28_std01"]["min_std"] == 0.1
    # nothing leaked into the default variant
    assert DEFAULT_PARAMS["branch_from"] is None and DEFAULT_PARAMS["min_std"] is None
    assert DEFAULT_PARAMS["override_ent_coef_on_resume"] is False and DEFAULT_PARAMS["reseed_on_resume"] is False


def test_branch_checkpoint_copies_once_and_never_overwrites(tmp_path):
    from experiments.phase0b_airl_training import branch_checkpoint

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    for n in ("reward_net_ts5.pt", "gen_algo_ts5.zip", "state_ts5.json", "state_ts6.json"):
        (src / n).write_text(n)
    with pytest.raises(FileNotFoundError):
        branch_checkpoint(str(src), str(dst), 7)            # source checkpoint missing
    assert not dst.exists()
    assert branch_checkpoint(str(src), str(dst), 5) is True
    assert sorted(p.name for p in dst.iterdir()) == ["gen_algo_ts5.zip", "reward_net_ts5.pt", "state_ts5.json"]
    (dst / "state_ts9.json").write_text("{}")               # the branch has since trained further
    assert branch_checkpoint(str(src), str(dst), 5) is False  # an interrupted branch resumes itself
    assert not (dst / "state_ts6.json").exists()


def test_train_airl_resume_overrides_ent_coef_and_floors_std(tmp_path):
    """On resume: ent_coef override replaces the checkpoint's value, min_std
    lifts the policy's std (here above its current ~1.0) before and during
    training, and the floor is in the saved checkpoint."""
    import torch
    from stable_baselines3 import PPO

    rng = np.random.default_rng(0)
    demonstrations, _stats = generate_nanogoal_demonstrations(
        NANOGOAL_PATH, model_difficulty="easy", seed_mode="easy",
        n_target_successes=5, rng=rng,
    )
    ckpt = str(tmp_path / "ckpt")
    kwargs = dict(seed_mode="easy", demo_batch_size=8, checkpoint_dir=ckpt, checkpoint_every=2048)
    _, g0 = train_airl(NANOGOAL_PATH, demonstrations, n_training_steps=4096, **kwargs)
    assert g0.ent_coef == 0.0
    assert float(g0.policy.log_std.exp().min()) < 2.0

    # without the override, the checkpoint's ent_coef is kept (documented behaviour)
    _, g1 = train_airl(NANOGOAL_PATH, demonstrations, n_training_steps=6144, ent_coef=0.5, **kwargs)
    assert g1.ent_coef == 0.0

    _, g2 = train_airl(
        NANOGOAL_PATH, demonstrations, n_training_steps=8192, ent_coef=1e-3,
        override_ent_coef_on_resume=True, min_std=2.0, reseed_on_resume=True, **kwargs,
    )
    assert g2.ent_coef == 1e-3
    assert float(g2.policy.log_std.exp().min()) >= 2.0 - 1e-5, g2.policy.log_std.exp()
    saved = PPO.load(f"{ckpt}/gen_algo_ts8192", device="cpu")
    assert float(saved.policy.log_std.exp().min()) >= 2.0 - 1e-5
