import pytest
import yaml

from flyprior.util.config import (
    ARMS,
    CONFIG_DIR,
    compose,
    config_hash,
    is_clean,
    run_paths,
    to_run_cfg,
)

ALLOWED_ARM_KEYS = {"defaults", "arm", "principle", "dataset", "model", "match"}


def test_arm_files_set_only_model_and_match():
    for arms in ARMS.values():
        for arm in arms:
            doc = yaml.safe_load((CONFIG_DIR / "arm" / f"{arm}.yaml").read_text())
            assert set(doc) <= ALLOWED_ARM_KEYS, (arm, set(doc) - ALLOWED_ARM_KEYS)
            assert doc["arm"] == arm


def test_train_block_is_shared_within_a_principle():
    for arms in ARMS.values():
        trains = {str(to_run_cfg(compose(a, 0)).train) for a in arms}
        assert len(trains) == 1


def test_hash_ignores_seed_and_wandb_but_not_hyperparameters():
    base = config_hash(compose("A-fly", 0))
    assert config_hash(compose("A-fly", 5, ["wandb.mode=offline"])) == base
    assert config_hash(compose("A-fly", 0, ["train.batch_size=64"])) != base


def test_unknown_keys_are_rejected():
    with pytest.raises(KeyError, match="unknown config keys"):
        to_run_cfg(compose("A-fly", 0, ["+train.typo=1"]))


def test_routing():
    assert is_clean(["arm=A-fly", "seed=0", "wandb.mode=offline", "post_freeze=true"])
    assert not is_clean(["arm=A-fly", "seed=0", "train.epochs.cifar100=1"])
    cfg = to_run_cfg(compose("A-fly", 0))
    assert run_paths(cfg, ["arm=A-fly", "seed=0"]).kind == "runs"
    assert run_paths(cfg, ["arm=A-fly", "seed=0"]).run_id == "A-fly-s0"
    dev = run_paths(cfg, ["arm=A-fly", "seed=0", "train.batch_size=64"])
    assert dev.kind == "dev" and dev.record.parent.name == "dev"
    sweep = to_run_cfg(compose("A-fly", 0, ["job=sweep"]))
    assert run_paths(sweep, ["job=sweep"]).kind == "sweeps"
