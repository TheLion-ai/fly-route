import pytest

from flyprior.data.datasets import load
from flyprior.util.record import RunRecord


def test_test_split_needs_final_and_an_empty_field(fake_data, tmp_path):
    rec = RunRecord(
        tmp_path / "r.json", {"run_id": "x", "test": None, "segmentation": {"pet_miou": None}}
    )
    with pytest.raises(PermissionError, match="final=True"):
        load("cifar100", "test", "cpu")
    with pytest.raises(PermissionError, match="final=True"):
        load("cifar100", "test", "cpu", record=rec)
    assert len(load("cifar100", "test", "cpu", final=True, record=rec)) > 0
    assert len(load("cifar100", "val", "cpu")) > 0  # validation needs nothing


def test_test_field_is_write_once(fake_data, tmp_path):
    rec = RunRecord(
        tmp_path / "r.json", {"run_id": "x", "test": None, "segmentation": {"pet_miou": None}}
    )
    rec.set_once("test", {"top1": 1.0})
    with pytest.raises(RuntimeError, match="write-once"):
        rec.set_once("test", {"top1": 2.0})
    with pytest.raises(PermissionError, match="already written"):
        load("cifar100", "test", "cpu", final=True, record=rec)
    rec.set_once("pet_miou", 50.0, "segmentation")
    with pytest.raises(PermissionError, match="already written"):
        load("oxford_pet", "test", "cpu", target="mask", final=True, record=rec)
