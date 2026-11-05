import pytest

from flyprior.data.splits import load_split, stratified, write_split


def test_stratified_is_fixed_and_balanced():
    labels = [i % 10 for i in range(1000)]
    keep, val = stratified(labels, 100)
    assert (keep, val) == stratified(labels, 100)
    assert len(val) == 100 and not set(keep) & set(val)
    assert all(sum(labels[i] == c for i in val) == 10 for c in range(10))


def test_split_file_is_write_once(tmp_path):
    split = {"train": [0, 1], "val": [2], "test": [3]}
    write_split("toy", split, tmp_path)
    write_split("toy", split, tmp_path)
    assert load_split("toy", tmp_path) == split
    with pytest.raises(RuntimeError, match="splits are fixed"):
        write_split("toy", {**split, "val": [1]}, tmp_path)
