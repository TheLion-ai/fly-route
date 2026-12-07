"""Offline tests for the FlyPrior v3 data API."""

import io
import json
import tarfile
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from flyprior.data import v3_datasets as data
from flyprior.data import v3_transforms as tf


def seed(value=13):
    return torch.Generator().manual_seed(value)


def test_occlusion_is_a_seeded_rectangle_in_range():
    x = torch.ones(32, 3, 32, 32, dtype=torch.uint8)
    y = tf.make_occluded(x, gen=seed())
    assert torch.equal(y, tf.make_occluded(x, gen=seed()))
    assert not torch.equal(y, tf.make_occluded(x, gen=seed(14)))
    assert y.dtype == x.dtype
    assert torch.equal(y[:, 0], y[:, 2])
    for image in y[:, 0]:
        rows, cols = torch.where(image == 0)
        assert 0.2 <= len(rows) / (32 * 32) <= 0.4
        assert len(rows) == len(rows.unique()) * len(cols.unique())
        assert rows.max() - rows.min() + 1 == len(rows.unique())
        assert cols.max() - cols.min() + 1 == len(cols.unique())
    assert x.all()
    assert tf.make_occluded(x[0], gen=seed()).shape == x[0].shape
    with pytest.raises(ValueError, match="fractions"):
        tf.make_occluded(x, (0.5, 0.2))


@pytest.mark.parametrize("size", [32, 64])
def test_saccades_change_location_and_extend_deterministically(size):
    x = torch.arange(1, size * size + 1, dtype=torch.float32).reshape(1, 1, size, size)
    sequence = tf.make_saccadic_sequence(x, T=6, gen=seed())
    prefix = tf.make_saccadic_sequence(x, T=4, gen=seed())
    assert sequence.shape == (1, 6, 1, 32, 32)
    assert torch.equal(sequence[:, :4], prefix)
    assert (sequence[:, 1:] != sequence[:, :-1]).flatten(2).any(dim=2).all()
    if size == 64:
        vertical = sequence[..., 1:, :] - sequence[..., :-1, :]
        horizontal = sequence[..., 1:] - sequence[..., :-1]
        assert (vertical == 64).all() and (horizontal == 1).all()
    else:
        assert (sequence == 0).any()


@pytest.mark.parametrize("size", [32, 64])
def test_dynamic_clutter_keeps_centered_content_and_moves(size):
    x = torch.ones(2, 3, size, size)
    short = tf.make_dynamic_clutter_sequence(x, gen=seed())
    long = tf.make_dynamic_clutter_sequence(x, T=6, gen=seed())
    assert short.shape == (2, 4, 3, 48, 48)
    assert long.shape == (2, 6, 3, 48, 48)
    assert torch.equal(short, long[:, :4])
    assert (long[:, 1:] != long[:, :-1]).flatten(2).any(dim=2).all()
    visible = (long == 1).all(dim=2)
    assert visible[:, :, 8:40, 8:40].sum(dim=(-2, -1)).min() >= 32 * 24
    assert not visible[:, :, :8].any()
    assert (visible[:, 1:] != visible[:, :-1]).flatten(2).any(dim=2).any()


def test_scale_shift_centered_padding_crop_and_identity():
    x = torch.ones(1, 3, 64, 64)
    x[:, :, 24:40, 24:40] = 2
    shifted = tf.make_scale_shift(x)
    assert list(shifted) == [0.5, 0.75, 1.0, 1.25, 1.5]
    assert all(y.shape == x.shape for y in shifted.values())
    assert shifted[0.5][..., 16:48, 16:48].min() == 1
    assert (shifted[0.5] == 0).sum() == 3 * (64 * 64 - 32 * 32)
    assert torch.equal(shifted[1.0], x)
    assert shifted[1.5].min() >= 1
    assert (shifted[1.5] == 2).sum() > (x == 2).sum()
    with pytest.raises(ValueError, match="positive"):
        tf.make_scale_shift(x, (0,))


def test_photometric_shift_for_byte_and_reflectance_inputs():
    x = torch.tensor([[[[0.0, 0.2], [0.4, 0.6]], [[0.2, 0.4], [0.6, 0.8]]]])
    torch.testing.assert_close(tf.make_photometric_shift(x, "brightness"), 1.3 * x)
    contrast = tf.make_photometric_shift(x, "contrast", strength=0.5)
    mean = x.mean((-2, -1), keepdim=True)
    torch.testing.assert_close(contrast, mean + 0.5 * (x - mean))
    haze = tf.make_photometric_shift(x, "haze")
    torch.testing.assert_close(haze, 0.75 * x + 0.25)
    torch.testing.assert_close(tf.make_photometric_shift(x, "fog"), haze)
    radiance = tf.make_photometric_shift(x * 10_000, "haze", white_level=10_000)
    torch.testing.assert_close(radiance, haze * 10_000)
    adaptive = tf.make_photometric_shift(x * 10_000, "haze")
    torch.testing.assert_close(adaptive, 7500 * x + 2000)
    byte = torch.full((1, 3, 4, 4), 250, dtype=torch.uint8)
    assert (tf.make_photometric_shift(byte, "brightness") == 255).all()
    with pytest.raises(ValueError, match="Unknown"):
        tf.make_photometric_shift(x, "gamma")


@pytest.mark.parametrize("name", ["m_eurosat", "m_bigearthnet"])
def test_band_groups_and_dropout(name):
    order, groups = data.BAND_ORDERS[name], data.band_groups(name)
    assert sorted(i for group in groups.values() for i in group) == list(range(len(order)))
    assert tuple(order[i] for i in groups["visible"]) == ("B02", "B03", "B04")
    assert tuple(order[i] for i in groups["nir"]) == ("B08", "B8A")
    assert ("B10" in order) == (name == "m_eurosat")
    x = torch.ones(32, len(order), 4, 4)
    dropped = tf.make_band_dropout(x, groups, ("visible", "swir"))
    assert not dropped[:, groups["visible"] + groups["swir"]].any()
    assert dropped[:, groups["red_edge"]].all()
    for count in (1, 2):
        y = tf.make_band_dropout(x, groups, count, gen=seed())
        assert torch.equal(y, tf.make_band_dropout(x, groups, count, gen=seed()))
        group_missing = torch.stack(
            [~y[:, indices].bool().flatten(1).any(1) for indices in groups.values()]
        )
        assert (group_missing.sum(0) == count).all()
    assert x.all()


def test_stratified_train_subsets_and_train_only_stats():
    labels = np.tile(np.arange(10), 250)
    train = np.arange(2100)
    splits = {"train": train, "val": np.arange(2100, 2300), "test": np.arange(2300, 2500)}
    data._eurosat_subsets(splits, labels)
    assert np.array_equal(splits["train_full"], train)
    assert np.array_equal(np.bincount(labels[splits["train_500"]]), np.full(10, 50))
    assert np.array_equal(np.bincount(labels[splits["train_2000"]]), np.full(10, 200))
    assert np.isin(splits["train_500"], splits["train_2000"]).all()
    assert np.isin(splits["train_2000"], train).all()
    assert np.intersect1d(splits["train_2000"], splits["val"]).size == 0
    repeated = {"train": train}
    data._eurosat_subsets(repeated, labels)
    np.testing.assert_array_equal(repeated["train_500"], splits["train_500"])
    pixels = np.arange(24).reshape(4, 2, 1, 3)
    stats = data._band_stats(pixels, np.array([0, 2]))
    np.testing.assert_allclose(stats["mean"], pixels[[0, 2]].mean(axis=(0, 2, 3)))
    np.testing.assert_allclose(stats["std"], pixels[[0, 2]].std(axis=(0, 2, 3)))


def test_thin_segmentation_pixels_survive_downsampling():
    raw = np.full((512, 1024), 6, dtype=np.uint8)
    pole = data.SEGMENTATION_GROUPS["ade20k"]["thin"][0]
    raw[300:380, 300] = pole  # nearest samples source columns 2, 6, 10, ...
    raw[:5, :5] = data.IGNORE_INDEX
    image = Image.new("RGB", (1024, 512), "red")
    x, mask = data._resize_segmentation(image, raw, (pole,))
    assert x.shape == (3, 128, 256) and mask.shape == (128, 256)
    assert set(np.unique(mask)) == {6, pole, data.IGNORE_INDEX}
    assert (mask == pole).sum() == 20
    assert (x[0] == 255).all() and not x[1:].any()


@pytest.mark.parametrize("mask_archive", [False, True])
def test_cityscapes_reads_training_and_validation(tmp_path, mask_archive):
    for part in ("train", "val"):
        for folder, suffix in (("leftImg8bit", "leftImg8bit"), ("gtFine", "gtFine_labelIds")):
            file = tmp_path / folder / part / "city" / f"city_{suffix}.png"
            file.parent.mkdir(parents=True)
            file.write_bytes(f"{part}/{suffix}".encode())
    if mask_archive:
        with zipfile.ZipFile(tmp_path / "gtFine_trainvaltest.zip", "w") as archive:
            for file in (tmp_path / "gtFine").glob("*/*/*.png"):
                archive.write(file, file.relative_to(tmp_path))
        (tmp_path / "gtFine").rename(tmp_path / "zipped_labels")
    assert list(data._cityscapes_samples(tmp_path, (1, 1))) == [
        (b"train/leftImg8bit", b"train/gtFine_labelIds"),
        (b"val/leftImg8bit", b"val/gtFine_labelIds"),
    ]


def test_geobench_parser_and_eurosat_metadata_correction(tmp_path):
    order = ("01", "02", "03", "04", "05", "06", "07", "08", "08A", "09", "10", "11", "12")
    bands = {f"{b} - band": np.full((2, 2), i, dtype=np.int16) for i, b in enumerate(order)}
    npz = io.BytesIO()
    np.savez(npz, **bands)
    path = tmp_path / "shard.tar"
    with tarfile.open(path, "w") as archive:
        for sample in ("one", "two"):
            metadata = json.dumps({"label": 2, "bands_order": list(bands)}).encode()
            for suffix, body in (("bands.npz", npz.getvalue()), ("meta.json", metadata)):
                member = tarfile.TarInfo(f"{sample}.{suffix}")
                member.size = len(body)
                archive.addfile(member, io.BytesIO(body))
    samples = list(data._geo_samples(path))
    assert [sample for sample, *_ in samples] == ["one", "two"]
    _, values, stored, label = samples[0]
    corrected = data._geo_band_order("m_eurosat", stored)
    assert (values[corrected.index("B8A")] == 12).all() and label == 2
    with pytest.raises(ValueError, match="band order"):
        data._geo_band_order("m_eurosat", stored[1:])


@pytest.mark.parametrize("loader", [data.load_memmap, data.load])
@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "final=True"),
        ({"final": True}, "run record"),
        ({"final": True, "record": {"test": 0.5}}, "already written"),
    ],
)
def test_test_guard_blocks_before_opening_cache(tmp_path, loader, kwargs, message):
    with pytest.raises(PermissionError, match=message):
        loader("cifar100", "test", root=tmp_path, **kwargs)


def test_cifar100c_mapping_and_guard(tmp_path):
    assert set(data.CIFAR100C_FAMILIES) == {"Noise", "Blur", "Weather", "Digital"}
    assert len(data.CIFAR100C_FAMILY) == 15
    assert data.CIFAR100C_SEVERITIES == (1, 2, 3, 4, 5)
    with pytest.raises(PermissionError, match="final=True"):
        data.load_cifar100c("fog", root=tmp_path)
    with pytest.raises(ValueError, match="severity"):
        data.load_cifar100c("fog", final=True, record={}, severity=6, root=tmp_path)


def test_cifar100c_severity_uses_the_corresponding_cached_rows(tmp_path):
    cache = tmp_path / "cache" / "v3" / "cifar100c"
    cache.mkdir(parents=True)
    images = np.lib.format.open_memmap(
        cache / "fog.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(50_000, 32, 32, 3),
    )
    images[29_999, 0, 0] = [1, 2, 3]
    images[30_000, 0, 0] = [4, 5, 6]
    images.flush()
    np.save(cache / "labels.npy", np.tile(np.arange(10_000) % 100, 5))
    severity3 = data.load_cifar100c_memmap("fog", final=True, record={}, root=tmp_path)
    severity4 = data.load_cifar100c_memmap("fog", severity=4, final=True, record={}, root=tmp_path)
    assert severity3.shape == severity4.shape == (10_000, 3, 32, 32)
    assert severity3[-1][0][:, 0, 0].tolist() == [1, 2, 3]
    assert severity4[0][0][:, 0, 0].tolist() == [4, 5, 6]
    assert severity3[-1][1] == 99 and severity4[0][1] == 0


def test_cache_is_idempotent_and_loads_written_data(tmp_path, monkeypatch):
    executions = []

    def fake_builder(root, path):
        executions.append(root)
        np.save(path / "x.npy", np.zeros((9, 3, 32, 32), dtype=np.uint8))
        np.save(path / "y.npy", np.arange(9, dtype=np.int64))
        data._save_indices(path, {"train": [0, 3, 5], "val": [1, 2], "test": [4, 6, 7, 8]})
        return {"num_classes": 9}

    monkeypatch.setitem(data._BUILDERS, "cifar100", fake_builder)
    first = data.build_cache("cifar100", tmp_path)
    assert data.build_cache("cifar100", tmp_path) == first
    assert executions == [tmp_path]
    train = data.load_memmap("cifar100", "train", root=tmp_path)
    assert train.shape == (3, 3, 32, 32)
    assert isinstance(train[0][0], np.memmap)
    assert not train[0][0].flags.writeable
    assert train[1][1] == 3
    val = data.load_memmap("cifar100", "val", root=tmp_path)
    assert isinstance(val.x, np.memmap) and len(val) == 2
    test = data.load("cifar100", "test", final=True, record={"test": None}, root=tmp_path)
    assert test.x.shape == (4, 3, 32, 32)
    assert test.y.tolist() == [4, 6, 7, 8]


def test_segmentation_fallback_resolves_to_ade20k(tmp_path, monkeypatch):
    def fake_builder(root, path):
        np.save(path / "x.npy", np.zeros((3, 3, 128, 256), dtype=np.uint8))
        np.save(path / "y.npy", np.full((3, 128, 256), data.IGNORE_INDEX, dtype=np.uint8))
        data._save_indices(path, {"train": [0, 1], "val": [2]})
        return data._segmentation_metadata("ade20k", 150)

    monkeypatch.setitem(data._BUILDERS, "ade20k", fake_builder)
    assert data.build_cache("cityscapes", tmp_path)["dataset"] == "ade20k"
    mask = data.load("cityscapes", "val", root=tmp_path).y
    assert mask.dtype == torch.int64 and (mask == data.IGNORE_INDEX).all()


@pytest.mark.parametrize(
    "name, shape, counts",
    [
        ("cifar100", (3, 32, 32), (45_000, 5000, 10_000)),
        ("tiny_imagenet", (3, 64, 64), (100_000, 10_000, 10_000)),
        ("ade20k", (3, 128, 256), (20_210, 2000)),
        ("m_eurosat", (13, 64, 64), (2000, 1000, 1000)),
        ("m_bigearthnet", (12, 64, 64), (20_000, 1000, 1000)),
    ],
)
def test_local_cache_shapes_if_present(name, shape, counts):
    try:
        metadata = data.dataset_metadata(name)
    except FileNotFoundError:
        pytest.skip(f"{name} cache not present")
    if name == "m_eurosat" and metadata["source"]["repo"] == "torchgeo/eurosat":
        counts = tuple(metadata["splits"][p] for p in ("train", "val", "test"))
        assert sum(counts) == 27_000
    for part, n in zip(("train", "val", "test"), counts):
        mapped = data.load_memmap(name, part, final=True, record={})
        assert len(mapped) == n
        assert mapped.shape == (n, *shape)
        assert mapped[0][0].shape == shape
    if name == "tiny_imagenet":
        assert (data.load_memmap(name, "test", final=True, record={}).y == -1).all()
        assert len(data.load_memmap(name, "train", protocol="labeled")) == 90_000
        assert (
            data.load_memmap(name, "test", protocol="labeled", final=True, record={}).y.min() >= 0
        )
    elif name == "m_eurosat":
        for subset in (500, 2000, "full"):
            assert len(data.load_memmap(name, "train", subset=subset)) == (
                counts[0] if subset == "full" else subset
            )
        assert data.band_stats(name, subset=500) != data.band_stats(name)
        if counts[0] == 2000:
            assert data.band_stats(name, subset=2000) == data.band_stats(name)
    if name in data.BAND_ORDERS:
        means, stds = data.band_stats(name)
        assert metadata["band_order"] == list(data.BAND_ORDERS[name])
        assert metadata["band_groups"] == {k: list(v) for k, v in data.band_groups(name).items()}
        assert len(means) == len(stds) == shape[0]
        assert np.isfinite(means).all() and (np.asarray(stds) > 0).all()
    if name == "m_bigearthnet":
        targets = data.load_memmap(name, "train").y
        assert targets.shape == (20_000, 43) and targets.dtype == np.float32
        assert np.isin(targets, (0, 1)).all()


def test_local_cifar100c_cache_if_present():
    try:
        metadata = data.dataset_metadata("cifar100c")
    except FileNotFoundError:
        pytest.skip("CIFAR-100-C cache not present")
    assert metadata["splits"] == {"test": 10_000}
    fog = data.load_cifar100c_memmap("fog", severity=5, final=True, record={})
    assert isinstance(fog.x, np.memmap) and fog.x.shape == (10_000, 3, 32, 32)
    assert fog.y.shape == (10_000,)
