import torch

from flyprior.budget.count import flops
from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg


def test_kind_split_within_one_point():
    for arm, target in [("A-fly", [0.45, 0.43, 0.12]), ("A-free", [1 / 3] * 3)]:
        model = build_model(to_run_cfg(compose(arm, 0)))
        assert max(abs(a - b) for a, b in zip(model.kind_split(), target)) <= 0.01


def test_null_permutes_the_split():
    model = build_model(to_run_cfg(compose("A-null", 0)))
    perm = model.realization["kind_permutation"]
    assert perm is not None and perm != [0, 1, 2]
    target = [[0.45, 0.43, 0.12][perm[i]] for i in range(3)]
    assert max(abs(a - b) for a, b in zip(model.kind_split(), target)) <= 0.01


def test_disjoint_slices():
    model = build_model(to_run_cfg(compose("A-fly", 0)))
    w, fb = model.widths, model.fb_ch
    assert fb[0] == 0 and fb[1] > 0 and fb[2] > 0
    assert model.ff[2].body[0][0].in_channels == w[1] - fb[1]  # FF reads the FF slice only
    assert model.fb[0].body[0][0].in_channels == fb[1]  # FB reads the FB slice only
    assert model.fb[1].body[0][0].in_channels == fb[2]


def test_feedback_gradient_does_not_reach_ff_slice_of_source():
    # Gradient of the feedback block's output with respect to stage 2's state reaches only
    # stage 2's feedback-source slice.
    model = build_model(to_run_cfg(compose("A-fly", 0)))
    model.eval()
    h2 = torch.randn(1, model.widths[1], 16, 16, requires_grad=True)
    src = h2[:, h2.shape[1] - model.fb_ch[1] :]
    model.fb[0](src).sum().backward()
    g = h2.grad.abs().sum(dim=(0, 2, 3))
    assert (g[: model.widths[1] - model.fb_ch[1]] == 0).all()
    assert (g[model.widths[1] - model.fb_ch[1] :] > 0).any()


def test_unrolled_flops_are_3ff_2lat_2fb():
    model = build_model(to_run_cfg(compose("A-fly", 0)))
    w = model.widths
    sides = [32, 16, 8]

    def f(block, ch, side):
        return flops(block, (1, ch, side, side))

    stem = flops(model.stem, (1, 3, 32, 32))
    ff_in = [(w[0], 32), (w[0] - model.fb_ch[0], 32), (w[1] - model.fb_ch[1], 16)]
    ff = sum(f(b, c, s) for b, (c, s) in zip(model.ff, ff_in))
    lat = sum(f(b, c, s) for b, c, s in zip(model.lat, w, sides))
    fb = f(model.fb[0], model.fb_ch[1], 16) + f(model.fb[1], model.fb_ch[2], 8)
    head = 2 * w[2] * 100
    assert flops(model, (1, 3, 32, 32)) == stem + 3 * ff + 2 * lat + 2 * fb + head


def test_eval_mode_matches_batch_statistics():
    # Blocks are reused at every timestep and their inputs differ by timestep, so their
    # BatchNorms need statistics per timestep; with shared ones eval mode departs from training.
    torch.manual_seed(0)
    x = torch.randn(32, 3, 32, 32)
    for arm in ("A-fly", "A-null", "A-free"):
        model = build_model(to_run_cfg(compose(arm, 0)))
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 1.0  # running statistics = this batch's
        with torch.no_grad():
            train_out = model.train()(x)
            eval_out = model.eval()(x)
        assert torch.allclose(train_out, eval_out, atol=2e-2), (train_out - eval_out).abs().max()
