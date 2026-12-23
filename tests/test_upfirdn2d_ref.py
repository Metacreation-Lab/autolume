import numpy as np
import pytest
import torch

from torch_utils.ops import upfirdn2d


def upfirdn2d_by_definition(x, f, up, down, padding, flip_filter, gain):
    """Upsample by zero insertion, pad or crop, filter, decimate, in float64."""
    upx, upy = up
    downx, downy = down
    padx0, padx1, pady0, pady1 = padding
    f = np.ones([1, 1]) if f is None else f.astype(np.float64)
    k = (np.outer(f, f) if f.ndim == 1 else f) * gain
    if not flip_filter:
        k = k[::-1, ::-1]

    n, c, h, w = x.shape
    z = np.zeros([n, c, h * upy, w * upx])
    z[:, :, ::upy, ::upx] = x
    z = np.pad(z, [(0, 0), (0, 0), (max(pady0, 0), max(pady1, 0)), (max(padx0, 0), max(padx1, 0))])
    z = z[:, :, max(-pady0, 0):z.shape[2] - max(-pady1, 0), max(-padx0, 0):z.shape[3] - max(-padx1, 0)]

    kh, kw = k.shape
    oh, ow = z.shape[2] - kh + 1, z.shape[3] - kw + 1
    out = np.zeros([n, c, oh, ow])
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * z[:, :, i:i + oh, j:j + ow]
    return out[:, :, ::downy, ::downx]


def random_case(rng):
    kind = rng.choice(["none", "1d", "outer", "dense"])
    if kind == "none":
        f = None
    elif kind == "1d":
        f = rng.uniform(-1, 2, rng.integers(1, 6))
    elif kind == "outer":
        f = np.outer(rng.uniform(-1, 2, rng.integers(1, 6)), rng.uniform(-1, 2, rng.integers(1, 6)))
    else:
        f = rng.uniform(-1, 2, (rng.integers(1, 6), rng.integers(1, 6)))
    if f is not None:
        f = f.astype(np.float32)
    fh, fw = (1, 1) if f is None else (f.shape[0], f.shape[-1])
    up = (int(rng.integers(1, 4)), int(rng.integers(1, 4)))
    down = (int(rng.integers(1, 4)), int(rng.integers(1, 4)))
    h, w = int(rng.integers(3, 12)), int(rng.integers(3, 12))
    while True:
        padding = tuple(int(v) for v in rng.integers(-3, 6, 4))
        if w * up[0] + padding[0] + padding[1] >= fw and h * up[1] + padding[2] + padding[3] >= fh:
            break
    # Gains whose per-pass scale is exact in float32, so float64 results can be compared tightly.
    gain = float(rng.choice([1, 4, 0.25] if kind == "1d" else [1, 2, 4, 0.5]))
    x = rng.standard_normal([int(rng.integers(1, 3)), int(rng.integers(1, 5)), h, w])
    return x, f, dict(up=up, down=down, padding=padding, flip_filter=bool(rng.integers(0, 2)), gain=gain)


def run_ref(x, f, dtype, **kwargs):
    f = None if f is None else torch.from_numpy(f)
    y = upfirdn2d.upfirdn2d(torch.from_numpy(x).to(dtype), f, impl="ref", **kwargs)
    return y.double().numpy()


@pytest.mark.parametrize("dtype, tol", [(torch.float64, 1e-9), (torch.float32, 1e-4)])
def test_ref_matches_definition(dtype, tol):
    rng = np.random.default_rng(0)
    for _ in range(300):
        x, f, kwargs = random_case(rng)
        expected = upfirdn2d_by_definition(x, f, **kwargs)
        actual = run_ref(x, f, dtype, **kwargs)
        assert actual.shape == expected.shape, kwargs
        scale = max(np.abs(expected).max(), 1.0) if expected.size else 1.0
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tol * scale, err_msg=str(kwargs))


def test_ref_matches_definition_for_stylegan2_upsampling_blur():
    # The call conv2d_resample makes after its stride-2 transposed convolution.
    rng = np.random.default_rng(1)
    x = rng.standard_normal([1, 8, 17, 17])
    f = upfirdn2d.setup_filter([1, 3, 3, 1]).numpy()
    kwargs = dict(up=(1, 1), down=(1, 1), padding=(1, 1, 1, 1), flip_filter=False, gain=4.0)
    expected = upfirdn2d_by_definition(x, f, **kwargs)
    actual = run_ref(x, f, torch.float64, **kwargs)
    assert actual.shape == (1, 8, 16, 16)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("f", [[1, 3, 3, 1], [1, 2, 1]])
@pytest.mark.parametrize("padding", [0, 2, (2, 1, 2, 1), (-1, 0, 1, -1)])
def test_ref_upsampling_output_is_contiguous(f, padding):
    # A strided view here sends the following pointwise ops down a slow path on MPS
    # (StyleGAN3's filtered_lrelu fallback rendered 4x slower).
    x = torch.randn(1, 4, 9, 9)
    for filt in (upfirdn2d.setup_filter(f), upfirdn2d.setup_filter(f, separable=True)):
        y = upfirdn2d.upfirdn2d(x, filt, up=2, padding=padding, gain=4, impl="ref")
        assert y.is_contiguous()
