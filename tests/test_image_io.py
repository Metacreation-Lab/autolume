import re
from pathlib import Path

import numpy as np
import PIL.Image
import pytest

from utils.image_io import read_image, write_image

REPO_ROOT = Path(__file__).resolve().parent.parent
NON_ASCII_DIRS = ["Autolume-tést", "自动", "Пользователь"]


def _gradient(channels):
    ramp = np.arange(16 * 8 * channels, dtype=np.uint8).reshape(16, 8, channels)
    return ramp * 3


@pytest.mark.parametrize("dirname", NON_ASCII_DIRS)
@pytest.mark.parametrize("channels", [3, 4])
def test_png_round_trip_in_a_non_ascii_folder(tmp_path, dirname, channels):
    folder = tmp_path / dirname
    folder.mkdir()
    image = _gradient(channels)
    path = folder / "image.png"

    write_image(str(path), image)

    assert path.exists()
    assert np.array_equal(read_image(str(path), "RGB" if channels == 3 else "RGBA"), image)


@pytest.mark.parametrize("dirname", NON_ASCII_DIRS)
def test_jpeg_round_trip_in_a_non_ascii_folder(tmp_path, dirname):
    folder = tmp_path / dirname
    folder.mkdir()
    image = np.full((32, 32, 3), (200, 100, 50), dtype=np.uint8)
    path = folder / "image.jpg"

    write_image(path, image, quality=95)

    assert np.abs(read_image(path).astype(int) - image).max() <= 3


def test_channel_order_is_rgb(tmp_path):
    path = tmp_path / "red.png"
    PIL.Image.new("RGB", (4, 4), (255, 0, 0)).save(path)

    assert read_image(path)[0, 0].tolist() == [255, 0, 0]


@pytest.mark.parametrize("source_mode", ["L", "LA", "P", "RGB", "RGBA"])
def test_every_source_mode_converts_to_rgba(tmp_path, source_mode):
    path = tmp_path / "image.png"
    PIL.Image.new("RGB", (6, 4), (255, 255, 255)).convert(source_mode).save(path)

    image = read_image(path, "RGBA")

    assert image.shape == (4, 6, 4)
    assert image.dtype == np.uint8
    assert image[0, 0].tolist() == [255, 255, 255, 255]


def _ramp16():
    return np.linspace(0, 65535, 16 * 8).astype(np.uint16).reshape(16, 8)


def test_16_bit_greyscale_png_is_scaled_not_clipped(tmp_path):
    path = tmp_path / "grey16.png"
    ramp = _ramp16()
    PIL.Image.fromarray(ramp).save(path)

    image = read_image(path)

    assert image.dtype == np.uint8
    assert np.array_equal(image[:, :, 0], ramp >> 8)
    assert np.array_equal(image[:, :, 0], image[:, :, 2])


def test_16_bit_greyscale_png_honours_exif_orientation(tmp_path):
    path = tmp_path / "grey16.png"
    exif = PIL.Image.Exif()
    exif[0x0112] = 6
    PIL.Image.fromarray(_ramp16()).save(path, exif=exif)

    image = read_image(path)

    assert image.shape == (8, 16, 3)
    assert image.max() == 255


@pytest.mark.parametrize("channels", [3, 4])
def test_16_bit_colour_png_is_scaled_not_clipped(tmp_path, channels):
    import cv2
    path = tmp_path / "colour16.png"
    ramp = _ramp16()
    bgr = np.dstack([ramp, ramp[::-1], ramp.T.reshape(16, 8)] + [ramp] * (channels - 3))
    path.write_bytes(cv2.imencode(".png", bgr)[1].tobytes())

    image = read_image(path)

    assert np.array_equal(image, (bgr[:, :, 2::-1] >> 8).astype(np.uint8))


def test_single_channel_array_is_written_as_greyscale(tmp_path):
    path = tmp_path / "grey.png"
    grey = _gradient(1)

    write_image(path, grey)

    with PIL.Image.open(path) as saved:
        assert saved.mode == "L"
    assert np.array_equal(read_image(path, "L"), grey[:, :, 0])


def test_read_image_returns_a_writable_array(tmp_path):
    path = tmp_path / "image.png"
    write_image(path, _gradient(4))

    image = read_image(path, "RGBA")
    image[:, :, 3] = 0

    assert not image[:, :, 3].any()


def test_exif_orientation_is_applied(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = PIL.Image.Exif()
    exif[0x0112] = 6
    PIL.Image.new("RGB", (8, 4)).save(path, exif=exif)

    assert read_image(path).shape == (8, 4, 3)


def test_write_image_accepts_a_reversed_channel_view(tmp_path):
    path = tmp_path / "image.png"
    bgr = np.full((4, 4, 3), (10, 20, 30), dtype=np.uint8)

    write_image(path, bgr[:, :, ::-1])

    assert read_image(path)[0, 0].tolist() == [30, 20, 10]


def test_jpeg_quality_is_honoured(tmp_path):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    write_image(tmp_path / "low.jpg", image, quality=30)
    write_image(tmp_path / "high.jpg", image, quality=95)

    assert (tmp_path / "high.jpg").stat().st_size > (tmp_path / "low.jpg").stat().st_size


def test_reading_a_missing_file_raises(tmp_path):
    with pytest.raises(OSError):
        read_image(tmp_path / "missing.png")


def test_writing_to_a_missing_folder_raises(tmp_path):
    with pytest.raises(OSError):
        write_image(tmp_path / "missing" / "image.png", _gradient(3))


def test_no_opencv_file_io_in_the_codebase():
    """cv2 file I/O fails on non-ASCII Windows paths; utils.image_io and utils.video_io replace it."""
    banned = re.compile(
        r"cv2\s*\.\s*(imread|imwrite|imreadmulti|imwritemulti|VideoCapture|VideoWriter)\s*\(")
    skipped = {".venv", ".git", "dist", "build", "site", "torch_extensions"}
    offenders = []
    for source in REPO_ROOT.rglob("*.py"):
        relative = source.relative_to(REPO_ROOT)
        if skipped.intersection(relative.parts):
            continue
        for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if banned.search(line):
                offenders.append(f"{relative}:{number}")
    assert offenders == []
