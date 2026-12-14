"""Image file reading and writing.

All image files go through here rather than ``cv2.imread``/``cv2.imwrite``:
on Windows OpenCV cannot open a path containing non-ASCII characters and
fails without raising.
"""
import numpy as np
import PIL.Image
import PIL.ImageOps


def read_image(path, mode="RGB"):
    """Load an image as a uint8 array in ``mode`` channel order, upright per its EXIF orientation."""
    with PIL.Image.open(path) as image:
        return np.array(PIL.ImageOps.exif_transpose(image).convert(mode))


def write_image(path, image, **save_options):
    """Save an RGB or RGBA uint8 array; the format follows the file extension.

    ``save_options`` are passed to PIL (e.g. ``quality`` for JPEG,
    ``compress_level`` for PNG).
    """
    PIL.Image.fromarray(np.ascontiguousarray(image)).save(path, **save_options)
