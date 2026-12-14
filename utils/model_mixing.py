"""Layer-name rules for model mixing.

Mixing rebuilds a StyleGAN2 generator block by block, so it only applies to
models whose synthesis parameters all belong to a resolution block
(``b64.conv0.weight``). StyleGAN3 layers (``input.weight``, ``L4_52_512.weight``)
do not.
"""
import re

UNSUPPORTED_MESSAGE = "Model mixing supports StyleGAN2 models only."
LOAD_FAILED_MESSAGE = "The model could not be loaded."

_RESOLUTION_BLOCK = re.compile(r"(?:^|\.)b(\d+)\.")


def layer_resolution(name):
    """Resolution of the StyleGAN2 block a parameter belongs to, or None."""
    match = _RESOLUTION_BLOCK.search(name)
    return int(match.group(1)) if match else None


def is_mixable(layer_names):
    """True if every layer belongs to a resolution block; padding entries ('') are ignored."""
    names = [name for name in layer_names if name]
    return bool(names) and all(layer_resolution(name) is not None for name in names)
