"""Resuming a training run from a network pickle."""

import logging

import dnnlib
from torch_utils import legacy, misc

logger = logging.getLogger(__name__)

DEFAULT_CHANNEL_BASE = 32768
DEFAULT_CHANNEL_MAX = 512


class ResumeError(Exception):
    """The checkpoint cannot be used for this run. The message is shown to the user."""


def load_checkpoint(path):
    try:
        with dnnlib.util.open_url(path) as f:
            return legacy.load_network_pkl(f)
    except Exception as e:
        raise ResumeError(f'Could not read the checkpoint "{path}": {e or type(e).__name__}') from e


def checkpoint_config(G):
    if not hasattr(G.synthesis, 'input'):
        return 'stylegan2'
    init_kwargs = getattr(G, 'init_kwargs', {})
    if init_kwargs.get('use_radial_filters') or init_kwargs.get('conv_kernel') == 1:
        return 'stylegan3-r'
    return 'stylegan3-t'


def check_config(G, cfg):
    found = checkpoint_config(G)
    if found != cfg:
        raise ResumeError(f'The checkpoint is a {found} model and Configuration is set to {cfg}. '
                          f'Set Configuration to {found} to resume from it.')


def capacity_from_channels(channels):
    """Recover channel_base and channel_max from per-resolution layer widths."""
    channel_max = max(channels.values())
    scaled = [res * width for res, width in channels.items() if width < channel_max]
    channel_base = max(scaled) if scaled else max(DEFAULT_CHANNEL_BASE, max(channels) * channel_max)
    if any(min(channel_base // res, channel_max) != width for res, width in channels.items()):
        raise ResumeError('The layer widths of the checkpoint do not follow a channel base and maximum, '
                          'so training cannot be resumed from it.')
    return channel_base, channel_max


def network_sizes(data):
    """Channel widths and mapping depth the networks need to hold the checkpoint's weights."""
    G, D = data['G'], data['D']
    channels = getattr(G.synthesis, 'channels_dict', None)
    if channels is not None:
        G_base, G_max = capacity_from_channels({int(res): int(width) for res, width in channels.items()})
    else:
        init_kwargs = getattr(G, 'init_kwargs', {})
        G_base = init_kwargs.get('channel_base', DEFAULT_CHANNEL_BASE)
        G_max = init_kwargs.get('channel_max', DEFAULT_CHANNEL_MAX)
    D_kwargs = getattr(D, 'init_kwargs', {})
    return dnnlib.EasyDict(
        G=dnnlib.EasyDict(channel_base=G_base, channel_max=G_max, mapping_layers=G.mapping.num_layers),
        D=dnnlib.EasyDict(channel_base=D_kwargs.get('channel_base', DEFAULT_CHANNEL_BASE),
                          channel_max=D_kwargs.get('channel_max', DEFAULT_CHANNEL_MAX)),
    )


def _mismatch_reason(name, src, dst, tensor_name, src_shape, dst_shape):
    src_labels, dst_labels = getattr(src, 'c_dim', 0), getattr(dst, 'c_dim', 0)
    if src_labels != dst_labels:
        return (f'The checkpoint was trained with {src_labels} label classes and this run has {dst_labels}, '
                f'so training cannot be resumed from it.')
    src_res, dst_res = getattr(src, 'img_resolution', None), getattr(dst, 'img_resolution', None)
    if src_res != dst_res:
        return (f'The checkpoint was trained at {src_res}x{src_res} and cannot be resumed '
                f'with a {dst_res}x{dst_res} dataset.')
    return (f'The checkpoint does not fit the networks of this run: {name}.{tensor_name} is '
            f'{list(src_shape)} in the checkpoint and {list(dst_shape)} here.')


def copy_checkpoint(name, src, dst):
    """Copy the checkpoint's weights into a network of this run, or raise ResumeError if they do not fit."""
    src_tensors = dict(misc.named_params_and_buffers(src))
    dst_tensors = dict(misc.named_params_and_buffers(dst))
    for tensor_name, tensor in dst_tensors.items():
        other = src_tensors.get(tensor_name)
        if other is not None and other.shape != tensor.shape:
            raise ResumeError(_mismatch_reason(name, src, dst, tensor_name, other.shape, tensor.shape))
    missing = [tensor_name for tensor_name in dst_tensors if tensor_name not in src_tensors]
    if missing:
        message = (f'{name}: {len(missing)} of {len(dst_tensors)} tensors are not in the checkpoint '
                   f'and start untrained (first: {missing[0]})')
        logger.warning(message)
        print(f'Warning: {message}')
    misc.copy_params_and_buffers(src, dst, require_all=False)
