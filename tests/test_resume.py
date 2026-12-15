import logging
import pickle
import types

import pytest
import torch

from architectures import custom_stylegan2
from modules.training_module import TrainingModule
from torch_utils import misc
from training import resume

STANDARD = dict(channel_base=256, channel_max=16)
NARROW = dict(channel_base=128, channel_max=16)


def generator(resolution=64, mapping_layers=8, c_dim=0, **capacity):
    return custom_stylegan2.Generator(z_dim=8, c_dim=c_dim, w_dim=8, img_resolution=resolution, img_channels=3,
                                      mapping_kwargs={"num_layers": mapping_layers},
                                      synthesis_kwargs=dict(capacity)).train().requires_grad_(False)


def discriminator(resolution=64, c_dim=0, **capacity):
    return custom_stylegan2.Discriminator(c_dim=c_dim, img_resolution=resolution, img_channels=3,
                                          epilogue_kwargs={"mbstd_group_size": 2},
                                          **capacity).train().requires_grad_(False)


def save_checkpoint(path, mapping_layers=8, **capacity):
    torch.manual_seed(1)
    G = generator(mapping_layers=mapping_layers, **capacity)
    data = dict(G=G, D=discriminator(**capacity), G_ema=generator(mapping_layers=mapping_layers, **capacity))
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return str(path)


def assert_same_weights(src, dst):
    src_tensors = dict(misc.named_params_and_buffers(src))
    for name, tensor in misc.named_params_and_buffers(dst):
        assert torch.equal(tensor, src_tensors[name]), name


def test_capacity_is_recovered_from_layer_widths():
    assert resume.capacity_from_channels({4: 512, 8: 512, 16: 512, 32: 512, 64: 512, 128: 256, 256: 128}) == (32768, 512)
    assert resume.capacity_from_channels({4: 512, 8: 512, 16: 512, 32: 512, 64: 256, 128: 128, 256: 64}) == (16384, 512)


def test_capacity_of_a_fully_capped_network_keeps_the_default_base():
    assert resume.capacity_from_channels({4: 512, 8: 512, 16: 512, 32: 512}) == (32768, 512)


def test_irregular_layer_widths_are_refused():
    with pytest.raises(resume.ResumeError, match="layer widths"):
        resume.capacity_from_channels({4: 512, 8: 512, 16: 100, 32: 64})


@pytest.mark.parametrize("capacity, mapping_layers", [(STANDARD, 8), (NARROW, 8), (NARROW, 2)])
def test_networks_built_from_the_checkpoint_sizes_take_all_its_weights(tmp_path, caplog, capacity, mapping_layers):
    data = resume.load_checkpoint(save_checkpoint(tmp_path / "net.pkl", mapping_layers=mapping_layers, **capacity))
    sizes = resume.network_sizes(data)

    assert (sizes.G.channel_base, sizes.G.channel_max) == (capacity["channel_base"], capacity["channel_max"])
    assert sizes.G.mapping_layers == mapping_layers
    assert (sizes.D.channel_base, sizes.D.channel_max) == (capacity["channel_base"], capacity["channel_max"])

    G = generator(mapping_layers=sizes.G.mapping_layers, channel_base=sizes.G.channel_base,
                  channel_max=sizes.G.channel_max)
    D = discriminator(channel_base=sizes.D.channel_base, channel_max=sizes.D.channel_max)
    with caplog.at_level(logging.WARNING):
        resume.copy_checkpoint("G", data["G"], G)
        resume.copy_checkpoint("D", data["D"], D)

    assert caplog.records == []
    assert_same_weights(data["G"], G)
    assert_same_weights(data["D"], D)


def test_a_checkpoint_of_another_width_is_refused_and_nothing_is_copied():
    src = generator(**NARROW)
    dst = generator(**STANDARD)
    before = {name: tensor.clone() for name, tensor in misc.named_params_and_buffers(dst)}

    with pytest.raises(resume.ResumeError, match=r"G\.synthesis\.b16\.conv0\.weight"):
        resume.copy_checkpoint("G", src, dst)

    for name, tensor in misc.named_params_and_buffers(dst):
        assert torch.equal(tensor, before[name]), name


def test_a_labelled_checkpoint_is_refused_for_an_unlabelled_run():
    with pytest.raises(resume.ResumeError, match="3 label classes and this run has 0"):
        resume.copy_checkpoint("G", generator(c_dim=3, **STANDARD), generator(**STANDARD))


def test_a_smaller_checkpoint_fills_the_shared_layers_and_warns(caplog):
    src = generator(resolution=32, **STANDARD)
    dst = generator(resolution=64, **STANDARD)

    with caplog.at_level(logging.WARNING):
        resume.copy_checkpoint("G", src, dst)

    assert "start untrained" in caplog.text
    assert "synthesis.b64" in caplog.text
    assert torch.equal(dst.synthesis.b32.conv1.weight, src.synthesis.b32.conv1.weight)


def stylegan3(**init_kwargs):
    return types.SimpleNamespace(synthesis=types.SimpleNamespace(input=object()), init_kwargs=init_kwargs)


def test_checkpoint_config_is_recognised():
    assert resume.checkpoint_config(generator(**STANDARD)) == "stylegan2"
    assert resume.checkpoint_config(stylegan3()) == "stylegan3-t"
    assert resume.checkpoint_config(stylegan3(use_radial_filters=True, conv_kernel=1)) == "stylegan3-r"


def test_a_checkpoint_of_another_config_is_refused():
    resume.check_config(generator(**STANDARD), "stylegan2")
    with pytest.raises(resume.ResumeError, match="Set Configuration to stylegan3-t"):
        resume.check_config(stylegan3(), "stylegan2")
    with pytest.raises(resume.ResumeError, match="Set Configuration to stylegan2"):
        resume.check_config(generator(**STANDARD), "stylegan3-r")


def test_an_unreadable_checkpoint_is_reported(tmp_path):
    path = tmp_path / "broken.pkl"
    path.write_bytes(b"not a pickle")
    with pytest.raises(resume.ResumeError, match="Could not read the checkpoint"):
        resume.load_checkpoint(str(path))


class FinishedProcess:
    def is_alive(self):
        return False

    def join(self):
        pass


def finished_run(message, done, done_button):
    module = TrainingModule.__new__(TrainingModule)
    module.training_process = FinishedProcess()
    module.message, module.done, module.done_button = message, done, done_button
    module.error, module.image_path = "", "grid.png"
    module._collect_finished_run()
    return module


def test_a_failure_message_stays_after_the_training_process_ends():
    module = finished_run("Training could not resume from the checkpoint.", done=True, done_button=False)
    assert module.error == "Training could not resume from the checkpoint."
    assert (module.message, module.done, module.image_path) == ("", False, "")


def test_stopping_a_run_leaves_no_failure_message():
    module = finished_run("tick 3", done=False, done_button=True)
    assert module.error == ""
    assert (module.message, module.done_button) == ("", False)
