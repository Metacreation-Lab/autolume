import imgui
import pytest

import dnnlib
from utils.model_mixing import UNSUPPORTED_MESSAGE, is_mixable, layer_resolution

# Parameter names as Renderer.get_layers(G.synthesis) reports them for real pickles.
STYLEGAN2 = [
    'b4.const', 'b4.conv1.weight', 'b4.conv1.noise_strength', 'b4.conv1.bias',
    'b4.conv1.affine.weight', 'b4.conv1.affine.bias',
    'b4.torgb.weight', 'b4.torgb.bias', 'b4.torgb.affine.weight', 'b4.torgb.affine.bias',
    'b8.conv0.weight', 'b8.conv0.noise_strength', 'b8.conv0.bias',
    'b8.conv0.affine.weight', 'b8.conv0.affine.bias',
    'b8.conv1.weight', 'b8.conv1.noise_strength', 'b8.conv1.bias',
    'b8.conv1.affine.weight', 'b8.conv1.affine.bias',
    'b8.torgb.weight', 'b8.torgb.bias', 'b8.torgb.affine.weight', 'b8.torgb.affine.bias',
]
STYLEGAN2_LARGER = STYLEGAN2 + [
    'b16.conv0.weight', 'b16.conv0.noise_strength', 'b16.conv0.bias',
    'b16.conv0.affine.weight', 'b16.conv0.affine.bias',
    'b16.torgb.weight', 'b16.torgb.bias', 'b16.torgb.affine.weight', 'b16.torgb.affine.bias',
]
STYLEGAN3 = [
    'input.weight', 'input.affine.weight', 'input.affine.bias',
    'L0_36_512.weight', 'L0_36_512.bias', 'L0_36_512.affine.weight', 'L0_36_512.affine.bias',
    'L1_36_512.weight', 'L1_36_512.bias', 'L1_36_512.affine.weight', 'L1_36_512.affine.bias',
    'L14_1024_3.weight', 'L14_1024_3.bias', 'L14_1024_3.affine.weight', 'L14_1024_3.affine.bias',
]


@pytest.mark.parametrize("name, resolution", [
    ('b4.const', 4),
    ('b64.conv0.weight', 64),
    ('b1024.torgb.affine.bias', 1024),
    ('synthesis.b256.conv1.noise_strength', 256),
])
def test_layer_resolution_reads_the_stylegan2_block(name, resolution):
    assert layer_resolution(name) == resolution


@pytest.mark.parametrize("name", [
    'input.weight', 'input.affine.bias', 'synthesis.input.weight',
    'L0_36_512.weight', 'L14_1024_3.affine.bias', 'synthesis.L4_52_512.weight', '',
])
def test_layer_resolution_is_none_outside_a_resolution_block(name):
    assert layer_resolution(name) is None


def test_stylegan2_layers_are_mixable():
    assert is_mixable(STYLEGAN2)
    assert is_mixable(['synthesis.' + name for name in STYLEGAN2])


def test_stylegan3_layers_are_not_mixable():
    assert not is_mixable(STYLEGAN3)
    assert not is_mixable(['synthesis.' + name for name in STYLEGAN3])


def test_padding_entries_do_not_affect_mixability():
    assert is_mixable(STYLEGAN2 + ['', ''])
    assert not is_mixable(STYLEGAN3 + ['', ''])


def test_no_layers_is_not_mixable():
    assert not is_mixable([])
    assert not is_mixable(['', ''])


class App:
    button_w = 80
    spacing = 8
    font_size = 16
    content_width = 1920
    content_height = 1080


@pytest.fixture
def frame(monkeypatch):
    """A real imgui frame without a window, recording the text drawn into it."""
    context = imgui.create_context()
    io = imgui.get_io()
    io.ini_file_name = b""  # keep imgui from writing imgui.ini into the working directory
    io.display_size = (1920, 1080)
    io.fonts.get_tex_data_as_rgba32()
    drawn = []
    real_text = imgui.text

    def record(text):
        drawn.append(text)
        real_text(text)

    monkeypatch.setattr(imgui, "text", record)
    imgui.new_frame()
    imgui.begin("pane")
    yield drawn
    try:
        imgui.end()
        imgui.end_frame()
        imgui.destroy_context(context)
    except imgui.ImGuiError:
        pass


def _mixing_widget(main, second):
    from widgets.mixing_widget import MixingWidget
    viz = dnnlib.EasyDict(app=App(), args=dnnlib.EasyDict(pkl="main.pkl"), result=dnnlib.EasyDict())
    viz.result.g1_layers = list(main)
    if second is not None:
        viz.result.g2_layers = list(second)
    widget = MixingWidget(viz)
    widget.model_pth = "" if second is None else "second.pkl"
    return viz, widget


@pytest.mark.parametrize("main, second", [
    (STYLEGAN3, STYLEGAN2),
    (STYLEGAN2, STYLEGAN3),
    (STYLEGAN3, STYLEGAN3),
])
def test_mixing_widget_shows_a_message_for_stylegan3(frame, main, second):
    viz, widget = _mixing_widget(main, second)

    widget(True)

    assert UNSUPPORTED_MESSAGE in frame
    assert viz.args.combined_layers == []


def test_mixing_widget_lists_layers_for_a_stylegan2_pair(frame):
    viz, widget = _mixing_widget(STYLEGAN2, STYLEGAN2_LARGER)

    widget(True)

    assert UNSUPPORTED_MESSAGE not in frame
    assert "Resolution 4 x 4" in frame
    assert "Resolution 16 x 16" in frame
    extra = len(STYLEGAN2_LARGER) - len(STYLEGAN2)
    assert viz.args.combined_layers == ["A"] * len(STYLEGAN2) + ["B"] * extra


@pytest.mark.parametrize("main", [STYLEGAN2, STYLEGAN3])
def test_mixing_widget_draws_nothing_without_a_second_model(frame, main):
    viz, widget = _mixing_widget(main, None)

    widget(True)

    assert UNSUPPORTED_MESSAGE not in frame
    assert viz.args.combined_layers == []


def test_mixing_widget_recovers_when_a_stylegan2_pair_returns(frame):
    viz, widget = _mixing_widget(STYLEGAN3, STYLEGAN2)
    widget(True)

    viz.result.g1_layers = list(STYLEGAN2)
    widget(True)

    assert viz.args.combined_layers == ["A"] * len(STYLEGAN2)


class FakeGenerator:
    def __init__(self, synthesis_names):
        self.names = ['synthesis.' + name for name in synthesis_names] + ['mapping.fc0.weight']

    def named_parameters(self):
        return [(name, None) for name in self.names]


@pytest.mark.parametrize("first, second", [
    (STYLEGAN3, STYLEGAN2),
    (STYLEGAN2, STYLEGAN3),
    (STYLEGAN3, STYLEGAN3),
])
def test_mixing_module_combine_popup_shows_a_message_for_stylegan3(frame, monkeypatch, first, second):
    from modules import network_mixing
    module = network_mixing.MixingModule(dnnlib.EasyDict(app=App()))
    module.model1, module.pkl1 = "first.pkl", FakeGenerator(first)
    module.model2, module.pkl2 = "second.pkl", FakeGenerator(second)
    real_button = network_mixing.imgui_utils.button

    def press_combine(label, *args, **kwargs):
        real_button(label, *args, **kwargs)
        return label == "Combine"

    monkeypatch.setattr(network_mixing.imgui_utils, "button", press_combine)

    module()

    assert UNSUPPORTED_MESSAGE in frame
