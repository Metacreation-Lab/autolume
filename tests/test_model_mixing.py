import imgui
import pytest

import dnnlib
from utils.model_mixing import LOAD_FAILED_MESSAGE, UNSUPPORTED_MESSAGE, is_mixable, layer_resolution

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


def _mixing_widget(main, validated=None):
    """Widget with a main model rendered and, optionally, a validated second model."""
    from widgets.mixing_widget import MixingWidget
    viz = dnnlib.EasyDict(app=App(), args=dnnlib.EasyDict(pkl="main.pkl"), result=dnnlib.EasyDict())
    viz.result.g1_layers = list(main)
    widget = MixingWidget(viz)
    if validated is not None:
        widget.model_pth = "second.pkl"
        _renderer_loaded(viz, "second.pkl", validated)
    return viz, widget


def _renderer_loaded(viz, path, layers):
    viz.result.pkl2 = path
    viz.result.g2_layers = list(layers)


def test_picked_model_is_sent_to_the_renderer_but_not_shown_until_validated(frame):
    viz, widget = _mixing_widget(STYLEGAN2)
    widget._request_model("picked.pkl")
    picked = widget._candidate

    widget(True)

    assert widget.model_pth == ""
    assert viz.args.pkl2 == picked


def test_picked_stylegan2_model_is_accepted_once_the_renderer_loaded_it(frame):
    viz, widget = _mixing_widget(STYLEGAN2)
    widget._request_model("picked.pkl")
    picked = widget._candidate
    _renderer_loaded(viz, picked, STYLEGAN2_LARGER)

    widget(True)

    assert widget.model_pth == picked
    assert viz.args.pkl2 == picked
    assert UNSUPPORTED_MESSAGE not in frame
    assert "Resolution 16 x 16" in frame
    extra = len(STYLEGAN2_LARGER) - len(STYLEGAN2)
    assert viz.args.combined_layers == ["A"] * len(STYLEGAN2) + ["B"] * extra


@pytest.mark.parametrize("main, picked_layers", [
    (STYLEGAN2, STYLEGAN3),
    (STYLEGAN3, STYLEGAN2),
    (STYLEGAN3, STYLEGAN3),
])
def test_unsupported_pick_shows_a_popup_and_leaves_the_field_empty(frame, main, picked_layers):
    viz, widget = _mixing_widget(main)
    widget._request_model("picked.pkl")
    _renderer_loaded(viz, widget._candidate, picked_layers)

    widget(True)

    assert UNSUPPORTED_MESSAGE in frame
    assert widget.model_pth == ""
    assert viz.args.pkl2 == ""
    assert viz.args.combined_layers == []


def test_unsupported_pick_keeps_the_previous_second_model(frame):
    viz, widget = _mixing_widget(STYLEGAN2, validated=STYLEGAN2_LARGER)
    widget._request_model("picked.pkl")
    _renderer_loaded(viz, widget._candidate, STYLEGAN3)

    widget(True)

    assert UNSUPPORTED_MESSAGE in frame
    assert widget.model_pth == "second.pkl"
    assert viz.args.pkl2 == "second.pkl"


def test_pick_that_fails_to_load_shows_a_popup_and_leaves_the_field_empty(frame):
    viz, widget = _mixing_widget(STYLEGAN2)
    widget._request_model("broken.pkl")
    viz.result.pkl2_error = widget._candidate

    widget(True)

    assert LOAD_FAILED_MESSAGE in frame
    assert widget.model_pth == ""
    assert viz.args.pkl2 == ""


def test_second_model_is_removed_when_the_main_model_becomes_stylegan3(frame):
    viz, widget = _mixing_widget(STYLEGAN2, validated=STYLEGAN2_LARGER)
    widget(True)
    assert UNSUPPORTED_MESSAGE not in frame

    viz.result.g1_layers = list(STYLEGAN3)
    widget(True)

    assert UNSUPPORTED_MESSAGE in frame
    assert widget.model_pth == ""
    assert viz.args.pkl2 == ""
    assert viz.args.combined_layers == []


def test_second_model_is_removed_even_when_the_header_is_collapsed(frame):
    viz, widget = _mixing_widget(STYLEGAN3, validated=STYLEGAN2)

    widget(False)

    assert widget.model_pth == ""
    assert viz.args.pkl2 == ""


def test_clearing_the_field_needs_no_validation(frame):
    viz, widget = _mixing_widget(STYLEGAN2, validated=STYLEGAN2_LARGER)

    widget._request_model("")
    widget(True)

    assert widget.model_pth == ""
    assert viz.args.pkl2 == ""


@pytest.mark.parametrize("main", [STYLEGAN2, STYLEGAN3])
def test_mixing_widget_draws_nothing_without_a_second_model(frame, main):
    viz, widget = _mixing_widget(main)

    widget(True)

    assert UNSUPPORTED_MESSAGE not in frame
    assert viz.args.combined_layers == []


class FakeGenerator:
    def __init__(self, synthesis_names):
        self.names = ['synthesis.' + name for name in synthesis_names] + ['mapping.fc0.weight']

    def named_parameters(self):
        return [(name, None) for name in self.names]


@pytest.fixture
def mixing_module(frame, monkeypatch):
    from modules import network_mixing
    module = network_mixing.MixingModule(dnnlib.EasyDict(app=App()))
    loadable = {}

    def get_network(pkl, key):
        outcome = loadable[pkl.replace('\\', '/').split('/')[-1]]
        return outcome if isinstance(outcome, Exception) else (outcome, {"D": None})

    monkeypatch.setattr(module, "get_network", get_network)
    return module, loadable


def test_mixing_module_accepts_a_stylegan2_model(mixing_module, frame):
    module, loadable = mixing_module
    loadable["good.pkl"] = FakeGenerator(STYLEGAN2)

    module.load_pkl("good.pkl", 1)
    module()

    assert module.model1.endswith("good.pkl")
    assert module.pkl1 is loadable["good.pkl"]
    assert UNSUPPORTED_MESSAGE not in frame


@pytest.mark.parametrize("slot", [1, 2])
def test_mixing_module_rejects_a_stylegan3_model_with_a_popup(mixing_module, frame, slot):
    module, loadable = mixing_module
    loadable["good.pkl"] = FakeGenerator(STYLEGAN2)
    loadable["sg3.pkl"] = FakeGenerator(STYLEGAN3)
    module.load_pkl("good.pkl", slot)
    previous = module.model1 if slot == 1 else module.model2

    module.load_pkl("sg3.pkl", slot)
    module()

    assert UNSUPPORTED_MESSAGE in frame
    assert (module.model1 if slot == 1 else module.model2) == previous
    assert (module.pkl1 if slot == 1 else module.pkl2) is loadable["good.pkl"]


def test_mixing_module_leaves_an_empty_field_empty_for_a_stylegan3_model(mixing_module, frame):
    module, loadable = mixing_module
    loadable["sg3.pkl"] = FakeGenerator(STYLEGAN3)

    module.load_pkl("sg3.pkl", 1)
    module()

    assert UNSUPPORTED_MESSAGE in frame
    assert module.model1 == ""
    assert module.pkl1 is None


def test_mixing_module_rejects_a_model_that_fails_to_load(mixing_module, frame):
    module, loadable = mixing_module
    loadable["broken.pkl"] = ValueError("not a pickle")

    module.load_pkl("broken.pkl", 2)
    module()

    assert LOAD_FAILED_MESSAGE in frame
    assert module.model2 == ""
    assert module.pkl2 is None


def test_mixing_module_clears_a_slot_when_the_field_is_emptied(mixing_module, frame):
    module, loadable = mixing_module
    loadable["good.pkl"] = FakeGenerator(STYLEGAN2)
    module.load_pkl("good.pkl", 1)

    module.load_pkl("", 1)

    assert module.model1 == ""
    assert module.pkl1 is None
