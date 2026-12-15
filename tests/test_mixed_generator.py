import imgui
import pytest
import torch

import dnnlib
from architectures import custom_stylegan2
from utils.mixed_generator import LayerMixer, MixError, build_mixed_generator

STANDARD = {4: 16, 8: 16, 16: 16, 32: 8, 64: 4}
NARROW = {4: 16, 8: 16, 16: 8, 32: 4}
NARROW_SMALL = {4: 16, 8: 16, 16: 8}


def generator(channels, **kwargs):
    torch.manual_seed(sum(channels.values()) + len(kwargs))
    settings = dict(z_dim=8, c_dim=0, w_dim=8, img_channels=3)
    settings.update(kwargs)
    return custom_stylegan2.Generator(img_resolution=max(channels), mapping_kwargs={"num_layers": 2},
                                      synthesis_kwargs={"channels_dict": dict(channels)},
                                      **settings).eval().requires_grad_(False)


def layer_names(G):
    return [name for name, _ in G.named_parameters() if "mapping" not in name]


def mixer_for(G1, G2):
    return LayerMixer(layer_names(G1), layer_names(G2), G1.synthesis.channels_dict, G2.synthesis.channels_dict)


def at(mixer, model, res):
    return [i for i, name in enumerate(mixer.names[model]) if name and mixer.resolution(model, i) == res]


def by_resolution(mixer, selection):
    """One letter per resolution, or the set of letters when a resolution is split."""
    summary = {}
    for model in ("A", "B"):
        for i, name in enumerate(mixer.names[model]):
            if name:
                summary.setdefault(mixer.resolution(model, i), set()).add(selection[i])
    return {res: "".join(sorted(entries)) for res, entries in sorted(summary.items())}


def assert_survives_saving(G):
    """Saved models are rebuilt from their constructor settings when they are loaded."""
    import io
    import pickle

    from torch_utils import legacy
    stored = io.BytesIO()
    pickle.dump({"G": G, "G_ema": G, "D": torch.nn.Identity()}, stored)
    stored.seek(0)
    loaded = legacy.load_network_pkl(stored, custom=True)["G_ema"]
    assert loaded.state_dict().keys() == G.state_dict().keys()
    for name, tensor in G.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor), name


def render(G):
    out = G(torch.zeros(1, G.z_dim), torch.zeros(1, G.c_dim), noise_mode="const")
    return out[0] if isinstance(out, tuple) else out


@pytest.fixture(scope="module")
def models():
    return {
        "standard": generator(STANDARD),
        "standard2": generator(STANDARD, w_dim=8, z_dim=8, img_channels=3, c_dim=0),
        "narrow": generator(NARROW),
        "narrow_small": generator(NARROW_SMALL),
    }


def test_models_with_the_same_widths_never_clash(models):
    mixer = mixer_for(models["standard"], models["standard2"])
    selection = mixer.default()

    assert selection == ["A"] * len(selection)
    for res in STANDARD:
        selection, reason = mixer.switch(selection, at(mixer, "B", res), "B")
        assert reason is None
    assert selection == ["B"] * len(selection)
    for index in range(len(selection)):
        assert mixer.assign(selection, index, "A")[0] is not None


def test_default_takes_model_2_from_where_the_widths_diverge(models):
    mixer = mixer_for(models["narrow_small"], models["standard"])

    selection = mixer.default()

    assert not mixer.conflicts(selection)
    assert by_resolution(mixer, selection) == {4: "A", 8: "A", 16: "B", 32: "B", 64: "B"}


def test_default_is_all_of_model_1_when_model_2_is_not_larger(models):
    mixer = mixer_for(models["standard"], models["narrow_small"])

    assert set(mixer.default()) == {"A"}


def test_a_narrow_model_can_be_mixed_with_itself(models):
    narrow = models["narrow"]
    mixer = mixer_for(narrow, narrow)

    mixed = build_mixed_generator({"A": narrow, "B": narrow}, mixer, mixer.default())

    assert mixed.synthesis.channels_dict == NARROW
    assert render(mixed).shape == (1, 3, 32, 32)


def test_switching_a_resolution_takes_the_linked_resolutions_along(models):
    mixer = mixer_for(models["narrow"], models["standard"])
    selection = mixer.default()
    assert by_resolution(mixer, selection) == {4: "A", 8: "A", 16: "B", 32: "B", 64: "B"}
    cut = list(selection)
    for index in at(mixer, "B", 64):
        cut[index] = "X"

    switched, reason = mixer.switch(cut, at(mixer, "A", 16), "A")

    assert reason is None
    assert not mixer.conflicts(switched)
    assert by_resolution(mixer, switched) == {4: "A", 8: "A", 16: "A", 32: "A", 64: "X"}

    back, reason = mixer.switch(switched, at(mixer, "B", 16), "B")

    assert reason is None
    assert by_resolution(mixer, back) == {4: "A", 8: "A", 16: "B", 32: "B", 64: "X"}


def test_a_choice_is_refused_while_the_other_model_keeps_layers_above(models):
    mixer = mixer_for(models["narrow_small"], models["standard"])
    selection = mixer.default()

    switched, reason = mixer.switch(selection, at(mixer, "A", 16), "A")

    assert switched is None
    assert "32 x 32" in reason and "16 x 16 is 8 channels wide" in reason and "need 16" in reason


def test_the_refused_choice_becomes_available_once_the_higher_resolutions_are_removed(models):
    narrow_small, standard = models["narrow_small"], models["standard"]
    mixer = mixer_for(narrow_small, standard)
    selection = mixer.default()
    for res in (32, 64):
        for index in at(mixer, "B", res):
            selection[index] = "X"

    switched, reason = mixer.switch(selection, at(mixer, "A", 16), "A")

    assert reason is None
    mixed = build_mixed_generator({"A": narrow_small, "B": standard}, mixer, switched)
    assert mixed.img_resolution == 16
    assert mixed.synthesis.channels_dict == NARROW_SMALL
    assert torch.equal(mixed.synthesis.b16.conv1.weight, narrow_small.synthesis.b16.conv1.weight)


def test_single_layers_cannot_be_split_where_the_widths_differ(models):
    mixer = mixer_for(models["narrow"], models["standard"])
    selection = mixer.default()
    low, high = at(mixer, "A", 8)[0], at(mixer, "A", 16)[0]

    assert mixer.assign(selection, low, "B")[0] is not None
    refused, reason = mixer.assign(selection, high, "A")
    assert refused is None
    assert "16 x 16" in reason and "8 and 16 channels" in reason


def test_restoring_removed_resolutions_is_refused_when_they_no_longer_fit(models):
    mixer = mixer_for(models["narrow_small"], models["standard"])
    before = mixer.default()
    selection = list(before)
    for res in (32, 64):
        for index in at(mixer, "B", res):
            selection[index] = "X"

    assert mixer.restore(selection, before)[0] == before

    selection, _ = mixer.switch(selection, at(mixer, "A", 16), "A")
    restored = list(selection)
    for res in (32, 64):
        for index in at(mixer, "B", res):
            restored[index] = "B"
    assert mixer.restore(selection, restored)[0] is None


def test_build_sizes_the_output_from_the_selected_layers(models):
    narrow, standard = models["narrow"], models["standard"]
    mixer = mixer_for(narrow, standard)

    mixed = build_mixed_generator({"A": narrow, "B": standard}, mixer, mixer.default())

    assert mixed.img_resolution == 64
    assert mixed.synthesis.channels_dict == STANDARD
    assert torch.equal(mixed.synthesis.b8.conv1.weight, narrow.synthesis.b8.conv1.weight)
    assert torch.equal(mixed.synthesis.b16.conv0.weight, standard.synthesis.b16.conv0.weight)
    assert torch.equal(mixed.mapping.fc0.weight, narrow.mapping.fc0.weight)
    image = render(mixed)
    assert image.shape == (1, 3, 64, 64) and torch.isfinite(image).all()
    assert_survives_saving(mixed)


def test_build_keeps_the_truncation_centre_and_noise_of_the_sources(models):
    first, second = models["standard"], models["standard2"]
    first.mapping.w_avg.copy_(torch.linspace(-1, 1, 8))
    mixer = mixer_for(first, second)
    selection, _ = mixer.switch(mixer.default(), at(mixer, "B", 32), "B")

    mixed = build_mixed_generator({"A": first, "B": second}, mixer, selection)

    assert torch.equal(mixed.mapping.w_avg, first.mapping.w_avg)
    assert torch.equal(mixed.synthesis.b16.conv1.noise_const, first.synthesis.b16.conv1.noise_const)
    assert torch.equal(mixed.synthesis.b32.conv0.noise_const, second.synthesis.b32.conv0.noise_const)
    assert not torch.equal(first.synthesis.b32.conv0.noise_const, second.synthesis.b32.conv0.noise_const)
    assert all(parameter.requires_grad for parameter in mixed.parameters())


def test_build_takes_the_mapping_network_from_the_model_of_the_first_layer(models):
    plain = models["standard"]
    conditional = generator(STANDARD, c_dim=5)
    deep = custom_stylegan2.Generator(z_dim=8, c_dim=0, w_dim=8, img_channels=3, img_resolution=64,
                                      mapping_kwargs={"num_layers": 4},
                                      synthesis_kwargs={"channels_dict": dict(STANDARD)})

    for first, second in ((plain, conditional), (conditional, plain), (plain, deep), (deep, plain)):
        mixer = mixer_for(first, second)
        for selection in (mixer.default(), mixer.switch(mixer.default(), at(mixer, "B", 4), "B")[0]):
            source = first if selection[0] == "A" else second

            mixed = build_mixed_generator({"A": first, "B": second}, mixer, selection)

            assert (mixed.c_dim, mixed.mapping.num_layers) == (source.c_dim, source.mapping.num_layers)
            assert mixed.mapping.state_dict().keys() == source.mapping.state_dict().keys()
            assert mixed.mapping.num_ws == mixed.synthesis.num_ws
            assert torch.isfinite(render(mixed)).all()
            assert_survives_saving(mixed)


def test_build_adjusts_the_mapping_network_to_a_shorter_output(models):
    standard = models["standard"]
    mixer = mixer_for(standard, standard)
    selection = mixer.default()
    start = at(mixer, "A", 32)[0]
    selection = selection[:start] + ["X"] * (len(selection) - start)

    mixed = build_mixed_generator({"A": standard, "B": standard}, mixer, selection)

    assert mixed.img_resolution == 16
    assert mixed.mapping.num_ws == mixed.num_ws < standard.num_ws
    assert standard.mapping.num_ws == standard.num_ws
    assert render(mixed).shape == (1, 3, 16, 16)


def test_build_refuses_a_selection_that_does_not_fit(models):
    narrow_small, standard = models["narrow_small"], models["standard"]
    mixer = mixer_for(narrow_small, standard)
    legacy_default = ["A"] * len(layer_names(narrow_small))
    legacy_default += ["B"] * (len(layer_names(standard)) - len(legacy_default))

    with pytest.raises(MixError, match="16 x 16"):
        build_mixed_generator({"A": narrow_small, "B": standard}, mixer, legacy_default)


def test_build_refuses_an_empty_selection(models):
    standard = models["standard"]
    mixer = mixer_for(standard, standard)

    with pytest.raises(MixError, match="No layers"):
        build_mixed_generator({"A": standard, "B": standard}, mixer, ["X"] * len(mixer.default()))


def test_layer_names_without_a_resolution_block_impose_nothing():
    stylegan3 = ["synthesis.input.weight", "synthesis.L0_36_512.weight"]
    mixer = LayerMixer(stylegan3, stylegan3, {}, {})

    assert not mixer.conflicts(mixer.default())


class Frame:
    def __init__(self):
        self.texts = []
        self.tooltips = []
        self.click = None


@pytest.fixture
def frame(monkeypatch):
    recorded = Frame()
    imgui.create_context()
    io = imgui.get_io()
    io.ini_file_name = b""
    io.display_size = (1920, 1080)
    io.fonts.get_tex_data_as_rgba32()
    checkbox = imgui.checkbox

    def clicking_checkbox(label, state):
        _, value = checkbox(label, state)
        return label == recorded.click, value

    monkeypatch.setattr(imgui, "checkbox", clicking_checkbox)
    monkeypatch.setattr(imgui, "is_item_hovered", lambda *args: True)
    monkeypatch.setattr(imgui, "set_tooltip", recorded.tooltips.append)
    monkeypatch.setattr(imgui, "text_wrapped", recorded.texts.append)
    monkeypatch.setattr(imgui, "text_colored", lambda text, *color: recorded.texts.append(text))
    imgui.new_frame()
    imgui.begin("test")
    yield recorded
    imgui.end()
    imgui.end_frame()


def mixing_module(G1, G2):
    from modules.network_mixing import MixingModule
    app = dnnlib.EasyDict(button_w=80, spacing=8, font_size=16, content_width=1920, content_height=1080)
    module = MixingModule(dnnlib.EasyDict(app=app))
    module.model1, module.model2 = "one.pkl", "two.pkl"
    module.pkl1, module.pkl2 = G1, G2
    module.data1, module.data2 = {"D": None}, {"D": None}
    module.mixer = module._new_mixer()
    module.combined_layers = module.mixer.default()
    module.cached_layers = list(module.combined_layers)
    module.collapsed = [">"] * len(module.combined_layers)
    return module


def draw_layers(module):
    return module.display_layers(module.mixer.names["A"], module.mixer.names["B"])


def test_popup_ignores_a_click_on_a_choice_that_cannot_connect(frame, models):
    module = mixing_module(models["narrow_small"], models["standard"])
    before = list(module.combined_layers)
    frame.click = f"##layer1{at(module.mixer, 'A', 16)[0]}"

    draw_layers(module)

    assert module.combined_layers == before
    assert any("Remove the higher resolutions" in tip for tip in frame.tooltips)


def test_popup_applies_a_click_together_with_the_linked_layers(frame, models):
    module = mixing_module(models["standard"], models["narrow"])
    for res in (64,):
        for index in at(module.mixer, "A", res):
            module.combined_layers[index] = "X"
    frame.click = f"##layer2{at(module.mixer, 'B', 16)[0]}"

    draw_layers(module)

    assert by_resolution(module.mixer, module.combined_layers) == {4: "A", 8: "A", 16: "B", 32: "B", 64: "X"}
    assert not module.mixer.conflicts(module.combined_layers)


def test_popup_shows_a_failed_build_as_text_instead_of_raising(frame, models, monkeypatch, tmp_path):
    from modules import network_mixing
    module = mixing_module(models["standard"], models["standard2"])
    module.output_name = "mixed"
    monkeypatch.setattr(network_mixing, "ensure_models_dir", lambda: str(tmp_path))

    def fail(*args):
        raise MixError("these do not fit")

    monkeypatch.setattr(network_mixing, "build_mixed_generator", fail)
    monkeypatch.setattr(network_mixing.imgui_utils, "button", lambda label, **kwargs: label == "Combine")

    module()

    assert "these do not fit" in frame.texts


@pytest.mark.parametrize("first, second", [
    ("narrow_small", "standard"), ("standard", "narrow_small"), ("narrow", "standard"),
    ("standard", "narrow"), ("narrow", "narrow_small"), ("standard", "standard2"),
])
def test_every_selection_the_popup_allows_can_be_built(models, first, second):
    import random
    rng = random.Random(f"{first}-{second}")
    generators = {"A": models[first], "B": models[second]}
    mixer = mixer_for(generators["A"], generators["B"])
    selection = mixer.default()
    snapshot = list(selection)
    resolutions = sorted(STANDARD)

    for step in range(300):
        action = rng.choice(["row", "row", "layer", "cut", "restore"])
        model = rng.choice("AB")
        if action == "row":
            indices = at(mixer, model, rng.choice(resolutions))
            if indices and selection[indices[0]] != "X":
                selection = mixer.switch(selection, indices, model)[0] or selection
        elif action == "layer":
            index = rng.randrange(len(selection))
            if mixer.names[model][index] and selection[index] != "X":
                selection = mixer.assign(selection, index, model)[0] or selection
        elif action == "cut":
            start = min(at(mixer, "A", res := rng.choice(resolutions[1:])) + at(mixer, "B", res), default=None)
            if start is not None:
                snapshot = list(selection)
                selection = selection[:start] + ["X"] * (len(selection) - start)
        else:
            selection = mixer.restore(selection, snapshot)[0] or selection

        assert not mixer.conflicts(selection)
        if step % 10 == 0 and any(entry != "X" for entry in selection):
            mixed = build_mixed_generator(generators, mixer, selection)
            assert torch.isfinite(render(mixed)).all()


@pytest.fixture
def saving_module(frame, models, monkeypatch, tmp_path):
    from modules import network_mixing
    module = mixing_module(models["standard"], models["standard2"])
    module.output_name = "mixed"
    pressed = set()
    monkeypatch.setattr(network_mixing, "ensure_models_dir", lambda: str(tmp_path))
    monkeypatch.setattr(network_mixing.imgui_utils, "button",
                        lambda label, enabled=True, **kwargs: bool(enabled) and label in pressed)
    return module, pressed, tmp_path / "mixed.pkl"


def test_popup_saves_under_a_new_name_and_clears_the_name_field(saving_module, frame):
    module, pressed, target = saving_module
    pressed.add("Combine")

    module()

    assert target.exists()
    assert module.output_name == ""
    assert not any("already exists" in text for text in frame.texts)


def test_popup_warns_before_replacing_an_existing_model(saving_module, frame):
    module, pressed, target = saving_module
    target.write_bytes(b"previous model")
    pressed.add("Combine")

    module()

    assert "mixed.pkl already exists and will be replaced." in frame.texts
    assert target.read_bytes() == b"previous model"
    assert module.output_name == "mixed"


def test_popup_replaces_an_existing_model_only_through_overwrite(saving_module, frame):
    module, pressed, target = saving_module
    target.write_bytes(b"previous model")
    pressed.update({"Combine", "Overwrite"})

    module()

    assert target.read_bytes() != b"previous model"
    assert module.output_name == ""
