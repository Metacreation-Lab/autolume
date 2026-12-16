import os
import pickle

import pytest
import torch

from tests.test_looping_params import make_widget as make_looping
from utils import user_data
from utils.user_data import local_path, portable_path
from widgets.adjuster_state import NUM_SLOTS, make_slot
from widgets.adjuster_widget import AdjusterWidget
from widgets.mixing_widget import MixingWidget
from widgets.pickle_widget import PickleWidget


@pytest.fixture
def use_root(tmp_path, monkeypatch):
    def use(name):
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        monkeypatch.setattr(user_data, "_prefs", {"data_root": str(root)})
        monkeypatch.setattr(user_data, "_data_root", str(root))
        return str(root)
    return use


@pytest.fixture
def root(use_root):
    return use_root("data")


def inside(root, *parts):
    return os.path.join(root, *parts)


@pytest.mark.parametrize("parts,ref", [
    (("models", "foo.pkl"), "models/foo.pkl"),
    (("models", "sub", "foo.pkl"), "models/sub/foo.pkl"),
    (("training-runs", "00014-run", "network-snapshot-000004.pkl"),
     "training-runs/00014-run/network-snapshot-000004.pkl"),
    (("foo.pkl",), "foo.pkl"),
])
def test_path_inside_data_root_is_relative(root, parts, ref):
    assert portable_path(inside(root, *parts)) == ref


def test_path_outside_data_root_is_unchanged(root, tmp_path):
    outside = str(tmp_path / "elsewhere" / "foo.pkl")
    assert portable_path(outside) == outside


def test_sibling_folder_sharing_the_root_prefix_is_outside(root):
    sibling = root + "-old" + os.sep + "foo.pkl"
    assert portable_path(sibling) == sibling


@pytest.mark.parametrize("value", [None, "", "https://example.com/foo.pkl", "foo"])
def test_values_that_are_not_local_absolute_paths_are_unchanged(root, value):
    assert portable_path(value) == value


def test_relative_reference_resolves_under_current_root(root):
    assert local_path("models/sub/foo.pkl") == inside(root, "models", "sub", "foo.pkl")


@pytest.mark.parametrize("value", [
    None, "", "https://example.com/foo.pkl",
    "D:\\autolume\\models\\foo.pkl", "/home/someone/autolume/models/foo.pkl",
])
def test_absolute_references_are_unchanged_on_any_host(root, value):
    assert local_path(value) == value


def test_reference_follows_the_data_root(use_root):
    first = use_root("first")
    ref = portable_path(inside(first, "models", "foo.pkl"))
    assert local_path(ref) == inside(first, "models", "foo.pkl")
    second = use_root("second")
    assert local_path(ref) == inside(second, "models", "foo.pkl")


def make_pickle_widget():
    w = PickleWidget.__new__(PickleWidget)
    w.recent_pkls = []
    w.browse_cache = []
    w.cur_pkl = None
    w.user_pkl = ""
    w.use_osc = False
    w.osc_addresses = ""
    return w


def test_pickle_widget_preset_follows_the_data_root(use_root, tmp_path):
    first = use_root("first")
    outside = str(tmp_path / "elsewhere" / "other.pkl")
    src = make_pickle_widget()
    src.cur_pkl = src.user_pkl = inside(first, "models", "foo.pkl")
    src.recent_pkls = [src.cur_pkl, outside]
    src.browse_cache = [src.cur_pkl]
    preset = tmp_path / "pickle.pkl"
    src.save(preset)

    with open(preset, "rb") as f:
        assert pickle.load(f) == (["models/foo.pkl", outside], [], "models/foo.pkl",
                                  "models/foo.pkl", False, "")

    second = use_root("second")
    local_model = inside(second, "models", "local.pkl")
    os.makedirs(os.path.dirname(local_model))
    open(local_model, "wb").close()
    dst = make_pickle_widget()
    dst.load(preset)
    assert dst.cur_pkl == dst.user_pkl == inside(second, "models", "foo.pkl")
    assert dst.recent_pkls == [dst.cur_pkl, outside]
    assert dst.browse_cache == [local_model]


def test_pickle_widget_preset_without_model_loads(root, tmp_path):
    preset = tmp_path / "pickle.pkl"
    make_pickle_widget().save(preset)
    dst = make_pickle_widget()
    dst.cur_pkl = "stale"
    dst.load(preset)
    assert dst.cur_pkl is None
    assert dst.user_pkl == ""


def make_mixing_widget():
    w = MixingWidget.__new__(MixingWidget)
    w.output_name = ""
    w.model_pth = ""
    w.layer1 = []
    w.layer2 = []
    w.combined_layers = []
    w.collapsed = []
    w.cached_layers = []
    w.mixing = False
    return w


def test_mixing_widget_preset_follows_the_data_root(use_root, tmp_path):
    first = use_root("first")
    src = make_mixing_widget()
    src.model_pth = inside(first, "models", "b.pkl")
    src.combined_layers = ["A", "B"]
    src.mixing = True
    preset = tmp_path / "mix.pkl"
    src.save(preset)

    with open(preset, "rb") as f:
        assert pickle.load(f)[1] == "models/b.pkl"

    second = use_root("second")
    dst = make_mixing_widget()
    dst.load(preset)
    assert dst.model_pth == inside(second, "models", "b.pkl")
    assert dst.combined_layers == ["A", "B"]
    assert dst.mixing is True


def test_mixing_widget_preset_without_model_b_loads(root, tmp_path):
    preset = tmp_path / "mix.pkl"
    make_mixing_widget().save(preset)
    dst = make_mixing_widget()
    dst.load(preset)
    assert dst.model_pth == ""


def test_looping_widget_preset_follows_the_data_root(use_root, tmp_path):
    first = use_root("first")
    src = make_looping()
    src.paths[0] = inside(first, "projection", "vec.pt")
    preset = tmp_path / "looper.pkl"
    src.save(preset)
    assert src.paths[0] == inside(first, "projection", "vec.pt")

    second = use_root("second")
    dst = make_looping()
    dst.load(preset)
    assert dst.paths == [inside(second, "projection", "vec.pt")] + [""] * 5
    assert dst.keyframes == src.keyframes


def make_adjuster_widget():
    w = AdjusterWidget.__new__(AdjusterWidget)
    w.model_pkl = None
    w.slots = [make_slot(torch.randn(16), component=i) for i in range(NUM_SLOTS)]
    w._mapped = {}
    w._start_lookup = lambda pkl, apply_dirs=True: None
    return w


def test_feature_mixer_and_model_picker_load_the_same_model_path(use_root, tmp_path):
    first = use_root("first")
    model = inside(first, "training-runs", "00014-run", "network-snapshot-000004.pkl")
    picker = make_pickle_widget()
    picker.cur_pkl = picker.user_pkl = model
    mixer = make_adjuster_widget()
    mixer.model_pkl = model
    picker.save(tmp_path / "pickle.pkl")
    mixer.save(tmp_path / "adjuster.pkl")

    with open(tmp_path / "adjuster.pkl", "rb") as f:
        assert pickle.load(f)["model_pkl"] == "training-runs/00014-run/network-snapshot-000004.pkl"

    second = use_root("second")
    picker, mixer = make_pickle_widget(), make_adjuster_widget()
    mixer.load(tmp_path / "adjuster.pkl")
    picker.load(tmp_path / "pickle.pkl")
    assert mixer.model_pkl == picker.cur_pkl
    assert mixer.model_pkl == inside(second, "training-runs", "00014-run",
                                     "network-snapshot-000004.pkl")
