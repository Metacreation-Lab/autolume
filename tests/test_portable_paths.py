import os

import pytest
from utils import user_data
from utils.user_data import local_path, portable_path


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
