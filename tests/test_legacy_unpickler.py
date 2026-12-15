"""numpy renamed numpy.core to numpy._core in 2.0, and pickles record whichever
name the saving numpy used. The legacy unpicklers must load both spellings even
when only one of the two modules is importable, which is the situation in the
frozen release build (issue #76)."""
import io
import pickle
import sys

import numpy as np
import pytest

import dnnlib.legacy
import torch_utils.legacy

UNPICKLERS = [torch_utils.legacy._LegacyUnpickler, dnnlib.legacy._LegacyUnpickler]
SPELLINGS = ['numpy.core', 'numpy._core']


def _pickle_with_spelling(obj, spelling):
    # Protocol 2 stores module names as newline delimited text, so the
    # spelling can be swapped without touching any length fields.
    data = pickle.dumps(obj, protocol=2)
    for other in SPELLINGS:
        data = data.replace(b'c' + other.encode() + b'.', b'c' + spelling.encode() + b'.')
    assert b'c' + spelling.encode() + b'.' in data
    return data


def _block(monkeypatch, package):
    # Only the modules pickles reference: under numpy 1 numpy.core is the real
    # implementation, so hiding the whole package would break numpy itself.
    for sub in ('.multiarray', '.numeric'):
        monkeypatch.setitem(sys.modules, package + sub, None)


def _numeric_frombuffer():
    for package in SPELLINGS:
        try:
            return __import__(package + '.numeric', fromlist=['_frombuffer'])._frombuffer
        except ImportError:
            continue
    raise AssertionError('numpy has no numeric module under either name')


@pytest.mark.parametrize('unpickler', UNPICKLERS)
@pytest.mark.parametrize('saved_as', SPELLINGS)
def test_loads_arrays_when_the_pickled_spelling_is_missing(monkeypatch, unpickler, saved_as):
    value = {'arr': np.arange(6, dtype=np.float32).reshape(2, 3), 'scalar': np.float32(1.5)}
    data = _pickle_with_spelling(value, saved_as)
    import numpy._core.multiarray  # noqa: F401  resolve the other spelling before blocking
    import numpy.core.multiarray  # noqa: F401
    with monkeypatch.context() as patch:
        _block(patch, saved_as)
        with pytest.raises(ModuleNotFoundError):
            pickle.loads(data)
        loaded = unpickler(io.BytesIO(data)).load()

    assert np.array_equal(loaded['arr'], value['arr'])
    assert loaded['arr'].dtype == np.float32
    assert loaded['scalar'] == value['scalar']


@pytest.mark.parametrize('unpickler', UNPICKLERS)
@pytest.mark.parametrize('saved_as', SPELLINGS)
def test_loads_submodule_only_one_spelling_provides(unpickler, saved_as):
    # Protocol 5 array pickles reference <spelling>.numeric, which numpy
    # 1.26's numpy._core stubs do not provide.
    frombuffer = _numeric_frombuffer()
    data = _pickle_with_spelling(frombuffer, saved_as)
    assert unpickler(io.BytesIO(data)).load() is frombuffer


@pytest.mark.parametrize('unpickler', UNPICKLERS)
def test_unrelated_missing_module_still_raises(unpickler):
    data = b'cno_such_package.core\nthing\n.'
    with pytest.raises(ModuleNotFoundError, match='no_such_package'):
        unpickler(io.BytesIO(data)).load()


@pytest.mark.parametrize('unpickler', UNPICKLERS)
def test_raises_when_both_spellings_are_missing(monkeypatch, unpickler):
    data = _pickle_with_spelling(np.arange(3), 'numpy._core')
    with monkeypatch.context() as patch:
        for package in SPELLINGS:
            _block(patch, package)
        with pytest.raises(ModuleNotFoundError, match='numpy'):
            unpickler(io.BytesIO(data)).load()
