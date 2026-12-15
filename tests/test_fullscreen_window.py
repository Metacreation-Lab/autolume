import ctypes
import logging
from types import SimpleNamespace

import pytest

try:
    from modules import visualizer
    from utils.gui_utils import glfw_window
except Exception as err:  # pylint: disable=broad-except
    pytest.skip(f"the window modules cannot be imported here: {err}", allow_module_level=True)

MAIN = ctypes.c_void_p(0x1000)
PREVIEW = ctypes.c_void_p(0x2000)


class RecordingGL:
    """Stands in for OpenGL: records every call and can fail on one of them."""

    def __init__(self):
        self.calls = []
        self.failing = None

    def __getattr__(self, name):
        if name.startswith("GL_"):
            return 0

        def call(*args):
            self.calls.append(name)
            if name == self.failing:
                raise RuntimeError(f"{name} failed")
            return 0
        return call


class Windows:
    """Stands in for GLFW: tracks which context is current."""

    def __init__(self, monkeypatch, size):
        self.size = size
        self.current = MAIN
        self.switches = []
        self.destroyed = []
        self.activation_works = True
        fakes = dict(
            get_window_size=lambda window: self.size,
            make_context_current=self.make_context_current,
            get_current_context=lambda: self.current,
            swap_buffers=lambda window: None,
            poll_events=lambda: None,
            get_error=lambda: (65544, b"WGL: Failed to make context current: The handle is invalid. "),
            get_primary_monitor=lambda: "monitor",
            get_video_mode=lambda monitor: SimpleNamespace(size=SimpleNamespace(width=1920, height=1080)),
            window_hint=lambda *args: None,
            create_window=lambda *args: PREVIEW,
            set_window_pos=lambda *args: None,
            set_key_callback=lambda *args: None,
            set_mouse_button_callback=lambda *args: None,
            set_cursor_pos_callback=lambda *args: None,
            destroy_window=self.destroyed.append,
        )
        for name, fake in fakes.items():
            monkeypatch.setattr(visualizer.glfw, name, fake)

    def make_context_current(self, window):
        self.switches.append(window)
        if self.activation_works:
            self.current = window


class Preview(visualizer.Visualizer):
    """The fullscreen methods of the Perform screen without the rest of it."""

    def __init__(self, texture=(64, 64)):  # pylint: disable=super-init-not-called
        self.fullscreen_window = PREVIEW
        self.main_window_context = MAIN
        self.fullscreen_shader = self.fullscreen_vao = self.fullscreen_vbo = 1
        self._fullscreen_error = None
        self._tex_obj = SimpleNamespace(width=texture[0], height=texture[1], gl_id=7)

    def __del__(self):
        pass


@pytest.fixture
def gl(monkeypatch):
    fake = RecordingGL()
    monkeypatch.setattr(visualizer, "gl", fake)
    monkeypatch.setattr(glfw_window, "gl", fake)
    return fake


def failures(caplog):
    return [record.getMessage() for record in caplog.records if "Fullscreen render failed" in record.getMessage()]


def test_fullscreen_render_draws_and_returns_to_the_main_context(monkeypatch, gl):
    windows = Windows(monkeypatch, size=(800, 600))

    Preview().render_fullscreen()

    assert "glDrawArrays" in gl.calls
    assert windows.switches == [PREVIEW, MAIN]


@pytest.mark.parametrize("size, texture", [
    ((0, 0), (64, 64)),
    ((400, 0), (64, 64)),
    ((0, 300), (64, 64)),
    ((800, 600), (64, 0)),
    ((800, 600), (0, 64)),
])
def test_fullscreen_render_is_skipped_when_there_is_no_area(monkeypatch, gl, caplog, size, texture):
    windows = Windows(monkeypatch, size=size)

    with caplog.at_level(logging.ERROR):
        Preview(texture).render_fullscreen()

    assert gl.calls == []
    assert windows.switches == []
    assert failures(caplog) == []


def test_fullscreen_render_returns_to_the_main_context_when_drawing_fails(monkeypatch, gl, caplog):
    windows = Windows(monkeypatch, size=(800, 600))
    gl.failing = "glDrawArrays"

    with caplog.at_level(logging.ERROR):
        Preview().render_fullscreen()

    assert windows.current is MAIN
    assert failures(caplog) == ["Fullscreen render failed: glDrawArrays failed"]


def test_a_repeating_fullscreen_failure_is_logged_once(monkeypatch, gl, caplog):
    Windows(monkeypatch, size=(800, 600))
    preview = Preview()

    with caplog.at_level(logging.ERROR):
        gl.failing = "glDrawArrays"
        for _ in range(5):
            preview.render_fullscreen()
        assert len(failures(caplog)) == 1

        gl.failing = "glClear"
        preview.render_fullscreen()
        assert len(failures(caplog)) == 2

        gl.failing = None
        preview.render_fullscreen()
        gl.failing = "glClear"
        preview.render_fullscreen()
        assert len(failures(caplog)) == 3


def test_fullscreen_window_creation_returns_to_the_main_context_when_setup_fails(monkeypatch, gl):
    windows = Windows(monkeypatch, size=(800, 600))
    preview = Preview()
    preview.fullscreen_window = None
    gl.failing = "glGenVertexArrays"
    monkeypatch.setattr(preview, "create_shader_program", lambda: 1)

    created = preview.create_fullscreen_window()

    assert created is None
    assert windows.switches == [PREVIEW, MAIN]
    assert windows.destroyed == [PREVIEW]


def main_window():
    window = glfw_window.GlfwWindow.__new__(glfw_window.GlfwWindow)
    window._glfw_window = MAIN
    window._drawing_frame = False
    window._frame_start_time = None
    window._fps_limit = None
    window._frame_delta = 0
    return window


def test_frame_start_fails_clearly_when_the_main_context_cannot_be_activated(monkeypatch, gl):
    windows = Windows(monkeypatch, size=(800, 600))
    windows.current = PREVIEW
    windows.activation_works = False

    with pytest.raises(RuntimeError) as raised:
        main_window().begin_frame()

    message = str(raised.value)
    assert "Could not activate the main window's OpenGL context" in message
    assert "The handle is invalid" in message
    assert gl.calls == []


def test_frame_start_proceeds_when_the_main_context_is_current(monkeypatch, gl):
    windows = Windows(monkeypatch, size=(800, 600))
    windows.current = PREVIEW
    monkeypatch.setattr(glfw_window.glfw, "get_framebuffer_size", lambda window: (800, 600))
    monkeypatch.setattr(glfw_window.GlfwWindow, "content_width", 800, raising=False)
    monkeypatch.setattr(glfw_window.GlfwWindow, "content_height", 600, raising=False)

    main_window().begin_frame()

    assert windows.current is MAIN
    assert "glMatrixMode" in gl.calls
