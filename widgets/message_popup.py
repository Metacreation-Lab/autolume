import imgui

from utils.gui_utils import imgui_utils


class MessagePopup:
    """Modal showing one message with an OK button; draw it every frame."""

    def __init__(self, title):
        self.title = title
        self.message = ""
        self._pending = False

    def open(self, message):
        self.message = message
        self._pending = True

    def __call__(self):
        if self._pending:
            imgui.open_popup(self.title)
            self._pending = False
        display = imgui.get_io().display_size
        imgui.set_next_window_position(display.x * 0.5, display.y * 0.5, imgui.APPEARING,
                                       pivot_x=0.5, pivot_y=0.5)
        opened, _ = imgui_utils.begin_popup_modal(
            self.title, flags=imgui.WINDOW_ALWAYS_AUTO_RESIZE | imgui.WINDOW_NO_MOVE)
        if opened:
            imgui.text(self.message)
            imgui.spacing()
            if imgui.button("OK"):
                imgui.close_current_popup()
            imgui.end_popup()
