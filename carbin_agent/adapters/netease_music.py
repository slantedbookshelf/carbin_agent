"""Read and control the NetEase Cloud Music playback bar through UI Automation."""

import asyncio
from ctypes import byref, create_unicode_buffer, wintypes
from pathlib import Path
import re
import sys
from time import monotonic


_APP_NAME = "网易云音乐"
_PLAY_BUTTON = "btn_pc_minibar_play"
_VOLUME_BUTTON = re.compile(r"volume\d*|mute|音量|静音", re.IGNORECASE)


class PlayerError(RuntimeError):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


async def _wait(read, accept, *, seconds: float = 6):
    deadline = monotonic() + seconds
    while True:
        value = read()
        if accept(value):
            return value
        if monotonic() >= deadline:
            return None
        await asyncio.sleep(0.2)


class NetEaseMusic:
    def __init__(self, executable: Path | None = None) -> None:
        self.executable = executable.resolve() if executable is not None else None

    @staticmethod
    def _name(control) -> str:
        return control.element_info.name or ""

    @staticmethod
    def _visible(control) -> bool:
        return control.is_visible() and control.rectangle().width() > 0 and control.rectangle().height() > 0

    def _by_id(self, document, identifier: str, control_type: str):
        for control in document.descendants(control_type=control_type):
            if control.element_info.automation_id == identifier and self._visible(control):
                return control
        return None

    def _window(self, *, interactive: bool):
        if sys.platform != "win32":
            raise PlayerError("unsupported_platform", "网易云媒体工具需要在 Windows 客户端所在的电脑运行")
        try:
            from pywinauto import Desktop
            from pywinauto.findwindows import ElementNotFoundError
            from comtypes import COMError
            from pywintypes import error as Win32Error
            import win32gui
        except ImportError as error:
            raise PlayerError("dependency_missing", '请安装 Windows UI 自动化依赖 pywinauto') from error

        desktop = Desktop(backend="uia")
        for candidate in Desktop(backend="win32").windows():
            executable = _process_image(candidate.process_id())
            if executable is None or executable.name.casefold() != "cloudmusic.exe":
                continue
            if self.executable is not None and executable != self.executable:
                continue
            if not win32gui.IsWindow(candidate.handle):
                continue
            try:
                if interactive and win32gui.IsIconic(candidate.handle):
                    win32gui.ShowWindow(candidate.handle, 9)
                window = desktop.window(handle=candidate.handle).wrapper_object()
                document = next((item for item in window.descendants(control_type="Document")
                                 if self._name(item) == _APP_NAME), None)
                if document is None:
                    continue
                if interactive and win32gui.GetForegroundWindow() != candidate.handle:
                    candidate.set_focus()
                    if win32gui.GetForegroundWindow() != candidate.handle:
                        continue
            except (COMError, ElementNotFoundError, OSError, Win32Error):
                continue
            return window, document
        raise PlayerError("client_unavailable", "请打开网易云音乐主窗口，并在客户端保持登录")

    @staticmethod
    def _pointer_target(window, control) -> tuple[tuple[int, int], tuple[int, int]]:
        import win32gui

        if win32gui.GetForegroundWindow() != window.handle:
            raise PlayerError("window_inactive", "网易云音乐窗口已失去焦点，请重试")
        bounds = control.rectangle()
        offset_x, offset_y = bounds.width() // 2, bounds.height() // 2
        point = (bounds.left + offset_x, bounds.top + offset_y)
        hit_handle = win32gui.WindowFromPoint(point)
        if hit_handle == 0 or not _belongs_to_window(hit_handle, window.handle):
            raise PlayerError("control_unavailable", "目标控件当前不在网易云音乐窗口内")
        return point, (offset_x, offset_y)

    def _click(self, window, control) -> None:
        _, offsets = self._pointer_target(window, control)
        control.click_input(coords=offsets)

    def _playback_status(self, play) -> str:
        name = self._name(play).casefold()
        return {"play": "paused", "pause": "playing", "播放": "paused", "暂停": "playing"}.get(name, "unconfirmed")

    def _state(self, document) -> dict:
        play = self._by_id(document, _PLAY_BUTTON, "MenuItem")
        if play is None:
            return {"status": "unconfirmed", "title": None, "artist": None}
        labels = []
        for item in play.parent().children():
            kind = item.element_info.control_type
            if kind in {"Button", "MenuItem"}:
                break
            if kind == "Text" and (text := self._name(item)) and text not in {"VIP", "试听"}:
                labels.append(text)
        return {"status": self._playback_status(play), "title": labels[0] if labels else None,
                "artist": labels[1] if len(labels) > 1 else None}

    async def state(self) -> dict:
        _, document = self._window(interactive=False)
        return self._state(document)

    async def set_playing(self, playing: bool) -> dict:
        window, document = self._window(interactive=True)
        play = self._by_id(document, _PLAY_BUTTON, "MenuItem")
        if play is None or (current := self._playback_status(play)) == "unconfirmed":
            raise PlayerError("control_unavailable", "无法识别网易云播放按钮当前状态")
        desired = "playing" if playing else "paused"
        if current == desired:
            return self._state(document)
        if playing and not self._state(document)["title"]:
            raise PlayerError("control_unavailable", "当前没有可以继续播放的歌曲")
        self._click(window, play)
        state = await _wait(lambda: self._state(document), lambda value: value["status"] == desired)
        if state is None:
            return {"status": "unconfirmed", "playback": self._state(document)}
        return state

    def _volume_slider(self, document):
        for panel in document.descendants(control_type="ToolTip"):
            if self._name(panel).startswith("音量调节") and self._visible(panel):
                # This client exposes the visible slider through a backing accessibility input with no bounds.
                return next(iter(panel.descendants(control_type="Slider")), None)
        return None

    def _volume_reading(self, document) -> int | None:
        slider = self._volume_slider(document)
        if slider is None:
            return None
        minimum, maximum, value = slider.min_value(), slider.max_value(), slider.value()
        if minimum < maximum and minimum <= value <= maximum:
            return round(100 * (value - minimum) / (maximum - minimum))
        return None

    async def set_volume(self, percent: int) -> dict:
        if type(percent) is not int or not 0 <= percent <= 100:
            raise PlayerError("invalid_request", "网易云音量需要是 0–100 的整数百分比")
        window, document = self._window(interactive=True)
        from pywinauto import mouse

        play = self._by_id(document, _PLAY_BUTTON, "MenuItem")
        if play is None:
            raise PlayerError("control_unavailable", "未找到网易云播放栏")
        volume = next((button for button in play.parent().children(control_type="Button")
                       if _VOLUME_BUTTON.fullmatch(self._name(button)) and self._visible(button)), None)
        if volume is None:
            raise PlayerError("control_unavailable", "未找到网易云音量按钮")
        # Hover reveals the slider. Clicking the icon toggles mute instead.
        point, _ = self._pointer_target(window, volume)
        mouse.move(coords=point)
        slider = await _wait(lambda: self._volume_slider(document), bool, seconds=3)
        if slider is None:
            raise PlayerError("control_unavailable", "未找到网易云音量滑块")
        previous = self._volume_reading(document)
        if previous is None:
            raise PlayerError("control_unavailable", "无法读取网易云音量滑块的百分比")
        if previous == percent:
            return {"status": "confirmed", "volume_percent": percent, "previous_volume_percent": previous}

        minimum, maximum = slider.min_value(), slider.max_value()
        slider.set_value(minimum + (maximum - minimum) * percent / 100)
        confirmed = await _wait(lambda: self._volume_reading(document), lambda value: value == percent, seconds=3)
        if confirmed is None:
            return {"status": "unconfirmed", "volume_percent": self._volume_reading(document),
                    "previous_volume_percent": previous}
        return {"status": "confirmed", "volume_percent": confirmed, "previous_volume_percent": previous}


def _belongs_to_window(control_handle: int, window_handle: int) -> bool:
    from ctypes import WinDLL

    ancestor = WinDLL("user32").GetAncestor
    ancestor.argtypes = (wintypes.HWND, wintypes.UINT)
    ancestor.restype = wintypes.HWND
    return ancestor(control_handle, 2) == window_handle


def _process_image(process_id: int) -> Path | None:
    from ctypes import WinDLL

    kernel = WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                 wintypes.LPDWORD)
    kernel.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, process_id)
    if not handle:
        return None
    try:
        buffer = create_unicode_buffer(32768)
        length = wintypes.DWORD(len(buffer))
        if kernel.QueryFullProcessImageNameW(handle, 0, buffer, byref(length)):
            return Path(buffer.value)
        return None
    finally:
        kernel.CloseHandle(handle)
