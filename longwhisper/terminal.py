import os
import sys
import threading
import time
from typing import TextIO

from longwhisper.progress import Progress, Stage
from longwhisper.result import Transcription


BANNER = r"""
    __                     _       ____    _
   / /   ____  ____  ____ | |     / / /_  (_)________  ___  _____
  / /   / __ \/ __ \/ __ `/ | /| / / __ \/ / ___/ __ \/ _ \/ ___/
 / /___/ /_/ / / / / /_/ /| |/ |/ / / / / (__  ) /_/ /  __/ /
/_____/\____/_/ /_/\__, / |__/|__/_/ /_/_/____/ .___/\___/_/
                  /____/                     /_/
""".strip("\n").splitlines()
TAGLINE = "Transcribe audio of any length"

GRADIENT_FROM_256_COLOR_PALETTE = (51, 45, 39, 75, 105, 141, 177, 213)
ACCENT = "38;5;141"
GREEN = "38;5;84"
RED = "38;5;203"
DIM = "38;5;245"
BOLD = "1"

HIDE_CURSOR = "\x1b[?25l"
SHOW_CURSOR = "\x1b[?25h"
CLEAR_LINE = "\r\x1b[2K"

BAR_WIDTH = 28
SWEEP_WIDTH = 7
FRAME_SECONDS = 0.1
DEFAULT_COLUMNS = 80

ACTIVE_LABELS: dict[Stage, str] = {
    "reading": "Reading the audio",
    "splitting": "Splitting at pauses",
    "transcribing": "Transcribing",
}
DONE_LABELS: dict[Stage, str] = {
    "reading": "Audio read",
    "splitting": "Split at pauses",
    "transcribing": "Transcribed",
}


class Terminal:
    def __init__(self, stream: TextIO | None = None):
        self._stream = stream or sys.stderr
        self.live = _supports_ansi(self._stream)
        self._colors = not os.environ.get("NO_COLOR")
        unicode = _can_encode(self._stream, "█░▌▀▐▄√×·─")
        self._full, self._empty = ("█", "░") if unicode else ("#", "-")
        self._spinner = "▌▀▐▄" if unicode else "|/-\\"
        self._ok, self._failed = ("√", "×") if unicode else ("+", "x")
        self._dot, self._rule = ("·", "─") if unicode else ("-", "-")

        self._lock = threading.Lock()
        self._progress: Progress | None = None
        self._stage_start = 0.0
        self._start = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def banner(self) -> None:
        if not self.live:
            return
        lines = BANNER if self._columns() > max(map(len, BANNER)) else ["LongWhisper"]
        art = "\n".join(self._gradient(line, len(max(lines, key=len))) for line in lines)
        self._write(f"\n{art}\n\n  {self._style(TAGLINE, DIM)}\n\n")

    def show_audio_file(self, path: str) -> None:
        if self.live:
            size = _format_size(os.path.getsize(path))
            name = self._style(os.path.basename(path), BOLD)
            self._write(f"  {self._style('>', ACCENT)} {name} {self._style(f'{self._dot} {size}', DIM)}\n\n")

    def show_progress(self, progress: Progress) -> None:
        if not self.live:
            return
        with self._lock:
            if self._progress is None or self._progress.stage != progress.stage:
                self._end_stage(succeeded=True)
                self._stage_start = time.monotonic()
            self._progress = progress
            if self._thread is None:
                self._write(HIDE_CURSOR)
                self._thread = threading.Thread(target=self._animate, daemon=True)
                self._thread.start()

    def ensure_stopped(self, succeeded: bool) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None
        self._end_stage(succeeded)
        self._write(SHOW_CURSOR)

    def summary(self, transcription: Transcription, output: str | None) -> None:
        if not self.live:
            return
        elapsed = time.monotonic() - self._start
        rows = [
            ("Language", transcription.language.capitalize()),
            ("Duration", _format_time(transcription.duration)),
            ("Words", f"{len(transcription.text.split()):,}"),
            ("Took", f"{_format_time(elapsed)} ({transcription.duration / max(elapsed, 0.1):.0f}x real time)"),
        ]
        if output:
            rows.append(("Saved to", output))
        self._write("\n")
        for label, value in rows:
            self._write(f"    {self._style(f'{label:<10}', DIM)}{self._style(value, BOLD)}\n")
        self._write("\n")

    def transcript_header(self) -> None:
        if self.live:
            title = f"{self._rule * 2} Transcript "
            self._write(self._style(title.ljust(min(self._columns() - 1, 64), self._rule), ACCENT) + "\n\n")

    def success(self, message: str) -> None:
        if self.live:
            self._write(f"  {self._style(self._ok, GREEN)} {message}\n")
        else:
            print(message)

    def error(self, message: object) -> None:
        if self.live:
            self._write(f"  {self._style(f'{self._failed} Error:', RED)} {message}\n")
        else:
            self._write(f"longwhisper: error: {message}\n")

    def cancelled(self, message: str) -> None:
        if self.live:
            self._write(f"\n  {self._style(self._failed, RED)} {message}\n")
        else:
            self._write(f"\nlongwhisper: {message}\n")

    def _animate(self) -> None:
        frame = 0
        while not self._stop.is_set():
            with self._lock:
                self._draw(frame)
            frame += 1
            self._stop.wait(FRAME_SECONDS)

    def _draw(self, frame: int) -> None:
        if self._progress is None:
            return
        done, total = self._progress.done, self._progress.total
        elapsed = _format_time(time.monotonic() - self._stage_start)
        details = f"{done}/{total} {self._dot} {100 * done // total}% {self._dot} {elapsed}" if total else elapsed

        spinner = self._spinner[frame % len(self._spinner)]
        label = f"{ACTIVE_LABELS[self._progress.stage]:<20}"
        bar = ""
        bar_fits_without_wrapping = self._columns() > len(f"  {spinner} {label} {details} ") + BAR_WIDTH + 1
        if bar_fits_without_wrapping:
            bar = self._bar(done / total if total else None, frame) + " "
        line = f"  {self._style(spinner, ACCENT)} {label} {bar}{self._style(details, DIM)}"
        self._write(CLEAR_LINE + line)

    def _bar(self, fraction: float | None, frame: int) -> str:
        start, end = _back_and_forth_range(frame) if fraction is None else (0, int(BAR_WIDTH * fraction))
        return "".join(
            self._style(self._full, _gradient_color(i, BAR_WIDTH))
            if start <= i < end
            else self._style(self._empty, DIM)
            for i in range(BAR_WIDTH)
        )

    def _end_stage(self, succeeded: bool) -> None:
        if self._progress is None:
            return
        stage, total = self._progress.stage, self._progress.total
        if succeeded:
            mark = self._style(self._ok, GREEN)
            label = DONE_LABELS[stage]
        else:
            mark = self._style(self._failed, RED)
            label = ACTIVE_LABELS[stage]
        details = _format_time(time.monotonic() - self._stage_start)
        if total:
            pieces = f"{total}" if succeeded else f"{self._progress.done}/{total}"
            details = f"{pieces} {'piece' if total == 1 else 'pieces'} {self._dot} {details}"
        self._write(f"{CLEAR_LINE}  {mark} {label:<20} {self._style(details, DIM)}\n")
        self._progress = None

    def _gradient(self, text: str, width: int) -> str:
        return "".join(
            char if char == " " else self._style(char, _gradient_color(i, width)) for i, char in enumerate(text)
        )

    def _style(self, text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.live and self._colors else text

    def _columns(self) -> int:
        try:
            return os.get_terminal_size(self._stream.fileno()).columns or DEFAULT_COLUMNS
        except (OSError, ValueError):
            return DEFAULT_COLUMNS

    def _write(self, text: str) -> None:
        self._stream.write(text)
        self._stream.flush()


def _back_and_forth_range(frame: int) -> tuple[int, int]:
    last_start = BAR_WIDTH - SWEEP_WIDTH
    position = frame % (2 * last_start)
    start = min(position, 2 * last_start - position)
    return start, start + SWEEP_WIDTH


def _supports_ansi(stream: TextIO) -> bool:
    if not stream.isatty() or os.environ.get("TERM") == "dumb":
        return False
    return _try_to_enable_ansi_on_windows(stream)


def _try_to_enable_ansi_on_windows(stream: TextIO) -> bool:
    if sys.platform != "win32":
        return True

    import ctypes
    import msvcrt
    from ctypes import wintypes

    enable_virtual_terminal_processing = 0x0004
    kernel32 = ctypes.WinDLL("kernel32")
    mode = wintypes.DWORD()
    try:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
    except (OSError, ValueError):
        return False
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(kernel32.SetConsoleMode(handle, mode.value | enable_virtual_terminal_processing))


def _can_encode(stream: TextIO, text: str) -> bool:
    try:
        text.encode(stream.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def _gradient_color(position: int, width: int) -> str:
    step = position * len(GRADIENT_FROM_256_COLOR_PALETTE) // width
    return f"38;5;{GRADIENT_FROM_256_COLOR_PALETTE[step]}"


def _format_time(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1000 * 1000:
        return f"{size_bytes / 1000:.0f} KB"
    return f"{size_bytes / 1000 / 1000:.1f} MB"
