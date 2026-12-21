import io
import os

import pytest

from longwhisper import Progress, Transcription, cli
from longwhisper.terminal import BANNER, HIDE_CURSOR, SHOW_CURSOR, TAGLINE, Terminal


class FakeConsole(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


@pytest.fixture
def console(monkeypatch):
    monkeypatch.setattr("longwhisper.terminal._try_to_enable_ansi_on_windows", lambda stream: True)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    console = FakeConsole()
    monkeypatch.setattr(cli, "Terminal", lambda: Terminal(console))
    return console


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "talk.mp3"
    path.write_bytes(b"x" * 2_000_000)
    return str(path)


def fake_transcribe(audio, on_progress, **options):
    on_progress(Progress("reading"))
    on_progress(Progress("transcribing", done=0, total=2))
    on_progress(Progress("transcribing", done=2, total=2))
    return Transcription("good morning", "english", 90.0)


def test_shows_banner_progress_and_summary(console, audio, monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)

    assert cli.main([audio]) == 0

    output = console.getvalue()
    assert output.lstrip("\n").startswith("    __  ")
    assert "talk.mp3 · 2.0 MB" in output
    assert "√ Audio read" in output
    assert "√ Transcribed          2 pieces" in output
    assert "English" in output
    assert "1:30" in output
    assert output.count(HIDE_CURSOR) == output.count(SHOW_CURSOR) == 1
    assert capsys.readouterr().out == "good morning\n"


@pytest.mark.parametrize(("no_color", "has_colors"), [("", True), ("1", False)])
def test_no_color_variable_turns_off_the_colors(console, monkeypatch, no_color, has_colors):
    monkeypatch.setenv("NO_COLOR", no_color)

    Terminal(console).banner()

    assert ("\x1b[38;5" in console.getvalue()) == has_colors


def test_banner_is_shown_if_the_terminal_reports_zero_columns(console, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(console, "fileno", lambda: 2)
    monkeypatch.setattr("os.get_terminal_size", lambda fd: os.terminal_size((0, 0)))

    Terminal(console).banner()

    assert BANNER[0] in console.getvalue()


@pytest.mark.parametrize(
    ("error", "exit_code", "message"),
    [(RuntimeError("whisper is down"), 1, "whisper is down"), (KeyboardInterrupt(), 130, "cancelled")],
)
def test_restores_the_terminal_on_failure(console, audio, monkeypatch, error, exit_code, message):
    def fail(audio, on_progress, **options):
        on_progress(Progress("transcribing", done=1, total=2))
        raise error

    monkeypatch.setattr(cli, "transcribe", fail)

    assert cli.main([audio]) == exit_code
    assert "1/2 pieces" in console.getvalue()
    assert message in console.getvalue().split(SHOW_CURSOR)[1]


def test_quiet_writes_nothing(console, audio, monkeypatch):
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)

    assert cli.main([audio, "--quiet"]) == 0
    assert console.getvalue() == ""


def test_no_ansi_codes_if_redirected(audio, monkeypatch, capsys):
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)

    assert cli.main([audio]) == 0
    assert "\x1b" not in capsys.readouterr().err


@pytest.mark.parametrize("args", [["--help"], []])
def test_banner_is_shown_with_help_and_usage_errors(console, args):
    with pytest.raises(SystemExit):
        cli.main(args)

    assert TAGLINE in console.getvalue()


def test_falls_back_to_ascii(console):
    console.encoding = "ascii"
    terminal = Terminal(console)

    terminal.banner()
    terminal.show_progress(Progress("transcribing", done=1, total=2))
    terminal.ensure_stopped(succeeded=True)

    assert console.getvalue().isascii()
