import io
import json

import pytest

from longwhisper import Transcription, cli, config


@pytest.fixture
def calls(monkeypatch):
    calls = []

    def fake_transcribe(audio, on_progress, **options):
        calls.append((audio, options))
        return Transcription("olá", "portuguese", 1.5, [{"id": 0, "start": 0.0, "text": " olá"}])

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    return calls


def test_prints_the_transcript(calls, capsys):
    assert cli.main(["talk.mp3"]) == 0
    assert capsys.readouterr().out == "olá\n"


def test_redirected_output_is_utf8_even_if_the_system_encoding_is_not(calls, monkeypatch):
    redirected = io.BytesIO()
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(redirected, encoding="cp1252", newline=""))

    cli.main(["talk.mp3"])
    cli.sys.stdout.flush()

    assert redirected.getvalue().decode("utf-8").strip() == "olá"


def test_json_format(calls, tmp_path):
    output = tmp_path / "talk.json"

    assert cli.main(["talk.mp3", "--format", "json", "-o", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "text": "olá",
        "language": "portuguese",
        "duration": 1.5,
        "segments": [{"id": 0, "start": 0.0, "text": " olá"}],
    }


def test_audio_is_required(calls, capsys):
    with pytest.raises(SystemExit):
        cli.main([])

    assert "audio file is required" in capsys.readouterr().err


@pytest.mark.parametrize("args", [["help"], ["--help"], ["-h"]])
def test_help(calls, capsys, args):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)

    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "longwhisper configure" in output
    assert "--whisper NAME=VALUE" in output


@pytest.mark.parametrize("args", [["help", "configure"], ["configure", "--help"]])
def test_help_of_configure_does_not_ask_for_the_key(monkeypatch, capsys, args):
    monkeypatch.setattr("getpass.getpass", lambda prompt: pytest.fail("asked for the key"))

    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)

    assert exit_info.value.code == 0
    assert "usage: longwhisper configure" in capsys.readouterr().out


def test_configure_saves_the_api_key(monkeypatch, capsys):
    monkeypatch.setattr("getpass.getpass", lambda prompt: "sk-secret")

    assert cli.main(["configure"]) == 0
    assert "sk-secret" in config.USER_ENV_FILE.read_text(encoding="utf-8")
    assert "sk-secret" not in capsys.readouterr().out


def test_configure_rejects_an_empty_key(monkeypatch, capsys):
    monkeypatch.setattr("getpass.getpass", lambda prompt: "")

    assert cli.main(["configure"]) == 1
    assert not config.USER_ENV_FILE.exists()


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_configure_can_be_cancelled(monkeypatch, capsys, error):
    def cancel(prompt):
        raise error

    monkeypatch.setattr("getpass.getpass", cancel)

    assert cli.main(["configure"]) == 1
    assert "cancelled" in capsys.readouterr().err
    assert not config.USER_ENV_FILE.exists()


def test_forwards_the_options(calls):
    cli.main(["talk.mp3", "--workers", "8", "--chunk-minutes", "5", "--language", "pt"])

    assert calls == [
        (
            "talk.mp3",
            {
                "language": "pt",
                "prompt": None,
                "temperature": None,
                "workers": 8,
                "chunk_minutes": 5,
                "whisper": {},
            },
        )
    ]


def test_any_whisper_parameter_can_be_set(calls):
    cli.main(
        ["talk.mp3", "--whisper", "temperature=0.2", "--whisper", "brand_new=a=b"]
        + ["--whisper", "granularities[]=word", "--whisper", "granularities[]=segment"]
    )

    assert calls[0][1]["whisper"] == {
        "temperature": "0.2",
        "brand_new": "a=b",
        "granularities": ["word", "segment"],
    }


@pytest.mark.parametrize("param", ["temperature", "=1", "[]=1"])
def test_malformed_parameters(calls, capsys, param):
    with pytest.raises(SystemExit):
        cli.main(["talk.mp3", "--whisper", param])

    assert "NAME=VALUE" in capsys.readouterr().err
    assert calls == []


def test_writes_the_output_file(calls, tmp_path, capsys):
    output = tmp_path / "talk.txt"

    assert cli.main(["talk.mp3", "-o", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == "olá\n"
    assert capsys.readouterr().out == ""


def test_transcript_is_not_lost_if_the_output_cannot_be_written(calls, tmp_path, capsys):
    assert cli.main(["talk.mp3", "-o", str(tmp_path / "missing" / "talk.txt")]) == 1
    assert capsys.readouterr().out == "olá\n"


def test_errors_are_reported_without_a_traceback(tmp_path, capsys):
    assert cli.main([str(tmp_path / "missing.mp3")]) == 1
    assert "longwhisper: error:" in capsys.readouterr().err
