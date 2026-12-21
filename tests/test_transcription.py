import os
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from longwhisper import Progress, transcribe, transcription
from longwhisper.audio_chunker import Chunk


API_OPTIONS = {"model": "whisper-1", "response_format": "verbose_json"}


class FakeClientThatAnswersWithTheFileContent:
    def __init__(self, delays=None, fail_on=None):
        self.audio = SimpleNamespace(transcriptions=self)
        self.delays = delays or {}
        self.fail_on = fail_on
        self.calls = []
        self.running = 0
        self.max_running = 0
        self.lock = threading.Lock()

    def create(self, *, file, **options):
        text = file.read().decode()
        with self.lock:
            self.calls.append((os.path.basename(file.name), options))
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        time.sleep(self.delays.get(text, 0.02))
        with self.lock:
            self.running -= 1
        if text == self.fail_on:
            raise RuntimeError("whisper is down")
        segment = {"id": 0, "seek": 0, "start": 0.5, "end": 9.5, "text": f" {text}", "tokens": [1]}
        return SimpleNamespace(
            text=f" {text} ",
            language="english",
            duration=10.0,
            segments=[SimpleNamespace(model_dump=lambda: segment)],
        )


def make_client(**options) -> Any:
    return FakeClientThatAnswersWithTheFileContent(**options)


@pytest.fixture
def long_audio_split_in_six(tmp_path, monkeypatch):
    monkeypatch.setattr(transcription, "WHISPER_MAX_FILE_SIZE_BYTES", 10)
    chunk_dirs = []

    def fake_chunkize(audio_file_path, output_dir, **options):
        chunk_dirs.append(output_dir)
        paths = [os.path.join(output_dir, f"{i}.mp3") for i in range(6)]
        for i, path in enumerate(paths):
            with open(path, "w") as chunk:
                chunk.write(str(i))
        return [Chunk(path, start_seconds=i * 10.0) for i, path in enumerate(paths)]

    monkeypatch.setattr(transcription, "chunkize_audio", fake_chunkize)
    path = tmp_path / "long.mp3"
    path.write_text("x" * 11)
    return SimpleNamespace(path=path, chunk_dirs=chunk_dirs)


def test_short_audio_is_sent_as_is(tmp_path):
    path = tmp_path / "short.MP3"
    path.write_text("hello")
    client = make_client()

    result = transcribe(path, client=client)

    assert result.text == "hello"
    assert result.language == "english"
    assert result.duration == 10
    assert [segment["text"] for segment in result.segments] == [" hello"]
    assert client.calls == [("short.MP3", API_OPTIONS)]


def test_long_audio_is_joined_in_order(long_audio_split_in_six):
    client = make_client(delays={"0": 0.2, "1": 0.1})

    result = transcribe(long_audio_split_in_six.path, workers=6, client=client)

    assert result.text == "0 1 2 3 4 5"
    assert result.duration == 60
    assert [(s["id"], s["start"], s["text"]) for s in result.segments] == [
        (0, 0.5, " 0"),
        (1, 10.5, " 1"),
        (2, 20.5, " 2"),
        (3, 30.5, " 3"),
        (4, 40.5, " 4"),
        (5, 50.5, " 5"),
    ]


def test_reports_the_progress(long_audio_split_in_six):
    progress = []

    transcribe(long_audio_split_in_six.path, workers=3, client=make_client(), on_progress=progress.append)

    assert progress == [Progress("transcribing", done=i, total=6) for i in range(7)]


def test_unsupported_format_goes_through_the_chunker(tmp_path, long_audio_split_in_six):
    path = tmp_path / "tiny.aac"
    path.write_text("x")

    assert transcribe(path, client=make_client()).text == "0 1 2 3 4 5"


@pytest.mark.parametrize("workers", [1, 3])
def test_workers_sets_the_parallelism(long_audio_split_in_six, workers):
    client = make_client()

    transcribe(long_audio_split_in_six.path, workers=workers, client=client)

    assert client.max_running == workers


def test_options_are_sent_with_every_chunk(long_audio_split_in_six):
    client = make_client()

    transcribe(long_audio_split_in_six.path, language="pt", prompt="João", temperature=0, client=client)

    expected = {**API_OPTIONS, "language": "pt", "prompt": "João", "temperature": 0}
    assert [options for _, options in client.calls] == [expected] * 6


def test_params_unknown_to_the_openai_client_are_sent_with_every_chunk(long_audio_split_in_six):
    client = make_client()

    transcribe(long_audio_split_in_six.path, whisper={"brand_new": "1"}, client=client)

    expected = {**API_OPTIONS, "extra_body": {"brand_new": "1"}}
    assert [options for _, options in client.calls] == [expected] * 6


@pytest.mark.parametrize("name", ["file", "response_format", "stream"])
def test_reserved_params_are_rejected(long_audio_split_in_six, name):
    client = make_client()

    with pytest.raises(ValueError, match=name):
        transcribe(long_audio_split_in_six.path, whisper={name: "x"}, client=client)

    assert client.calls == []


def test_failure_is_raised_and_chunks_are_removed(long_audio_split_in_six):
    client = make_client(fail_on="0")

    with pytest.raises(RuntimeError, match="whisper is down"):
        transcribe(long_audio_split_in_six.path, workers=1, client=client)

    assert len(client.calls) < 6
    assert not os.path.exists(long_audio_split_in_six.chunk_dirs[0])


@pytest.mark.parametrize("options", [{"workers": 0}, {"chunk_minutes": 0}, {"chunk_minutes": 46}])
def test_invalid_options(long_audio_split_in_six, options):
    with pytest.raises(ValueError):
        transcribe(long_audio_split_in_six.path, client=make_client(), **options)


def test_missing_api_key(long_audio_split_in_six, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LW_OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="LW_OPENAI_API_KEY"):
        transcribe(long_audio_split_in_six.path)
