import os
import sys
from itertools import pairwise

import pytest
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
from pydub.generators import Sine

from longwhisper import Progress
from longwhisper.audio_chunker import (
    CHUNK_BITRATE,
    MAX_CHUNK_MINUTES,
    SEARCH_WINDOW_MINUTES,
    _calculate_chunk_minutes,
    _find_chunk_boundaries,
    chunkize_audio,
)


SECOND = 1000
MB = 1_000_000
LIMIT = 25 * MB


def tone(seconds: float) -> AudioSegment:
    return Sine(440, sample_rate=16_000).to_audio_segment(duration=seconds * SECOND, volume=-10)


def silence(seconds: float) -> AudioSegment:
    return AudioSegment.silent(duration=seconds * SECOND, frame_rate=16_000)


def test_splits_in_the_silence_closest_to_the_target():
    audio = tone(8) + silence(1) + tone(11) + silence(1) + tone(9)

    boundaries = _find_chunk_boundaries(audio, 10 * SECOND, 3 * SECOND)

    assert len(boundaries) == 3
    assert 8 * SECOND <= boundaries[0][1] <= 9 * SECOND
    assert 20 * SECOND <= boundaries[1][1] <= 21 * SECOND


@pytest.mark.parametrize("audio", [tone(47), silence(47)], ids=["no silence", "all silence"])
@pytest.mark.parametrize("window_seconds", [0, 3, 10, 60])
def test_boundaries_cover_the_whole_audio(audio, window_seconds):
    boundaries = _find_chunk_boundaries(audio, 10 * SECOND, window_seconds * SECOND)

    assert boundaries[0][0] == 0
    assert boundaries[-1][1] == len(audio)
    for (_, end), (next_start, _) in pairwise(boundaries):
        assert end == next_start
    assert all(0 < end - start <= 15 * SECOND for start, end in boundaries)


@pytest.mark.parametrize(
    ("size", "duration", "expected"),
    [
        pytest.param(26 * MB, 27, 13.5, id="just above the limit is split in half"),
        pytest.param(154 * MB, 64, 64 / 7, id="seven times the limit is split in seven"),
        pytest.param(635 * MB, 60, 5, id="uncompressed audio is not split in too short chunks"),
        pytest.param(30 * MB, 125, 45, id="very compressed audio is not split in chunks above the limit"),
        pytest.param(1 * MB, 4, 5, id="small file in an unsupported format is a single chunk"),
    ],
)
def test_chunk_duration_is_calculated_from_the_file_size(size, duration, expected):
    assert _calculate_chunk_minutes(size, LIMIT, duration) == pytest.approx(expected)


def test_longest_possible_chunk_fits_in_the_whisper_limit():
    longest_seconds = (MAX_CHUNK_MINUTES + SEARCH_WINDOW_MINUTES) * 60
    bytes_per_second = int(CHUNK_BITRATE.removesuffix("k")) * 1000 / 8

    assert longest_seconds * bytes_per_second < LIMIT


def test_chunks_by_file_size_if_no_duration_is_given(tmp_path):
    source = tmp_path / "talk.wav"
    tone(12 * 60).export(source, format="wav").close()
    limit = source.stat().st_size // 2 + 1000

    chunks = chunkize_audio(str(source), str(tmp_path / "chunks"), limit)

    assert len(chunks) == 2
    assert all(os.path.getsize(chunk.path) <= limit for chunk in chunks)


def test_does_not_create_a_tiny_trailing_chunk_on_which_whisper_would_hallucinate():
    audio = tone(11) + silence(1)

    assert _find_chunk_boundaries(audio, 10 * SECOND, 3 * SECOND) == [(0, 12 * SECOND)]


@pytest.mark.parametrize("extension", ["wav", "mp3"])
def test_exports_ordered_mono_16khz_chunks(tmp_path, extension):
    source = tmp_path / f"talk.{extension}"
    audio = (tone(58) + silence(4) + tone(58)).set_frame_rate(44_100).set_channels(2)
    audio.export(source, format=extension).close()

    chunks = chunkize_audio(str(source), str(tmp_path / "chunks"), LIMIT, target_duration_minutes=1)

    assert [os.path.basename(chunk.path) for chunk in chunks] == [
        "talk_chunk_001.mp3",
        "talk_chunk_002.mp3",
    ]
    assert chunks[0].start_seconds == 0
    assert 58 <= chunks[1].start_seconds <= 62
    exported = [AudioSegment.from_file(chunk.path) for chunk in chunks]
    assert all((audio.channels, audio.frame_rate) == (1, 16_000) for audio in exported)
    assert len(exported[0]) == pytest.approx(chunks[1].start_seconds * SECOND, abs=100)
    assert sum(len(audio) for audio in exported) == pytest.approx(len(audio), abs=500)


def test_reports_the_progress(tmp_path):
    source = tmp_path / "talk.wav"
    AudioSegment.silent(duration=1000).export(source, format="wav").close()
    progress = []

    chunkize_audio(str(source), str(tmp_path / "chunks"), LIMIT, on_progress=progress.append)

    assert progress == [
        Progress("reading"),
        Progress("splitting"),
        Progress("splitting", done=0, total=1),
        Progress("splitting", done=1, total=1),
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows forbids colons in file names")
def test_file_name_with_a_colon(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tone(1).export("john1:1-4.mp3", format="mp3").close()

    assert len(chunkize_audio("john1:1-4.mp3", "chunks", LIMIT)) == 1


def test_file_that_is_not_audio(tmp_path):
    source = tmp_path / "notes.mp3"
    source.write_text("not audio")

    with pytest.raises(CouldntDecodeError, match="notes.mp3"):
        chunkize_audio(str(source), str(tmp_path / "chunks"), LIMIT)


def test_missing_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        chunkize_audio("talk.mp3", str(tmp_path / "chunks"), LIMIT)
