from longwhisper.result import Transcription, join_transcriptions


def segment(start, end, text, **extra):
    return {"id": 0, "seek": 0, "start": start, "end": end, "text": text, **extra}


def test_joins_as_if_it_were_a_single_transcription():
    first = Transcription("a b", "english", 60.02, [segment(0, 5, " a"), segment(5, 59.5, " b")])
    second = Transcription("c", "english", 30.0, [segment(1.2, 3.4, " c", avg_logprob=-0.3)])

    result = join_transcriptions([first, second], offsets=[0, 60.05])

    assert result.text == "a b c"
    assert result.duration == 90.05
    assert [(s["id"], s["start"], s["end"]) for s in result.segments] == [
        (0, 0, 5),
        (1, 5, 59.5),
        (2, 61.25, 63.45),
    ]
    assert result.segments[2]["seek"] == 6005
    assert result.segments[2]["avg_logprob"] == -0.3


def test_joining_does_not_change_the_originals():
    chunk = Transcription("a", "english", 10.0, [segment(1.2, 3.4, " a")])

    join_transcriptions([chunk], offsets=[60])

    assert chunk.segments == [segment(1.2, 3.4, " a")]


def test_silent_chunks_and_most_common_language():
    chunks = [
        Transcription("", "welsh", 10.0),
        Transcription("a", "english", 10.0, [segment(0, 1, " a")]),
        Transcription("b", "english", 10.0, [segment(0, 1, " b")]),
    ]

    result = join_transcriptions(chunks, offsets=[0, 10, 20])

    assert result.text == "a b"
    assert result.language == "english"
    assert [s["start"] for s in result.segments] == [10, 20]


def test_words_are_moved_to_their_position_in_the_original_audio():
    chunks = [
        Transcription("a", "english", 10.0, words=[{"word": "a", "start": 1.0, "end": 1.5}]),
        Transcription("b", "english", 10.0, words=[{"word": "b", "start": 2.0, "end": 2.5}]),
    ]

    result = join_transcriptions(chunks, offsets=[0, 10])

    assert result.to_dict()["words"] == [
        {"word": "a", "start": 1.0, "end": 1.5},
        {"word": "b", "start": 12.0, "end": 12.5},
    ]
    assert "words" not in Transcription("a", "english", 10.0).to_dict()
