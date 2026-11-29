"""Catalog-specific Whisper output, without pulling weights."""

import sys
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace as NS

import pytest

from ultron_worker.jobs.base import JobStopped
from ultron_worker.jobs.transcribe import catalog_transcript


def test_catalog_transcript_uses_source_and_word_timing(monkeypatch, tmp_path):
    path = tmp_path / "lecture.mp4"
    ctx = NS(cache={}, stop=Event(), phase=lambda name: nullcontext())
    loads = []

    def load(model, **kwargs):
        loads.append((model, kwargs))
        return NS(transcribe=decode)

    def decode(source, **kwargs):
        assert source == str(path)
        assert kwargs == {"vad_filter": True, "word_timestamps": True}
        return iter(
            [
                NS(
                    start=710.2,
                    end=711.4,
                    text=" The spine.",
                    words=[NS(start=711, end=711.4, word=" spine.")],
                ),
                NS(start=730, end=731, text=" Second thought.", words=None),
            ]
        ), None

    monkeypatch.setitem(sys.modules, "faster_whisper", NS(WhisperModel=load))
    monkeypatch.setitem(
        sys.modules, "av", NS(open=lambda _: nullcontext(NS(streams=NS(audio=[1]))))
    )
    first = catalog_transcript(path, "small", ctx)
    assert first["model_id"] == "faster-whisper:small"
    assert first["text"] == "The spine. Second thought."
    assert first["segments"] == [
        {
            "start_s": 710.2,
            "end_s": 711.4,
            "text": "The spine.",
            "words": [{"start_s": 711, "end_s": 711.4, "text": "spine."}],
        },
        {"start_s": 730, "end_s": 731, "text": "Second thought."},
    ]
    catalog_transcript(path, "small", ctx)
    assert loads == [("small", {"device": "cpu", "compute_type": "int8"})]
    ctx.stop.set()
    with pytest.raises(JobStopped):
        catalog_transcript(path, "small", ctx)


def test_no_audio_returns_completed_empty_transcript(monkeypatch, tmp_path):
    ctx = NS(cache={}, stop=Event())
    monkeypatch.setitem(sys.modules, "av", NS(open=lambda _: nullcontext(NS(streams=NS(audio=[])))))
    transcript = catalog_transcript(tmp_path / "silent.mp4", "small", ctx)
    assert transcript["text"] == "" and transcript["segments"] == []
    assert not ctx.cache
