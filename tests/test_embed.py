"""embed_assets + publish-time embeddings: one local model, one space, assets and clips."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ultron_worker import embedding as emb
from ultron_worker.jobs import segment
from ultron_worker.jobs.publish import asset_id

from .test_segment import (  # noqa: F401 (fixtures)
    NATICK,
    OTHER,
    ROOT,
    Glimmer,
    _parents,
    raw,
    videos,
)

MID = "nomic-embed-text:v1.5@0a109f422b47"
ORGS = {f"{ROOT}/Guild Hall": "guild_hall"}
PROBE = "a presenter explaining AI workforce training to a room"


@pytest.fixture
def env(make, cfg, raw, tmp_path):  # noqa: F811
    """env.run(kind, tid, status="done", inputs=None, model=None, **params) -> (note, report)."""
    config = replace(cfg, media_roots=((ROOT, str(raw)),))

    class Env:
        ollama = Glimmer()
        runner, bb, _ = make(ollama=ollama, config=config)
        bb.assets.update(_parents(raw))

        def run(self, kind, tid="t1", *, status="done", inputs=None, model=None, **params):
            out = tmp_path / "out" / f"{tid}.json"
            self.bb.add(tid, kind=kind, model=model, inputs=inputs or [f"{ROOT}/{NATICK}"],
                        output=str(out), params=params)  # fmt: skip
            self.runner.tick()
            assert self.bb.tasks[tid]["status"] == status, self.bb.events
            notes = [n["body"] for t, n in self.bb.notes if t == tid]
            return notes[-1], json.loads(out.read_text()) if status == "done" else None

    return Env()


def _natick(bb) -> dict[str, dict]:
    return {k: d for k, d in bb.assets.items() if d["data"].get("org") == "guild_hall"
            and not d["data"].get("parent_asset_id")}  # fmt: skip


def _embeds(ollama) -> list[dict]:
    return [c for c in ollama.calls if "texts" in c]


def _describes(ollama) -> list[dict]:
    return [c for c in ollama.calls if c.get("prompt", "").startswith("These images are frames")]


def test_backfill_embeds_every_published_asset_in_one_space(env) -> None:
    note, report = env.run("embed_assets", orgs=ORGS)
    natick = _natick(env.bb)
    assert len(natick) == 3
    for doc in natick.values():
        e = doc["data"]["embedding"]
        assert set(e) == {"model_id", "dims", "vector"}  # the backbone's closed shape
        assert e["model_id"] == MID and e["dims"] == emb.DIMS == len(e["vector"]) == 768
        assert abs(sum(x * x for x in e["vector"]) - 1) < 1e-9  # unit length
        assert doc["version"] == 2  # same record updated, never a new one
    assert all(c["model"] == emb.MODEL for c in _embeds(env.ollama))
    texts = [c["texts"][0] for c in _embeds(env.ollama)]
    assert all(t.startswith("search_document: Caption: whole take") for t in texts)
    assert all("Visual: a presenter at a whiteboard" in t for t in texts)
    assert all(len(c["images"]) == emb.FRAMES for c in _describes(env.ollama))
    t = report["totals"]
    assert t == {"scanned": 3, "embedded": 3, "current": 0, "held": 0, "failed": 0}
    assert report["model"] == MID and report["dims"] == 768 and "wall_seconds" in report
    assert note.startswith(f"Ultron finished: Embeddings with {MID} (768 dims; frames described "
                           "by muse-glimmer:30b): 3 record(s) scanned, 3 embedded, "
                           "0 skipped-current, 0 held, 0 failed; wall time")  # fmt: skip
    ledger = json.loads((env.runner.cfg.state_dir / emb.LEDGER).read_text())
    assert set(ledger) == set(natick)
    stamp = ledger[next(iter(natick))]
    assert stamp["model_id"] == MID and stamp["model_version"] == "0a109f422b47"
    assert stamp["dims"] == 768 and stamp["source_ref"] == "t1"
    assert stamp["input_hash"].startswith("sha256:") and stamp["generated_at"]


def test_rerun_skips_current_records_and_writes_nothing(env) -> None:
    env.run("embed_assets", orgs=ORGS)
    before = json.loads(json.dumps(env.bb.assets))
    calls = len(env.ollama.calls)
    note, report = env.run("embed_assets", "t2", orgs=ORGS)
    assert report["totals"]["embedded"] == 0 and report["totals"]["current"] == 3
    assert env.bb.assets == before  # no write, no duplicate
    assert len(env.ollama.calls) == calls  # no model call either
    assert "0 embedded, 3 skipped-current" in note


def test_changed_tags_or_model_version_re_embed(env, monkeypatch) -> None:
    env.run("embed_assets", orgs=ORGS)
    aid = next(iter(_natick(env.bb)))
    env.bb.assets[aid]["data"]["tags"]["flat"].append("keynote")
    _, report = env.run("embed_assets", "t2", orgs=ORGS)
    assert report["totals"]["embedded"] == 1 and report["totals"]["current"] == 2
    monkeypatch.setattr(type(env.ollama), "model_digest", lambda self, m: "f" * 64)
    _, report = env.run("embed_assets", "t3", orgs=ORGS)
    assert report["totals"]["embedded"] == 3
    assert {d["data"]["embedding"]["model_id"] for d in _natick(env.bb).values()} == {
        f"{emb.MODEL}@ffffffffffff"
    }


def test_nothing_to_embed_is_held_never_embedded(env, raw) -> None:  # noqa: F811
    aid = next(iter(_natick(env.bb)))
    data = env.bb.assets[aid]["data"]
    data["tags"] = {"structured": {}, "flat": []}
    data["locations"][0]["status"] = "missing"  # no readable media
    note, report = env.run("embed_assets", inputs=[aid])
    assert report["totals"]["held"] == 1 and env.bb.assets[aid]["data"].get("embedding") is None
    assert "no usable text" in note and "media unreadable" in note
    assert not _embeds(env.ollama)


def test_text_alone_or_frames_alone_are_enough(env) -> None:
    a, b = list(_natick(env.bb))[:2]
    env.bb.assets[a]["data"]["locations"][0]["status"] = "missing"
    env.bb.assets[b]["data"]["tags"] = {"structured": {}, "flat": []}
    _, report = env.run("embed_assets", inputs=[a, b])
    assert report["totals"]["embedded"] == 2
    rows = {r["asset_id"]: r for r in report["records"]}
    assert rows[a]["visual"] is False and "unreadable" in rows[a]
    assert rows[b]["visual"] is True


def test_unpublished_and_unmapped_records_are_held(env) -> None:
    note, report = env.run("embed_assets", inputs=[f"{ROOT}/{OTHER}"])
    assert report["totals"] == {"scanned": 1, "embedded": 0, "current": 0, "held": 1,
                                "failed": 0}  # fmt: skip
    assert "no org mapping" in note
    missing = "mas_" + "0" * 24
    _, report = env.run("embed_assets", "t2", inputs=[missing])
    assert "not in the catalog" in report["records"][0]["held"]


def test_probe_ranks_lecture_assets_ahead_of_unrelated_ones(env) -> None:
    unrelated = "mas_" + "1" * 24
    env.bb.assets[unrelated] = {"id": unrelated, "type": "record.media_asset", "version": 1,
                                "data": {"content_hash": "sha256:" + "1" * 64, "kind": "audio",
                                         "org": "gcs", "rights": "cleared", "embedding": None,
                                         "provenance": {"feeder": "nas_mirror",
                                                        "ingested_by": "u", "ingested_at": "t",
                                                        "source_ref": "t0"},
                                         "locations": [{"storage_id": "nas-main",
                                                        "path": f"{ROOT}/x/waves.mp3",
                                                        "status": "verified"}],
                                         "tags": {"structured": {"caption": "ocean waves at dusk"},
                                                  "flat": ["beach", "sunset"]}}}  # fmt: skip
    lecture = list(_natick(env.bb))
    note, report = env.run("embed_assets", inputs=[*lecture, unrelated],
                           probes=["a presenter explaining the build to a room"])  # fmt: skip
    ranking = report["probes"][0]["ranking"]
    assert [r["asset_id"] for r in ranking][-1] == unrelated
    assert ranking[0]["cosine"] > ranking[-1]["cosine"]
    assert "Probe 'a presenter explaining the build to a room'" in note
    query = [c for c in _embeds(env.ollama) if c["texts"][0].startswith("search_query: ")]
    assert len(query) == 1 and query[0]["model"] == emb.MODEL


def test_rejected_embedding_shape_stops_for_david(env) -> None:
    env.bb.embedding_fields = {"vector"}  # a backbone that refuses today's shape
    note, _ = env.run("embed_assets", status="needs_david", orgs=ORGS)
    assert "rejected the embedding field shape" in note
    assert all(d["data"].get("embedding") is None for d in env.bb.assets.values())


def test_embedding_model_is_not_a_job_model(env) -> None:
    note, _ = env.run("embed_assets", status="needs_david", model="nomic-embed-text:v1.5")
    assert "the embedding model is fixed" in note


def test_clip_segment_embeds_each_clip_from_its_own_range(env, monkeypatch) -> None:
    ranges = []
    real = segment._frames

    def spy(local, seg, scratch, n, ctx):
        if scratch.name.startswith("embed_"):
            ranges.append((seg["start"], seg["end"]))
        return real(local, seg, scratch, n, ctx)

    monkeypatch.setattr(segment, "_frames", spy)
    note, report = env.run("clip_segment", model="muse-glimmer:30b", orgs=ORGS)
    clips = {k: d["data"] for k, d in env.bb.assets.items() if d["data"].get("parent_asset_id")}
    assert clips
    for c in clips.values():
        assert c["embedding"]["model_id"] == MID and len(c["embedding"]["vector"]) == 768
    assert sorted(ranges) == sorted((c["range_start_sec"], c["range_end_sec"])
                                    for c in clips.values())  # fmt: skip
    clip_texts = [t for c in _embeds(env.ollama) for t in c["texts"]]
    assert all("presenter explains the build at" in t for t in clip_texts)
    assert not any("whole take" in t for t in clip_texts)  # never the parent take's text
    assert f"clip embeddings ({MID}, 768 dims): {len(clips)} embedded, 0 held" in note
    # a backfill over the folder finds those clips and finds them current
    _, report = env.run("embed_assets", "t2", orgs=ORGS)
    assert report["totals"]["scanned"] == 3 + len(clips)
    assert report["totals"]["current"] == len(clips) and report["totals"]["embedded"] == 3


def test_clip_segment_embed_false_publishes_without(env) -> None:
    env.run("clip_segment", model="muse-glimmer:30b", orgs=ORGS, embed=False)
    clips = [d["data"] for d in env.bb.assets.values() if d["data"].get("parent_asset_id")]
    assert clips and all(c["embedding"] is None for c in clips)
    assert not _embeds(env.ollama)


def test_text_surface_and_input_hash() -> None:
    data = {"kind": "video", "content_hash": "sha256:" + "a" * 64,
            "tags": {"structured": {"caption": "A talk", "keywords": ["AI", "lecture"],
                                    "folder": "Guild Hall/x", "segmented_by": "m"},
                     "flat": ["ai", "stage"]}}  # fmt: skip
    text, usable = emb.text_surface(data)
    assert usable and text == "Caption: A talk. Tags: AI, lecture, stage. Folder: Guild Hall/x."
    h = emb.input_hash(data, MID, frames=4, describer="g", media=True)
    assert h == emb.input_hash(json.loads(json.dumps(data)), MID, frames=4, describer="g",
                               media=True)  # fmt: skip
    assert h != emb.input_hash(data, MID + "x", frames=4, describer="g", media=True)
    data["tags"]["flat"].append("keynote")
    assert h != emb.input_hash(data, MID, frames=4, describer="g", media=True)
    assert emb.text_surface({"tags": {"structured": {"folder": "x"}, "flat": []}})[1] is False


def test_query_and_documents_share_the_model() -> None:
    assert emb.QUERY_PREFIX == "search_query: " and emb.DOC_PREFIX == "search_document: "
    assert asset_id("sha256:" + "1" * 64).startswith("mas_")
    assert Path(emb.__file__).name == "embedding.py"


def test_text_only_fallback_re_embeds_once_frames_are_readable(env) -> None:
    aid = next(iter(_natick(env.bb)))
    env.bb.assets[aid]["data"]["locations"][0]["status"] = "missing"
    _, report = env.run("embed_assets", inputs=[aid])
    assert report["records"][0]["visual"] is False
    env.bb.assets[aid]["data"]["locations"][0]["status"] = "verified"
    _, report = env.run("embed_assets", "t2", inputs=[aid])
    assert report["totals"]["embedded"] == 1 and report["records"][0]["visual"] is True
    _, report = env.run("embed_assets", "t3", inputs=[aid])
    assert report["totals"]["current"] == 1


def test_replaced_file_is_not_described_onto_the_asset(env) -> None:
    aid = next(iter(_natick(env.bb)))
    env.bb.assets[aid]["data"]["technical"]["size_bytes"] = 1
    _, report = env.run("embed_assets", inputs=[aid])
    row = report["records"][0]
    assert row["visual"] is False and "file changed" in row["unreadable"]
    assert not _describes(env.ollama)


def test_report_never_replaces_a_registered_index(env, raw) -> None:  # noqa: F811
    idx = raw / NATICK / "index.json"
    idx.write_text("[]")
    toc = raw / "_index" / "catalog.jsonl"
    toc.parent.mkdir(exist_ok=True)
    entry = {"root": ROOT, "folder": NATICK, "index": f"{NATICK}/index.json"}
    toc.write_text((toc.read_text() if toc.exists() else "") + json.dumps(entry) + "\n")
    aid = next(iter(_natick(env.bb)))
    env.bb.add("t1", kind="embed_assets", model=None, inputs=[aid], output=str(idx), params={})
    env.runner.tick()
    assert env.bb.tasks["t1"]["status"] == "needs_david"
    assert idx.read_text() == "[]"


def test_clip_segment_embed_false_keeps_existing_clip_vectors(env) -> None:
    env.run("clip_segment", model="muse-glimmer:30b", orgs=ORGS)
    before = {k: d["data"]["embedding"] for k, d in env.bb.assets.items()
              if d["data"].get("parent_asset_id")}  # fmt: skip
    env.run("clip_segment", "t2", model="muse-glimmer:30b", orgs=ORGS, embed=False)
    after = {k: d["data"]["embedding"] for k, d in env.bb.assets.items()
             if d["data"].get("parent_asset_id")}  # fmt: skip
    assert before and after == before


def test_lost_ledger_is_rebuilt_without_rewriting_records(env) -> None:
    env.run("embed_assets", orgs=ORGS)
    ledger = env.runner.cfg.state_dir / emb.LEDGER
    first = json.loads(ledger.read_text())
    ledger.unlink()
    before = json.loads(json.dumps(env.bb.assets))
    _, report = env.run("embed_assets", "t2", orgs=ORGS)
    assert report["totals"]["embedded"] == 0 and report["totals"]["current"] == 3
    assert env.bb.assets == before

    def inputs(doc):
        return {k: {f: v for f, v in e.items() if f not in ("generated_at", "source_ref")}
                for k, e in doc.items()}  # fmt: skip

    assert inputs(json.loads(ledger.read_text())) == inputs(first)
    calls = len(env.ollama.calls)
    env.run("embed_assets", "t3", orgs=ORGS)
    assert len(env.ollama.calls) == calls  # current again from the rebuilt ledger


def test_late_transcript_reembeds_once(env) -> None:
    env.run("embed_assets", orgs=ORGS)
    aid = next(iter(_natick(env.bb)))
    env.bb.assets[aid]["data"]["transcript"] = {
        "text": "The anatomy of the spine",
        "segments": [{"start_s": 713, "end_s": 715, "text": "The anatomy of the spine"}],
        "model_id": "faster-whisper:small",
        "generated_at": "2026-11-29T00:00:00Z",
    }
    _, report = env.run("embed_assets", "late", orgs=ORGS)
    assert report["totals"]["embedded"] == 1 and report["totals"]["current"] == 2
    assert any("Transcript: The anatomy of the spine" in str(c) for c in env.ollama.calls)
    calls = len(env.ollama.calls)
    _, report = env.run("embed_assets", "replay", orgs=ORGS)
    assert report["totals"]["current"] == 3
    assert len(env.ollama.calls) == calls


def test_copy_failure_is_retried_not_embedded_from_text_alone(tmp_path) -> None:
    from ultron_worker.jobs.base import CopyFailed, JobContext

    from .conftest import FakeOllama

    ctx = JobContext(task_id="t1", ollama=FakeOllama(), allowed_roots=(tmp_path,),
                     work_dir=tmp_path)  # fmt: skip
    data = {"kind": "video", "tags": {"structured": {"caption": "Camps day one"}, "flat": ["camp"]}}

    def frames():
        raise CopyFailed("copy to scratch stalled: no data from the share for 120s")

    with pytest.raises(CopyFailed):
        emb.ensure(ctx, "mas_1", data, frames)
