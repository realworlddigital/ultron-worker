"""Stage lights: per-stage state derivation, the runner's feed, the GUI panel."""

from __future__ import annotations

import json

from ultron_worker.gui import StatusGui
from ultron_worker.jobs.vision import VisionTag
from ultron_worker.stages import STAGES, StageTracker, view

from .test_gui import get


def _states(raw: dict, *, live: bool = False) -> dict[str, str]:
    return {s["stage"]: s["state"] for s in view(raw, live=live)["stages"]}


def _stage(raw: dict, name: str, *, live: bool = False) -> dict:
    return next(s for s in view(raw, live=live)["stages"] if s["stage"] == name)


def _prep(media: str = "video", **over: str) -> dict:
    stages = {"tags": "tagged", "publish": "created"}
    if media == "video":
        stages |= {"segments": "segmented", "transcript": "transcribed"}
    stages["embeddings"] = "embedded"
    return {"path": "x", "media": media, "stages": {**stages, **over}}


def _tracker(kind: str, total: int = 3) -> tuple[StageTracker, list[dict]]:
    saved: list[dict] = []
    t = StageTracker(task_id="t1", title="Nov shoot", kind=kind, started_at=None, total=total,
                     done=0, persist=saved.append)  # fmt: skip
    return t, saved


def test_clean_prep_run_is_all_green() -> None:
    t, _ = _tracker("prep_assets")
    for i in range(3):
        t.begin_item(f"NAS/a{i}.mp4")
        t.enter("tags")
        t.enter("segments")
        t.end_item(f"NAS/a{i}.mp4", _prep(), done=i + 1)
    raw = t.finish("finished", "2026-11-30T12:00:00+00:00")
    assert _states(raw) == dict.fromkeys(STAGES, "ok")
    assert view(raw, live=False)["job"]["kind_label"] == "Fused prep"
    assert _stage(raw, "segments")["done_count"] == 3


def test_one_failed_embedding_is_partial_and_named() -> None:
    t, _ = _tracker("prep_assets")
    t.end_item("NAS/a.mp4", _prep(), done=1)
    t.end_item("NAS/b.mp4", _prep(embeddings="failed: embedding call failed"), done=1)
    t.end_item("NAS/c.mp4", _prep(), done=2)
    emb = _stage(t.raw(), "embeddings", live=True)
    assert emb["state"] == "partial" and emb["failed_count"] == 1 and emb["done_count"] == 2
    assert emb["last_error_item"] == "NAS/b.mp4" and "embedding call failed" in emb["last_error"]
    assert _states(t.raw())["tags"] == "ok"


def test_a_stage_failing_on_every_item_is_red() -> None:
    t, _ = _tracker("prep_assets")
    for i in range(3):
        t.end_item(f"NAS/{i}.mp4", _prep(embeddings="failed: model down"), done=0)
    assert _states(t.raw())["embeddings"] == "failed"
    # the current item just failed it after successes: red until a success
    t2, _ = _tracker("vision_tag")
    t2.end_item("a.png", {"tags": ["x"]}, done=1)
    t2.end_item("b.png", {"skipped": "unreadable file"}, done=2)
    assert _states(t2.raw(), live=True)["tags"] == "failed"
    t2.end_item("c.png", {"tags": ["y"]}, done=3)
    assert _states(t2.raw(), live=True)["tags"] == "partial"


def test_running_stage_and_single_kind_stages() -> None:
    t, _ = _tracker("embed_assets")
    t.begin_item("NAS/a.mp4")
    st = view(t.raw(), live=True)
    assert st["job"]["kind_label"] == "Embedding backfill"
    assert {s["stage"]: s["state"] for s in st["stages"]} == {
        "tags": "na", "segments": "na", "embeddings": "running", "transcript": "na"}  # fmt: skip
    assert [s["live"] for s in st["stages"]] == [False, False, True, False]
    t.end_item("NAS/a.mp4", {"outcome": "current"}, done=1)
    assert _stage(t.raw(), "embeddings")["skipped_count"] == 1
    assert _states(t.raw())["embeddings"] == "ok"


def test_segments_on_a_photo_only_folder_are_na() -> None:
    t, _ = _tracker("prep_assets")
    for i in range(3):
        t.end_item(f"NAS/{i}.png", _prep("image"), done=i + 1)
    s = _states(t.finish("finished", "2026-11-30T12:00:00+00:00"))
    assert s == {"tags": "ok", "segments": "na", "embeddings": "ok", "transcript": "na"}


def test_an_interrupted_run_shows_interrupted_not_running() -> None:
    t, saved = _tracker("vision_tag")
    t.begin_item("a.png")
    t.end_item("a.png", {"skipped": "unreadable"}, done=1)
    st = view(saved[-1], live=False)
    assert st["result"] == "interrupted" and st["current_item"] is None and not st["running"]
    assert st["stages"][0]["state"] == "failed"


def _bad_c(monkeypatch) -> None:
    real = VisionTag._ask

    def ask(self, spec, ctx, prompt, images):
        return "not json at all" if images and "c" in str(images[0]) else real(
            self, spec, ctx, prompt, images)  # fmt: skip

    monkeypatch.setattr(VisionTag, "_ask", ask)


def test_runner_feed_live_then_final_states_persist(make, library, tmp_path, monkeypatch) -> None:
    _bad_c(monkeypatch)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(library)], output=str(tmp_path / "tags.jsonl"))
    seen: list[dict] = []
    ollama.hook = lambda n: seen.append(runner.board.snapshot()["stages"])
    runner.tick()
    live = seen[0]
    assert live["running"] and live["job"]["kind"] == "vision_tag"
    assert live["job"]["kind_label"] == "Ingest — tagging" and live["job"]["total"] == 5
    assert live["current_item"]["stage"] == "tags" and live["stages"][0]["state"] == "running"
    assert runner.store.job("t1")["status"] == "retry_wait"  # c.png failed: retried later
    final = runner.board.snapshot()["stages"]
    assert not final["running"] and final["result"] == "failed, will retry"
    assert final["finished_at"]
    tags = final["stages"][0]
    assert tags["state"] == "partial" and tags["failed_count"] == 1 and tags["done_count"] == 4
    assert tags["last_error_item"].endswith("c.png")
    assert [s["state"] for s in final["stages"][1:]] == ["na", "na", "na"]
    # a restarted runner (same state dir) still shows the last run's lights
    runner.store.close()
    again, _, _ = make(bb=bb, ollama=ollama)
    assert again.board.snapshot()["stages"]["stages"][0]["state"] == "partial"


def test_gui_serves_the_pipeline_panel_from_fixture_state(make) -> None:
    runner, _, _ = make()
    t = StageTracker(task_id="t9", title="Nov shoot", kind="prep_assets", started_at=None,
                     total=4, done=2, publish=runner.board.set_stages)  # fmt: skip
    t.end_item("NAS/a.mp4", _prep(), done=1)
    t.end_item("NAS/b.mp4", _prep(embeddings="failed: model down"), done=2)
    t.begin_item("NAS/c.mp4")
    t.enter("segments")
    g = StatusGui(runner.board, host="127.0.0.1", port=0).start()
    try:
        st = json.loads(get(g, "/api/state")[1])["stages"]
        assert st["job"]["kind_label"] == "Fused prep" and st["job"]["done"] == 2
        assert [s["stage"] for s in st["stages"]] == list(STAGES)
        states = {s["stage"]: s["state"] for s in st["stages"]}
        assert states["segments"] == "running" and states["embeddings"] == "failed"
        assert states["tags"] == "ok" and states["transcript"] == "ok"
        page = get(g, "/")[1].decode()
        assert 'id="pipeline"' in page and 'id="pipe-lights"' in page and 'id="pipe-kind"' in page
        js = get(g, "/app.js")[1].decode()
        assert "renderStages(s.stages)" in js
        assert 'ok: "green", failed: "red", partial: "amber", running: "amber"' in js
    finally:
        g.close()


def test_a_missing_model_turns_the_stage_red_with_the_item(
    make, library, tmp_path, monkeypatch
) -> None:
    from ultron_worker.ollama import OllamaModelMissing

    def missing(self, spec, ctx, prompt, images):
        raise OllamaModelMissing("model 'muse-glimmer:30b' not found")

    monkeypatch.setattr(VisionTag, "_ask", missing)
    runner, bb, _ = make()
    bb.add("t1", inputs=[str(library)], output=str(tmp_path / "tags.jsonl"))
    runner.tick()
    final = runner.board.snapshot()["stages"]
    tags = final["stages"][0]
    assert final["result"] == "needs David"
    assert tags["state"] == "failed" and tags["failed_count"] == 1
    assert tags["last_error_item"].endswith("a.png") and "not found" in tags["last_error"]


def test_a_refused_clip_fails_a_clip_segment_item() -> None:
    t, _ = _tracker("clip_segment")
    t.end_item("NAS/a.mp4", {"kept": 1, "clips": [{"start": 0, "error": "backbone 422"}]}, done=1)
    seg = _stage(t.raw(), "segments")
    assert seg["state"] == "failed" and "backbone 422" in seg["last_error"]


def test_refused_clips_stay_red_on_resume_and_clear_once_published() -> None:
    t, _ = _tracker("prep_assets")
    refused = {**_prep(), "clips_refused": ["backbone 422: overlaps"]}
    t.seed({"k1": refused}, {"k1": "NAS/keynote.mp4"})
    seg = _stage(t.raw(), "segments")
    assert seg["state"] == "failed" and seg["last_error_item"] == "NAS/keynote.mp4"
    t2, _ = _tracker("clip_segment")
    t2.end_item("NAS/a.mp4", {"clips": [{"clip_id": "c1", "error": "backbone 422"}]}, done=1)
    assert _states(t2.raw())["segments"] == "ok"  # refused once, published since
