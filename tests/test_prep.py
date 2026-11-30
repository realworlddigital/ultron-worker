"""prep_assets: tags, segments and embeddings for a whole folder in one pass per asset."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from ultron_worker import embedding as emb
from ultron_worker.jobs import prep, vision
from ultron_worker.jobs.publish import asset_id
from ultron_worker.jobs.vision import VisionTag
from ultron_worker.ollama import OllamaError

from .conftest import PNG
from .test_segment import ROOT, Glimmer, _ffmpeg, videos  # noqa: F401 (fixture)

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg"
)
FOLDER = "Guild Hall/2026-11 prep"
ORGS = {f"{ROOT}/Guild Hall": "guild_hall"}
CAPTION, TAGS = "a builder at a workbench", ["workbench", "drill"]
MID = "nomic-embed-text:v1.5@0a109f422b47"


class PrepGlimmer(Glimmer):
    """Glimmer for all three prompts: tagging, segment verdicts, frame descriptions."""

    fail_embed = False

    def generate(self, model, prompt, *, images=None, json_format=False, options=None):
        if prompt.startswith("You are cataloging"):
            with self.lock:
                self.calls.append({"model": model, "images": [str(i) for i in images or []],
                                   "prompt": prompt})  # fmt: skip
            return json.dumps({"caption": CAPTION, "tags": TAGS})
        return super().generate(model, prompt, images=images, json_format=json_format,
                                options=options)  # fmt: skip

    def embed(self, model, texts):
        if self.fail_embed:
            raise OllamaError("embedding model crashed")
        return super().embed(model, texts)


@pytest.fixture(scope="session")
def long_take(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("long") / "keynote.mp4"
    _ffmpeg(out, 130, silences=[(24, 26), (50, 53), (80, 82), (110, 112)])
    return out


@pytest.fixture
def env(make, cfg, tmp_path, videos, long_take, monkeypatch):  # noqa: F811
    base = tmp_path / "nas" / ROOT
    folder = base / FOLDER
    folder.mkdir(parents=True)
    (folder / "bench.png").write_bytes(PNG)
    shutil.copyfile(videos["short.mp4"], folder / "short.mp4")
    shutil.copyfile(long_take, folder / "keynote.mp4")
    copies: Counter[str] = Counter()
    real_copy = VisionTag._copy

    def counted(self, path, local, ctx):
        copies[Path(path).name] += 1
        real_copy(self, path, local, ctx)
        if e.after_copy:
            e.after_copy(Path(path))

    monkeypatch.setattr(VisionTag, "_copy", counted)
    config = replace(cfg, media_roots=((ROOT, str(base)),))

    class Env:
        ollama = PrepGlimmer()
        runner, bb, _ = make(ollama=ollama, config=config)

        def run(self, tid="t1", *, status="done", model="muse-glimmer:30b", add=True,
                output=None, **params):  # fmt: skip
            out = output or tmp_path / "out" / f"{tid}.json"
            if add:
                self.bb.add(tid, kind="prep_assets", model=model, inputs=[f"{ROOT}/{FOLDER}"],
                            output=str(out), params={"orgs": ORGS, **params})  # fmt: skip
            self.runner.tick()
            assert self.bb.tasks[tid]["status"] == status, self.bb.events
            notes = [n["body"] for t, n in self.bb.notes if t == tid]
            report = json.loads(out.read_text()) if out.is_file() else None
            return (notes[-1] if notes else None), report

    e = Env()
    e.folder, e.copies, e.after_copy = folder, copies, None
    return e


def _assets(bb) -> dict[str, dict]:
    return {k: d["data"] for k, d in bb.assets.items() if not d["data"].get("parent_asset_id")}


def _clips(bb) -> dict[str, dict]:
    return {k: d["data"] for k, d in bb.assets.items() if d["data"].get("parent_asset_id")}


def _index(folder: Path) -> dict[str, dict]:
    lines = (folder / "tags.jsonl").read_text().splitlines()
    return {Path(r["relpath"]).name: r for r in map(json.loads, lines)}


def test_one_job_tags_segments_and_embeds_a_mixed_folder(env) -> None:
    note, report = env.run()
    index = _index(env.folder)
    assert set(index) == {"bench.png", "short.mp4", "keynote.mp4"}
    for rec in index.values():
        assert rec["caption"] == CAPTION and rec["tags"] == TAGS
        assert rec["content_hash"].startswith("sha256:") and rec["size_bytes"] > 0
    assets = _assets(env.bb)
    assert set(assets) == {asset_id(r["content_hash"]) for r in index.values()}
    for data in assets.values():
        assert data["tags"]["structured"]["caption"] == "a builder at a workbench"
        assert data["org"] == "guild_hall"
        e = data["embedding"]
        assert set(e) == {"model_id", "dims", "vector"} and e["model_id"] == MID
        assert e["dims"] == len(e["vector"]) == emb.DIMS == 768
    keynote = asset_id(index["keynote.mp4"]["content_hash"])
    clips = _clips(env.bb)
    assert clips and {c["parent_asset_id"] for c in clips.values()} == {keynote}
    for c in clips.values():
        assert c["tags"]["structured"]["caption"].startswith("presenter explains the build at")
        assert emb.valid(c["embedding"], MID)
    # one decode per asset: each video read off the share once, for every stage
    assert env.copies == {"short.mp4": 1, "keynote.mp4": 1}
    # the tagging frames are reused for the embedding's description: no second sample
    describes = [c for c in env.ollama.calls if c.get("prompt", "").startswith("These images")]
    tags = [c for c in env.ollama.calls if c.get("prompt", "").startswith("You are cataloging")]
    assert len(tags) == 3
    asset_describes = [c for c in describes if c["images"] in [t["images"] for t in tags]]
    assert len(asset_describes) == 3
    t = report["totals"]
    assert t["assets"] == 3 and t["tagged"] == 3 and t["published"] == 3
    assert t["segmented"] == 1 and t["short"] == 1 and t["clips"] == len(clips)
    assert t["embedded"] == 3 and t["skipped"] == 0 and t["failed"] == 0
    by_name = {Path(a["path"]).name: a["stages"] for a in report["assets"]}
    assert by_name["short.mp4"]["segments"] == "short"
    assert "segments" not in by_name["bench.png"]
    assert note.startswith(
        f"Ultron finished: Prepped 3 asset(s) in one pass: tagged 3 (0 already), segmented 1 into "
        f"{len(clips)} clip(s) (0 already, 1 under 120s), embedded 3 (0 already current; {MID}, "
        "768 dims), 0 skipped, 0 failed"
    )
    toc = env.folder.parents[1] / "_index" / "catalog.jsonl"
    assert FOLDER in toc.read_text()


def test_rerun_over_a_finished_folder_is_a_no_op(env) -> None:
    env.run()
    before = json.loads(json.dumps(env.bb.assets))
    calls, copies = len(env.ollama.calls), dict(env.copies)
    index = (env.folder / "tags.jsonl").read_text()
    _, report = env.run("t2")
    assert env.bb.assets == before  # no write
    assert len(env.ollama.calls) == calls  # no model call
    assert dict(env.copies) == copies  # no decode
    assert (env.folder / "tags.jsonl").read_text() == index
    t = report["totals"]
    assert t["tagged"] == 0 and t["tags_current"] == 3 and t["published"] == 0
    assert t["segmented"] == 0 and t["segments_current"] == 1
    assert t["embedded"] == 0 and t["embeddings_current"] == 3


def test_an_embedding_failure_still_lands_tags_and_segments(env) -> None:
    env.ollama.fail_embed = True
    _, report = env.run(status="in_progress")  # retry_wait: the failed stage is retried
    assert len(_assets(env.bb)) == 3 and _clips(env.bb)
    assert all(not d["data"].get("embedding") for d in env.bb.assets.values())
    assert all(a["stages"]["tags"] == "tagged" for a in report["assets"])
    keynote = next(a for a in report["assets"] if a["path"].endswith("keynote.mp4"))
    assert keynote["stages"]["segments"] == "segmented"
    assert keynote["stages"]["embeddings"].startswith("failed: embedding call failed")
    assert report["totals"]["failed"] == 3
    env.runner.flush_outbox()
    retries = [e for e in env.bb.events if "retry" in str(e.get("action"))]
    assert retries and "embeddings: embedding call failed" in json.dumps(retries)
    # the retry runs only the failed stage
    env.ollama.fail_embed = False

    def tagging() -> int:
        return len([c for c in env.ollama.calls if c.get("prompt", "").startswith("You are")])

    before = tagging()
    _, report = env.run(add=False)
    assert all(emb.valid(d["data"]["embedding"], MID) for d in env.bb.assets.values())
    assert tagging() == before
    assert report["totals"]["embedded"] == 3 and report["totals"]["failed"] == 0


def test_a_bad_asset_never_stalls_the_folder(env) -> None:
    (env.folder / "broken.mp4").write_bytes(b"not a video")
    note, report = env.run()
    broken = next(a for a in report["assets"] if a["path"].endswith("broken.mp4"))
    assert broken["stages"]["tags"].startswith("skipped:")
    assert report["totals"]["embedded"] == 3 and report["totals"]["skipped"] == 1
    assert "broken.mp4" in note and "skipped" in _index(env.folder)["broken.mp4"]


def test_embedding_model_is_refused_as_job_model(env) -> None:
    note, _ = env.run(status="needs_david", model="nomic-embed-text:v1.5")
    assert "job.model is the frame describer" in json.dumps(env.bb.events)


def test_unmapped_footage_is_tagged_but_held_from_the_catalog(env) -> None:
    _, report = env.run(orgs={})
    assert not env.bb.assets
    assert set(_index(env.folder)) == {"bench.png", "short.mp4", "keynote.mp4"}
    assert all(a["stages"]["publish"].startswith("held: org") for a in report["assets"])
    assert report["totals"]["skipped"] == 3


def test_a_video_replaced_after_its_prefetch_is_read_again(env) -> None:
    def replace_once(path: Path) -> None:
        if path.name == "keynote.mp4" and threading.current_thread().name.endswith("prefetch"):
            env.after_copy = None
            with path.open("ab") as fh:
                fh.write(b"\0" * 64)  # the take is replaced after the prefetch read it

    env.after_copy = replace_once
    env.run()
    assert env.copies["keynote.mp4"] == 2  # the stale prefetch is never used
    rec = _index(env.folder)["keynote.mp4"]
    data = (env.folder / "keynote.mp4").read_bytes()
    assert rec["content_hash"] == "sha256:" + hashlib.sha256(data).hexdigest()
    assert rec["size_bytes"] == len(data)


def test_the_folder_index_registered_in_the_toc_is_kept(env) -> None:
    base = env.folder.parents[1]
    (base / "_index").mkdir()
    toc = {"root": ROOT, "folder": FOLDER, "index": f"{FOLDER}/cape.json"}
    (base / "_index" / "catalog.jsonl").write_text(json.dumps(toc) + "\n")
    png = env.folder / "bench.png"
    old = {
        "root": ROOT,
        "relpath": f"{FOLDER}/bench.png",
        "media": "image",
        "caption": "old",
        "tags": ["bench"],
        "size_bytes": png.stat().st_size,
        "mtime": png.stat().st_mtime,
    }
    (env.folder / "cape.json").write_text(json.dumps({"items": [old]}))
    env.run("t0", status="needs_david", output=env.folder / "cape.json")
    assert "not a prep_assets report" in json.dumps(env.bb.events)
    _, report = env.run()
    assert not (env.folder / "tags.jsonl").exists()
    items = {
        Path(r["relpath"]).name: r
        for r in json.loads((env.folder / "cape.json").read_text())["items"]
    }
    assert set(items) == {"bench.png", "short.mp4", "keynote.mp4"}
    assert items["bench.png"]["caption"] == "old"  # unchanged since tagged: not re-tagged
    assert report["totals"]["tags_current"] == 1 and report["totals"]["tagged"] == 2


def test_a_linked_index_outside_the_allowed_roots_is_refused(env, tmp_path_factory) -> None:
    outside = tmp_path_factory.mktemp("private") / "tags.jsonl"
    private = json.dumps({"root": ROOT, "relpath": "x.png", "caption": "secret", "tags": ["x"]})
    outside.write_text(private + "\n")
    (env.folder / "tags.jsonl").symlink_to(outside)
    env.run(status="needs_david")
    assert "outside runner.allowed_roots" in json.dumps(env.bb.events)
    assert outside.read_text() == private + "\n"  # never read into, nor written from, the job
    assert not (env.folder.parents[1] / "_index").exists()


def test_a_cancel_keeps_the_tags_written_so_far(env) -> None:
    fired: list[int] = []

    def hook(i: int, call: dict) -> None:
        if not fired and call["prompt"].startswith("These images are frames"):
            fired.append(i)  # bench.png (the first asset) is being embedded
            env.runner.act("cancel", "t1")

    env.ollama.hook = hook
    env.run(status="in_progress")  # halted at 1/3; the next tick closes the card
    assert fired and set(_index(env.folder)) == {"bench.png"}
    assert _index(env.folder)["bench.png"]["caption"] == CAPTION
    assert not list((env.runner.cfg.state_dir / "jobs" / "t1").glob("frames/*"))  # no prefetch left


def test_a_stop_kills_the_next_videos_prefetch_copy(env, monkeypatch) -> None:
    trickle = (
        "import sys, time\n"
        "open(sys.argv[2], 'wb')\n"
        "while True:\n"
        "    print(0, flush=True)\n"
        "    time.sleep(0.05)\n"
    )
    monkeypatch.setattr(vision, "COPY_SCRIPT", trickle)  # a copy that never ends but moves
    monkeypatch.setattr(prep, "PREFETCH_ORPHAN_SECONDS", 0.5)
    fired: list[int] = []

    def hook(i: int, call: dict) -> None:
        if not fired and call["prompt"].startswith("These images are frames"):
            fired.append(i)  # bench.png is being embedded; the next video is prefetched
            env.runner.act("stop", "t1")

    env.ollama.hook = hook
    env.run(status="in_progress")
    assert fired and sum(env.copies.values()) == 1  # only the next video, by the prefetch
    prefetch = [t for t in threading.enumerate() if t.name == "ultron-prep-prefetch"]
    for t in prefetch:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in prefetch)  # the halted run's copy doesn't outlive it


def test_the_inbox_watchers_folder_is_refused(env) -> None:
    base = env.folder.parents[1]
    (base / "_index").mkdir()
    toc = {"root": ROOT, "folder": FOLDER, "index": "_index/inbox-tags.jsonl"}
    (base / "_index" / "catalog.jsonl").write_text(json.dumps(toc) + "\n")
    (base / "_index" / "inbox-tags.jsonl").write_text("")
    env.run(status="needs_david")
    assert "generated index" in json.dumps(env.bb.events)
    assert not (env.folder / "tags.jsonl").exists() and not env.bb.assets
    assert (base / "_index" / "catalog.jsonl").read_text() == json.dumps(toc) + "\n"


def test_an_allowlist_without_the_roots_catalog_still_preps(env, cfg) -> None:
    env.runner.cfg = replace(
        env.runner.cfg, allowed_roots=(env.folder, cfg.allowed_roots[0] / "out")
    )
    _, report = env.run(orgs={})  # no TOC entry can be written either: noted, not fatal
    assert set(_index(env.folder)) == {"bench.png", "short.mp4", "keynote.mp4"}
    assert report["totals"]["assets"] == 3


def test_a_catalog_linked_out_of_the_roots_is_refused(env, tmp_path_factory) -> None:
    outside = tmp_path_factory.mktemp("elsewhere") / "catalog.jsonl"
    outside.write_text(json.dumps({"root": ROOT, "folder": "x", "index": "x/tags.jsonl"}) + "\n")
    (env.folder.parents[1] / "_index").mkdir()
    (env.folder.parents[1] / "_index" / "catalog.jsonl").symlink_to(outside)
    env.run(status="needs_david")
    assert "outside runner.allowed_roots" in json.dumps(env.bb.events)
    assert not (env.folder / "tags.jsonl").exists()


def test_the_report_never_replaces_another_file(env) -> None:
    index = env.folder / "cape.json"
    index.write_text(json.dumps({"items": []}))
    env.run(status="needs_david", output=index)
    assert "is not a prep_assets report" in json.dumps(env.bb.events)
    assert index.read_text() == json.dumps({"items": []})
    env.run("t2")
    env.run("t3", output=env.runner.cfg.allowed_roots[0] / "out" / "t2.json")  # its own: rewritten


def test_a_vision_tag_index_kept_under_index_is_used(env) -> None:
    base = env.folder.parents[1]
    (base / "_index").mkdir()
    toc = {"root": ROOT, "folder": FOLDER, "index": "_index/prep-folder.jsonl"}
    (base / "_index" / "catalog.jsonl").write_text(json.dumps(toc) + "\n")
    env.run()
    lines = (base / "_index" / "prep-folder.jsonl").read_text().splitlines()
    assert {Path(json.loads(r)["relpath"]).name for r in lines} == {
        "bench.png",
        "short.mp4",
        "keynote.mp4",
    }
    assert not (env.folder / "tags.jsonl").exists()


def test_stage_lights_name_a_failing_embedding(env) -> None:
    env.ollama.fail_embed = True
    env.run(status="in_progress")
    st = env.runner.board.snapshot()["stages"]
    assert st["job"]["kind_label"] == "Fused prep" and not st["running"]
    by = {s["stage"]: s for s in st["stages"]}
    assert by["tags"]["state"] == "ok" and by["tags"]["done_count"] == 3
    assert by["segments"]["state"] == "ok"  # one segmented, one short (skipped), image: n/a
    assert by["segments"]["done_count"] + by["segments"]["skipped_count"] == 2
    assert by["embeddings"]["state"] == "failed" and by["embeddings"]["failed_count"] == 3
    assert by["embeddings"]["last_error_item"].startswith(ROOT)
    assert by["transcript"]["state"] == "na"  # no transcription model configured


def test_stage_lights_photo_only_folder_has_no_segments(env) -> None:
    for name in ("short.mp4", "keynote.mp4"):
        (env.folder / name).unlink()
    env.run()
    st = env.runner.board.snapshot()["stages"]
    states = {s["stage"]: s["state"] for s in st["stages"]}
    assert states == {"tags": "ok", "segments": "na", "embeddings": "ok", "transcript": "na"}


def test_stage_lights_show_clips_the_catalog_refused(env, monkeypatch) -> None:
    from ultron_worker.backbone import BackboneError

    def refuse(body):
        raise BackboneError(422, "clip range overlaps an existing clip")

    monkeypatch.setattr(env.bb, "put_media_clip", refuse)
    env.run()
    by = {s["stage"]: s for s in env.runner.board.snapshot()["stages"]["stages"]}
    seg = by["segments"]
    assert seg["state"] == "failed" and seg["failed_count"] == 1
    assert seg["last_error_item"].endswith("keynote.mp4") and "refused" in seg["last_error"]
    assert by["tags"]["state"] == "ok"
