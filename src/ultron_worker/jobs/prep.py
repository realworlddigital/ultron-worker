"""prep_assets: one pass per asset - tags, segments, embeddings (and optionally a transcript).

The three media-prep kinds (``vision_tag``, ``clip_segment``, ``embed_assets``) each read,
decode and frame-sample the same files off the share. This kind visits every image/video in
its input folders once, in one work item per asset:

1. **decode once**: a video is copied into the item's scratch dir in one sequential read (the
   next video's copy is prefetched on a background thread while this one is on the GPU) and
   every stage samples from that local copy; the frames sampled for tagging are reused for the
   embedding's frame description;
2. **tags** (vision_tag): caption + tags into the folder's ``tags.jsonl`` index (same record,
   stamps and TOC as vision_tag), then the asset is hashed, probed and upserted as its
   ``record.media_asset`` exactly as catalog_publish does (org from ``params.org``/``orgs``);
3. **segments** (clip_segment): videos longer than ``params.segment_min_sec`` (120 s) are cut
   into range-tagged clip records from the same local copy; ``params.segment`` carries
   clip_segment's own params;
4. **transcript** (``params.transcribe``, off by default): local Whisper on the local copy;
5. **embeddings** (embed_assets): the asset and its clips in the catalog's one space
   (``nomic-embed-text:v1.5``, 768 dims, ``{model_id, dims, vector}``).

Every stage whose output already exists is skipped (an unchanged tagged index record, an
unchanged published record, a finished segmentation state, a current embedding), so a re-run
over a finished folder makes no model call and no write. A stage failure is recorded on the
asset and never stops the later stages that don't depend on it, nor the folder; an asset with
a failed stage is retried from the runner's checkpoint on the next attempt (done stages skip).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import embedding as emb
from ..catalog import (
    CATALOG_DIR,
    TOC_NAME,
    file_stamp,
    has_stamp,
    stamp_matches,
    update_catalog,
)
from ..inbox import INDEX_NAME as INBOX_INDEX
from ..inbox import sha256
from ..media import MediaRoots, is_absolute, load_index, read_index
from . import register
from .base import (
    SCRATCH_DIR,
    CopyFailed,
    ItemFailed,
    ItemRetry,
    JobContext,
    JobError,
    JobKind,
    JobSpec,
    JobStopped,
    Output,
    WorkItem,
    atomic_write_text,
    file_key,
    iter_files,
    write_records,
)
from .embed import CLIP_FIELDS_FROM_PARENT, describer, write
from .publish import (
    BACKBONE_ORGS,
    _asset,
    _content_hash,
    _now,
    _org_for,
    _orgs,
    _probe,
    _same,
    _technical,
    _upsert,
)
from .segment import STATE_DIR, _load_state, _read, _save_state, _settings, _window, segment_parent
from .segment import _frames as range_frames
from .transcribe import available, catalog_transcript
from .vision import (
    IMAGE_EXTS,
    PROMPT,
    REPAIR,
    VIDEO_EXTS,
    TagParseError,
    VisionTag,
    _failed,
    _location,
    is_tag_record,
    parse_tags,
)

INDEX_NAME = "tags.jsonl"
SEGMENT_MIN_SEC = 120.0
TRANSCRIPTION_MODEL = "large-v3"
NAMED_MAX = 20
STAGES = ("tags", "publish", "segments", "transcript", "embeddings")
KNOWN, NEXT, PREFETCH = "prep.known", "prep.next", "prep.prefetch"
BETWEEN = "prep.between"  # when the last item returned; None while one is running
# A prefetch nobody claims this long after an item returned belongs to a halted run (a stop or
# pause ends the run at the item boundary without telling the kind): its copy is killed.
PREFETCH_ORPHAN_SECONDS = 60.0


class _LocalCopy(VisionTag):
    """vision_tag's frame sampler over a local copy that is already in the scratch dir."""

    def _copy(self, path: Path, local: Path, ctx: JobContext) -> None:
        if not local.is_file():
            super()._copy(path, local, ctx)


def _scratch(ctx: JobContext, key: str) -> Path:
    return ctx.work_dir / SCRATCH_DIR / hashlib.sha1(key.encode()).hexdigest()[:16]


class _Decoded:
    """One asset's bytes as every stage sees them: the local copy (made once, or taken from
    the prefetch), and the last frame sample (reused when a stage asks for the same count)."""

    def __init__(
        self, path: Path, media: str, scratch: Path, key: str, stamp: dict[str, Any],
        ctx: JobContext,
    ) -> None:  # fmt: skip
        self.path, self.media, self.scratch, self.key, self.ctx = path, media, scratch, key, ctx
        self.stamp = stamp  # the file as this item stat-ed it: a prefetch of other bytes is unused
        self._local: Path | None = None
        self._frames: tuple[int, list[Path]] | None = None

    def local(self) -> Path:
        if self.media != "video":
            return self.path
        if self._local is None:
            self.scratch.mkdir(parents=True, exist_ok=True)
            local = self.scratch / f"source{self.path.suffix.lower()}"
            pending = self.ctx.cache.get(PREFETCH, {}).pop(self.key, None)
            if pending is not None:
                with self.ctx.phase("prefetch_wait"):
                    pending[0].join()
            fresh = pending and pending[1].get("ok") and pending[1].get("stamp") == self.stamp
            if not (fresh and local.is_file()):
                try:
                    local.unlink(missing_ok=True)
                except OSError as exc:  # still held open (Windows) by a copy that hasn't died
                    raise CopyFailed(f"copy to scratch failed: stale scratch copy: {exc}") from exc
                with self.ctx.phase("copy"):
                    VisionTag()._copy(self.path, local, self.ctx)
            self._local = local
        return self._local

    def copied(self) -> Path | None:
        return self._local

    def frames(self, n: int) -> list[Path]:
        if self._frames and self._frames[0] == n:
            return self._frames[1]
        if self.media == "video":
            local = self.local()
            assert local.parent == self.scratch
            with self.ctx.phase("frames"):
                shots = _LocalCopy()._frames(self.path, self.scratch, n, self.ctx)
        else:
            with self.ctx.phase("image"):
                shots = [VisionTag()._image(self.path, self.scratch)]
        self._frames = (n, shots)
        return shots

    def drop_prefetch(self) -> None:
        pending = self.ctx.cache.get(PREFETCH, {}).pop(self.key, None)
        if pending is not None:
            pending[0].join()


def _int(spec: JobSpec, key: str, default: int, lo: int, hi: int) -> int:
    n = spec.params.get(key, default)
    if isinstance(n, bool) or not isinstance(n, int) or not lo <= n <= hi:
        raise JobError(f"params.{key} must be an integer {lo}-{hi}")
    return n


def _threshold(spec: JobSpec) -> float:
    v = spec.params.get("segment_min_sec", SEGMENT_MIN_SEC)
    if isinstance(v, bool) or not isinstance(v, int | float) or v <= 0:
        raise JobError("params.segment_min_sec must be a positive number of seconds")
    return float(v)


def _segment_spec(spec: JobSpec) -> JobSpec:
    sub = spec.params.get("segment") or {}
    if not isinstance(sub, dict):
        raise JobError("params.segment must be an object (clip_segment's params)")
    # clips are embedded by this kind's embeddings stage, so an embedding failure never
    # costs the segmentation
    return replace(spec, model=describer(spec), params={**sub, "embed": False})


def _transcription(spec: JobSpec) -> str | None:
    on = spec.params.get("transcribe", False)
    if not isinstance(on, bool):
        raise JobError("params.transcribe must be true or false")
    if not on:
        return None
    model = spec.params.get("transcription_model", TRANSCRIPTION_MODEL)
    if not isinstance(model, str) or not model.strip() or len(model) > 85:
        raise JobError("params.transcription_model must be a non-empty Whisper model name")
    return model


class PrepAssets(JobKind):
    name = "prep_assets"
    needs_model = False  # job.model is the frame describer: Glimmer by default

    # ---- spec --------------------------------------------------------------------
    def validate(self, spec: JobSpec, ctx: JobContext) -> None:
        out = ctx.allowed(spec.output, what="output target")
        if out.suffix.lower() != ".json" or out.is_dir():
            raise JobError(f"output target {str(out)!r} must be a .json report file")
        if out.name == INDEX_NAME or out.parent.name == CATALOG_DIR:
            raise JobError(f"output target {str(out)!r} would overwrite a catalog file")
        if out.is_file() and not _prep_report(out):
            raise JobError(f"output target {str(out)!r} exists and is not a prep_assets report")
        for raw in spec.inputs:
            p = ctx.allowed(raw, what="input")
            if not p.is_dir():
                raise JobError(f"input {raw!r} is not a folder")
            if ctx.media_roots.relativize(p) is None:
                raise JobError(f"input {raw!r} is not under a named media root")
        _orgs(spec, ctx)
        describer(spec)
        _window(_segment_spec(spec))
        _threshold(spec)
        _int(spec, "video_frames", 4, 1, 16)
        _int(spec, "embed_frames", emb.FRAMES, 0, emb.FRAMES_MAX)
        if _transcription(spec) and not available():
            raise JobError("install ultron-worker[transcribe] to enable params.transcribe")
        if getattr(ctx, "backbone", None) is None:
            raise JobError("prep_assets needs the runner's backbone client")

    def plan(self, spec: JobSpec, ctx: JobContext) -> list[WorkItem]:
        roots: MediaRoots = ctx.media_roots
        orgs = _orgs(spec, ctx)
        exts = IMAGE_EXTS | VIDEO_EXTS
        recursive = bool(spec.params.get("recursive", True))
        known: dict[tuple[str, str], dict[str, Any]] = {}
        items: list[WorkItem] = []
        seen: set[str] = set()
        for raw in spec.inputs:
            folder = ctx.allowed(raw, what="input")
            root, rel = roots.relativize(folder)  # type: ignore[misc]
            label = f"{root}/{rel}" if rel else root
            index = _folder_index(root, rel, folder, ctx)
            if _same(index) == _same(ctx.allowed(spec.output, what="output target")):
                raise JobError(f"output target {spec.output!r} is a folder index it would replace")
            if index.is_file():
                try:
                    recs = load_index(index, roots)
                except (OSError, ValueError) as exc:
                    raise JobError(f"index {str(index)!r} can't be read: {exc}") from exc
                for rec in recs:
                    if "root" in rec and is_tag_record(rec) and "skipped" not in rec:
                        known[roots.identity(rec)] = rec
            for f in iter_files([raw], ctx, exts, recursive=recursive):
                if file_key(f) in seen:
                    continue
                seen.add(file_key(f))
                where = roots.relativize(f)
                if where is None:
                    continue
                rec = {"root": where[0], "relpath": where[1]}
                items.append(
                    WorkItem(
                        key=file_key(f),
                        label=f"{where[0]}/{where[1]}",
                        payload={
                            "path": str(f),
                            "media": "video" if f.suffix.lower() in VIDEO_EXTS else "image",
                            "record": rec,
                            "folder": label,
                            "folder_path": str(folder),
                            "index": str(index),
                            "org": _org_for(rec, orgs, roots),
                        },
                    )
                )
        ctx.cache[KNOWN] = known
        ctx.cache[NEXT] = {a.key: b for a, b in zip(items, items[1:], strict=False)}
        ctx.cache[PREFETCH] = {}
        return items

    # ---- one asset ---------------------------------------------------------------
    def run_item(self, item: WorkItem, spec: JobSpec, ctx: JobContext) -> dict[str, Any]:
        p = item.payload
        path = Path(p["path"])
        try:
            stamp = file_stamp(path)  # before reading: a changed file is prepped again
        except OSError as exc:
            raise ItemFailed(f"unreadable file: {exc}") from exc
        ctx.cache[BETWEEN] = None
        self._prefetch_next(item, spec, ctx)
        scratch = _scratch(ctx, item.key)
        dec = _Decoded(path, p["media"], scratch, item.key, stamp, ctx)
        res: dict[str, Any] = {"path": item.label, "folder": p["folder"], "media": p["media"]}
        stages: dict[str, str] = {}
        retry: list[str] = []

        def stage(name: str, fn: Callable[[], str]) -> bool:
            ctx.enter_stage(name)
            try:
                stages[name] = fn()
            except emb.Held as exc:
                stages[name] = f"held: {exc}"
            except ItemRetry as exc:
                stages[name] = f"failed: {exc}"
                retry.append(f"{name}: {exc}")
            except ItemFailed as exc:
                stages[name] = f"skipped: {exc}"
            ok = stages[name].split(":")[0] not in ("held", "failed", "skipped")
            if ok:
                ctx.count(f"{name} {stages[name]}", 1)
            return ok

        try:
            ctx.enter_stage("tags")
            rec, tagged = self._tags(item, spec, ctx, dec, stamp)
            stages["tags"] = tagged
            res["index_record"] = rec
            if "failed" in rec:
                retry.append(f"tags: {rec['failed']}")
            if tagged not in ("tagged", "current"):
                return self._done(res, stages, retry)
            ctx.count(f"tags {tagged}", 1)
            pub: dict[str, Any] = {}
            if not stage("publish", lambda: self._publish(p, rec, path, stamp, dec, ctx, pub)):
                return self._done(res, stages, retry)
            aid = res["asset_id"] = pub["asset_id"]
            clips: list[dict[str, Any]] = []
            refused: list[str] = []
            if p["media"] == "video":
                stage("segments", lambda: self._segments(aid, rec, stamp, spec, ctx, dec, clips,
                                                         refused))  # fmt: skip
                res["clips"] = len(clips)
                if refused:
                    res["clips_refused"] = refused  # kept clips the catalog didn't take
                if model := _transcription(spec):
                    stage("transcript", lambda: self._transcript(aid, model, path, stamp, dec, ctx))
            stage("embeddings", lambda: self._embeddings(aid, clips, spec, ctx, dec))
            return self._done(res, stages, retry)
        finally:
            dec.drop_prefetch()
            shutil.rmtree(scratch, ignore_errors=True)
            ctx.cache[BETWEEN] = time.monotonic()

    def _done(
        self, res: dict[str, Any], stages: dict[str, str], retry: list[str]
    ) -> dict[str, Any]:
        res["stages"] = stages
        if retry:
            res["failed"] = "; ".join(retry)  # retried on the next attempt; done stages skip
        return res

    # ---- stage A: tags (vision_tag) + the record (catalog_publish) -----------------------
    def _tags(
        self, item: WorkItem, spec: JobSpec, ctx: JobContext, dec: _Decoded, stamp: dict[str, Any]
    ) -> tuple[dict[str, Any], str]:
        known = self._known(item, ctx)
        if known is not None:
            if has_stamp(known) and stamp_matches(known, stamp):
                return {**known, "path": str(dec.path)}, "current"
            if not has_stamp(known):  # written before stamps existed: trusted once, backfilled
                return {**known, **stamp, "path": str(dec.path)}, "current"
        loc = {**_location(dec.path, ctx), "media": dec.media}
        max_tags = int(spec.params.get("max_tags", 25))
        prompt = str(spec.params.get("prompt") or PROMPT).format(max_tags=max_tags)
        tag_spec = replace(spec, model=describer(spec))
        tagger = VisionTag()
        try:
            n = _int(spec, "video_frames", 4, 1, 16)
            images = dec.frames(n)
            raw = tagger._ask(tag_spec, ctx, prompt, images)
            try:
                caption, tags = parse_tags(raw, max_tags)
            except TagParseError as first:
                previous = json.dumps(" ".join(raw.split())[:200])
                raw = tagger._ask(
                    tag_spec, ctx, prompt + REPAIR.format(reason=first, previous=previous), images
                )
                try:
                    caption, tags = parse_tags(raw, max_tags)
                except TagParseError as exc:
                    raise ItemRetry(
                        f"unusable model reply after a repair re-ask: {first}; then {exc}"
                    ) from exc
        except ItemRetry as exc:
            return {**loc, "failed": str(exc)}, f"failed: {exc}"
        except ItemFailed as exc:
            return {**loc, "skipped": str(exc)}, f"skipped: {exc}"
        rec = {**loc, "caption": caption, "tags": tags}
        if dec.media == "video":
            rec["frames"] = len(images)
            rec["frame_timeouts"] = ctx.timing.counts.get("frame_timeouts", 0)
        return {**rec, **stamp}, "tagged"

    def _known(self, item: WorkItem, ctx: JobContext) -> dict[str, Any] | None:
        return ctx.cache.get(KNOWN, {}).get(ctx.media_roots.identity(item.payload["record"]))

    def _publish(
        self, p: dict[str, Any], rec: dict[str, Any], path: Path, stamp: dict[str, Any],
        dec: _Decoded, ctx: JobContext, out: dict[str, Any],
    ) -> str:  # fmt: skip
        content_hash = _content_hash(rec)
        if content_hash is None:
            with ctx.phase("hash"):
                digest = sha256(dec.copied() or path, ctx.stop)  # the local copy if made
            if digest is None:
                raise JobStopped
            content_hash = rec["content_hash"] = f"sha256:{digest}"
        technical = _technical(rec)
        if technical is None:
            with ctx.phase("ffprobe"):
                technical, probed = _probe(dec.copied() or path)
            if probed:
                rec["technical"] = dict(technical)
        technical.setdefault("size_bytes", stamp["size_bytes"])
        org = p["org"]
        if org not in BACKBONE_ORGS:
            raise emb.Held(f"org {org!r} is not a backbone org; supply params.orgs")
        body = _asset(rec, path, content_hash, technical, org, ctx)
        got = _upsert(body, ctx, path, stamp, None)
        out.update(got)
        return "current" if got["outcome"] == "skipped" else str(got["outcome"])

    # ---- stage B: segments (clip_segment) ------------------------------------------------
    def _segments(
        self, aid: str, rec: dict[str, Any], stamp: dict[str, Any], spec: JobSpec,
        ctx: JobContext, dec: _Decoded, clips: list[dict[str, Any]], refused: list[str],
    ) -> str:  # fmt: skip
        duration = (rec.get("technical") or _technical(rec) or {}).get("duration_sec")
        if not isinstance(duration, int | float) or duration <= 0:
            raise ItemFailed("no duration: ffprobe could not read the video")
        if duration <= _threshold(spec):
            return "short"
        seg_spec = _segment_spec(spec)
        win = _window(seg_spec)
        settings = _settings(seg_spec, win)
        own = ctx.work_dir / STATE_DIR / f"{aid}.json"
        best = None
        for f in sorted(ctx.work_dir.parent.glob(f"*/{STATE_DIR}/{aid}.json")):
            state = _load_state(f, stamp, settings)
            if state.get("segments") is None:
                continue
            if _complete(state):
                clips.extend(_kept(state))
                return "current"
            best = best or state
        if best is not None and not own.is_file():
            _save_state(own, best)  # resume where an earlier run stopped
        parent = _read(ctx, aid)
        if parent is None:
            raise ItemFailed(f"{aid} is not in the catalog")
        pdata = parent.get("data") or {}
        if pdata.get("kind") != "video":
            raise ItemFailed(f"{aid} is a {pdata.get('kind')}, not a video")
        got = segment_parent({}, aid, pdata, stamp, float(duration), seg_spec, ctx, win,
                             dec.local, dec.scratch / "segments", own)  # fmt: skip
        clips.extend(c for c in got.get("clips", []) if c.get("clip_id"))
        refused.extend(
            str(c["error"])[:200]
            for c in got.get("clips", [])
            if c.get("error") and not c.get("clip_id")
        )
        return "segmented"

    # ---- optional stage: transcript --------------------------------------------------------
    def _transcript(
        self, aid: str, model: str, path: Path, stamp: dict[str, Any], dec: _Decoded,
        ctx: JobContext,
    ) -> str:  # fmt: skip
        doc = _read(ctx, aid)
        data = (doc or {}).get("data") or {}
        if data.get("transcript") is not None:
            return "current"
        transcript = catalog_transcript(dec.local(), model, ctx)
        if stamp != file_stamp(path):
            raise ItemFailed("file changed during transcription; it is prepped again next run")
        data = ((_read(ctx, aid) or {}).get("data")) or data  # decoding may take minutes
        body = {k: v for k, v in data.items() if k != "rights_review"}
        body["transcript"] = transcript
        write(ctx, body, False)
        return "transcribed"

    # ---- stage C: embeddings (embed_assets) ------------------------------------------------
    def _embeddings(
        self, aid: str, clips: list[dict[str, Any]], spec: JobSpec, ctx: JobContext,
        dec: _Decoded,
    ) -> str:  # fmt: skip
        n = _int(spec, "embed_frames", emb.FRAMES, 0, emb.FRAMES_MAX)
        model = describer(spec)
        outcomes: list[str] = []
        targets: list[tuple[str, Any]] = [(aid, None), *((c["clip_id"], c) for c in clips)]
        for rid, clip in targets:
            doc = _read(ctx, rid)
            if doc is None:
                if clip is None:
                    raise ItemFailed(f"{rid} is not in the catalog")
                continue
            data = doc.get("data") or {}
            frames: Callable[[], list[Path]] | None = None
            if emb.frames_for(data.get("kind")) and n:
                if clip is None:
                    frames = lambda: dec.frames(n)  # noqa: E731 (the tagging sample, reused)
                else:
                    where = dec.scratch / f"embed_{float(clip['start']):.2f}"
                    frames = lambda c=clip, w=where: range_frames(dec.local(), c, w, n, ctx)  # noqa: E731
            try:
                got = emb.ensure(ctx, rid, data, frames, describer=model, n_frames=n)
            except emb.Held:
                if clip is None:
                    raise
                outcomes.append("held")
                continue
            if got["outcome"] == "current":
                outcomes.append("current")
                continue
            body = {k: v for k, v in data.items() if k != "rights_review"}
            if clip is not None:
                body = {k: v for k, v in body.items() if k not in CLIP_FIELDS_FROM_PARENT}
            body["embedding"] = got["embedding"]
            write(ctx, body, clip is not None)
            emb.remember(ctx, rid, got["stamp"])
            outcomes.append("embedded")
        return "embedded" if "embedded" in outcomes else "current"

    # ---- prefetch: the next video's copy while this one is on the GPU ------------------------
    def _prefetch_next(self, item: WorkItem, spec: JobSpec, ctx: JobContext) -> None:
        if not spec.params.get("prefetch", True):
            return
        nxt: WorkItem | None = ctx.cache.get(NEXT, {}).get(item.key)
        pending = ctx.cache.setdefault(PREFETCH, {})
        if nxt is None or nxt.payload["media"] != "video" or nxt.key in pending:
            return
        path = Path(nxt.payload["path"])
        known = self._known(nxt, ctx)
        if known is not None:
            try:
                if not has_stamp(known) or stamp_matches(known, file_stamp(path)):
                    return  # tagged and unchanged: it may need no decode at all
            except OSError:
                return
        scratch = _scratch(ctx, nxt.key)
        local = scratch / f"source{path.suffix.lower()}"
        box: dict[str, Any] = {}

        def run() -> None:
            try:
                box["stamp"] = file_stamp(path)  # before reading, as the item's own stat
                scratch.mkdir(parents=True, exist_ok=True)
                VisionTag()._copy(path, local, replace(ctx, stop=_PrefetchStop(ctx)))
                box["ok"] = True
            except Exception:  # noqa: BLE001 (the item copies it again itself and reports it)
                with contextlib.suppress(OSError):
                    local.unlink()

        thread = threading.Thread(target=run, name="ultron-prep-prefetch", daemon=True)
        thread.start()
        pending[nxt.key] = (thread, box)

    # ---- result ------------------------------------------------------------------
    def abandon(
        self, spec: JobSpec, results: list[tuple[WorkItem, dict[str, Any]]], ctx: JobContext
    ) -> None:
        _stop_prefetch(ctx)
        _write_indexes(spec, results, ctx)  # what was tagged before the cancel stays tagged

    def finalize(
        self, spec: JobSpec, results: list[tuple[WorkItem, dict[str, Any]]], ctx: JobContext
    ) -> Output:
        _stop_prefetch(ctx)
        out = ctx.allowed(spec.output, what="output target")
        totals = dict.fromkeys(
            ("assets", "tagged", "tags_current", "published", "segmented", "segments_current",
             "short", "clips", "transcribed", "embedded", "embeddings_current", "skipped",
             "failed"), 0)  # fmt: skip
        named: dict[str, list[str]] = {"skipped": [], "failed": []}
        rows = []
        for item, res in results:
            totals["assets"] += 1
            stages = res.get("stages") or {}
            words = {k: str(v).split(":")[0] for k, v in stages.items()}
            totals["tagged"] += words.get("tags") == "tagged"
            totals["tags_current"] += words.get("tags") == "current"
            totals["published"] += words.get("publish") in ("created", "updated")
            totals["segmented"] += words.get("segments") == "segmented"
            totals["segments_current"] += words.get("segments") == "current"
            totals["short"] += words.get("segments") == "short"
            totals["clips"] += int(res.get("clips") or 0)
            totals["transcribed"] += words.get("transcript") == "transcribed"
            totals["embedded"] += words.get("embeddings") == "embedded"
            totals["embeddings_current"] += words.get("embeddings") == "current"
            if "failed" in res:
                totals["failed"] += 1
                named["failed"].append(f"{item.label} ({res['failed']})")
            elif "skipped" in res or any(w in ("skipped", "held") for w in words.values()):
                totals["skipped"] += 1
                why = res.get("skipped") or next(
                    f"{k} {v}" for k, v in stages.items() if words[k] in ("skipped", "held")
                )
                named["skipped"].append(f"{item.label} ({why})")
            rows.append({k: v for k, v in res.items() if k != "index_record"} | {
                "path": item.label})  # fmt: skip
        catalog_notes, indexes = _write_indexes(spec, results, ctx)
        threshold = _threshold(spec)
        report = {
            "kind": self.name,
            "task_id": ctx.task_id,
            "describer": describer(spec),
            "embedding_model": ctx.cache.get("embed.model_id", emb.MODEL),
            "dims": emb.DIMS,
            "segment_min_sec": threshold,
            "transcribe": bool(_transcription(spec)),
            "generated_at": _now(),
            "totals": totals,
            "assets": rows,
        }
        atomic_write_text(out, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        t = totals
        head = (
            f"Prepped {t['assets']} asset(s) in one pass: tagged {t['tagged']} "
            f"({t['tags_current']} already), segmented {t['segmented']} into {t['clips']} clip(s) "
            f"({t['segments_current']} already, {t['short']} under {threshold:g}s), "
            f"embedded {t['embedded']} ({t['embeddings_current']} already current; "
            f"{ctx.cache.get('embed.model_id', emb.MODEL)}, {emb.DIMS} dims)"
            + (f", transcribed {t['transcribed']}" if report["transcribe"] else "")
            + f", {t['skipped']} skipped, {t['failed']} failed"
        )
        lines = [head]
        for key, what in (("failed", "Failed (retried on the next attempt)"),
                          ("skipped", "Skipped or held")):  # fmt: skip
            if named[key]:
                more = len(named[key]) - NAMED_MAX
                tail = f"; ... {more} more in the report" if more > 0 else ""
                lines.append(
                    f"{what}: {len(named[key])}: " + "; ".join(named[key][:NAMED_MAX]) + tail
                )
        lines += catalog_notes
        return Output(paths=[str(out), *indexes], summary="\n".join(lines))


class _PrefetchStop(threading.Event):
    """The prefetch copy's stop: the runner's, or the run having halted between items."""

    def __init__(self, ctx: JobContext) -> None:
        super().__init__()
        self.ctx = ctx

    def is_set(self) -> bool:
        between = self.ctx.cache.get(BETWEEN)
        orphaned = between is not None and time.monotonic() - between > PREFETCH_ORPHAN_SECONDS
        return orphaned or self.ctx.stop.is_set()


def _stop_prefetch(ctx: JobContext) -> None:
    for key, (thread, _) in list(ctx.cache.get(PREFETCH, {}).items()):
        thread.join()
        shutil.rmtree(_scratch(ctx, key), ignore_errors=True)
    ctx.cache[PREFETCH] = {}


def _write_indexes(
    spec: JobSpec, results: list[tuple[WorkItem, dict[str, Any]]], ctx: JobContext
) -> tuple[list[str], list[str]]:
    """Merge this pass's records into each folder index (vision_tag's rules) and its TOC entry;
    returns the catalog notes and the index paths."""
    roots: MediaRoots = ctx.media_roots
    model = describer(spec)
    by_index: dict[str, list[dict[str, Any]]] = {}
    folders: dict[str, str] = {}
    for item, res in results:
        p = item.payload
        folders[p["index"]] = p["folder_path"]
        rec = res.get("index_record")
        if rec is None:  # the runner's record of an item that raised before any stage
            why = res.get("skipped") or res.get("failed") or "not processed"
            rec = {**_location(Path(p["path"]), ctx), "media": p["media"], "skipped": why}
        by_index.setdefault(p["index"], []).append(rec)
    catalog_notes = []
    for index, recs in by_index.items():
        path = Path(index)
        earlier = []
        if path.is_file():
            try:
                earlier = [r if is_tag_record(r) else _failed(r) for r in load_index(path, roots)]
            except (OSError, ValueError) as exc:
                raise JobError(f"index {index!r} can't be read: {exc}") from exc
        this_pass = [r if is_tag_record(r) else _failed(r) for r in recs]
        records = roots.merge(earlier, this_pass)
        counts = {
            "files": len(records),
            "tagged": sum(1 for r in records if "skipped" not in r and "failed" not in r),
            "skipped": sum(1 for r in records if "skipped" in r),
            "failed": sum(1 for r in records if "failed" in r),
        }
        header = {
            "job": "prep_assets",
            "task_id": ctx.task_id,
            "model": model,
            "generated_at": _now(),
            **{k: counts[k] for k in ("tagged", "skipped", "failed")},
            "media_roots": sorted({r["root"] for r in records if "root" in r}),
        }  # vision_tag's header for a .json index; a .jsonl index has none
        write_records(path, header, records)
        catalog_notes.append(
            update_catalog(
                roots,
                lambda ref: ctx.allowed(ref, what="catalog folder"),
                index_path=path,
                folder_path=Path(folders[index]),
                counts=counts,
                model=model,
            )
        )
    return catalog_notes, list(by_index)


def _folder_index(root: str, rel: str, folder: Path, ctx: JobContext) -> Path:
    """The folder's own index: the one the TOC registers for exactly this folder (any name,
    so an earlier vision_tag index keeps its catalog entry), else ``<folder>/tags.jsonl``.
    Either way it must resolve inside the allowed roots (a linked index is refused)."""
    roots: MediaRoots = ctx.media_roots
    where = roots.resolve(root, f"{CATALOG_DIR}/{TOC_NAME}")
    toc = None
    if where:
        try:
            ctx.allowed(Path(where).parent, what="catalog folder")
        except JobError:  # the allowlist covers the folder, not its root's catalog
            where = None
    if where:
        toc = ctx.allowed(where, what="catalog")  # a catalog linked out of the roots is refused
    if toc is not None and toc.is_file():
        try:
            entries = read_index(toc)
        except (OSError, ValueError) as exc:
            raise JobError(f"catalog {str(toc)!r} can't be read: {exc}") from exc
        name = roots.lookup(root)
        fold = roots.folds[name] if name else False
        want = rel.strip("/").casefold() if fold else rel.strip("/")
        for entry in entries:
            ref, got = entry.get("index"), str(entry.get("folder") or "").strip("/")
            if roots.lookup(str(entry.get("root") or root)) != name:
                continue
            if (got.casefold() if fold else got) != want or not isinstance(ref, str) or not ref:
                continue
            target = ref if is_absolute(ref) else roots.resolve(root, ref)
            if not target:
                continue
            path = ctx.allowed(target, what="folder index")
            if _same(path) == _same(toc.parent / INBOX_INDEX):
                raise JobError(
                    f"{root}/{rel} is catalogued by a generated index ({ref}: the inbox "
                    "watcher's); prep the folders its media is filed into instead"
                )
            return path
    return ctx.allowed(folder / INDEX_NAME, what="folder index")


def _prep_report(path: Path) -> bool:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("kind") == "prep_assets"


def _complete(state: dict[str, Any]) -> bool:
    segs = state.get("segments") or []
    return all(
        s.get("verdict") is not None and (s.get("verdict") != "kept" or s.get("clip_id"))
        for s in segs
    )


def _kept(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"clip_id": s["clip_id"], "start": s["start"], "end": s["end"]}
        for s in state.get("segments") or []
        if s.get("verdict") == "kept" and s.get("clip_id")
    ]


register(PrepAssets())
