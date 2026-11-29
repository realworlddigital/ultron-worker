"""embed_assets: give published catalog records (assets and clips) their embedding.

Backfill over the catalog in the catalog's one vector space (``ultron_worker.embedding``):
``inputs`` are folders (as ``catalog_publish``: the TOC's folder indexes at or under them,
``params.org``/``params.orgs`` mapping) and/or record ids (``mas_...``). A folder brings every
tagged entry in it that has a ``content_hash`` (its asset id), plus the clips this runner's
``clip_segment`` jobs published from those assets. Each record is read back from the catalog
(``GET /records/mas_...``); unpublished entries, unmapped or mismatched orgs, and records with
nothing to embed (no usable text and no readable media) are **held** and named, never
embedded. A record whose stored embedding is current (same model version, same input) is
skipped; everything else is embedded locally and written back with ``PUT /media/assets``
(assets by ``content_hash``, clips by parent + range: the same record, never a duplicate).

``params.probes`` (optional): query texts embedded in the same space and ranked against
every record in scope by cosine similarity, in the note and the report (the comparability
proof; the production vector search is the backbone's).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from .. import embedding as emb
from ..backbone import BackboneError, BackboneUnavailable
from ..media import MediaRoots, read_index
from . import register
from .base import (
    KEY_MAX,
    SCRATCH_DIR,
    ItemFailed,
    JobContext,
    JobError,
    JobKind,
    JobSpec,
    Output,
    WorkItem,
    atomic_write_text,
)
from .publish import (
    BACKBONE_ORGS,
    STORAGE_ID,
    _better,
    _content_hash,
    _indexes,
    _now,
    _org_for,
    _orgs,
    _same,
    _under,
    asset_id,
)
from .segment import ASSET_ID, STATE_DIR, _read, _record_from_locations

NAMED_MAX = 20
PROBES_MAX = 10
PROBE_TOP = 10
CLIP_FIELDS_FROM_PARENT = ("content_hash", "locations", "rights_review", "technical")


def frame_count(spec: JobSpec) -> int:
    n = spec.params.get("frames", emb.FRAMES)
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= emb.FRAMES_MAX:
        raise JobError(f"params.frames must be an integer 0-{emb.FRAMES_MAX}")
    return n


def describer(spec: JobSpec) -> str:
    model = spec.model or emb.DESCRIBER
    if model.split(":")[0] == emb.MODEL.split(":")[0]:
        raise JobError(
            f"job.model is the frame describer (a vision model, {emb.DESCRIBER} by default); "
            f"the embedding model is fixed for the whole catalog: {emb.MODEL}"
        )
    return model


class EmbedAssets(JobKind):
    name = "embed_assets"
    needs_model = False  # job.model is the frame describer: Glimmer by default

    # ---- spec --------------------------------------------------------------------
    def validate(self, spec: JobSpec, ctx: JobContext) -> None:
        out = ctx.allowed(spec.output, what="output target")
        if out.suffix.lower() != ".json" or out.is_dir():
            raise JobError(f"output target {str(out)!r} must be a .json report file")
        if out.name == "tags.jsonl" or out.parent.name == "_index":
            raise JobError(f"output target {str(out)!r} would overwrite a catalog file")
        for raw in spec.inputs:
            if ASSET_ID.fullmatch(raw):
                continue
            p = ctx.allowed(raw, what="input")
            if not p.is_dir():
                raise JobError(f"input {raw!r} is neither a folder nor an asset id (mas_...)")
            if ctx.media_roots.relativize(p) is None:
                raise JobError(f"input {raw!r} is not under a named media root")
        _orgs(spec, ctx)
        frame_count(spec)
        describer(spec)
        probes = spec.params.get("probes", [])
        if (
            not isinstance(probes, list)
            or len(probes) > PROBES_MAX
            or not all(isinstance(p, str) and p.strip() and len(p) <= 500 for p in probes)
        ):
            raise JobError(f"params.probes must be a list of up to {PROBES_MAX} query texts")
        if getattr(ctx, "backbone", None) is None:
            raise JobError("embed_assets needs the runner's backbone client")

    def plan(self, spec: JobSpec, ctx: JobContext) -> list[WorkItem]:
        ctx.cache["embed.started"] = time.monotonic()
        roots: MediaRoots = ctx.media_roots
        orgs = _orgs(spec, ctx)
        items: dict[str, WorkItem] = {}
        notes: list[str] = []
        out_path = ctx.allowed(spec.output, what="output target")
        where = roots.relativize(out_path)
        if where and any(_same(i) == _same(out_path) for i in _indexes(where[0], "", ctx)):
            raise JobError(f"output target {spec.output!r} is a folder index it would replace")
        for raw in spec.inputs:
            if ASSET_ID.fullmatch(raw):
                items.setdefault(raw, WorkItem(key=raw, label=raw, payload={"asset_id": raw}))
                continue
            root, folder = roots.relativize(ctx.allowed(raw, what="input"))  # type: ignore[misc]
            label = f"{root}/{folder}" if folder else root
            indexes = _indexes(root, folder, ctx)
            out = _same(ctx.allowed(spec.output, what="output target"))
            if any(_same(index) == out for index in indexes):
                raise JobError(f"output target {spec.output!r} is a folder index it would replace")
            if not indexes:
                raise JobError(
                    f"{label}: no folder index (tags.jsonl) in the TOC or in the folder; tag and "
                    "publish it (vision_tag, catalog_publish) before embedding"
                )
            picked: dict[tuple[str, str], dict[str, Any]] = {}
            for index in indexes:
                try:
                    recs = read_index(index)
                except (OSError, ValueError) as exc:
                    raise JobError(f"index {str(index)!r} can't be read: {exc}") from exc
                for rec in map(roots.normalize, recs):
                    same_root = "root" in rec and roots.lookup(str(rec["root"])) == roots.lookup(
                        root
                    )
                    if not same_root or not _under(rec["relpath"], folder, roots, root):
                        continue
                    key = roots.identity(rec)
                    if key not in picked or _better(rec, picked[key]):
                        picked[key] = rec
            assets = clips = 0
            for rec in picked.values():
                ref = f"{rec['root']}/{rec['relpath']}"
                content_hash = _content_hash(rec)
                aid = asset_id(content_hash) if content_hash else None
                key = aid or f"path:{ref}"[:KEY_MAX]
                if key in items:
                    continue
                assets += 1
                org = _org_for(rec, orgs, roots)
                items[key] = WorkItem(
                    key=key,
                    label=ref,
                    payload={
                        "asset_id": aid,
                        "record": {"root": rec["root"], "relpath": rec["relpath"]},
                        "folder": label,
                        "org": org,
                    },
                )
                for clip_id, seg in _clips(ctx, aid) if aid else []:
                    if clip_id in items:
                        continue
                    clips += 1
                    items[clip_id] = WorkItem(
                        key=clip_id,
                        label=f"{ref} [{seg['start']:.2f}-{seg['end']:.2f}s]",
                        payload={"asset_id": clip_id, "parent": aid, "folder": label, "org": org},
                    )
            notes.append(f"{label}: {assets} entr{'y' if assets == 1 else 'ies'}, "
                         f"{clips} clip(s), from {len(indexes)} index(es)")  # fmt: skip
        ctx.cache["embed.plan"] = notes
        return list(items.values())

    # ---- one record --------------------------------------------------------------
    def run_item(self, item: WorkItem, spec: JobSpec, ctx: JobContext) -> dict[str, Any]:
        payload = item.payload
        result: dict[str, Any] = {"path": item.label, "folder": payload.get("folder")}
        rid = payload.get("asset_id")
        if rid is None:
            return {**result, "held": "no content_hash in its index: not published "
                    "(catalog_publish)"}  # fmt: skip
        result["asset_id"] = rid
        doc = _read(ctx, rid)
        if doc is None:
            return {**result, "held": f"{rid} is not in the catalog: publish it first"}
        data = doc.get("data") or {}
        clip = bool(data.get("parent_asset_id"))
        result["clip"] = clip
        org = payload.get("org")
        if "org" in payload and org not in BACKBONE_ORGS:
            return {**result, "held": "no org mapping for this footage; supply params.orgs"}
        if org is not None and data.get("org") != org:
            return {**result, "held": f"mapped to {org!r} but the record is "
                    f"{data.get('org')!r}"}  # fmt: skip
        n = frame_count(spec)
        scratch = ctx.work_dir / SCRATCH_DIR / hashlib.sha1(item.key.encode()).hexdigest()[:16]
        frames = _sampler(ctx, data, payload, scratch, n)
        try:
            got = emb.ensure(ctx, rid, data, frames, describer=describer(spec), n_frames=n)
        except emb.Held as exc:
            return {**result, "held": str(exc)}
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        vector = got["embedding"]["vector"]
        if got["outcome"] == "current":
            return {**result, "outcome": "current", "vector": vector}
        body = {k: v for k, v in data.items() if k != "rights_review"}
        if clip:
            body = {k: v for k, v in body.items() if k not in CLIP_FIELDS_FROM_PARENT}
        body["embedding"] = got["embedding"]
        write(ctx, body, clip)
        emb.remember(ctx, rid, got["stamp"])
        return {**result, "outcome": "embedded", "visual": got["visual"],
                **({"unreadable": got["unreadable"]} if got.get("unreadable") else {}),
                "vector": vector}  # fmt: skip

    # ---- result ------------------------------------------------------------------
    def finalize(
        self, spec: JobSpec, results: list[tuple[WorkItem, dict[str, Any]]], ctx: JobContext
    ) -> Output:
        out = ctx.allowed(spec.output, what="output target")
        wall = time.monotonic() - ctx.cache.get("embed.started", time.monotonic())
        totals = dict.fromkeys(("scanned", "embedded", "current", "held", "failed"), 0)
        held: list[str] = []
        failed: list[str] = []
        rows: list[dict[str, Any]] = []
        vectors: list[tuple[str, str, list[float]]] = []
        for item, res in results:
            totals["scanned"] += 1
            label = res.get("path") or item.label
            row = {k: v for k, v in res.items() if k != "vector"}
            if "held" in res:
                outcome = "held"
                held.append(f"{label} ({res['held']})")
            elif "error" in res or "skipped" in res or "failed" in res:
                outcome = "failed"
                failed.append(
                    f"{label} ({res.get('error') or res.get('skipped') or res.get('failed')})"
                )
            else:
                outcome = res["outcome"]
                if isinstance(res.get("vector"), list):
                    vectors.append((res.get("asset_id") or item.key, label, res["vector"]))
            totals[outcome] += 1
            rows.append({**row, "path": label, "outcome": outcome})
        mid = ctx.cache.get("embed.model_id", emb.MODEL)
        probes = []
        for text in spec.params.get("probes", []):
            if not vectors:
                break
            q = emb.embed_query(ctx, text)
            ranked = sorted(
                ({"asset_id": rid, "path": label, "cosine": round(emb.cosine(q, v), 4)}
                 for rid, label, v in vectors),
                key=lambda r: -r["cosine"],
            )  # fmt: skip
            probes.append({"text": text, "ranking": ranked})
        report = {
            "kind": self.name,
            "task_id": ctx.task_id,
            "model": mid,
            "dims": emb.DIMS,
            "describer": describer(spec),
            "frames": frame_count(spec),
            "generated_at": _now(),
            "wall_seconds": round(wall, 1),
            "totals": totals,
            "probes": probes,
            "records": rows,
        }
        atomic_write_text(out, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        lines = [
            f"Embeddings with {mid} ({emb.DIMS} dims; frames described by {describer(spec)}): "
            f"{totals['scanned']} record(s) scanned, {totals['embedded']} embedded, "
            f"{totals['current']} skipped-current, {totals['held']} held, "
            f"{totals['failed']} failed; wall time {wall:.0f}s",
            *(f"Plan: {n}" for n in ctx.cache.get("embed.plan", [])),
        ]
        for what, named in (("Held, not embedded", held), ("Failed", failed)):
            if named:
                more = len(named) - NAMED_MAX
                tail = f"; ... {more} more in the report" if more > 0 else ""
                lines.append(f"{what}: {len(named)}: " + "; ".join(named[:NAMED_MAX]) + tail)
        for p in probes:
            lines.append(f"Probe {p['text']!r}, top {min(PROBE_TOP, len(p['ranking']))} of "
                         f"{len(p['ranking'])} by cosine:")  # fmt: skip
            lines += [f"  {i}. {r['asset_id']} {r['cosine']:.4f} {r['path']}"
                      for i, r in enumerate(p["ranking"][:PROBE_TOP], 1)]  # fmt: skip
        return Output(paths=[str(out)], summary="\n".join(lines))


# ---- helpers -----------------------------------------------------------------------
def _clips(ctx: JobContext, aid: str) -> list[tuple[str, dict[str, Any]]]:
    """Clips this runner's clip_segment jobs published from ``aid`` (their state files)."""
    found: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(ctx.work_dir.parent.glob(f"*/{STATE_DIR}/{aid}.json")):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for seg in (state.get("segments") or []) if isinstance(state, dict) else []:
            if isinstance(seg, dict) and isinstance(seg.get("clip_id"), str):
                found.append((seg["clip_id"], seg))
    return found


def _sampler(ctx: JobContext, data: dict[str, Any], payload: dict[str, Any], scratch: Path,
             n: int):  # fmt: skip
    """The record's frame sampler (``None``: no visual media). A clip samples its own range
    of the parent's file."""
    if not emb.frames_for(data.get("kind")) or n == 0:
        return None
    clip = data.get("parent_asset_id")

    def frames() -> list[Path]:
        source = data
        if clip:
            parent = _read(ctx, str(clip))
            if parent is None:
                raise ItemFailed(f"parent {clip} is not in the catalog")
            source = parent.get("data") or {}
        rec = payload.get("record") or _record_from_locations(source, ctx.media_roots)
        if rec is None:
            raise ItemFailed(f"no verified {STORAGE_ID} location under the media roots")
        where = ctx.media_roots.resolve(rec["root"], rec["relpath"])
        path = ctx.allowed(where, what="media file") if where else None
        if path is None or not path.is_file():
            raise ItemFailed("file missing on disk")
        size = (source.get("technical") or {}).get("size_bytes")
        if isinstance(size, int) and size != path.stat().st_size:
            raise ItemFailed("file changed since it was published (size differs)")
        if clip:
            return emb.clip_frames(path, float(data["range_start_sec"]),
                                   float(data["range_end_sec"]), scratch, n, ctx)  # fmt: skip
        return emb.asset_frames(path, str(data.get("kind")), scratch, n, ctx)

    return frames


def write(ctx: JobContext, body: dict[str, Any], clip: bool) -> dict[str, Any]:
    """Write one record with its embedding. A refusal of the embedding's shape stops the job
    for David (never a shadow field); an outage parks it; any other refusal fails the record."""
    try:
        with ctx.phase("backbone"):
            put = ctx.backbone.put_media_clip if clip else ctx.backbone.put_media_asset
            return put(body) or {}
    except BackboneUnavailable as exc:
        raise JobError(f"backbone unreachable ({exc}); the job resumes at this record",
                       retryable=True) from exc  # fmt: skip
    except BackboneError as exc:
        if exc.status in (401, 403):
            raise JobError(f"backbone refused the runner's key for media assets: {exc}") from exc
        if emb.rejected(exc):
            raise JobError(
                f"the records API rejected the embedding field shape ({exc}); stopped, nothing "
                "written to any other field"
            ) from exc
        raise ItemFailed(f"backbone refused the write: {exc}") from exc


register(EmbedAssets())
