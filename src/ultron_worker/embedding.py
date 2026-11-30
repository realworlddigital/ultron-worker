"""The catalog's one embedding space: local generation for media assets, clips and queries.

One model and one dimension for the whole catalog (assets, clips and future query embeddings
must be comparable): ``nomic-embed-text:v1.5`` on the local Ollama, 768 dims. Its contract is
text-in with task prefixes (``search_document:`` for what is indexed, ``search_query:`` for
what is asked), so a record's frames enter the vector as text: the local vision model
(Glimmer) describes frames sampled from the record (a clip: inside its own range), and that
description is embedded together with the record's title/caption/tags. A query is then plain
text in the same space, with no image model needed at search time.

A record is *current* when its stored embedding names this model at this exact pulled version
(``model_id`` = ``<model>@<digest>``) and was made from the same input (``input_hash``: the
text surface, the media identity, the frame count and the describer). The record's
``embedding`` field holds what the backbone schema accepts; the full provenance (input hash,
generated_at, source card) is kept in the runner's embedding ledger and, where the schema
accepts them, on the record too (``RECORD_STAMPS``).
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .jobs.base import CopyFailed, ItemFailed, ItemRetry, JobContext, atomic_write_text
from .ollama import OllamaError, OllamaModelMissing, OllamaUnavailable

MODEL = "nomic-embed-text:v1.5"
DIMS = 768
DESCRIBER = "muse-glimmer:30b"
FRAMES = 4
FRAMES_MAX = 8
INPUT_VERSION = 1  # bump when the text surface or the describe prompt changes
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
TEXT_MAX = 6000  # characters: well inside the model's context with the visual description
VISUAL_MAX = 1500
LEDGER = "embeddings.json"
# Provenance the backbone's `embedding` object accepts besides model_id/dims/vector. Empty
# while record.media_asset.embedding is closed to {model_id, dims, vector}.
RECORD_STAMPS: tuple[str, ...] = ()
DESCRIBE_PROMPT = (
    "These images are frames sampled in order from one {what}. For a search index, describe in "
    "two to four plain sentences what is visible: who is doing what, the setting, notable "
    "objects or equipment, and copy any readable text (slides, signs, screens) exactly. No "
    "preamble, no lists, no guessing names."
)
SKIP_FACETS = ("caption", "title", "keywords", "folder", "segmented_by", "usable_because")

_ledger_lock = threading.Lock()


class Held(Exception):
    """The record has nothing to embed (no usable text and no readable media)."""


def now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def model_id(ctx: JobContext) -> str:
    """``nomic-embed-text:v1.5@<digest12>``: the exact pulled weights, cached per job."""
    if "embed.model_id" not in ctx.cache:
        try:
            digest = ctx.ollama.model_digest(MODEL)
        except OllamaModelMissing as exc:
            raise OllamaModelMissing(
                f"the catalog embedding model {MODEL} is not pulled; run `ollama pull {MODEL}` "
                "on Ultron"
            ) from exc
        ctx.cache["embed.model_id"] = f"{MODEL}@{digest[:12]}"
    return str(ctx.cache["embed.model_id"])


# ---- input -------------------------------------------------------------------------
def _words(value: Any) -> list[str]:
    vals = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return [" ".join(str(v).split()) for v in vals if isinstance(v, str | int | float) and str(v)]


def transcript_text(data: dict[str, Any]) -> str | None:
    transcript = data.get("transcript")
    if not isinstance(transcript, dict):
        return None
    return " ".join(" ".join(_words(transcript.get("text"))).split())


def text_surface(data: dict[str, Any]) -> tuple[str, bool]:
    """The record's title/caption/tags as one passage, and whether any of it is usable
    (a folder name alone is context, not content)."""
    tags = data.get("tags") or {}
    s = tags.get("structured") if isinstance(tags.get("structured"), dict) else {}
    parts: list[str] = []
    for label, key in (("Title", "title"), ("Caption", "caption")):
        if v := _words(s.get(key)):
            parts.append(f"{label}: {'; '.join(v)}.")
    seen: list[str] = []
    facets = [w for k, val in s.items() if k not in SKIP_FACETS for w in _words(val)]
    for v in _words(s.get("keywords")) + facets + _words(tags.get("flat")):
        if v.lower() not in (x.lower() for x in seen):
            seen.append(v)
    if seen:
        parts.append(f"Tags: {', '.join(seen)}.")
    usable = bool(parts)
    if folder := _words(s.get("folder")):
        parts.append(f"Folder: {folder[0]}.")
    base = " ".join(parts)
    if spoken := transcript_text(data):
        # Reserve room even when a record is already saturated with metadata.
        base = base[: TEXT_MAX // 2]
        label = " Transcript: " if base else "Transcript: "
        return (base + label + spoken)[:TEXT_MAX], True
    return base[:TEXT_MAX], usable


def media_key(data: dict[str, Any]) -> str:
    if data.get("parent_asset_id"):
        start, end = data.get("range_start_sec"), data.get("range_end_sec")
        return f"clip:{data['parent_asset_id']}:{start}:{end}"
    return str(data.get("content_hash") or "")


def input_hash(data: dict[str, Any], mid: str, *, frames: int, describer: str,
               media: bool) -> str:  # fmt: skip
    text, _ = text_surface(data)
    key = {"v": INPUT_VERSION, "model": mid, "text": text, "kind": data.get("kind"),
           "media": media_key(data) if media else None,
           "frames": frames if media else 0, "describer": describer if media else None}  # fmt: skip
    if (spoken := transcript_text(data)) is not None:
        # Includes the empty result and text beyond the embedding model's character budget.
        key["transcript"] = hashlib.sha256(spoken.encode()).hexdigest()
    return "sha256:" + hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def clip_record_id(parent_asset_id: str, start: float, end: float) -> str:
    """The backbone's id for a clip (``media_catalog.clip_record_id``): parent + range."""
    key = f"clip:{parent_asset_id}:{float(start):.3f}:{float(end):.3f}"
    return "mas_" + hashlib.sha256(key.encode()).hexdigest()[:24]


# ---- ledger --------------------------------------------------------------------------
def ledger_path(ctx: JobContext) -> Path:
    """Runner-wide (not per card): ``<state_dir>/embeddings.json``."""
    return ctx.work_dir.parent.parent / LEDGER


def _load(ctx: JobContext) -> dict[str, Any]:
    try:
        doc = json.loads(ledger_path(ctx).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def ledger_entry(ctx: JobContext, record_id: str) -> dict[str, Any]:
    with _ledger_lock:
        entry = _load(ctx).get(record_id)
    return entry if isinstance(entry, dict) else {}


def remember(ctx: JobContext, record_id: str, stamp: dict[str, Any]) -> None:
    with _ledger_lock:
        doc = _load(ctx)
        doc[record_id] = stamp
        path = ledger_path(ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(doc, indent=1, sort_keys=True) + "\n")


def valid(emb: Any, mid: str | None = None) -> bool:
    if not isinstance(emb, dict) or not isinstance(emb.get("vector"), list):
        return False
    vec = emb["vector"]
    return (
        emb.get("dims") == DIMS
        and len(vec) == DIMS
        and (mid is None or emb.get("model_id") == mid)
        and all(isinstance(x, int | float) and not isinstance(x, bool) for x in vec)
    )


def current(ctx: JobContext, record_id: str | None, data: dict[str, Any], mid: str,
            ihash: str) -> bool:  # fmt: skip
    emb = data.get("embedding")
    if not valid(emb, mid):
        return False
    stored = emb.get("input_hash") or (ledger_entry(ctx, record_id).get("input_hash")
                                       if record_id else None)  # fmt: skip
    return stored == ihash


# ---- generation ----------------------------------------------------------------------
def _unit(vec: Any) -> list[float]:
    if not isinstance(vec, list) or len(vec) != DIMS:
        n = len(vec) if isinstance(vec, list) else 0
        raise ItemFailed(f"{MODEL} returned a {n}-dim vector, not {DIMS}")
    vals = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in vals))
    if not math.isfinite(norm) or norm == 0:
        raise ItemFailed(f"{MODEL} returned a zero or non-finite vector")
    return [x / norm for x in vals]


def _embed(ctx: JobContext, text: str) -> list[float]:
    try:
        [vec] = ctx.ollama.embed(MODEL, [text])
    except (OllamaUnavailable, OllamaModelMissing):
        raise
    except (OllamaError, ValueError) as exc:
        raise ItemRetry(f"embedding call failed: {exc}") from exc
    return _unit(vec)


def embed_query(ctx: JobContext, text: str) -> list[float]:
    """A search query in the catalog's space (the comparability probe; later, search)."""
    return _embed(ctx, QUERY_PREFIX + " ".join(text.split()))


def describe(ctx: JobContext, describer: str, frames: list[Path], what: str) -> str:
    try:
        raw = ctx.ollama.generate(describer, DESCRIBE_PROMPT.format(what=what), images=frames)
    except (OllamaUnavailable, OllamaModelMissing):
        raise
    except OllamaError as exc:
        raise ItemRetry(f"frame description failed: {exc}") from exc
    return " ".join(str(raw or "").split())[:VISUAL_MAX]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def ensure(
    ctx: JobContext,
    record_id: str | None,
    data: dict[str, Any],
    frames: Callable[[], list[Path]] | None,
    *,
    describer: str = DESCRIBER,
    n_frames: int = FRAMES,
) -> dict[str, Any]:
    """Embed one record unless it is current. Returns ``{"outcome": "current"|"embedded",
    "embedding": <field for the record>, "stamp": <ledger entry>, "visual": ...}``; raises
    :class:`Held` when there is nothing to embed. ``frames`` samples the record's own media
    (raising ``ItemFailed`` when it can't be read, ``CopyFailed`` when it can't be copied off the
    share, which propagates); ``None`` means it has no visual media."""
    mid = model_id(ctx)
    text, usable = text_surface(data)
    media = frames is not None and n_frames > 0
    ihash = input_hash(data, mid, frames=n_frames, describer=describer, media=media)
    if current(ctx, record_id, data, mid, ihash):
        return {"outcome": "current", "embedding": data["embedding"], "input_hash": ihash}
    visual, unreadable = "", None
    if media:
        try:
            shots = frames()  # type: ignore[misc]
        except CopyFailed:
            raise  # the share, not the media: retry rather than embed from text alone
        except ItemFailed as exc:
            shots, unreadable = [], str(exc)
        if shots:
            what = "video clip" if data.get("parent_asset_id") else (
                "video" if data.get("kind") == "video" else "photo")  # fmt: skip
            visual = describe(ctx, describer, shots, what)
        elif unreadable is None:
            unreadable = "no frames could be extracted"
    if media and not visual:
        # embedded from text alone: not current for the visual input, so a later run whose
        # frames can be read embeds it again
        ihash = input_hash(data, mid, frames=n_frames, describer=describer, media=False)
    if not usable and not visual:
        why = "no usable text (title/caption/tags)"
        why += f" and media unreadable ({unreadable})" if media else " and no visual media"
        raise Held(why)
    doc = DOC_PREFIX + " ".join(p for p in (text, f"Visual: {visual}" if visual else "") if p)
    vector = _embed(ctx, doc[: TEXT_MAX + VISUAL_MAX + 64])
    stamp = {"model_id": mid, "model_version": mid.split("@", 1)[1], "dims": DIMS,
             "input_hash": ihash, "generated_at": now(), "source_ref": ctx.task_id}  # fmt: skip
    old = data.get("embedding")
    if isinstance(old, dict) and old.get("model_id") == mid and old.get("vector") == vector:
        # the stored vector is this input's: record the input so the next run skips cheaply
        prev = ledger_entry(ctx, record_id) if record_id else {}
        if prev.get("model_id") == mid and prev.get("generated_at"):
            stamp.update(generated_at=prev["generated_at"], source_ref=prev.get("source_ref"))
        if record_id:
            remember(ctx, record_id, stamp)
        return {"outcome": "current", "embedding": old, "input_hash": ihash, "stamp": stamp}
    field = {"model_id": mid, "dims": DIMS, "vector": vector,
             **{k: stamp[k] for k in RECORD_STAMPS}}  # fmt: skip
    return {"outcome": "embedded", "embedding": field, "stamp": stamp, "input_hash": ihash,
            "visual": bool(visual), "unreadable": unreadable}  # fmt: skip


def rejected(exc: Exception) -> bool:
    """A backbone refusal of the embedding's shape (stop and ask David, never a shadow field)."""
    return getattr(exc, "status", None) in (400, 422) and "embedding" in str(exc).lower()


# ---- frames --------------------------------------------------------------------------
def asset_frames(path: Path, kind: str, scratch: Path, n: int, ctx: JobContext) -> list[Path]:
    """Frames of a whole asset: the photo itself, or ``n`` frames across the video."""
    from .jobs.vision import VisionTag

    scratch.mkdir(parents=True, exist_ok=True)
    if kind == "image":
        return [VisionTag()._image(path, scratch)]
    with ctx.phase("frames"):
        return VisionTag()._frames(path, scratch, n, ctx)


def clip_frames(
    path: Path, start: float, end: float, scratch: Path, n: int, ctx: JobContext
) -> list[Path]:
    """``n`` frames inside a clip's own range of its parent's file (never the whole take)."""
    from .jobs.segment import _frames
    from .jobs.vision import VisionTag

    scratch.mkdir(parents=True, exist_ok=True)
    local = scratch / f"source{path.suffix.lower()}"
    if not local.is_file():
        with ctx.phase("copy"):
            VisionTag()._copy(path, local, ctx)
    return _frames(local, {"start": start, "end": end}, scratch, n, ctx)


def frames_for(kind: Any) -> bool:
    return kind in ("video", "image")
