"""Per-stage health of the running job: the GUI's status lights (tags / segments /
embeddings / transcript).

The runner feeds a :class:`StageTracker` from the job thread: each finished item's result is
mapped to an outcome per stage (``done`` / ``skipped`` / ``failed``, or nothing when the stage
doesn't apply to that item, e.g. segments for a still image). The tracker's raw counts go to
the :class:`~ultron_worker.state.StatusBoard` (live) and to the local state DB after every item
and when the job ends, so the last job's lights outlive the run. Display only: nothing here
changes what a job does.

Outcome rules: an item error (``failed``: retried; ``skipped``/``error``: a file the stage
could not process) counts as ``failed``; ``held`` (no org mapping, not published), ``current``
(already done) and ``short`` (no segmenting needed) count as ``skipped``; anything else is
``done``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

STAGES = ("tags", "segments", "embeddings", "transcript")
KIND_STAGES: dict[str, tuple[str, ...]] = {
    "vision_tag": ("tags",),
    "clip_segment": ("segments",),
    "embed_assets": ("embeddings",),
    "transcribe": ("transcript",),
    "prep_assets": STAGES,
}
KIND_LABELS = {
    "vision_tag": "Ingest — tagging",
    "clip_segment": "Ingest — segmenting",
    "embed_assets": "Embedding backfill",
    "transcribe": "Transcription",
    "prep_assets": "Fused prep",
    "catalog_publish": "Catalog publish",
    "folder_inventory": "Folder inventory",
    "text_batch": "Text batch",
    "embeddings": "Text embeddings",
}
ERROR_CHARS = 300

Outcome = str  # "done" | "skipped" | "failed"


def kind_class(kind: str) -> str:
    return kind if kind in KIND_STAGES else "other"


def kind_label(kind: str) -> str:
    return KIND_LABELS.get(kind) or kind.replace("_", " ").capitalize() or "Job"


def _error(result: dict[str, Any]) -> str | None:
    for key in ("failed", "skipped", "error"):
        if key in result:
            return str(result[key])
    return None


def _word(text: str) -> tuple[Outcome, str | None]:
    """A prep_assets stage word (``tagged``, ``current``, ``failed: why``, ...)."""
    word, _, why = str(text).partition(":")
    if word in ("failed", "skipped"):
        return "failed", why.strip() or word
    if word in ("held", "current", "short"):
        return "skipped", None
    return "done", None


def item_outcomes(kind: str, result: dict[str, Any]) -> dict[str, tuple[Outcome, str | None]]:
    """``{stage: (outcome, error)}`` for one finished item; a stage that didn't run on it
    (doesn't apply, or an earlier stage stopped the item) is absent."""
    if kind == "prep_assets":
        stages = result.get("stages")
        if not isinstance(stages, dict):  # the item failed before any stage ran
            return {"tags": ("failed", _error(result) or "not processed")}
        return {s: _word(stages[s]) for s in STAGES if s in stages}
    live = KIND_STAGES.get(kind)
    if not live:
        return {}
    (stage,) = live
    if (why := _error(result)) is not None:
        return {stage: ("failed", why)}
    if refused := [c for c in result.get("clips") or [] if c.get("error")]:  # clip_segment
        return {stage: ("failed", f"{len(refused)} clip(s) refused: {refused[0]['error']}")}
    if "held" in result or result.get("short") or result.get("outcome") == "current":
        return {stage: ("skipped", None)}
    return {stage: ("done", None)}


def stage_state(s: dict[str, Any], running: str | None = None) -> str:
    """running | ok | failed | partial | na (see the module docstring)."""
    if not s.get("live"):
        return "na"
    if s["failed_count"] and s["failing"]:
        return "failed"  # nothing has succeeded on this stage since its last failure
    if s["failed_count"]:
        return "partial"
    if running == s["stage"]:
        return "running"
    if s["done_count"] + s["skipped_count"]:
        return "ok"
    return "na"


def view(raw: dict[str, Any] | None, *, live: bool) -> dict[str, Any] | None:
    """The GUI's ``stages`` feed: ``raw`` (a tracker snapshot, live or persisted) with each
    stage's ``state`` derived. A persisted run that never recorded its end (the runner was
    killed mid-job) shows as interrupted, with nothing left running."""
    if not raw:
        return None
    out = {**raw, "running": live}
    running = (raw.get("current_item") or {}).get("stage") if live else None
    if not live:
        out["current_item"] = None
        if not raw.get("finished_at"):
            out["result"] = raw.get("result") or "interrupted"
    out["stages"] = [{**s, "state": stage_state(s, running)} for s in raw.get("stages", [])]
    return out


class StageTracker:
    """One job run's stage counts, fed by the runner on the job thread. ``publish`` gets a
    raw snapshot after every change; ``persist`` after every item and at the end."""

    def __init__(
        self,
        *,
        task_id: str,
        title: str,
        kind: str,
        started_at: str | None,
        total: int,
        done: int,
        publish: Callable[[dict[str, Any]], None] = lambda raw: None,
        persist: Callable[[dict[str, Any]], None] = lambda raw: None,
    ) -> None:
        self.kind = kind
        self.live = KIND_STAGES.get(kind, ())
        self.job = {
            "task_id": task_id,
            "title": title,
            "kind": kind,
            "kind_class": kind_class(kind),
            "kind_label": kind_label(kind),
            "started_at": started_at,
            "done": done,
            "total": total,
        }
        self.stages = {
            s: {
                "stage": s,
                "live": s in self.live,
                "done_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "failing": False,
                "last_error_item": None,
                "last_error": None,
            }
            for s in STAGES
        }
        self.current: dict[str, Any] | None = None
        self._stage_started = 0.0
        self._flagged: dict[str, str] = {}
        self.finished_at: str | None = None
        self.result: str | None = None
        self._publish, self._persist = publish, persist

    # ---- feeding ------------------------------------------------------------------
    def seed(self, results: dict[str, dict[str, Any]], names: dict[str, str]) -> None:
        """Count the items a resumed run won't redo (settled checkpoints), by item key."""
        for key, result in results.items():
            self._count(names.get(key, key), item_outcomes(self.kind, result))
        self._publish(self.raw())

    def seed_skipped(self, n: int) -> None:
        """Items known done from outside the checkpoint (a kind's ``seed``): skipped."""
        if n and len(self.live) == 1:
            self.stages[self.live[0]]["skipped_count"] += n
            self._publish(self.raw())

    def begin_item(self, name: str) -> None:
        single = self.live[0] if len(self.live) == 1 else None
        self.current = {"name": name, "stage": single, "stage_seconds": {}, "phases": {}}
        self._flagged: dict[str, str] = {}
        self._stage_started = time.perf_counter()
        self._publish(self.raw())

    def enter(self, stage: str, phases: dict[str, float] | None = None) -> None:
        """The item moved on to ``stage`` (a multi-stage kind reports this itself)."""
        if self.current is None:
            return
        self._lap()
        self.current["stage"] = stage
        if phases is not None:
            self.current["phases"] = {k: round(v, 3) for k, v in phases.items()}
        self._publish(self.raw())

    def flag(self, stage: str, why: str) -> None:
        """The current item's ``stage`` went wrong in a way its result word doesn't show."""
        if self.current is not None:
            self._flagged[stage] = why

    def end_item(self, name: str, result: dict[str, Any], *, done: int) -> None:
        outcomes = item_outcomes(self.kind, result)
        for stage, why in self._flagged.items():
            if outcomes.get(stage, ("done", None))[0] == "done":
                outcomes[stage] = ("failed", why)
        self._flagged = {}
        stage = (self.current or {}).get("stage")
        if stage and self.kind == "prep_assets" and not isinstance(result.get("stages"), dict):
            outcomes = {stage: ("failed", _error(result) or "not processed")}  # failed mid-stage
        self._count(name, outcomes)
        self.job["done"] = done
        self.current = None
        raw = self.raw()
        self._publish(raw)
        self._persist(raw)

    def finish(self, result: str, finished_at: str, error: str | None = None) -> dict[str, Any]:
        """The run ended. ``error``: why it failed; an item still in flight then failed the
        stage it was on (a missing model, a broken job), so that light goes red, named."""
        if error is not None and self.current is not None:
            stage = self.current["stage"] or next(iter(self.live), None)
            if stage:
                self._count(self.current["name"], {stage: ("failed", error)})
        self.current = None
        self.result, self.finished_at = result, finished_at
        raw = self.raw()
        self._persist(raw)
        return raw

    # ---- internals ----------------------------------------------------------------
    def _lap(self) -> None:
        assert self.current is not None
        now = time.perf_counter()
        if self.current["stage"]:
            secs = self.current["stage_seconds"]
            stage = self.current["stage"]
            secs[stage] = round(secs.get(stage, 0.0) + now - self._stage_started, 3)
        self._stage_started = now

    def _count(self, name: str, outcomes: dict[str, tuple[Outcome, str | None]]) -> None:
        for stage, (outcome, why) in outcomes.items():
            s = self.stages.get(stage)
            if s is None:
                continue
            s[f"{outcome}_count"] += 1
            if outcome == "failed":
                s["failing"] = True
                s["last_error_item"] = name
                s["last_error"] = (why or "")[:ERROR_CHARS]
            elif outcome == "done":
                s["failing"] = False

    def raw(self) -> dict[str, Any]:
        return {
            "job": dict(self.job),
            "current_item": dict(self.current) if self.current else None,
            "stages": [dict(self.stages[s]) for s in STAGES],
            "finished_at": self.finished_at,
            "result": self.result,
        }
