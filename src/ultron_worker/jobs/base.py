"""The contract every job kind implements, and the helpers they share."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..media import MediaRoots
from ..ollama import Ollama

KEY_MAX = 1000
SCRATCH_DIR = "frames"  # <work_dir>/frames/<item id>: per-item scratch, removed after the item


class JobStopped(Exception):
    """The runner is shutting down: the job pauses at its last checkpoint (not a failure)."""


class JobError(RuntimeError):
    """The job can't go on. ``retryable`` failures get bounded retries, the rest go straight
    to needs_david (a bad spec won't fix itself)."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class ItemFailed(RuntimeError):
    """One work item couldn't be processed (corrupt file, unsupported format...). Recorded in
    the output as skipped with its reason; the job carries on."""


class ItemRetry(ItemFailed):
    """This item's model output was unusable (e.g. a reply that won't parse even after a
    repair re-ask). Checkpointed as ``failed``, never as a result: the job finishes its pass,
    then the runner's retry/resume re-runs just these items on a later attempt."""


class CopyFailed(ItemRetry):
    """The source couldn't be copied off the share into scratch (stalled, cut short, share
    gone). Says nothing about the file itself - that is "unreadable", reserved for a copy that
    landed but won't probe/decode - so it is retried from the checkpoint like an ItemRetry."""


@dataclass(frozen=True)
class JobSpec:
    kind: str
    inputs: tuple[str, ...]
    model: str
    output: str
    budget_minutes: float
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_card(cls, data: dict[str, Any]) -> JobSpec:
        job = data.get("job")
        if not isinstance(job, dict):
            raise JobError("card data.job is missing: it carries the job spec")
        inputs = job.get("inputs")
        if isinstance(inputs, str):
            inputs = [inputs]
        missing = [k for k in ("kind", "output") if not job.get(k)]
        if not inputs:
            missing.append("inputs")
        if missing:
            raise JobError(f"card data.job is missing {', '.join(missing)}")
        try:
            budget = float(job.get("budget_minutes"))
        except (TypeError, ValueError) as exc:
            raise JobError(
                "card data.job.budget_minutes is required (a number of minutes)"
            ) from exc
        if budget <= 0:
            raise JobError("card data.job.budget_minutes must be positive")
        params = job.get("params") or {}
        if not isinstance(params, dict):
            raise JobError("card data.job.params must be an object")
        return cls(
            kind=str(job["kind"]),
            inputs=tuple(str(i) for i in inputs),
            model=str(job.get("model") or ""),
            output=str(job["output"]),
            budget_minutes=budget,
            params=params,
        )


@dataclass(frozen=True)
class WorkItem:
    key: str  # stable across restarts: the checkpoint key
    label: str  # what the GUI shows as "processing now"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Output:
    paths: list[str]
    summary: str  # first line: the headline (events, GUI); later lines: detail for the note


class ItemTiming:
    """Where one work item's time went: wall seconds (and call counts) per named phase, plus
    named event counts a job reports (e.g. ``frame_timeouts``)."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.counts: dict[str, int] = {}

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - started
            self.calls[name] = self.calls.get(name, 0) + 1


class TimedOllama:
    """Ollama as a job sees it: every model call (a repair re-ask too) lands in the current
    item's ``model`` phase, for every job kind without touching them."""

    def __init__(self, ollama: Any, ctx: JobContext) -> None:
        self._ollama = ollama
        self._ctx = ctx

    def generate(self, *args: Any, **kwargs: Any) -> str:
        with self._ctx.phase("model"):
            return self._ollama.generate(*args, **kwargs)

    def embed(self, *args: Any, **kwargs: Any) -> list[list[float]]:
        with self._ctx.phase("model"):
            return self._ollama.embed(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ollama, name)


@dataclass
class JobContext:
    task_id: str
    ollama: Ollama
    allowed_roots: tuple[Path, ...]
    work_dir: Path
    stop: threading.Event = field(default_factory=threading.Event)
    cache: dict[str, Any] = field(default_factory=dict)
    media_roots: MediaRoots | None = None
    timing: ItemTiming = field(default_factory=ItemTiming)  # the runner resets it per item
    backbone: Any = None  # the runner's scoped client, for kinds that publish (catalog_publish)
    on_stage: Callable[[str], None] | None = None  # the runner's stage-lights feed
    # the runner's checkpoints from this kind's other jobs: {item key: result}
    earlier: Callable[[], dict[str, Any]] | None = None

    def phase(self, name: str) -> contextlib.AbstractContextManager[None]:
        """Time a block of the current item under ``name`` (see the runner's per-item line)."""
        return self.timing.phase(name)

    def count(self, name: str, n: int = 0) -> None:
        """Add ``n`` to the current item's ``name`` count (shown in its timing line even at 0)."""
        self.timing.counts[name] = self.timing.counts.get(name, 0) + n

    def enter_stage(self, name: str) -> None:
        """A multi-stage kind tells the GUI's stage lights which stage the item is on now."""
        if self.on_stage is not None:
            self.on_stage(name)

    def __post_init__(self) -> None:
        if self.media_roots is None:
            self.media_roots = MediaRoots.build(None, self.allowed_roots)

    def allowed(self, path: str | os.PathLike[str], *, what: str) -> Path:
        """Resolve ``path`` (absolute, or ``ROOT/relative/...`` through the media roots) and
        refuse it unless the resolved path sits under one of the allowed roots."""
        p = Path(self.media_roots.resolve_ref(path)).expanduser()
        resolved = p.resolve(strict=False)
        norm = os.path.normcase(str(resolved))
        for root in self.allowed_roots:
            r = os.path.normcase(str(root.expanduser().resolve(strict=False)))
            if norm == r or norm.startswith(r.rstrip("\\/") + os.sep):
                return resolved
        raise JobError(f"{what} {str(p)!r} is outside runner.allowed_roots")


class JobKind:
    """Subclass, set ``name``, implement :meth:`plan`, :meth:`run_item`, :meth:`finalize`."""

    name = ""
    needs_model = True

    def validate(self, spec: JobSpec, ctx: JobContext) -> None:
        for i in spec.inputs:
            if not ctx.allowed(i, what="input").exists():
                raise JobError(f"input {i!r} does not exist on this machine")
        ctx.allowed(spec.output, what="output target")

    def plan(self, spec: JobSpec, ctx: JobContext) -> list[WorkItem]:
        raise NotImplementedError

    def run_item(self, item: WorkItem, spec: JobSpec, ctx: JobContext) -> dict[str, Any]:
        raise NotImplementedError

    def finalize(
        self, spec: JobSpec, results: list[tuple[WorkItem, dict[str, Any]]], ctx: JobContext
    ) -> Output:
        raise NotImplementedError

    def abandon(
        self, spec: JobSpec, results: list[tuple[WorkItem, dict[str, Any]]], ctx: JobContext
    ) -> None:
        """The card was cancelled mid-run, so ``finalize`` will never run: release anything it
        would have flushed for the items done so far (``results``). Default: nothing."""

    def seed(
        self, spec: JobSpec, items: list[WorkItem], ctx: JobContext
    ) -> dict[str, dict[str, Any]]:
        """Results already known from outside this card's checkpoint (e.g. the job's existing
        output index), by item key. Seeded items count as done and never reach the model."""
        return {}

    def settled(self, result: dict[str, Any]) -> bool:
        """Whether a checkpointed result is final. Unsettled ones (marked ``failed``) are
        re-run when the job resumes."""
        return "failed" not in result


# ---- helpers shared by the kinds ---------------------------------------------
def iter_files(
    inputs: Iterable[str],
    ctx: JobContext,
    exts: set[str],
    *,
    recursive: bool = True,
    exclude: Iterable[Path] = (),
) -> list[Path]:
    """Every file under ``inputs`` with one of ``exts`` (resolved, inside the allowed roots,
    not in ``exclude``), sorted, de-duplicated."""
    skip = {os.path.normcase(str(Path(e).resolve(strict=False))) for e in exclude}
    seen: dict[str, Path] = {}
    for raw in inputs:
        p = ctx.allowed(raw, what="input")
        if p.is_file():
            candidates: Iterable[Path] = [p]
        elif p.is_dir():
            candidates = p.rglob("*") if recursive else p.glob("*")
        else:
            raise JobError(f"input {raw!r} does not exist on this machine")
        for f in candidates:
            if not (f.is_file() and f.suffix.lower() in exts):
                continue
            try:
                real = ctx.allowed(f, what="input")  # a link out of the allowed roots is skipped
            except JobError:
                continue
            key = os.path.normcase(str(real))
            if key not in skip:
                seen.setdefault(key, real)
    return [seen[k] for k in sorted(seen)]


def sweep_scratch(jobs_dir: Path) -> int:
    """Remove per-item scratch dirs (``<jobs_dir>/<task>/frames/<item>``) a hard kill left
    behind; returns how many. Only safe while no job runs: call it at runner startup, under the
    runner lock."""
    removed = 0
    try:
        scratch_dirs = [d for d in jobs_dir.glob(f"*/{SCRATCH_DIR}") if d.is_dir()]
    except OSError:
        return 0
    for scratch in scratch_dirs:
        with contextlib.suppress(OSError):
            for d in list(scratch.iterdir()):
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)
                else:
                    d.unlink()
                removed += 1
            scratch.rmdir()
    return removed


def file_key(path: Path) -> str:
    return str(path)[:KEY_MAX]


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temp file + rename, so readers (and a crash) only ever
    see the old or the new whole file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError as exc:
                # Some SMB/network shares reject fsync/FlushFileBuffers with EINVAL/ENOSYS.
                if exc.errno not in (
                    errno.EINVAL,
                    errno.ENOSYS,
                    getattr(errno, "ENOTSUP", errno.EINVAL),
                ):
                    raise
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def write_records(path: Path, header: dict[str, Any], records: list[dict[str, Any]]) -> None:
    """``.jsonl`` -> one record per line; anything else -> one JSON document."""
    if path.suffix.lower() == ".jsonl":
        atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    else:
        atomic_write_text(
            path, json.dumps({**header, "items": records}, indent=2, ensure_ascii=False) + "\n"
        )
