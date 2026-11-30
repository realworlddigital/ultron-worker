"""The app's controls over what the runner does: stop / cancel the running card, reorder or
cancel a queued card, pause and resume the queue.

Controls land at item boundaries only: the job loop asks :meth:`Controls.halt_for` before each
item, and every item already commits atomically, so a halt never leaves half an item. The queue
order, the queue pause and the held (stopped / cancelled) cards persist in the state DB, so a
restart keeps them. Every action is recorded on the affected card as an ``ultron.*`` event and a
note (queued through the runner's outbox, never a network call on the GUI or job thread).

The runner key's lifecycle moves are claim (dispatched -> in_progress) and close (in_progress ->
done | needs_david); see the README for how stop and cancel fit inside them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from .state import Store, now_iso

ORDER, PAUSED, HELD = "queue_order", "queue_paused", "held"
STOPPED, CANCELLED = "stopped", "cancelled"
BY = "the Ultron app"
MOVES = ("up", "down", "next")

Emit = Callable[..., None]  # emit(action, tid, summary, *, severity, **data)
Note = Callable[..., None]  # note(tid, body, *, kind)


class ControlError(ValueError):
    """An action the current state doesn't allow (unknown card, nothing running, ...)."""


class Controls:
    def __init__(self, store: Store, *, emit: Emit, note: Note, wake: Callable[[], None]) -> None:
        self.store = store
        self.emit, self.note, self.wake = emit, note, wake
        self._lock = threading.Lock()
        self._pending: dict[str, str] = {}  # running card -> stop | cancel | pause | external:<to>
        self.current: str | None = None
        self.queue: list[str] = []  # the claimable dispatched cards, in effective claim order

    # ---- persisted state ----------------------------------------------------
    @property
    def paused(self) -> bool:
        return bool(self.store.control(PAUSED, False))

    def order(self) -> list[str]:
        return list(self.store.control(ORDER, []))

    def held(self) -> dict[str, dict[str, Any]]:
        return dict(self.store.control(HELD, {}))

    def is_held(self, tid: str) -> bool:
        return tid in self.held()

    def hold(self, tid: str, why: str, **extra: Any) -> None:
        with self._lock:
            held = self.held()
            held[tid] = {"why": why, "at": now_iso(), "by": BY, **extra}
            self.store.set_control(HELD, held)
            self.queue = [t for t in self.queue if t != tid]

    def update_hold(self, tid: str, **fields: Any) -> None:
        with self._lock:
            held = self.held()
            if tid in held:
                held[tid].update(fields)
                self.store.set_control(HELD, held)

    def release(self, tid: str) -> dict[str, Any] | None:
        with self._lock:
            held = self.held()
            rec = held.pop(tid, None)
            self.store.set_control(HELD, held)
        return rec

    # ---- claim order ----------------------------------------------------------
    def claim_order(self, dispatched: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``dispatched`` (oldest first) minus held cards, in the stored order; cards the order
        doesn't name follow in FIFO order (so new dispatches append at the end). No stored
        order = FIFO, unchanged."""
        held = self.held()
        pos = {t: i for i, t in enumerate(self.order())}
        live = [t for t in dispatched if t["id"] not in held]
        return sorted(live, key=lambda t: pos.get(t["id"], len(pos)))

    def observe(self, open_ids: set[str], queue: list[str], current: str | None) -> None:
        """After a good poll: remember the claimable queue, and drop stored order entries and
        holds for cards that left the runner's open cards (closed, moved to backlog, ...).
        An undelivered cancel is kept until it reaches the backbone."""
        with self._lock:
            self.queue, self.current = list(queue), current
            order = self.order()
            kept = [t for t in order if t in open_ids]
            if kept != order:
                self.store.set_control(ORDER, kept)
            held = self.held()
            live = {
                t: r
                for t, r in held.items()
                if t in open_ids or (r["why"] == CANCELLED and not r.get("reported"))
            }
            if live != held:
                self.store.set_control(HELD, live)

    # ---- the job loop's side ----------------------------------------------------
    def halt_for(self, tid: str) -> str | None:
        """Checked at every item boundary: the control that stops this run, if any."""
        with self._lock:
            pending = self._pending.get(tid)
        if pending is None and self.paused:
            return "pause"
        return pending

    def external(self, tid: str, status: str) -> None:
        """The running card was moved off in_progress outside the runner (a manager-view
        cancel, David on the board): halt at the next boundary."""
        with self._lock:
            self._pending.setdefault(tid, f"external:{status}")

    def finished(self, tid: str) -> None:
        with self._lock:
            self._pending.pop(tid, None)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            pending = dict(self._pending)
        return {
            "queue_paused": self.paused,
            "order_set": bool(self.order()),
            "pending": pending,
            "held": self.held(),
            "actions": ["stop", "cancel", "up", "down", "next", "resume", "pause", "unpause"],
        }

    # ---- GUI actions ----------------------------------------------------------
    def act(self, action: str, tid: str | None = None) -> dict[str, Any]:
        if action in ("pause", "unpause"):
            return self._pause(action == "pause")
        if not tid:
            raise ControlError(f"{action} needs a task_id")
        if action == "stop":
            return self._halt(tid, "stop")
        if action == "cancel":
            if tid == self.current:
                return self._halt(tid, "cancel")
            return self._cancel_queued(tid)
        if action in MOVES:
            return self._move(tid, action)
        if action == "resume":
            return self._resume(tid)
        raise ControlError(f"unknown action {action!r}")

    def _halt(self, tid: str, what: str) -> dict[str, Any]:
        if tid != self.current:
            raise ControlError(f"{tid} is not the running card")
        with self._lock:
            if self._pending.get(tid) == what:
                return {"ok": True, "changed": False, "pending": what}
            self._pending[tid] = what
        verb = "Stop" if what == "stop" else "Cancel"
        self.emit(
            "control",
            tid,
            f"Ultron app: {verb.lower()} requested for {tid}; lands at the next item boundary",
            control=what,
            by=BY,
        )
        return {"ok": True, "changed": True, "pending": what}

    def _cancel_queued(self, tid: str) -> dict[str, Any]:
        if tid not in self.queue and not (self.held().get(tid) or {}).get("why") == STOPPED:
            raise ControlError(f"{tid} is not in Ultron's queue")
        self.hold(tid, CANCELLED, reported=False, done=None)
        summary = f"Ultron app: cancelled queued card {tid}"
        self.emit("control", tid, summary, control="cancel", by=BY)
        self.wake()
        return {"ok": True, "changed": True, "held": CANCELLED}

    def _move(self, tid: str, how: str) -> dict[str, Any]:
        with self._lock:
            queue = list(self.queue)
            if tid not in queue:
                raise ControlError(f"{tid} is not a queued card (only dispatched cards reorder)")
            i = queue.index(tid)
            j = 0 if how == "next" else max(0, i - 1) if how == "up" else min(len(queue) - 1, i + 1)
            if i == j:
                return {"ok": True, "changed": False, "queue": queue}
            queue.insert(j, queue.pop(i))
            self.queue = queue
            self.store.set_control(ORDER, queue)
        self.emit(
            "reprioritized",
            tid,
            f"Ultron app moved {tid} to queue position {j + 1} of {len(queue)}",
            position=j,
            queue=queue,
            by=BY,
        )
        self.note(
            tid,
            f"Moved {how} to queue position {j + 1} of {len(queue)} from {BY} "
            f"(local claim order: {', '.join(queue)}).",
        )
        self.wake()
        return {"ok": True, "changed": True, "queue": queue}

    def _resume(self, tid: str) -> dict[str, Any]:
        rec = self.held().get(tid)
        if not rec or rec["why"] != STOPPED:
            raise ControlError(f"{tid} is not a stopped card")
        self.release(tid)
        self.emit("resume_requested", tid, f"Ultron app: resume {tid} (stopped card)", by=BY)
        self.note(tid, f"Resumed from {BY}: Ultron picks it up from its checkpoint.")
        self.wake()
        return {"ok": True, "changed": True}

    def _pause(self, on: bool) -> dict[str, Any]:
        with self._lock:
            if self.paused == on:
                return {"ok": True, "changed": False, "queue_paused": on}
            self.store.set_control(PAUSED, on)
            cur = self.current
        if cur:
            word = "paused" if on else "resumed"
            self.emit(
                "queue_paused" if on else "queue_resumed",
                cur,
                f"Ultron app {word} the queue"
                + (" (this card halts at the next item boundary)" if on else ""),
                by=BY,
            )
            if on:
                self.note(
                    cur,
                    f"Queue paused from {BY}: this card halts after its current item, keeps "
                    "its checkpoint and resumes first when the queue resumes.",
                )
        self.wake()
        return {"ok": True, "changed": True, "queue_paused": on}
