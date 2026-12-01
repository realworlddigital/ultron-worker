"""App controls: stop / cancel / reorder / pause land at item boundaries, with an audit trail."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path

import pytest

from ultron_worker.controls import ControlError
from ultron_worker.gui import StatusGui

from .conftest import FakeBackbone

# what apollo-backbone lets the ultron-runner key do to a task.local_job card
RUNNER_MOVES = {
    ("dispatched", "in_progress"),
    ("in_progress", "done"),
    ("in_progress", "needs_david"),
}


def card(bb: FakeBackbone, tid: str, library: Path, tmp_path: Path):
    return bb.add(tid, inputs=[str(library)], output=str(tmp_path / f"{tid}.jsonl"))


def notes(bb: FakeBackbone, tid: str) -> list[dict]:
    return [n for t, n in bb.notes if t == tid]


def claims(bb: FakeBackbone) -> list[str]:
    return [t for t, to in bb.transitions if to == "in_progress"]


def act_at(runner, ollama, n: int, *args) -> None:
    def hook(i: int) -> None:
        if i == n:
            runner.act(*args)

    ollama.hook = hook


def test_fifo_unchanged_without_a_local_order(make, library, tmp_path) -> None:
    runner, bb, _ = make()
    for tid in ("t1", "t2", "t3"):
        card(bb, tid, library, tmp_path)
    for _ in range(3):
        runner.tick()
    assert claims(bb) == ["t1", "t2", "t3"]
    assert runner.store.control("queue_order") is None


def test_gui_queue_order_changes_the_next_claim(make, library, tmp_path) -> None:
    runner, bb, _ = make()
    for tid in ("t1", "t2", "t3"):
        card(bb, tid, library, tmp_path)
    runner.stop.set()  # list only
    runner.tick()
    runner.stop.clear()
    assert [q["task_id"] for q in runner.board.snapshot()["queue"]] == ["t1", "t2", "t3"]
    assert runner.act("next", "t3")["queue"] == ["t3", "t1", "t2"]
    assert runner.act("down", "t1")["queue"] == ["t3", "t2", "t1"]
    assert runner.act("up", "t1")["queue"] == ["t3", "t1", "t2"]
    assert runner.store.control("queue_order") == ["t3", "t1", "t2"]  # persisted
    card(bb, "t4", library, tmp_path)  # a new dispatch appends at the end
    for _ in range(4):
        runner.tick()
    assert claims(bb) == ["t3", "t1", "t2", "t4"]
    moved = [e for e in bb.events if e["action"] == "ultron.reprioritized"]
    assert [e["target"]["id"] for e in moved] == ["t3", "t1", "t1"]
    assert len(notes(bb, "t3")) >= 1 and "queue position 1 of 3" in notes(bb, "t3")[0]["body"]


def test_unordered_cards_fall_back_to_fifo_after_the_ordered_ones(make, library, tmp_path) -> None:
    runner, bb, _ = make()
    for tid in ("t1", "t2", "t3", "t4"):
        card(bb, tid, library, tmp_path)
    runner.store.set_control("queue_order", ["t3", "gone"])
    for _ in range(4):
        runner.tick()
    assert claims(bb) == ["t3", "t1", "t2", "t4"]


def test_stop_lands_at_the_next_item_boundary_and_keeps_progress(make, library, tmp_path) -> None:
    runner, bb, ollama = make()
    card(bb, "t1", library, tmp_path)
    card(bb, "t2", library, tmp_path)
    act_at(runner, ollama, 2, "stop", "t1")  # requested while item 2 is in flight
    runner.tick()
    assert len(ollama.calls) == 2  # item 2 finished and committed; item 3 never started
    job = runner.store.job("t1")
    assert job["done"] == 2 and job["status"] == "stopped"
    assert bb.tasks["t1"]["status"] == "in_progress"  # the runner key has no -> dispatched
    acts = bb.actions("t1")
    assert "ultron.control" in acts and "ultron.stopped" in acts and "ultron.completed" not in acts
    assert any("Stopped from the Ultron app at 2/5" in n["body"] for n in notes(bb, "t1"))

    ollama.hook = None
    runner.tick()  # the slot goes to the next card
    assert bb.tasks["t2"]["status"] == "done" and bb.tasks["t1"]["status"] == "in_progress"
    held = [q for q in runner.board.snapshot()["queue"] if q.get("held")]
    assert [(q["task_id"], q["held"]["why"]) for q in held] == [("t1", "stopped")]

    runner.act("resume", "t1")
    runner.tick()
    assert bb.tasks["t1"]["status"] == "done"
    # t2 seeds t1's two from its checkpoints and t1's resume seeds t2's: no image twice
    assert len(ollama.calls) == 2 + 3
    assert "ultron.resume_requested" in bb.actions("t1") and "ultron.resumed" in bb.actions("t1")


def test_stopped_card_survives_a_restart_held(make, library, tmp_path) -> None:
    runner, bb, ollama = make()
    card(bb, "t1", library, tmp_path)
    act_at(runner, ollama, 1, "stop", "t1")
    runner.tick()
    runner.store.close()
    ollama.hook = None
    again, _, _ = make(bb=bb, ollama=ollama)
    again.tick()
    assert bb.tasks["t1"]["status"] == "in_progress" and len(ollama.calls) == 1


@pytest.mark.parametrize("strict", [False, True])
def test_cancel_running_card(make, library, tmp_path, strict) -> None:
    runner, bb, ollama = make()
    if strict:
        bb.runner_moves = RUNNER_MOVES
    card(bb, "t1", library, tmp_path)
    card(bb, "t2", library, tmp_path)
    act_at(runner, ollama, 3, "cancel", "t1")
    runner.tick()  # halts after item 3
    assert runner.store.job("t1")["done"] == 3 and len(ollama.calls) == 3
    ollama.hook = None
    runner.tick()  # delivers the cancel, then claims t2
    if strict:  # today's apollo-backbone: refused, so needs_david with an action note
        assert bb.tasks["t1"]["status"] == "needs_david"
        assert any(
            n["kind"] == "action" and "move it to cancelled" in n["body"] for n in notes(bb, "t1")
        )
    else:
        assert bb.tasks["t1"]["status"] == "cancelled"
    assert bb.tasks["t2"]["status"] == "done"
    acts = bb.actions("t1")
    assert {"ultron.control", "ultron.halted", "ultron.cancelled"} <= set(acts)
    assert notes(bb, "t1")
    runner.tick()
    assert claims(bb).count("t1") == 1  # never resumed


@pytest.mark.parametrize("strict", [False, True])
def test_cancel_queued_card(make, library, tmp_path, strict) -> None:
    runner, bb, _ = make()
    if strict:
        bb.runner_moves = RUNNER_MOVES
    card(bb, "t1", library, tmp_path)
    card(bb, "t2", library, tmp_path)
    runner.act("pause")
    runner.tick()
    runner.act("cancel", "t1")
    runner.act("unpause")
    runner.tick()
    runner.tick()
    assert claims(bb) == ["t2"]
    assert bb.tasks["t1"]["status"] == ("dispatched" if strict else "cancelled")
    assert {"ultron.control", "ultron.cancelled"} <= set(bb.actions("t1"))
    assert notes(bb, "t1")
    if strict:
        assert notes(bb, "t1")[-1]["kind"] == "action"
        held = runner.store.control("held")["t1"]
        assert held["why"] == "cancelled" and held["result"] == "skipped"


def test_pause_queue_claims_nothing_until_resumed(make, library, tmp_path) -> None:
    runner, bb, ollama = make()
    card(bb, "t1", library, tmp_path)
    runner.act("pause")
    for _ in range(3):
        runner.tick()
    assert claims(bb) == [] and runner.board.snapshot()["controls"]["queue_paused"] is True
    runner.act("unpause")
    runner.tick()
    assert bb.tasks["t1"]["status"] == "done"


def test_pause_mid_run_finishes_the_item_and_resumes_first(make, library, tmp_path) -> None:
    runner, bb, ollama = make()
    card(bb, "t1", library, tmp_path)
    card(bb, "t2", library, tmp_path)
    act_at(runner, ollama, 2, "pause")
    runner.tick()
    assert runner.store.job("t1")["done"] == 2 and bb.tasks["t1"]["status"] == "in_progress"
    assert {"ultron.queue_paused", "ultron.paused"} <= set(bb.actions("t1"))
    assert any("Queue paused" in n["body"] for n in notes(bb, "t1"))
    ollama.hook = None
    runner.tick()
    assert claims(bb) == ["t1"]
    runner.act("unpause")
    runner.tick()
    assert bb.tasks["t1"]["status"] == "done" and bb.tasks["t2"]["status"] == "dispatched"


def test_backbone_side_cancel_lands_at_the_next_boundary(make, library, tmp_path) -> None:
    """The manager-view cancel Apollo used on Nov 29: the card moves to cancelled on the
    backbone; the runner sees it on its next poll and frees the slot after the current item."""
    runner, bb, ollama = make(background=True)
    card(bb, "t1", library, tmp_path)
    card(bb, "t2", library, tmp_path)
    in_item, polled = threading.Event(), threading.Event()

    def hook(n: int) -> None:
        if n == 2:
            bb.tasks["t1"]["status"] = "cancelled"  # what POST /manager/controls cancel does
            in_item.set()
            polled.wait(5)

    ollama.hook = hook
    runner.tick()
    assert in_item.wait(5)
    runner.tick()  # the normal poll tick, while item 2 is in flight
    polled.set()
    runner._job_thread.join(5)
    ollama.hook = None
    assert runner.store.job("t1")["done"] == 2 and runner.store.job("t1")["status"] == "cancelled"
    runner.flush_outbox()
    assert "ultron.stopped" in bb.actions("t1") and "ultron.completed" not in bb.actions("t1")
    assert any("cancelled" in n["body"] for n in notes(bb, "t1"))
    runner.tick()
    runner._job_thread.join(10)
    assert bb.tasks["t2"]["status"] == "done"


def test_controls_reject_what_isnt_there(make, library, tmp_path) -> None:
    runner, bb, _ = make()
    card(bb, "t1", library, tmp_path)
    runner.stop.set()
    runner.tick()
    for args in (("stop", "t1"), ("up", "nope"), ("resume", "t1"), ("fly", "t1"), ("stop", None)):
        with pytest.raises(ControlError):
            runner.act(*args)
    assert bb.notes == [] and runner.act("next", "t1")["changed"] is False


def post(
    g: StatusGui, body, *, token: str | None, host=None, origin=None, ctype="application/json"
):
    h, p = g.server.server_address[:2]
    conn = http.client.HTTPConnection(h, p, timeout=5)
    headers = {"Host": host or f"127.0.0.1:{p}", "Content-Type": ctype}
    if token is not None:
        headers["X-Ultron-Control"] = token
    if origin:
        headers["Origin"] = origin
    conn.request("POST", "/api/control", body=json.dumps(body), headers=headers)
    resp = conn.getresponse()
    out = resp.read()
    conn.close()
    return resp.status, out


def test_gui_control_endpoint_is_token_gated_loopback_json(make, library, tmp_path) -> None:
    runner, bb, _ = make()
    card(bb, "t1", library, tmp_path)
    card(bb, "t2", library, tmp_path)
    runner.stop.set()
    runner.tick()
    g = StatusGui(runner.board, host="127.0.0.1", port=0, control=runner.act).start()
    try:
        h, p = g.server.server_address[:2]
        conn = http.client.HTTPConnection(h, p, timeout=5)
        conn.request("GET", "/", headers={"Host": f"127.0.0.1:{p}"})
        assert g.token.encode() in conn.getresponse().read()
        conn.close()
        body = {"action": "next", "task_id": "t2"}
        assert post(g, body, token=None)[0] == 403
        assert post(g, body, token="nope")[0] == 403
        assert post(g, body, token=g.token, host="evil.example")[0] == 403
        assert post(g, body, token=g.token, origin="https://evil.example")[0] == 403
        assert post(g, body, token=g.token, ctype="text/plain")[0] == 415
        assert runner.store.control("queue_order") is None
        status, out = post(g, body, token=g.token, origin=f"http://127.0.0.1:{p}")
        assert status == 200 and json.loads(out)["queue"] == ["t2", "t1"]
        assert post(g, {"action": "stop", "task_id": "t1"}, token=g.token)[0] == 409
        assert post(g, {"nope": 1}, token=g.token)[0] == 400
    finally:
        g.close()


def test_view_only_gui_has_no_token_and_refuses_controls(make) -> None:
    runner, _, _ = make()
    g = StatusGui(runner.board, host="127.0.0.1", port=0).start()
    try:
        h, p = g.server.server_address[:2]
        conn = http.client.HTTPConnection(h, p, timeout=5)
        conn.request("GET", "/", headers={"Host": f"127.0.0.1:{p}"})
        page = conn.getresponse().read()
        conn.close()
        assert b"{{CONTROL_TOKEN}}" not in page and g.token.encode() not in page
        assert post(g, {"action": "pause"}, token=g.token)[0] == 405
    finally:
        g.close()


def test_snapshot_carries_phase_timing_and_controls(make, library, tmp_path) -> None:
    runner, bb, ollama = make()
    card(bb, "t1", library, tmp_path)
    seen: list = []
    ollama.hook = lambda n: seen.append(runner.board.snapshot()) if n == 3 else None
    runner.tick()
    cur = seen[0]["current"]
    assert cur["last_item"]["phases"] and "post" in cur["last_item"]["phases"]
    assert seen[0]["controls"]["queue_paused"] is False
    assert time.time() - seen[0]["ts"] < 60


def test_halt_during_the_last_item_still_lands(make, library, tmp_path) -> None:
    runner, bb, ollama = make()
    card(bb, "t1", library, tmp_path)
    act_at(runner, ollama, 5, "stop", "t1")  # 5 items: requested during the last one
    runner.tick()
    assert runner.store.job("t1")["done"] == 5 and runner.store.job("t1")["status"] == "stopped"
    assert bb.tasks["t1"]["status"] == "in_progress" and "ultron.completed" not in bb.actions("t1")
    ollama.hook = None
    runner.act("resume", "t1")
    runner.tick()
    assert bb.tasks["t1"]["status"] == "done" and len(ollama.calls) == 5


def test_pending_cancel_of_a_card_closed_meanwhile_doesnt_wedge_a_restart(
    make, library, tmp_path
) -> None:
    runner, bb, _ = make()
    card(bb, "t1", library, tmp_path)
    card(bb, "t2", library, tmp_path)
    runner.act("pause")
    runner.tick()
    runner.act("cancel", "t1")
    runner.act("unpause")
    runner.store.close()
    bb.tasks["t1"]["status"] = "cancelled"  # closed elsewhere before the cancel was delivered
    again, _, _ = make(bb=bb)
    again.bb._own.clear()  # a fresh process has seen no cards yet
    again.tick()
    assert "t1" not in again.store.control("held")  # settled, then pruned: the card is closed
    assert bb.transitions.count(("t1", "cancelled")) == 0
    assert bb.tasks["t2"]["status"] == "done"


@pytest.mark.parametrize(("control", "abandons"), [("cancel", True), ("stop", False)])
def test_a_cancelled_run_lets_its_kind_release_partial_work(
    make, library, tmp_path, monkeypatch, control, abandons
) -> None:
    from ultron_worker.jobs.base import JobKind

    seen: list[int] = []
    monkeypatch.setattr(JobKind, "abandon", lambda self, spec, done, ctx: seen.append(len(done)))
    runner, bb, ollama = make()
    card(bb, "t1", library, tmp_path)
    act_at(runner, ollama, 2, control, "t1")
    runner.tick()
    assert seen == ([2] if abandons else [])
