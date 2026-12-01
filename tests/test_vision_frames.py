"""vision_tag frame extraction: the video is copied to the item's scratch dir before any
probe/seek, and a frame call that times out is logged and counted, never swallowed."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from ultron_worker.jobs import vision
from ultron_worker.jobs.base import SCRATCH_DIR, CopyFailed, JobContext, JobStopped

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell stubs")

FFPROBE = """#!/bin/sh
for a; do last=$a; done
[ -n "$STUB_PROBE_FAIL" ] && { echo "moov atom not found" >&2; exit 1; }
state=probe; [ -f "$last" ] || state=probe-missing
echo "$state $last" >> "$STUB_LOG"
echo '{"streams": [{"codec_name": "hevc", "width": 3840, "height": 2160}],'
echo ' "format": {"duration": "10.0"}}'
"""
FFMPEG = """#!/bin/sh
ss=""; in=""; prev=""
for a; do
  [ "$prev" = "-ss" ] && ss=$a
  [ "$prev" = "-i" ] && in=$a
  prev=$a; last=$a
done
echo "ffmpeg $ss $in" >> "$STUB_LOG"
echo "stdin $(readlink /proc/self/fd/0 2>/dev/null || echo unknown)" >> "$STUB_LOG"
case " $* " in *" -nostdin "*) ;; *) echo "no -nostdin" >> "$STUB_LOG";; esac
case " $STUB_HANG " in *" $ss "*) exec sleep 5;; esac
printf 'jpg' > "$last"
"""


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    """Stub ffprobe (10 s video) / ffmpeg on PATH; ``STUB_HANG`` seek offsets sleep 5 s."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("ffprobe", FFPROBE), ("ffmpeg", FFMPEG)):
        script = bin_dir / name
        script.write_text(body)
        script.chmod(0o755)
    log = tmp_path / "stub.log"
    log.touch()
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("STUB_LOG", str(log))
    monkeypatch.setenv("STUB_HANG", "")
    monkeypatch.setenv("STUB_PROBE_FAIL", "")
    monkeypatch.setattr(vision, "FRAME_TIMEOUT", 0.5)
    return log


def _share_video(tmp_path: Path, name: str = "C9001.MP4") -> Path:
    share = tmp_path / "NAS" / "Natick"
    share.mkdir(parents=True)
    video = share / name
    video.write_bytes(b"\0" * 4096)
    return video


def test_share_video_is_copied_to_scratch_before_probing(make, tmp_path, stubs) -> None:
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    runner.tick()
    assert bb.tasks["t1"]["status"] == "done"
    calls = stubs.read_text().splitlines()
    probes = [c for c in calls if c.startswith("probe")]
    seeks = [c.split(" ", 2)[2] for c in calls if c.startswith("ffmpeg")]
    assert len(probes) == 1 and probes[0].startswith("probe ")  # the copy existed when probed
    probed = Path(probes[0].split(" ", 1)[1])
    assert probed != video and SCRATCH_DIR in probed.parts and probed.suffix == ".mp4"
    assert len(seeks) == 4 and set(seeks) == {str(probed)}  # every seek reads the local copy
    assert not probed.exists()  # dies with the scratch dir
    assert len(ollama.calls[0]["images"]) == 4
    lines = (tmp_path / "tags.jsonl").read_text().splitlines()
    [record] = [json.loads(x) for x in lines if "C9001.MP4" in x]
    assert record["frames"] == 4 and record["frame_timeouts"] == 0


def test_frame_timeout_is_logged_and_counted(make, tmp_path, stubs, monkeypatch, caplog) -> None:
    monkeypatch.setenv("STUB_HANG", "2.00")  # frame 0 of 4 (at 2.00 s of 10 s) hangs
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="ultron"):
        runner.tick()
    assert time.monotonic() - started < 4  # killed at FRAME_TIMEOUT, not left to sleep
    assert bb.tasks["t1"]["status"] == "done"
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    msg = warning.getMessage()
    assert str(video) in msg and "frame 0/4" in msg and "timed out after 0.5s" in msg
    [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("item ")]
    assert " done in " in line and "frame_timeouts 1" in line
    for phase in ("stat ", "frames ", "model ", "other ", "post "):
        assert phase in line, line
    key = str(video.resolve())
    checkpoint = runner.store.item_results("t1")[key]
    assert checkpoint["frames"] == 3 and checkpoint["frame_timeouts"] == 1
    assert len(ollama.calls[0]["images"]) == 3
    [event] = [
        e for e in bb.events if e["action"] == "ultron.progress" and e["data"]["current_item"]
    ]
    assert event["data"]["last_item"]["counts"] == {"frame_timeouts": 1}
    assert "frame_timeouts 1" in event["summary"]


def test_hung_frame_calls_fail_the_item_fast(make, tmp_path, stubs, monkeypatch, caplog):
    """Every seek hangs: the item stops after MAX_FRAME_TIMEOUTS calls (not one per frame) and
    is skipped with a distinct error naming the policy and the video stream."""
    monkeypatch.setenv("STUB_HANG", "2.00 4.00 6.00 8.00")
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="ultron"):
        runner.tick()
    assert time.monotonic() - started < 2 * vision.MAX_FRAME_TIMEOUTS * vision.FRAME_TIMEOUT + 2
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("timed out" in w for w in warnings) == vision.MAX_FRAME_TIMEOUTS == 2
    assert sum(c.startswith("ffmpeg") for c in stubs.read_text().splitlines()) == 2
    result = runner.store.item_results("t1")[str(video.resolve())]
    assert result["skipped"].startswith("frame extraction timed out: 2 frame call(s) ran past")
    assert "hevc" in result["skipped"] and "3840x2160" in result["skipped"]
    assert not ollama.calls
    [line] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("item ")]
    assert " skipped in " in line and "frame_timeouts 2" in line


def test_frames_budget_bounds_the_item(make, tmp_path, stubs, monkeypatch) -> None:
    monkeypatch.setenv("STUB_HANG", "2.00 4.00 6.00 8.00")
    monkeypatch.setattr(vision, "MAX_FRAME_TIMEOUTS", 99)
    monkeypatch.setattr(vision, "FRAMES_BUDGET", 1.2)  # room for 2.4 calls of 0.5 s
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    started = time.monotonic()
    runner.tick()
    assert time.monotonic() - started < 3
    assert sum(c.startswith("ffmpeg") for c in stubs.read_text().splitlines()) == 3
    result = runner.store.item_results("t1")[str(video.resolve())]
    assert result["skipped"].startswith("frame extraction timed out: 3 frame call(s)")


def test_frame_calls_never_inherit_the_runners_stdin(make, tmp_path, stubs) -> None:
    """Under the desktop app the runner's stdin is the app's pipe; ffmpeg must not see it."""
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    runner.tick()
    calls = stubs.read_text().splitlines()
    stdins = [c for c in calls if c.startswith("stdin ")]
    assert len(stdins) == 4 and all(c == "stdin /dev/null" for c in stdins)
    assert "no -nostdin" not in calls


def test_failed_keyframe_call_gets_one_accurate_try(make, tmp_path, stubs, monkeypatch) -> None:
    fail_keyframe = (
        'case " $* " in *" -skip_frame nokey "*) echo "keyframe" >> "$STUB_LOG"; '
        'echo "bad keyframe" >&2; exit 1;; esac\n'
    )
    script = tmp_path / "bin" / "ffmpeg"
    body = script.read_text().replace('echo "ffmpeg $ss', fail_keyframe + 'echo "ffmpeg $ss', 1)
    script.write_text(body)
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    runner.tick()
    calls = stubs.read_text().splitlines()
    assert calls.count("keyframe") == 4 and sum(c.startswith("ffmpeg") for c in calls) == 4
    result = runner.store.item_results("t1")[str(video.resolve())]
    assert result["frames"] == 4 and result["frame_timeouts"] == 0


def test_stalled_scratch_copy_is_bounded_and_fails_as_a_copy_failure(
    make, tmp_path, stubs, monkeypatch, caplog
) -> None:
    monkeypatch.setattr(vision, "COPY_SCRIPT", "import time; time.sleep(5)")  # share read hangs
    monkeypatch.setattr(vision, "COPY_STALL_SECONDS", 0.5)
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="ultron"):
        runner.tick()
    assert time.monotonic() - started < 4  # the job thread is not held by the stalled read
    result = runner.store.item_results("t1")[str(video.resolve())]
    assert result["failed"].startswith("copy to scratch stalled: no data from the share")
    assert "skipped" not in result and "unreadable" not in result["failed"]
    assert runner.store.job("t1")["status"] == "retry_wait"  # retried, not settled
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(str(video) in w and "copy to scratch stalled" in w for w in warnings)
    assert not stubs.read_text() and not ollama.calls  # never probed or seeked


def _slow_copy(monkeypatch, delay: float) -> None:
    """The real copy script, sleeping ``delay`` after every 512-byte chunk."""
    script = "import time\n" + vision.COPY_SCRIPT.replace(
        "print(n, flush=True)\n", f"print(n, flush=True)\n        time.sleep({delay})\n"
    )
    monkeypatch.setattr(vision, "COPY_SCRIPT", script)
    monkeypatch.setattr(vision, "COPY_CHUNK", 512)


def test_slow_copy_that_keeps_moving_completes(make, tmp_path, stubs, monkeypatch) -> None:
    # 8 chunks 0.25 s apart: 2 s in all, four times the stall window, at ~2 kB/s
    _slow_copy(monkeypatch, 0.25)
    monkeypatch.setattr(vision, "COPY_STALL_SECONDS", 0.5)
    monkeypatch.setattr(vision, "COPY_FLOOR_BYTES_PER_S", 100)
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    started = time.monotonic()
    runner.tick()
    assert time.monotonic() - started >= 2 * vision.COPY_STALL_SECONDS
    assert bb.tasks["t1"]["status"] == "done"
    result = runner.store.item_results("t1")[str(video.resolve())]
    assert result["frames"] == 4 and result["caption"]
    assert len(ollama.calls[0]["images"]) == 4


def test_time_asleep_counts_against_neither_copy_limit(tmp_path, stubs, monkeypatch) -> None:
    _slow_copy(monkeypatch, 0.1)
    monkeypatch.setattr(vision, "COPY_STALL_SECONDS", 0.5)
    monkeypatch.setattr(vision, "COPY_FLOOR_BYTES_PER_S", 4096)  # cap: 0.5 s + 1 s
    monkeypatch.setattr(vision, "COPY_ASLEEP_SECONDS", 2)
    real = time.monotonic
    calls = {"n": 0}

    def clock() -> float:  # the laptop sleeps for 1000 s after the copy's second poll
        calls["n"] += 1
        return real() + (1000 if calls["n"] > 3 else 0)

    monkeypatch.setattr(vision.time, "monotonic", clock)
    video = _share_video(tmp_path)
    ctx = JobContext(task_id="t1", ollama=None, allowed_roots=(tmp_path,), work_dir=tmp_path)
    vision.VisionTag()._copy(video, tmp_path / "copy.mp4", ctx)
    assert (tmp_path / "copy.mp4").read_bytes() == video.read_bytes()


def test_copy_deadline_scales_with_size_at_the_floor(tmp_path, stubs, monkeypatch) -> None:
    _slow_copy(monkeypatch, 0.2)  # moving, so never a stall, but far below the floor
    monkeypatch.setattr(vision, "COPY_STALL_SECONDS", 0.5)
    monkeypatch.setattr(vision, "COPY_FLOOR_BYTES_PER_S", 4096)  # cap: 0.5 s + 1 s
    video = _share_video(tmp_path)
    ctx = JobContext(task_id="t1", ollama=None, allowed_roots=(tmp_path,), work_dir=tmp_path)
    started = time.monotonic()
    with pytest.raises(CopyFailed, match=r"^copy to scratch timed out after 2s .* copied\)$"):
        vision.VisionTag()._copy(video, tmp_path / "copy.mp4", ctx)
    assert 1.4 <= time.monotonic() - started < 3


def test_failed_or_short_copy_is_a_copy_failure(tmp_path, stubs, monkeypatch) -> None:
    video = _share_video(tmp_path)
    ctx = JobContext(task_id="t1", ollama=None, allowed_roots=(tmp_path,), work_dir=tmp_path)
    local = tmp_path / "copy.mp4"
    monkeypatch.setattr(vision, "COPY_SCRIPT", "import sys; sys.exit('share went away')")
    with pytest.raises(CopyFailed, match="^copy to scratch failed: share went away"):
        vision.VisionTag()._copy(video, local, ctx)
    short = "import sys; open(sys.argv[2], 'wb').write(b'x' * 100); print(100)"
    monkeypatch.setattr(vision, "COPY_SCRIPT", short)
    with pytest.raises(CopyFailed, match=r"^copy to scratch incomplete: 100 B landed"):
        vision.VisionTag()._copy(video, local, ctx)
    with pytest.raises(CopyFailed, match="^copy to scratch failed: can't stat the source"):
        vision.VisionTag()._copy(tmp_path / "gone.mp4", local, ctx)


def test_corrupt_video_that_copies_is_unreadable_not_a_copy_failure(
    make, tmp_path, stubs, monkeypatch
) -> None:
    monkeypatch.setenv("STUB_PROBE_FAIL", "1")
    video = _share_video(tmp_path)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    runner.tick()
    result = runner.store.item_results("t1")[str(video.resolve())]
    assert result["skipped"].startswith("unreadable video:") and "copy" not in result["skipped"]
    assert bb.tasks["t1"]["status"] == "done" and not ollama.calls


def test_copy_failures_resume_from_the_checkpoint(make, tmp_path, stubs, monkeypatch) -> None:
    video = _share_video(tmp_path)
    for name in ("C9002.MP4", "C9003.MP4"):
        (video.parent / name).write_bytes(b"\0" * 4096)
    runner, bb, ollama = make()
    bb.add("t1", inputs=[str(video.parent)], output=str(tmp_path / "tags.jsonl"))
    real = vision.COPY_SCRIPT
    calls = {"n": 0}
    original = vision.VisionTag._copy

    def share_drops_after_first(self, path, local, ctx):
        calls["n"] += 1
        if calls["n"] > 1:
            monkeypatch.setattr(vision, "COPY_SCRIPT", "import sys; sys.exit('share went away')")
        try:
            original(self, path, local, ctx)
        finally:
            monkeypatch.setattr(vision, "COPY_SCRIPT", real)

    monkeypatch.setattr(vision.VisionTag, "_copy", share_drops_after_first)
    runner.tick()
    first = runner.store.item_results("t1")
    assert sum("caption" in r for r in first.values()) == 1
    assert (
        sum(r.get("failed", "").startswith("copy to scratch failed") for r in first.values()) == 2
    )
    assert runner.store.job("t1")["status"] == "retry_wait"
    monkeypatch.setattr(vision.VisionTag, "_copy", original)
    runner.tick()
    assert bb.tasks["t1"]["status"] == "done"
    assert all("caption" in r for r in runner.store.item_results("t1").values())
    assert len(ollama.calls) == 3  # the item done before the drop was not tagged again


def test_runner_stop_kills_a_stalled_scratch_copy(tmp_path, stubs, monkeypatch) -> None:
    pid_file = tmp_path / "copy.pid"
    script = (
        f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    )
    monkeypatch.setattr(vision, "COPY_SCRIPT", script)
    monkeypatch.setattr(vision, "COPY_STALL_SECONDS", 60)  # stall window far beyond the stop
    video = _share_video(tmp_path)
    ctx = JobContext(task_id="t1", ollama=None, allowed_roots=(tmp_path,), work_dir=tmp_path)
    timer = threading.Timer(1.0, ctx.stop.set)
    timer.start()
    started = time.monotonic()
    with pytest.raises(JobStopped):
        vision.VisionTag()._copy(video, tmp_path / "copy.mp4", ctx)
    assert time.monotonic() - started < 4
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # killed and reaped, not left running past the stop
