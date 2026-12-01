"""Diagnose slow vision_tag frame calls on one video: its stream properties, then the four
frame positions timed with the pre-0.8.2 command (frame-accurate seek, inherited stdin) and
with the current one (keyframe seek, stdin detached). Stdlib only; run it on the runner box:

    python scripts/frame_diag.py "D:\\path\\C0529.MP4" [--timeout 90]

Copy the file to a local disk first to time decode only (vision_tag seeks a local copy)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--timeout", type=float, default=90)
    ap.add_argument("--frames", type=int, default=4)
    args = ap.parse_args()
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        print("ffmpeg/ffprobe not on PATH")
        return 2
    version = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True).stdout
    print(version.split("\n")[0])
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "format=duration,size,bit_rate:stream=codec_name,profile,width,height,pix_fmt,"
         "avg_frame_rate,field_order,has_b_frames,refs",
         "-of", "json", str(args.video)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=args.timeout,
    )  # fmt: skip
    doc = json.loads(probe.stdout or "{}")
    print(json.dumps(doc, indent=1))
    duration = float(doc.get("format", {}).get("duration") or 0)
    keys = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
         "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(args.video)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    times = [float(x) for x in keys.stdout.split() if x.replace(".", "", 1).isdigit()]
    if len(times) > 1:
        gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
        print(f"keyframes: {len(times)}, gap avg {sum(gaps) / len(gaps):.2f}s max {max(gaps):.2f}s")
    side = "scale='min(768,iw)':-2"
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "f.jpg")
        for label, stdin, cmd in (
            ("old: accurate seek, inherited stdin", None,
             lambda at: [ffmpeg, "-v", "error", "-y", "-ss", f"{at:.2f}", "-i", str(args.video),
                         "-frames:v", "1", "-vf", side, out]),
            ("new: keyframe seek, -nostdin", subprocess.DEVNULL,
             lambda at: [ffmpeg, "-nostdin", "-v", "error", "-y", "-threads", "1",
                         "-skip_frame", "nokey", "-noaccurate_seek", "-ss", f"{at:.2f}",
                         "-i", str(args.video), "-an", "-sn", "-dn", "-frames:v", "1",
                         "-vf", side, out]),
        ):  # fmt: skip
            print(label)
            for i in range(args.frames):
                at = duration * (i + 1) / (args.frames + 1)
                t0 = time.monotonic()
                try:
                    p = subprocess.run(cmd(at), stdin=stdin, capture_output=True, text=True,
                                       timeout=args.timeout)  # fmt: skip
                    what = "ok" if p.returncode == 0 else f"exit {p.returncode}: {p.stderr[-200:]}"
                except subprocess.TimeoutExpired:
                    what = f"TIMED OUT after {args.timeout:g}s"
                print(f"  frame {i} at {at:.2f}s: {time.monotonic() - t0:.2f}s {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
