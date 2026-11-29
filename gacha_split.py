#!/usr/bin/env python3
"""
gacha_split.py — a long video cut into parts, so the Videos tab can pick
which stretches of it a show may use.

A feature film or a two-hour tape is one file in videos/: ticked, the
whole thing is the pool, and the backdrop lands anywhere in it. Split,
it becomes the set folder videos/<name>/ holding <name>_001, _002, ...
of a given length each, one leaf per part in the Videos tab, and the
ticks choose the parts. The movie itself stays where it is (untick it).

Two ways to cut, both with the ffmpeg gacha_video already uses (the
imageio-ffmpeg build when none is on PATH; no ffprobe needed):

  copy    the picture and the sound as they are, no re-encode: a 2 GB
          film is in parts in well under a minute. The cuts land on the
          keyframes at or after the asked length, so the parts run a
          little long and uneven (a few seconds at most).
  seek    re-encoded to the spec gacha_transcode.py uses, 1080p at most,
          30 fps at most, MJPEG in a .mov: every frame a keyframe, a seek
          lands in 15 ms on the downbeat, and the parts are exact. Slow:
          minutes for a film, roughly real time at 1080p.

    python3 gacha_split.py videos/papa.mp4                 # 60 s parts, copy
    python3 gacha_split.py videos/papa.mp4 --seconds 30
    python3 gacha_split.py videos/papa.mp4 --seek          # MJPEG parts
    python3 gacha_split.py videos/papa.mp4 --from 10:00 --to 25:00
    python3 gacha_split.py videos/papa.mp4 --dry-run

The Videos tab has the same thing as a row under the list: pick the
video, choose the part length, Split.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

from gacha_engine import NO_WINDOW, ffmpeg_exe

BASE = Path(__file__).parent
VIDEOS_DIR = BASE / "videos"
DEFAULT_SECONDS = 60
SEEK_HEIGHT, SEEK_FPS, SEEK_QUALITY = 1080, 30, 6      # gacha_transcode.py's defaults

_DURATION = re.compile(r"Duration:\s*(\d+):(\d\d):(\d\d(?:\.\d+)?)")
_FPS = re.compile(r"(\d+(?:\.\d+)?)\s*fps")
_OUT_TIME = re.compile(r"^out_time=(\d+):(\d\d):(\d\d(?:\.\d+)?)")


def parse_time(text):
    """'90', '1:30', '0:01:30' or '1:30.5' -> seconds."""
    parts = str(text).strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(parts):
        raise ValueError(f"not a time: {text!r}")
    secs = 0.0
    for p in parts:
        secs = secs * 60 + float(p)
    return secs


def probe(src):
    """(duration in seconds, fps) read off `ffmpeg -i`, or (0, 0) when
    the file cannot be read."""
    try:
        out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(src)],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", **NO_WINDOW).stderr
    except OSError:
        return 0.0, 0.0
    m = _DURATION.search(out)
    dur = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else 0.0
    m = _FPS.search(out)
    return dur, (float(m.group(1)) if m else 0.0)


def parts_folder(src):
    """Where the parts go: a set folder in videos/ named after the file,
    so the Videos tab shows them as a node of their own."""
    return VIDEOS_DIR / Path(src).stem


def part_pattern(src, seek):
    return f"{Path(src).stem}_%03d{'.mov' if seek else Path(src).suffix.lower()}"


def split_cmd(src, folder, seconds, seek=False, start=None, end=None, fps=0.0):
    """The ffmpeg command: the segment muxer writes one file per
    `seconds`, numbered from 1, timestamps starting at 0 in each."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostats",
           "-progress", "pipe:1", "-y"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if end:
        cmd += ["-to", f"{end:.3f}"]
    cmd += ["-i", str(src)]
    if seek:
        vf = [f"scale=-2:'min({SEEK_HEIGHT},ih)'"]
        if fps > SEEK_FPS + 0.05 or fps == 0:
            vf.append(f"fps={SEEK_FPS}")
        cmd += ["-map", "0:v:0", "-map", "0:a?", "-vf", ",".join(vf),
                "-c:v", "mjpeg", "-q:v", str(SEEK_QUALITY), "-c:a", "copy"]
    else:
        cmd += ["-map", "0", "-c", "copy"]
    cmd += ["-f", "segment", "-segment_time", f"{seconds:g}",
            "-reset_timestamps", "1", "-segment_start_number", "1",
            str(Path(folder) / part_pattern(src, seek))]
    return cmd


def old_parts(src, folder):
    """The parts an earlier split of this file left in the folder: they go
    before a new split, so a shorter run leaves no stale tail behind."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    rx = re.compile(re.escape(Path(src).stem) + r"_\d{3}\.\w+$", re.IGNORECASE)
    return sorted(p for p in folder.iterdir() if p.is_file() and rx.match(p.name))


def run_split(src, seconds=DEFAULT_SECONDS, seek=False, start=None, end=None,
              say=print, progress=None, folder=None, proc_box=None):
    """Split `src`; `say` gets the log lines, `progress` (when given) the
    percent done, `proc_box` (a list) the Popen while it runs so a GUI can
    kill it. Returns the folder with the parts, or None on failure."""
    src = Path(src)
    if not src.is_file():
        say(f"✗ {src} is not a file")
        return None
    if seconds <= 0:
        say("✗ the part length must be positive")
        return None
    folder = Path(folder) if folder else parts_folder(src)
    dur, fps = probe(src)
    if dur <= 0:
        say(f"✗ ffmpeg cannot read {src.name}")
        return None
    lo = max(0.0, start or 0.0)
    hi = min(dur, end) if end else dur
    if hi <= lo:
        say(f"✗ nothing between {lo:.1f} s and {hi:.1f} s")
        return None
    span = hi - lo
    n = max(1, int(-(-span // seconds)))
    length = f"{dur / 60:.1f} min" if dur >= 60 else f"{dur:.1f} s"
    say(f"splitting {src.name} ({length}): about {n} parts of {seconds:g} s "
        f"into {folder.relative_to(BASE) if BASE in folder.parents else folder}"
        f"{' as MJPEG for instant seeking' if seek else ', no re-encode'}")
    folder.mkdir(parents=True, exist_ok=True)
    for p in old_parts(src, folder):
        p.unlink()
    cmd = split_cmd(src, folder, seconds, seek, lo if lo > 0 else None,
                    hi if end else None, fps)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace", **NO_WINDOW)
    if proc_box is not None:
        proc_box.append(proc)
    shown = -10.0
    for ln in proc.stdout:
        m = _OUT_TIME.match(ln)
        if not m:
            continue
        done = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        pct = min(100.0, 100.0 * done / span)
        if progress is not None:
            progress(pct)
        if pct - shown >= 10:
            shown = pct
            say(f"  {pct:3.0f} %")
    err = proc.stderr.read().strip()
    rc = proc.wait()
    if proc_box is not None:
        proc_box.clear()
    if rc != 0:
        say(f"✗ ffmpeg failed ({rc}){': ' + err.splitlines()[-1] if err else ''}")
        return None
    made = old_parts(src, folder)
    size = sum(p.stat().st_size for p in made) / 1e6
    say(f"✔ {len(made)} parts, {size:.0f} MB, in {folder.name}/")
    return folder


# ---------------------------------------------------------------- the GUI's worker
try:
    from PySide6.QtCore import QThread, Signal
except ImportError:                       # the CLI needs no Qt
    QThread = None

if QThread is not None:
    class SplitWorker(QThread):
        """run_split on a thread. Signals: `line` for the log, `progress`
        in percent, `done(ok, folder)` with the parts' folder ("" when
        it failed)."""
        line = Signal(str)
        progress = Signal(float)
        done = Signal(bool, str)

        def __init__(self, src, seconds=DEFAULT_SECONDS, seek=False):
            super().__init__()
            self.src, self.seconds, self.seek = Path(src), seconds, seek
            self._proc = []

        def run(self):
            try:
                folder = run_split(self.src, self.seconds, self.seek,
                                   say=self.line.emit, progress=self.progress.emit,
                                   proc_box=self._proc)
            except Exception as e:
                self.line.emit(f"split error: {e}")
                folder = None
            self.done.emit(folder is not None, str(folder or ""))

        def stop(self):
            """Kill ffmpeg (window closing); the parts written so far stay."""
            for proc in list(self._proc):
                if proc.poll() is None:
                    proc.kill()
            self.wait(3000)


# ---------------------------------------------------------------- the CLI
def main():
    if hasattr(sys.stdout, "reconfigure"):      # Windows consoles: no crash on ✔
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(
        description="Cut a long video into parts the Videos tab lists one by one, "
                    "as the set folder videos/<name>/.")
    ap.add_argument("video", help="the file to split (anywhere; the parts go to videos/)")
    ap.add_argument("--seconds", "-s", type=parse_time, default=DEFAULT_SECONDS,
                    help="length of a part, seconds or m:ss (default 60)")
    ap.add_argument("--seek", action="store_true",
                    help="re-encode the parts as 1080p 30 fps MJPEG (instant seeking, "
                         "exact cuts, slow) instead of copying the streams")
    ap.add_argument("--from", dest="start", type=parse_time, default=None,
                    help="only from this time on (seconds or h:mm:ss)")
    ap.add_argument("--to", dest="end", type=parse_time, default=None,
                    help="only up to this time")
    ap.add_argument("--dry-run", action="store_true", help="only say what would be done")
    a = ap.parse_args()
    src = Path(a.video)
    if a.dry_run:
        dur, fps = probe(src)
        if dur <= 0:
            sys.exit(f"ffmpeg cannot read {src}")
        lo, hi = max(0.0, a.start or 0.0), min(dur, a.end) if a.end else dur
        n = max(1, int(-(-(hi - lo) // a.seconds)))
        print(f"{src.name}: {dur / 60:.1f} min at {fps:g} fps -> about {n} parts of "
              f"{a.seconds:g} s in {parts_folder(src)}/ ({'MJPEG' if a.seek else 'copied'})")
        print(" ".join(split_cmd(src, parts_folder(src), a.seconds, a.seek,
                                 a.start, a.end, fps)))
        return
    if run_split(src, a.seconds, a.seek, a.start, a.end) is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
