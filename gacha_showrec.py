#!/usr/bin/env python3
"""
gacha_showrec.py — a whole performance to disk, as it was heard.

One press starts it, the next stops it (Ctrl+R, the Perform tab's button,
a MIDI binding); every recording is a folder of its own under recordings/:

    recordings/2026-10-16_213045/
        master.wav        stereo, 24-bit: the output itself (after the racks,
                          the VST inserts, the gain, the limiter, the click)
        live.flac         the six buses, stereo 24-bit each, after their
        drums.flac        racks and their F1-F4 (a muted stem is silence),
        layers.flac       before the freeze, the inserts and the gain: the
        chops.flac        stems to mix again in a DAW, sample-aligned with
        events.flac       the master
        loop.flac         (the looped file, gacha_loop: silence without one)
        midi.mid          what left the MIDI out (notes, CCs), placed as heard
        meta.json         the start, the tempo, the sections as they landed

The buses go one file each because FLAC stops at 8 channels (libsndfile
refuses 10), and a DAW takes stereo files one per track anyway.

ShowRecorder lives in the audio engine: the audio thread hands it a
(14, block) array per block (push()), a writer thread of its own encodes
and writes, so the audio thread never waits for the disk; libsndfile runs
without the interpreter's lock (cffi lets it go), so the encoding does not
hold the audio thread up either. FLAC and WAV are integers: a bus louder
than full scale (the master limiter comes after it) is clipped in its file,
and counted (meta.json "clipped"). A plain WAV stops at 4 GB, about four
hours of 24-bit stereo at 48 kHz.

write_midi() and write_meta() are the GUI's side: the MIDI out's port is
there (gacha_midi.MidiOut.tap), the sections too.

Listening to one again (the Recordings tab of the lists pane): Replay
lives in the audio engine too and plays a recording's master, or a sum of
its buses, read from the disk as it goes. LiveAudio adds it to outputs
1-2 after everything else, past the master's limiter and past the
recorder's own tap, under the main volume alone: the master comes out as
it was recorded, whatever the racks, the F keys and the pedal are at, and
is never recorded again. listing() and glitch_marks() are the window's
side of that tab: the folders with their meta.json, and the glitches of
logs/glitches.log by recording.
"""
import json
import math
import os
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

BUSES =("live", "drums", "layers", "chops", "events", "loop")   # rows 2.. of a pushed block, in pairs
ROWS = 2 + 2 * len(BUSES)                                # the master first
MIDI_KINDS = ("note_on", "note_off", "control_change", "program_change", "pitchwheel")
TPB = 480                                                # MIDI ticks per beat
MASTER = "master"                                        # a recording's parts: this one, or BUSES
PARTS = (MASTER,) + BUSES


def part_file(part):
    """The file of a recording's part: master.wav, or a bus's FLAC."""
    return "master.wav" if part == MASTER else f"{part}.flac"


def new_folder(base):
    """recordings/<date>_<time>, with _2, _3 ... if that one exists."""
    base = Path(base)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    p, n = base / stamp, 2
    while p.exists():
        p, n = base / f"{stamp}_{n}", n + 1
    p.mkdir(parents=True)
    return p


class ShowRecorder:
    """The master and the buses to files in `folder`, from the audio
    thread's blocks, written by a thread of its own."""

    BATCH_S = 0.25                    # the writer wakes this often

    @staticmethod
    def between(need=0.0, wait=0.0, fresh=False):
        """LiveAudio's, set on the recorder it makes: the writer begins each
        piece of its work between two buffers of the audio thread, whose
        lock it shares (LiveAudio.between). Nothing to wait for here."""
        return 0.0

    def __init__(self, folder, sr):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.sr = int(sr)
        self.t0 = None                # perf_counter moment frame 0 is heard
        self.t0_mono = None           # monotonic moment frame 0 was rendered (the player's clock)
        self.frames = 0
        self.error = None
        self.clipped = {b: 0 for b in BUSES}
        self._q = queue.SimpleQueue()
        self._files = []
        try:
            self._files.append(sf.SoundFile(str(self.folder / "master.wav"), "w", self.sr, 2,
                                            subtype="PCM_24", format="WAV"))
            for b in BUSES:
                self._files.append(sf.SoundFile(str(self.folder / f"{b}.flac"), "w", self.sr, 2,
                                                subtype="PCM_24", format="FLAC"))
        except Exception:
            for f in self._files:
                f.close()
            raise
        self._thread = threading.Thread(target=self._run, name="gacha-showrec", daemon=True)
        self._thread.start()

    def push(self, rows, t_heard, now):
        """The audio thread: one block, (ROWS, n) float32, the master in
        rows 0-1 and BUSES after it; `t_heard` the perf_counter moment its
        first frame is heard, `now` the block's monotonic time."""
        if self.t0 is None:
            self.t0, self.t0_mono = t_heard, now
        self.frames += rows.shape[1]
        self._q.put(rows)

    def _run(self):
        done = False
        while not done:
            blocks = []
            try:
                b = self._q.get(timeout=self.BATCH_S)
                while True:
                    if b is None:
                        done = True
                        break
                    blocks.append(b)
                    b = self._q.get_nowait()
            except queue.Empty:
                pass
            if blocks and self.error is None:
                try:
                    self.between(0.0003, fresh=True)
                    self._write(np.concatenate(blocks, axis=1))
                except Exception as e:           # disk full, the drive gone: say so, stop writing
                    self.error = str(e)
            if not done:
                time.sleep(self.BATCH_S)         # a quarter second of audio per write
        for f in self._files:
            try:
                f.close()
            except Exception as e:
                self.error = self.error or str(e)

    def _write(self, data):
        for i, f in enumerate(self._files):
            self.between(0.0003, fresh=True)   # (the file's write before lets the lock go: not a piece)
            ch = data[2 * i:2 * i + 2]
            if i:                                # a bus: over full scale is clipped, counted
                over = int(np.count_nonzero(np.abs(ch) > 1.0))
                if over:
                    self.clipped[BUSES[i - 1]] += over
                    ch = np.clip(ch, -1.0, 1.0)
            f.write(np.ascontiguousarray(ch.T))

    def state(self):
        """For the GUI's status line."""
        return {"s": self.frames / self.sr, "error": self.error,
                "clipped": sum(self.clipped.values())}

    def close(self):
        """Stop: what is queued is written, the files closed. Returns what
        the GUI needs for the MIDI file and meta.json."""
        self._q.put(None)
        self._thread.join(30.0)
        return {"folder": str(self.folder), "sr": self.sr, "frames": self.frames,
                "seconds": self.frames / self.sr, "t0": self.t0, "t0_mono": self.t0_mono,
                "clipped": dict(self.clipped), "error": self.error}


def write_midi(path, events, t0, lead_s, bpm, marks=()):
    """midi.mid out of the MIDI out's tap: `events` [(perf_counter sent,
    mido message)], placed at sent + lead (the moment the receiver was
    meant to sound it, the master's time line) minus `t0` (when the
    master's frame 0 is heard); what came before t0 is left out, a note
    still on at the end gets its off there. `marks` [(seconds, text)] go
    in as markers. One track, the tempo `bpm` (the grid only: every event
    sits at its time in seconds). Returns the count of messages written."""
    import mido
    tempo = mido.bpm2tempo(bpm if bpm and bpm > 0 else 120.0)
    tick = TPB * 1e6 / tempo                             # ticks per second

    items = []                                           # (tick, order, message)
    on = set()
    for t, msg in events:
        if msg.type not in MIDI_KINDS:
            continue
        s = t + lead_s - t0
        if s < 0:
            continue
        items.append((int(round(s * tick)), 1, msg))
    for s, text in marks:
        if s >= 0:
            items.append((int(round(s * tick)), 0, mido.MetaMessage("marker", text=str(text))))
    items.sort(key=lambda it: (it[0], it[1]))
    end = items[-1][0] if items else 0
    mf = mido.MidiFile(type=0, ticks_per_beat=TPB)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    last, n = 0, 0
    for tk, _o, msg in items:
        tr.append(msg.copy(time=tk - last))
        last = tk
        if msg.type == "note_on" and msg.velocity > 0:
            on.add((msg.channel, msg.note))
            n += 1
        elif msg.type in ("note_on", "note_off"):
            on.discard((msg.channel, msg.note))
            n += 1
        elif not msg.is_meta:
            n += 1
    for ch, note in sorted(on):
        tr.append(mido.Message("note_off", channel=ch, note=note, velocity=0, time=end - last))
        last = end
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mf.save(str(path))
    return n


def write_meta(path, info, **extra):
    meta = {"buses": list(BUSES), "files": ["master.wav"] + [f"{b}.flac" for b in BUSES],
            "sr": info.get("sr"), "seconds": round(info.get("seconds") or 0.0, 3),
            "clipped": info.get("clipped"), "error": info.get("error")}
    meta.update(extra)
    Path(path).write_text(json.dumps(meta, indent=1))


# ------------------------------------------------------------ listening again
class _Source:
    """The files of one recording that play together, open: read a chunk
    at a time, summed, at the stream's rate. A recording made at another
    rate than the stream's is resampled chunk by chunk, each chunk read
    with `pad` frames of the file around it and cut on a line both rates
    share, so the pieces join as the whole file resampled would."""

    def __init__(self, folder, parts, sr, chunk, pad, between):
        self.key = (folder, parts)
        self.files = []
        fsr = None
        try:
            for part in parts:
                p = Path(folder) / part_file(part)
                if not p.is_file():                  # a recording without that bus: silence
                    continue
                between(0.0003, fresh=True)
                f = sf.SoundFile(str(p))
                self.files.append(f)
                if fsr is None:
                    fsr = int(f.samplerate)
                elif int(f.samplerate) != fsr:
                    raise ValueError(f"{p.name} is at another rate than the files with it")
            if not self.files:
                raise FileNotFoundError("not there: " + ", ".join(part_file(p) for p in parts))
        except Exception:
            self.close()
            raise
        g = math.gcd(int(sr), fsr)
        self.up, self.down = int(sr) // g, fsr // g
        self.frames = max(f.frames for f in self.files)          # the files' own count
        self.n = -(-self.frames * self.up // self.down)          # ...and at the stream's rate
        self.step = self.down * max(1, int(chunk) // self.down)  # file frames a read
        self.pad = 0 if self.up == self.down else self.down * -(-int(pad) // self.down)
        self.at = 0                                              # the next file frame to read

    def close(self):
        files, self.files = self.files, []
        for f in files:
            try:
                f.close()
            except Exception:
                pass

    def seek(self, frame):
        """Read on from `frame` (at the stream's rate), or from the line
        the two rates share just before it; returns the frame that is."""
        at = max(0, min(self.frames, int(frame) * self.down // self.up))
        self.at = at - at % self.down
        return self.at * self.up // self.down

    def read(self, between):
        """The next chunk, (2, n) float32 at the stream's rate, or None at
        the end. `between` before each file's read (LiveAudio.between)."""
        a = self.at
        b = min(self.frames, a + self.step)
        if b <= a:
            return None
        lo, hi = max(0, a - self.pad), min(self.frames, b + self.pad)
        want, acc = hi - lo, None
        for f in self.files:
            if lo >= f.frames:                       # a shorter file: silence from its end on
                continue
            between(0.0003, fresh=True)              # (the read before let the lock go: not a piece)
            if f.tell() != lo:
                f.seek(lo)
            d = f.read(want, dtype="float32", always_2d=True)
            if not len(d):
                continue
            if d.shape[1] == 1:
                d = np.repeat(d, 2, axis=1)
            elif d.shape[1] > 2:
                d = d[:, :2]
            if acc is None and len(d) == want:
                acc = d                              # the read's own array: ours to add into
            else:
                if acc is None:
                    acc = np.zeros((want, 2), np.float32)
                acc[:len(d)] += d
        if acc is None:
            acc = np.zeros((want, 2), np.float32)
        self.at = b
        if self.up != self.down:
            between(0.0005)
            y = resample_poly(acc, self.up, self.down, axis=0)
            k = (a - lo) * self.up // self.down
            acc = y[k:k + -(-(b - a) * self.up // self.down)]
        return np.ascontiguousarray(acc.T, dtype=np.float32)


class Ceiling:
    """Full scale for a sum that may pass it (a recording's buses, which
    were recorded before the master's limiter): the gain comes down over
    the block a peak passes full scale in, to what holds that peak, stays
    there `hold_s` seconds past the last such peak (a bass note's peaks
    come back every cycle: let up between them, the gain would be too
    high again at each) and then comes back up over `release_s`. Under
    full scale the gain is 1 and nothing is done: one bus alone, or a
    quiet sum, is its files' own samples. Not the master's limiter
    (pedalboard's, which also compresses from -10 dB up, and would colour
    every bus)."""

    def __init__(self, sr, hold_s=0.1, release_s=0.3):
        self.sr, self.hold_s, self.release_s = int(sr), float(hold_s), float(release_s)
        self.g = 1.0                 # the gain reached
        self._held = 0               # frames since the peak it is held for

    def process(self, x):
        """`x` (2, n) float32, in place; returns it."""
        n = x.shape[1]
        g0 = self.g
        peak = float(np.abs(x).max()) if n else 0.0
        need = 1.0 / peak if peak > 1.0 else 1.0
        if need <= g0 < 1.0 or need < g0:            # a peak that needs this gain, or less
            g1, self._held = need, 0
        elif g0 >= 1.0:
            return x                                 # under full scale: as it is
        else:
            self._held += n
            if self._held <= self.hold_s * self.sr:
                g1 = g0
            else:
                g1 = min(need, g0 + (1.0 - g0) * (1.0 - math.exp(-n / (self.release_s * self.sr))))
                if g1 > 0.999:
                    g1 = 1.0
        if g1 != g0:
            x *= np.linspace(g0, g1, n, dtype=np.float32)
        else:
            x *= np.float32(g0)
        self.g = g1
        return x


class Replay:
    """A recording listened to again: its master, or its buses summed
    (`parts`, of PARTS), from the disk to the audio thread.

    It is not a player of the mix. LiveAudio adds its block to outputs 1-2
    after everything else (past the master's limiter, past the recorder's
    tap), under the main volume alone, so the master is heard as it was
    recorded whatever the racks, the F keys, the pedal and the inserts are
    at, and playing one can never land in a recording. Buses were recorded
    before the master's limiter and their sum can pass full scale:
    LiveAudio holds it under with `ceiling` (`raw` says buses play), which
    does nothing to a sum that stays under.

    Nothing is loaded whole: a thread of its own (the reader) keeps AHEAD_S
    seconds read ahead in a queue, a chunk at a time, each read begun
    between two buffers of the audio thread, whose lock it shares
    (`between`, LiveAudio's; the files' reads let that lock go). The audio
    thread (block()) only takes from the queue. Every order from the
    window (open, seek_ms, set_parts, stop) is a job with a number of its
    own: what was read ahead for the job before is dropped, the block in
    hand fades out and the new place fades in, a block each, so a jump
    does not click. With the reader late (a slow disk) the block is
    silence and `starved` counts it.

    The window's orders come from one thread (the engine's reader); the
    values it reads are state()'s. `tag` is the window's own count of its
    orders, set as an order's last word and given back in state(): a state
    with another tag is older than what was last asked. The files are let go once nothing has played for
    IDLE_S seconds (a folder can be renamed or deleted in the file
    manager) and opened again by play()."""

    CHUNK = 4096                     # frames read from the files at a time
    AHEAD_S = 0.6                    # kept read ahead of the audio thread, s
    NAP_S = 0.04                     # the reader looks again this often while it plays
    PAD = 64                         # frames of the file around a chunk that is resampled
    IDLE_S = 20.0                    # not playing this long: the files are let go

    @staticmethod
    def between(need=0.0, wait=0.0, fresh=False):
        """LiveAudio's, set on the Replay it makes (LiveAudio.between).
        Nothing to wait for here."""
        return 0.0

    def __init__(self, sr):
        self.sr = int(sr)
        self.status = "stopped"      # loading / playing / paused / stopped
        self.loaded = False          # its files are read: `n` is known
        self.ended = False           # it played to its end
        self.error = None
        self.folder, self.parts = None, ()
        self.raw = False             # buses play, not the master
        self.ceiling = Ceiling(self.sr)   # ...their sum held under full scale (LiveAudio)
        self.tag = 0
        self.n = 0                   # its length, frames at self.sr
        self.starved = 0             # blocks the reader was late for
        self._want = False           # play as soon as it is read
        self._gen = 0                # the jobs' count
        self._job = None             # (number, folder, parts, first frame): what the reader reads
        self._at = (0, 0)            # (job, the next frame to play): the audio thread's
        self._q = deque()            # (job, first frame, (2, n) float32): read ahead, in order
        self._pgen = 0               # the job the audio thread plays
        self._cur = None             # ...its chunk in hand: [first frame, data, frames taken]
        self._g = 0.0                # ...and the gain it has reached, 0 or 1
        self._wake = threading.Event()
        self._closed = threading.Event()
        self._thread = None

    # ---- the window's orders
    @property
    def pos(self):
        """The next frame to play: where the audio thread is in the job in
        hand, the job's first frame until it has played any of it."""
        job, at = self._job, self._at
        if job is None:
            return 0
        return at[1] if at[0] == job[0] else job[3]

    def _ask(self, frame):
        self.ended = False
        self._gen += 1
        self._job = (self._gen, self.folder, self.parts, max(0, int(frame)))
        t = self._thread
        if t is None or not t.is_alive():
            t = self._thread = threading.Thread(target=self._run, name="gacha-replay", daemon=True)
            t.start()
        self._wake.set()

    def open(self, folder, parts=(MASTER,), ms=0.0, play=True, tag=None):
        """The recording in `folder`, its `parts` summed, from `ms` on."""
        self.status, self._want = "loading", bool(play)
        self.folder, self.parts = str(folder), tuple(parts) or (MASTER,)
        self.raw = self.parts != (MASTER,)
        self.error, self.loaded, self.n = None, False, 0
        self._ask(max(0.0, float(ms)) / 1000.0 * self.sr)
        self._told(tag)

    def _told(self, tag):
        """The last word of an order: state() is that order's from here on."""
        if tag is not None:
            self.tag = tag

    def set_parts(self, parts, tag=None):
        """Other parts of the same recording, from where it is."""
        if self.folder is not None:
            at = self.pos
            self.parts = tuple(parts) or (MASTER,)
            self.raw = self.parts != (MASTER,)
            self.error = None
            if not self.loaded:                      # the parts before could not be read
                self.status = "loading"
            self._ask(at)
        self._told(tag)

    def play(self, tag=None):
        self._want = True
        if self.loaded:                              # (else as soon as it is read, if it is being)
            if self.ended or self.pos >= self.n:
                self._ask(0)                         # from its start again
            self.status = "playing"
            self._wake.set()
        self._told(tag)

    def pause(self, tag=None):
        self._want = False
        if self.status == "playing":
            self.status = "paused"
        self._told(tag)

    def stop(self, tag=None):
        """Silent, and back at its start."""
        self._want = False
        if self.loaded:
            self.status = "stopped"
            self._ask(0)
        self._told(tag)

    def seek_ms(self, ms, tag=None):
        if self.folder is not None:
            frame = int(max(0.0, float(ms)) / 1000.0 * self.sr)
            self._ask(min(frame, self.n) if self.loaded else frame)
        self._told(tag)

    def close(self):
        """Nothing loaded, the files closed when this returns (a folder
        about to be deleted, the stream closing): waits for the reader,
        which ends."""
        self.status, self.loaded, self._want = "stopped", False, False
        self.folder, self.parts, self.n = None, (), 0
        self._gen += 1
        self._job = None
        t = self._thread
        if t is not None and t.is_alive():
            self._closed.clear()
            self._wake.set()
            self._closed.wait(3.0)
        self._thread = None

    def state(self):
        """For the window, in the engine's snapshot. None with nothing asked."""
        if self.folder is None:
            return None
        return {"status": self.status, "tag": self.tag, "loaded": self.loaded,
                "ended": self.ended, "error": self.error,
                "pos_ms": 1000.0 * self.pos / self.sr, "dur_ms": 1000.0 * self.n / self.sr,
                "folder": self.folder, "parts": self.parts, "starved": self.starved}

    # ---- the audio thread
    def block(self, bs):
        """The next block, (2, bs) float32, or None with nothing to play.
        A start, a pause, a stop and a jump are ramped over a block."""
        want = 1.0 if self.status == "playing" else 0.0
        g0, q, job = self._g, self._q, self._job
        gen = job[0] if job is not None else -1
        if want == 0.0 and g0 == 0.0:
            while q and q[0][0] != gen:              # read ahead for a place since left
                q.popleft()
            return None
        if self._pgen != gen:
            if g0 > 0.0:
                want = 0.0                           # what was playing fades out first, this block
            else:
                self._pgen, self._cur = gen, None
        pgen = self._pgen
        cur, got, last, out = self._cur, 0, 0, None
        while got < bs:
            if cur is None:
                while q and q[0][0] < pgen:
                    q.popleft()
                if not q or q[0][0] != pgen:
                    break
                item = q.popleft()
                cur = [item[1], item[2], 0]
            start, data, k = cur
            m = min(bs - got, data.shape[1] - k)
            if out is None:
                out = np.zeros((2, bs), np.float32)
            out[:, got:got + m] = data[:, k:k + m]
            got += m
            k += m
            last = start + k
            if k >= data.shape[1]:
                cur = None
            else:
                cur[2] = k
        self._cur = cur
        if got == 0:
            self._g = 0.0
            if want > 0.0:
                if self.loaded and self.pos >= self.n:   # played to its end, or sent there
                    self.status, self.ended = "stopped", True
                elif g0 > 0.0:
                    self.starved += 1                # the reader was late: a hole
            return None
        if pgen == gen:                              # (not what a jump left behind, fading)
            self._at = (pgen, last)
        if g0 != want:
            out *= np.linspace(g0, want, bs, dtype=np.float32)
        self._g = want
        if want > 0.0 and self.loaded and last >= self.n:
            self.status, self.ended, self._g = "stopped", True, 0.0
        elif want > 0.0 and got < bs:                # the reader was late: silence ends the block,
            self._g = 0.0                            # what comes next fades in
            self.starved += 1
        return out

    # ---- the reader
    def _run(self):
        me = threading.current_thread()
        ahead = int(self.AHEAD_S * self.sr)
        mine, src, nxt, rest = None, None, 0, None   # the job in hand, its files, the next frame
        while True:                                  # to read, since when it rests
            job = self._job if self._thread is me else None   # (closed, another reader since)
            read = False
            try:
                if job is not mine:                  # another recording, other parts, another place
                    if src is not None and (job is None or src.key != (job[1], job[2])):
                        self.between(0.0003, fresh=True)
                        src.close()
                        src = None
                    mine, rest = job, None
                    if job is None:
                        if self._thread is me:
                            self._closed.set()
                        return
                    if src is None:
                        src = _Source(job[1], job[2], self.sr, self.CHUNK, self.PAD, self.between)
                    self.between(0.0003, fresh=True)
                    nxt = src.seek(job[3])
                    if job is self._job:
                        self.n, self.loaded = src.n, True
                        if self.status == "loading":
                            self.status = "playing" if self._want else "paused"
                elif src is None and mine is not None and self.status == "playing" \
                        and self.error is None:
                    # its files were let go while it rested: opened again, where it was
                    src = _Source(mine[1], mine[2], self.sr, self.CHUNK, self.PAD, self.between)
                    self.between(0.0003, fresh=True)
                    nxt = src.seek(nxt)
                if src is not None and nxt < src.n and nxt - self.pos < ahead:
                    self.between(0.0005, fresh=True)
                    blk = src.read(self.between)
                    if blk is None:
                        nxt = src.n
                    else:
                        if mine is self._job:
                            self._q.append((mine[0], nxt, blk))
                        nxt += blk.shape[1]
                        read = True
            except Exception as e:                   # a file gone, or not a sound: said, and it stops
                if src is not None:
                    src.close()
                    src = None
                if mine is not None and mine is self._job:
                    self.error = str(e) or type(e).__name__
                    self.status, self.loaded = "stopped", False
            if read or self._job is not mine or self._thread is not me:
                continue
            if self.status in ("playing", "loading"):
                rest = None
                self._wake.wait(self.NAP_S)
            elif src is None:
                self._wake.wait()                    # nothing open: until it is asked for
            else:
                now = time.monotonic()
                rest = now if rest is None else rest
                if now - rest >= self.IDLE_S:        # at rest long enough: the files let go
                    self.between(0.0003, fresh=True)
                    src.close()
                    src = None
                    continue
                self._wake.wait(1.0)
            self._wake.clear()


_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})(\d{2})(.*)$")   # new_folder()'s names
_GLITCH = re.compile(r"^\S+ \S+  glitch \d+  .*  recording (\S+) at (\d+):(\d\d)\s*$")
_CAUSE = re.compile(r"  (waited|held|worked): ")
_AROUND = re.compile(r"  around it: (.*?)  recording \S+ at \d+:\d\d\s*$")


def listing(base, skip=()):
    """The recordings under `base`, the newest first, a dict each: `folder`
    (Path), `name`, `when` (the date and time of its name, with what was
    added to it by hand), `seconds`, `bpm`, `sections` [(seconds, what)],
    `clipped` (samples, in the buses), `error`, `parts` (those of PARTS
    whose file is there), `size` (bytes), `whole` (it has its meta.json:
    it was stopped, not cut short). A folder with none of the files is
    not one; `skip`: folder names left out (the one being recorded)."""
    out = []
    try:
        dirs = [e for e in os.scandir(base) if e.is_dir() and e.name not in skip]
    except OSError:
        return out
    for e in dirs:
        names, size = set(), 0
        try:
            for f in os.scandir(e.path):
                if f.is_file():
                    names.add(f.name)
                    size += f.stat().st_size
        except OSError:
            continue
        parts = tuple(p for p in PARTS if part_file(p) in names)
        if not parts:
            continue
        meta = None
        if "meta.json" in names:
            try:
                meta = json.loads((Path(e.path) / "meta.json").read_text())
            except (OSError, ValueError):
                meta = None
        whole = isinstance(meta, dict)
        meta = meta if whole else {}
        m = _STAMP.match(e.name)
        if m:
            when = f"{m.group(1)} {m.group(2)}:{m.group(3)}{m.group(5)}"
            key = f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}"
        else:
            when = e.name
            key = str(meta.get("started") or "")
            if not key:
                try:
                    key = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e.stat().st_mtime))
                except OSError:
                    key = ""
        seconds = meta.get("seconds")
        if not isinstance(seconds, (int, float)):    # cut short: the file's own length
            try:
                seconds = sf.info(str(Path(e.path) / part_file(parts[0]))).duration
            except Exception:
                seconds = 0.0
        sections = [(float(s.get("t") or 0.0), str(s.get("what") or "section"))
                    for s in meta.get("sections") or [] if isinstance(s, dict)]
        clipped = meta.get("clipped")
        clipped = sum(int(v or 0) for v in clipped.values()) if isinstance(clipped, dict) else 0
        out.append({"folder": Path(e.path), "name": e.name, "when": when, "key": key,
                    "seconds": float(seconds), "bpm": meta.get("bpm"), "sections": sections,
                    "clipped": clipped, "error": meta.get("error"), "parts": parts,
                    "size": size, "whole": whole})
    out.sort(key=lambda r: (r["key"], r["name"]), reverse=True)
    return out


def glitch_marks(log):
    """The glitches heard while a performance was being recorded, out of
    the glitch log (logs/glitches.log, gacha_glitch.SessionLog): {the
    recording's folder name: [(seconds into it, "waited" / "held" /
    "worked" or "", what was done around it or "")]}, in the log's order.
    The place is the log's, to the second, written when the glitch was
    noticed: a moment after it."""
    out = {}
    try:
        with open(log, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "  recording " not in line:
                    continue
                m = _GLITCH.match(line)
                if not m:
                    continue
                c, a = _CAUSE.search(line), _AROUND.search(line)
                out.setdefault(m.group(1), []).append(
                    (60.0 * int(m.group(2)) + int(m.group(3)), c.group(1) if c else "",
                     a.group(1).strip() if a else ""))
    except OSError:
        pass
    return out
