#!/usr/bin/env python3
"""
gacha_loop.py — a file from the disk looped on the clock: a drum loop, a
video's sound.

Three parts. What the file is (its tempo and its length in beats), the
loop made to fit the clock's tempo (offline, on a thread of the window),
and the player in the audio engine that keeps it on the bar.

The tempo, in the order a sampler asks:

    the name        "85bpm_break.wav", "break 120 bpm.wav", "bpm92_x.wav"
    the file's tag  a WAV's ACID chunk (the loop libraries write one)
    its length      a loop is cut to whole bars, so the length in beats is
                    a whole number and the tempo follows from it; which
                    whole number is read off the rhythm (the count whose
                    beat the hits repeat on), powers of two first

A named tempo is checked against the length: within a hair of whole bars
the length wins (the seam lands on the grid), else the first whole bars at
the named tempo are the loop and the rest (a tail, a count-in) is left out.
A tempo is only known to an octave (a 60 bpm loop is a 120 bpm one twice as
long), so the loop is read at the octave nearest the clock (fold(), "auto"),
or as named, at half or at double time: it is never stretched by more than
a factor of 1.41 on auto.

The fit (render()), three ways, the best software's three:

    beats    the hits are found (attacks()) and each slice, from one hit to
             the next, is copied untouched to where its hit falls at the
             new tempo: Ableton's Beats mode, ReCycle. Faster, a slice is
             cut short by the next; slower, its tail is read back and forth
             to fill the gap. The attacks are the file's own samples, on
             the new grid to the frame: the one for drums.
    smooth   Rubber Band (pedalboard's time_stretch, the R3 engine): a
             phase vocoder, for sound that is not hits (a voice, a chord, a
             video's sound). It softens a drum's attack and moves hits by
             a few ms, which is why it is not the drums' default.
    tape     resampled, the pitch going with the tempo: a record's speed.

The player (LoopPlayer, in the audio engine, LiveAudio.loop): one loop at
a time, through its own rack (gacha_fx.LOOP), not under the A/B pedal. It
has no clock of its own: every block it reads the playing section's
transport (its bar is the loop's bar, to the frame, through a tempo
follow, a nudge and a break) or, with no section, the live clock's
downbeat as heard (the metronome's and the MIDI clock's grid, measured per
block and smoothed), and keeps its read on it: on the mark it copies
frames, a little off it leans at 1 % at the most until it is back, far off
(a downbeat tapped, a section landing on another bar) it jumps with a
short fade. It starts, stops and takes another loop on the bar; a tempo
change is followed at once (the read speeds up or slows down, a record's
way) until the window hands over the loop fitted to the new tempo, taken
in place with a crossfade. It is part of the transport: a section that
stops (Shift+N, an outro's end) stops the loop on the same bar, and the
loop stays, for the clock's next start.

    src = prepare(path, 48000)                # read, tempo, hits (a thread)
    k, beats = fold(src.bpm, src.beats, 120.0)
    y, hits = render(src.x, 48000, loop_frames(beats, 120.0, 48000), "beats", src.hits)
    la.loop.load({"loop": y}, beats, key, hits)   # the engine: on the bar
    la.loop.play(); la.loop.stop()
"""
import math
import re
import struct
import threading
from pathlib import Path

import numpy as np

from gacha_fx import DECAY_OFF, Decay, onset_table

MAX_S = 60.0                     # the most of a file that is looped: its first minute
BPM_LO, BPM_HI = 60.0, 180.0     # a tempo read off the length lands in here
STRETCHES = ("beats", "smooth", "tape")
SPEEDS = ("auto", "x1", "x1/2", "x2")
PRE = 0.0015                     # s of a slice before its hit: the crossfade from the last one
MIN_SLICE = 0.03                 # s: two hits nearer than this are one slice
RISE = 2.0                       # a hit: the 3 ms after it hold this many times the level before
                                 # (a spectrum that only moves, a kick's falling pitch, is none)
QUIET = 10.0 ** -3.6             # ...and no less than 36 dB under the loop's strong hits
SF_EXTS = (".wav", ".flac", ".ogg", ".aif", ".aiff", ".mp3")


# ------------------------------------------------------------------ the tempo
_BPM_RE = (re.compile(r"(?<![\d.])(\d{2,3}(?:\.\d+)?)[\s_-]?bpm", re.I),
           re.compile(r"bpm[\s_-]?(\d{2,3}(?:\.\d+)?)(?!\d)", re.I))


def name_bpm(name):
    """The tempo a file's name states ("85bpm", "120 BPM", "bpm_92"), or None."""
    stem = Path(str(name)).stem
    for rx in _BPM_RE:
        m = rx.search(stem)
        if m:
            v = float(m.group(1))
            if 30.0 <= v <= 300.0:
                return v
    return None


def acid_bpm(path):
    """(tempo, beats) from a WAV's ACID chunk, or None: no chunk, a
    one-shot, or a file that is no WAV."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            for _ in range(64):
                h = f.read(8)
                if len(h) < 8:
                    return None
                size = struct.unpack("<I", h[4:])[0]
                if h[:4] == b"acid" and size >= 24:
                    flags, _root, _a, _b, beats, _den, _num, tempo = \
                        struct.unpack("<IHHfIHHf", f.read(24))
                    if flags & 1 or not 30.0 <= tempo <= 300.0:      # a one-shot, or nonsense
                        return None
                    return float(tempo), int(beats)
                f.seek(size + (size & 1), 1)
    except (OSError, struct.error):
        return None
    return None


def read_audio(path, max_s=MAX_S):
    """The first `max_s` seconds of a sound file, or of a video's sound:
    ((2, n) float32, its rate)."""
    p = Path(path)
    x, rate = None, 0
    if p.suffix.lower() in SF_EXTS:
        try:
            import soundfile as sf
            with sf.SoundFile(str(p)) as f:
                rate = int(f.samplerate)
                x = f.read(int(max_s * rate), dtype="float32", always_2d=True).T
        except Exception:
            x = None
    if x is None:
        x, rate = _read_av(p, max_s)
    if x.shape[1] == 0:
        raise ValueError("no sound in this file")
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    return np.ascontiguousarray(x[:2], dtype=np.float32), rate


def _read_av(p, max_s):
    import av
    chunks, got = [], 0
    with av.open(str(p)) as ctr:
        if not ctr.streams.audio:
            raise ValueError("no sound in this file")
        stream = ctr.streams.audio[0]
        rate = int(stream.rate)
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
        for frame in ctr.decode(stream):
            for out in rs.resample(frame):
                a = out.to_ndarray()
                chunks.append(a)
                got += a.shape[1]
            if got >= max_s * rate:
                break
    if not chunks:
        raise ValueError("no sound in this file")
    return np.concatenate(chunks, axis=1)[:, :int(max_s * rate)], rate


def to_rate(x, rate, sr):
    """`x` (2, n) at `rate` as `sr`, read as a loop: the ends see each
    other through the filter, so the seam stays as it was cut."""
    if int(rate) == int(sr):
        return x
    from scipy.signal import resample_poly
    g = math.gcd(int(sr), int(rate))
    up, down = int(sr) // g, int(rate) // g
    n = x.shape[1]
    pad = min(n, 64 * down)                             # whole output frames at each end
    idx = np.arange(-pad, n + pad) % n
    y = resample_poly(x[:, idx], up, down, axis=1)
    a = pad * up // down
    m = int(round(n * up / down))
    return np.ascontiguousarray(y[:, a:a + m], dtype=np.float32)


FLUX_BANDS = (200.0, 2000.0)     # Hz: the lows, the middle, the highs, each heard on its own


def _flux(mono, sr):
    """How much new sound each hop of `mono` (read as a loop) brings: the
    spectral flux, the rise of the log spectrum, taken in three bands (a
    kick is a few low bins, a hat hundreds of high ones: summed over the
    whole spectrum the kick would not count) and each band measured
    against itself, 0 at its median and 1 at its loudest rises; a band
    where nothing stands out of its own noise is left out. Returns (flux,
    hop, window); frame k is the window that ends at frame k * hop."""
    win = 1 << max(6, int(round(math.log2(0.02 * sr))))       # 1024 at 48 k: 21 ms
    hop = win // 8
    n = len(mono)
    nf = max(1, -(-n // hop))
    padded = mono[np.arange(-win, nf * hop) % n]
    view = np.lib.stride_tricks.sliding_window_view(padded, win)[::hop][:nf]
    w = np.hanning(win).astype(np.float32)
    edges = [0] + [max(1, min(win // 2, int(round(f * win / sr)))) for f in FLUX_BANDS] + [win // 2 + 1]
    bands = np.zeros((len(edges) - 1, nf), np.float32)
    first = prev = None
    for a in range(0, nf, 2048):
        s = np.abs(np.fft.rfft(view[a:a + 2048] * w, axis=1)).astype(np.float32)
        s = np.log1p(s * (2000.0 / win))                      # -60 dB still counts
        if first is None:
            first = s[0].copy()
            d = np.diff(s, axis=0, prepend=s[:1])
        else:
            d = np.diff(s, axis=0, prepend=prev[None])
        d = np.maximum(d, 0.0)
        for i in range(len(edges) - 1):
            bands[i, a:a + len(s)] = d[:, edges[i]:edges[i + 1]].sum(axis=1)
        prev = s[-1]
    d0 = np.maximum(first - prev, 0.0)                        # round the seam
    out = np.zeros(nf, np.float32)
    for i in range(len(edges) - 1):
        bands[i, 0] = d0[edges[i]:edges[i + 1]].sum()
        med, top = float(np.median(bands[i])), float(np.percentile(bands[i], 99.5))
        if top > 4.0 * med + 1e-6:
            out = np.maximum(out, np.clip((bands[i] - med) / (top - med), 0.0, None))
    return out, hop, win


def attacks(x, sr, flux=None):
    """Where the hits of `x` ((2, n), read as a loop) start: frames, in
    order. The flux's peaks (over the local median and a share of a strong
    hit's, alone within MIN_SLICE), each then placed on the frame the
    sound rises from: where the 3 ms after hold the most over the 6 ms
    before."""
    from scipy.ndimage import maximum_filter1d, median_filter
    n = x.shape[1]
    mono = x.mean(axis=0)
    f, hop, win = flux if flux is not None else _flux(mono, sr)
    if len(f) < 8 or not float(f.max()) > 0.0:
        return np.zeros(0, np.int64)
    near = max(1, int(MIN_SLICE * sr / hop))
    loc = max(2, int(0.25 * sr / hop))
    thr = 1.5 * median_filter(f, size=2 * loc + 1, mode="wrap") + 0.15    # 1 = a strong hit
    peaks = np.nonzero((f >= maximum_filter1d(f, size=2 * near + 1, mode="wrap")) & (f > thr))[0]
    if not len(peaks):
        return np.zeros(0, np.int64)
    after, before = max(8, int(0.003 * sr)), max(16, int(0.006 * sr))
    # the sound's energy and its highs' (the frame-to-frame difference: a
    # hat over a kick's tail is a rise up there and none in the whole)
    energies = ((np.square(x).sum(axis=0, dtype=np.float64), 1e-7 * after),
                (np.square(x - np.roll(x, 1, axis=1)).sum(axis=0, dtype=np.float64), 1e-8 * after))
    span = win // 2 + before + after + int(0.004 * sr)
    step = max(1, int(sr / 12000))
    out, level = [], []
    for k in peaks:
        # the hit entered the window between its middle and its end
        lo = int(k) * hop - win // 2 - int(0.002 * sr)
        q = lo + np.arange(0, win // 2 + int(0.004 * sr), step)
        i = q - (lo - before)
        best, where, loud = 0.0, 0, 0.0
        for e, floor in energies:
            c = np.concatenate([[0.0], np.cumsum(e[np.arange(lo - before, lo + span) % n])])
            ratio = (c[i + after] - c[i]) / ((c[i] - c[i - before]) * (after / before) + floor)
            j = int(np.argmax(ratio))
            if ratio[j] > best:
                best, where = float(ratio[j]), int(q[j])
            if e is energies[0][0]:
                loud = float(c[i[j] + after] - c[i[j]])
        if best >= RISE:                                # it does get louder there: a hit
            out.append(where % n)
            level.append(loud)
    if not out:
        return np.zeros(0, np.int64)
    # a crackle far under the loop's hits is no hit to cut on
    level = np.asarray(level)
    order = np.argsort(out)
    out = np.asarray(out, np.int64)[order][level[order] >= QUIET * np.percentile(level, 95.0)]
    keep = []
    gap = int(MIN_SLICE * sr)
    for h in out:
        if not keep or h - keep[-1] >= gap:
            keep.append(int(h))
    if len(keep) > 1 and keep[0] + n - keep[-1] < gap:        # round the seam too
        keep.pop()
    return np.asarray(keep, np.int64)


def guess_beats(flux, dur):
    """How many beats a loop of `dur` seconds is, from its rhythm: for
    every count of whole bars that puts the tempo between BPM_LO and
    BPM_HI, how well the hits repeat a beat, two beats and a bar apart
    (the flux's autocorrelation round the loop); powers of two and a
    middling tempo are preferred, and decide alone when nothing repeats (a
    voice, a noise). A sound under a bar long is one or two beats."""
    cands = [b for b in (1, 2) + tuple(range(4, 513, 4)) if BPM_LO <= 60.0 * b / dur < BPM_HI]
    if not cands:
        return 1 if dur < 2.0 else 4 * max(1, int(round(dur * 105.0 / 240.0)))
    n = len(flux)
    e = np.asarray(flux, np.float64) - float(np.mean(flux))
    spec = np.fft.rfft(e)
    ac = np.fft.irfft(spec * np.conj(spec), n)
    ac = ac / (ac[0] + 1e-12)

    def at(lag):
        i = int(math.floor(lag))
        fr = lag - i
        return (1.0 - fr) * ac[i % n] + fr * ac[(i + 1) % n]
    best, best_s = cands[0], -1.0
    for b in cands:
        lag = n / b
        tot = wsum = 0.0
        for mult, w in ((1, 1.0), (2, 0.5), (4, 0.5)):
            if mult * lag <= n / 2 + 1e-9 and mult * lag >= 2:
                tot += w * at(mult * lag)
                wsum += w
        s = tot / wsum if wsum else 0.0
        bars = b / 4.0
        pow2 = b >= 4 and abs(math.log2(bars) - round(math.log2(bars))) < 1e-9
        prior = math.exp(-0.5 * (math.log2(60.0 * b / dur / 105.0) / 0.6) ** 2)
        score = (0.3 + max(0.0, s)) * (1.0 if pow2 else 0.8) * (0.5 + 0.5 * prior)
        if score > best_s:
            best, best_s = b, score
    return best


def detect(x, rate, name="", tag=None):
    """What a file is: (tempo, beats, source, frames). `x` (2, n) at
    `rate`; `tag` an acid_bpm() answer. `frames` of `x` are the loop, all
    of it unless a named tempo says it holds more than whole bars; source
    "name", "tag" or "length". See the module note."""
    n = x.shape[1]
    dur = n / float(rate)
    known, source = name_bpm(name), "name"
    if known is None and tag:
        known, source = float(tag[0]), "tag"
    if known:
        bf = dur * known / 60.0                         # the file in beats at that tempo
        tol = max(0.06, 0.004 * bf)
        bars = int(round(bf / 4.0))
        if bars >= 1 and abs(bf - 4 * bars) <= tol:     # whole bars: the length is the truth
            return 60.0 * 4 * bars / dur, 4 * bars, source, n
        if bf < 4.0 - tol:                              # under a bar: whole beats
            beats = max(1, int(round(bf)))
            if abs(bf - beats) <= tol:
                return 60.0 * beats / dur, beats, source, n
            return known, beats, source, int(round(beats * 60.0 / known * rate))
        beats = 4 * int((bf + tol) // 4.0)              # a tail, a count-in: the first whole bars
        return known, beats, source, int(round(beats * 60.0 / known * rate))
    beats = guess_beats(_flux(x.mean(axis=0), rate)[0], dur)
    return 60.0 * beats / dur, beats, "length", n


def fold(bpm, beats, clock_bpm, speed="auto"):
    """The octave a loop is read at: (k, beats of the clock it spans). The
    loop counts as bpm * 2**k: "auto" the octave nearest the clock's tempo
    (the least stretch), "x1" as found, "x2" twice as fast as that, "x1/2"
    half."""
    if speed == "x1":
        k = 0
    elif speed == "x2":
        k = -1
    elif speed == "x1/2":
        k = 1
    else:
        k = int(round(math.log2(max(1e-6, clock_bpm) / max(1e-6, bpm))))
    while beats * 2.0 ** k < 0.25:
        k += 1
    while beats * 2.0 ** k > 1024:
        k -= 1
    return k, beats * 2.0 ** k


def loop_frames(beats, bpm, sr):
    """The frames of a loop of `beats` at `bpm`: whole frames a beat, as
    the sections count them, so the two stay frame on frame."""
    return max(16, int(round(beats * int(round(60.0 / bpm * sr)))))


# ------------------------------------------------------------------ the fit
def stretch_beats(x, n_out, sr, hits=None):
    """`x` (2, n) as a loop of `n_out` frames, its hits untouched: see the
    module note. Returns (the loop, the frames its hits start on)."""
    n = x.shape[1]
    pre = max(1, min(int(PRE * sr), n // 16, n_out // 16))
    if hits is None:
        hits = attacks(x, sr)
    gap = int(MIN_SLICE * sr)
    # the sound turned `pre` frames later: a slice starts `pre` before its
    # hit (the crossfade's room), which for a hit on the file's first frame
    # is the file's last frames; there a slice's start is its hit's frame
    starts = [0]
    for h in sorted(int(h) % n for h in hits):
        if h - starts[-1] >= gap and n - h >= gap:
            starts.append(h)
    xr = np.roll(x, pre, axis=1)
    ratio = n / float(n_out)
    outs = [int(round(s / ratio)) for s in starts] + [n_out]
    out = np.zeros((2, n_out + pre), np.float32)
    fin = np.linspace(0.0, 1.0, pre, endpoint=False, dtype=np.float32)
    for i, a in enumerate(starts):
        b = starts[i + 1] if i + 1 < len(starts) else n
        oa, ob = outs[i], outs[i + 1]
        lo, ls = ob - oa, b - a
        if lo <= 0:
            continue
        m = lo + pre                                    # the slot and the fade into the next
        j = np.arange(m)
        g = np.ones(m, np.float32)
        if lo <= ls:                                    # faster: the slice cut short
            idx = a + j
        else:                                           # slower: its tail back and forth
            fill = lo - ls
            reach = max(1.0, min(fill / 2.0, ls / 2.0))
            rounds = max(1, int(math.ceil(fill / (2.0 * reach))))
            reach = fill / (2.0 * rounds)
            k = np.maximum(j - ls, 0)
            tri = reach - np.abs(np.mod(k, 2.0 * reach) - reach)
            idx = np.where(j < ls, a + j,
                           np.where(k < fill, b - 1 - np.round(tri).astype(np.int64),
                                    b + (k - fill)))
            if rounds > 1:                              # round and round: let it sink
                g = g * np.where((j >= ls) & (k < fill), 1.0 - 0.5 * k / fill, 1.0)
        g[:pre] *= fin
        g[lo:] *= 1.0 - fin
        out[:, oa:oa + m] += xr[:, idx % n] * g.astype(np.float32)
    out[:, :pre] += out[:, n_out:]                      # the last fade is the first's other half
    y = np.roll(out[:, :n_out], -pre, axis=1)
    return np.ascontiguousarray(y), np.asarray(outs[:-1], np.int64)


def _fit(y, n_out):
    if y.shape[1] >= n_out:
        return y[:, :n_out]
    return np.concatenate([y, np.zeros((y.shape[0], n_out - y.shape[1]), y.dtype)], axis=1)


def _edges(y, sr):
    """A sound that is no cut loop meets itself at the seam: closed over
    its last 3 ms, opened over 1 ms when it does not start from nothing."""
    y = np.array(y, dtype=np.float32, copy=True)
    n = y.shape[1]
    out_n = min(n // 4, int(0.003 * sr))
    if out_n > 1:
        y[:, n - out_n:] *= np.linspace(1.0, 0.0, out_n, dtype=np.float32)
    in_n = min(n // 4, int(0.001 * sr))
    if in_n > 1 and float(np.abs(y[:, 0]).max()) > 0.02:
        y[:, :in_n] *= np.linspace(0.0, 1.0, in_n, dtype=np.float32)
    return y


def render(x, sr, n_out, mode="beats", hits=None):
    """`x` (2, n) at `sr` as a loop of `n_out` frames, by `mode` (one of
    STRETCHES); `hits` its attacks() when known. Returns (the loop (2,
    n_out) float32, the frames its hits start on, for the decay)."""
    n = x.shape[1]
    n_out = int(n_out)
    if hits is None:
        hits = attacks(x, sr)
    if mode == "beats":
        y, ho = stretch_beats(x, n_out, sr, hits)
        return y, ho
    if n == n_out:
        y = x
    elif mode == "tape":
        from fractions import Fraction
        from scipy.signal import resample_poly
        fr = Fraction(n_out, n).limit_denominator(128)  # near enough: _fit takes the last frames
        pad = min(n, 64 * fr.denominator)               # read as a loop: the seam as it was cut
        y = resample_poly(x[:, np.arange(-pad, n + pad) % n], fr.numerator, fr.denominator, axis=1)
        y = _fit(y[:, pad * fr.numerator // fr.denominator:], n_out)
    else:
        from pedalboard import time_stretch
        y = _fit(time_stretch(np.ascontiguousarray(x), float(sr), stretch_factor=n / float(n_out),
                              high_quality=True), n_out)
    ho = np.unique(np.round(np.asarray(hits, np.float64) * (n_out / float(n))).astype(np.int64)
                   % n_out) if len(hits) else np.zeros(0, np.int64)
    return np.ascontiguousarray(_edges(y, sr)), ho


class Source:
    """A file read for looping: its sound at the engine's rate (`x`, the
    loop's frames alone), its tempo, its beats, where the tempo came from
    and where its hits start."""
    __slots__ = ("path", "x", "sr", "bpm", "beats", "source", "hits", "seconds")

    def __init__(self, path, x, sr, bpm, beats, source, hits):
        self.path, self.x, self.sr = str(path), x, int(sr)
        self.bpm, self.beats, self.source, self.hits = float(bpm), beats, source, hits
        self.seconds = x.shape[1] / float(sr)


def prepare(path, sr, max_s=MAX_S):
    """A file read for looping at the engine's rate `sr`: a Source. Slow
    (the read, the resample, the analysis): for a thread."""
    x, rate = read_audio(path, max_s)
    bpm, beats, source, frames = detect(x, rate, Path(path).name, acid_bpm(path))
    if frames < x.shape[1]:
        x = x[:, :frames]
    elif frames > x.shape[1]:
        x = _fit(x, frames)
    x = to_rate(np.ascontiguousarray(x), rate, sr)
    return Source(path, x, sr, bpm, beats, source, attacks(x, sr))


# ------------------------------------------------------------------ the player
class LoopPlayer:
    """The loop in the audio engine (the module note). load(), play() and
    stop() from any thread; block() on the audio thread, once per block,
    after the section player's; state() for the window."""

    FADE = 0.004            # s: a stop's fade, the old loop's under a jump
    FADE_IN = 0.001         # s: the new place's after a jump (not on a bar: a hit starts there)
    SLEW = 0.01             # the most the read leans off the clock's speed to close a gap
    HORIZON = 1.0           # s it gives itself to close one
    JUMP = 0.035            # s: a gap past this is jumped, under it leaned on
    DEAD = 0.002            # s: a gap under this is left alone while the read is frame on frame
    EXACT = 3e-5            # the read's speed this near 1 is 1: frames copied, no resampling
    GRACE = 0.03            # s: a start asked this soon after the bar goes in at once, late
    EMA = 0.01              # the live clock's downbeat, smoothed (its stamp is coarse)

    def __init__(self, sr):
        self.sr = int(sr)
        self.dec = Decay(self.sr)           # the rack's decay knob, on the loop's hits
        self.decay = 1.0                    # ...LiveAudio hands it over per block
        self._lock = threading.Lock()
        self._req = []                      # commands asked from other threads
        self._cur = None                    # the loop: {"data", "n", "beats", "key", "table"}
        self._next = None                   # the one waiting for the bar
        self._want = False                  # asked to play
        self._asked = False                 # ...in this very block: a start just past the bar
        self._run = False                   # sounding
        self._stop = None                   # "bar": a stop waiting for it
        self._forget = False                # ...after which the loop is let go
        self._p = 0.0                       # the read position, frames of the loop
        self._tails = []                    # [loop, p, step, frames done, of]: fading out
        self._fadein = 0                    # frames of a fade-in to go, of _fadein_n
        self._fadein_n = 1
        self._slew = False                  # closing a gap, frame on frame after it
        self._frames = 0                    # output frames so far
        self._free = None                   # the live clock: [downbeat frame, frames a beat,
                                            # the frame its downbeat is read again from]
        self._sec = None                    # the section: [its swap count, last frame, rounds]
        self._on_sec = False                # the last block ran on a section
        self._ar = np.arange(4096)
        # for the window
        self.beat = 0.0                     # beats into the loop at the last block's end
        self.round = 0                      # times it came round
        self.t = 0.0                        # that block's stamp (monotonic)
        self.bps = 0.0                      # beats a second it runs at
        self.err_ms = 0.0                   # the gap to the clock, + behind
        self.master = ""                    # "sec", "free" or ""

    # ---- any thread
    def load(self, data, beats, key, hits=None, replace=False):
        """A loop: `data` {"loop": (2, n) float32 at sr} spanning `beats`
        of the clock's beats, `key` what the window calls it, `hits` the
        frames its samples start on (the decay). It takes the place of the
        one playing on the next bar, or, `replace` (the same sound fitted
        to another tempo), in place at once with a crossfade; nothing
        playing, it is simply the loop."""
        arr = np.array(data["loop"], dtype=np.float32, order="C", copy=True)   # ours, whatever it was
        n = arr.shape[1]
        loop = {"data": arr, "n": n, "beats": max(1e-3, float(beats)), "key": key,
                "table": onset_table(np.asarray(hits, np.int64), n)
                if hits is not None and len(hits) else None}
        with self._lock:
            self._req.append(("load", loop, bool(replace)))

    def play(self):
        """Start: with the section queued, on the bar of the one playing
        or of the clock, at once with no clock at all."""
        with self._lock:
            self._req.append(("play",))

    def stop(self, now=False, forget=False):
        """Stop on the bar, or `now` (a 4 ms fade); `forget`: and let the
        loop go, else it stays for the next play()."""
        with self._lock:
            self._req.append(("stop", bool(now), bool(forget)))

    def state(self):
        cur, nxt = self._cur, self._next
        return {"key": cur["key"] if cur else None, "next": nxt["key"] if nxt else None,
                "want": bool(self._want), "sounding": bool(self._run),
                "beats": cur["beats"] if cur else 0.0, "beat": float(self.beat),
                "round": int(self.round), "t": float(self.t), "bps": float(self.bps),
                "err_ms": float(self.err_ms), "master": self.master}

    # ---- the audio thread
    def _commands(self):
        if not self._req:
            return
        with self._lock:
            req, self._req = self._req, []
        for cmd in req:
            if cmd[0] == "load":
                loop, replace = cmd[1], cmd[2]
                cur, nxt = self._cur, self._next
                if replace:                               # the same sound, fitted anew
                    if nxt is not None:
                        if nxt["key"] == loop["key"]:     # not in yet: the newer fit waits instead
                            self._next = loop
                    elif cur is not None and cur["key"] == loop["key"]:
                        if self._run:                     # the same place in the bar, crossfaded
                            self._tail(cur, self._p, 1.0)
                            self._p = self._p / cur["n"] * loop["n"]
                            self._fade_in(self.FADE)
                        self._set(loop)
                elif self._run:
                    self._next = loop
                else:
                    self._next = None
                    self._set(loop)
            elif cmd[0] == "play":
                if not self._want:
                    self._asked = True
                self._want, self._stop, self._forget = True, None, False
            elif cmd[0] == "stop":
                self._want = False
                self._forget = self._forget or cmd[2]
                if cmd[1] or not self._run:
                    self._halt()
                else:
                    self._stop = "bar"

    def _set(self, loop):
        self._cur = loop
        self.dec.tables = {"loop": loop["table"]} if loop["table"] is not None else {}
        self._slew = False

    def _halt(self):
        """Silent from this block on, a short fade for what sounds."""
        if self._run and self._cur is not None:
            self._tail(self._cur, self._p, 1.0)
        self._run, self._stop, self._fadein = False, None, 0
        if self._forget:
            self._cur, self._next, self._forget = None, None, False
            self.dec.tables = {}
        elif self._next is not None:                       # asked while it played: it is the loop
            nxt, self._next = self._next, None
            self._set(nxt)

    def _tail(self, loop, p, step):
        self._tails.append([loop, float(p), float(step), 0, max(8, int(self.FADE * self.sr))])

    def _fade_in(self, seconds):
        self._fadein = self._fadein_n = max(2, int(seconds * self.sr))

    def _grid(self, f0, now, out_lat, pl, anchor, beat_s):
        """The clock at this block's first frame: (kind, beat, beats a
        frame, fresh, lead) or None. "sec": the playing section's
        transport, its loop's beats counted on through its rounds, `fresh`
        the block it went live in, `lead` the frames of silence before it
        there. "free": the live clock, beats from its downbeat as heard."""
        bf = pl.beat_frames
        if pl.playing and bf and pl.grid_i0 is not None and pl.n:
            i0, lead, r = pl.grid_i0, pl.grid_lead, pl.rate
            st, fresh = self._sec, False
            if st is None or st[0] != pl.swaps:
                st = self._sec = [pl.swaps, i0, 0]
                fresh = True
            elif i0 < st[1] - pl.n / 2:                    # its loop came round
                st[2] += 1
            st[1] = i0
            self._free = None
            return "sec", st[2] * (pl.n / bf) + (i0 - lead * r) / bf, r / bf, fresh, int(lead)
        self._sec = None
        if anchor is None or not beat_s or beat_s <= 0:
            return None
        beat_f = float(beat_s) * self.sr
        bar_f = 4.0 * beat_f
        meas = f0 + (float(anchor) - now - out_lat) * self.sr
        fr = self._free
        if fr is None:
            fr = self._free = [meas, beat_f, 0]
        else:
            if fr[1] != beat_f:                            # a tempo change keeps the place in the bar
                fr[0] = f0 - (f0 - fr[0]) / fr[1] * beat_f
                fr[1] = beat_f
                fr[2] = f0 + int(0.1 * self.sr)            # ...and the downbeat that goes with the
            if f0 >= fr[2]:                                # new beat comes in a message of its own:
                d = (meas - fr[0] + bar_f / 2.0) % bar_f - bar_f / 2.0   # not read for a moment
                fr[0] += d if abs(d) > self.JUMP * self.sr else self.EMA * d   # (bars apart: the same downbeat)
        return "free", (f0 - fr[0]) / beat_f, 1.0 / beat_f, False, 0

    @staticmethod
    def _mod(loop, kind):
        """What the loop's place is counted round: its own length on a
        section (the section's bar 1 is the loop's), the bar on the live
        clock (the loop counts its own bars there)."""
        beats = loop["beats"]
        if kind == "sec":
            return beats
        if beats % 4.0 == 0.0:
            return 4.0
        return beats if beats < 4.0 and (4.0 / beats) % 1.0 == 0.0 else 1.0

    def _place(self, loop, kind, b, bar_start):
        """The loop's frame for the clock's beat `b`: its place on a
        section; on the live clock its bar 1 when it starts on a bar, else
        that far into it."""
        fpb = loop["n"] / loop["beats"]
        if kind == "sec":
            return (b % loop["beats"]) * fpb
        if bar_start:
            return 0.0
        return (b % self._mod(loop, kind)) * fpb

    def _read(self, loop, p, step, m, decay=True):
        """`m` frames of `loop` from `p` at `step` frames a frame: ((2,
        m), the place after them). Frames copied at step 1, between two
        frames otherwise."""
        n, data = loop["n"], loop["data"]
        if m > len(self._ar):
            self._ar = np.arange(2 * m)
        ar = self._ar[:m]
        decay = decay and self.dec.on and loop is self._cur
        if step == 1.0:
            i0 = int(round(p)) % n
            src = (i0 + ar) % n if i0 + m > n else None
            y = data[:, src] if src is not None else data[:, i0:i0 + m]
            if src is None and decay:
                src = i0 + ar
            p2 = float((i0 + m) % n)
        else:
            pos = p + step * ar
            lo = np.floor(pos).astype(np.int64)
            fr = (pos - lo).astype(np.float32)
            src = lo % n
            y = data[:, src] * (1.0 - fr) + data[:, (lo + 1) % n] * fr
            p2 = (p + step * m) % n
        if decay:
            g = self.dec.gain("loop", src)
            if g is not None:
                y = y * g
        return y, p2

    def block(self, bs, now, out_lat, pl, anchor, beat_s):
        """The loop's next `bs` frames, (2, bs) float32, or None while
        nothing sounds. `now` the block's monotonic stamp, `out_lat` the
        seconds until its first frame is heard, `pl` the section player
        after its own block, `anchor` and `beat_s` the live clock's
        downbeat (monotonic) and beat."""
        f0 = self._frames
        self._frames += bs
        self._commands()
        d = float(self.decay)
        self.dec.values = {"loop": d} if d < DECAY_OFF else {}
        self.dec.begin()
        out = self._voices(bs, f0, now, out_lat, pl, anchor, beat_s)
        if self._tails:                                    # what a jump or a stop left, this
            if out is None:                                # block's own included
                out = np.zeros((2, bs), np.float32)
            keep = []
            for t in self._tails:
                loop, p, step, k, of = t
                m = min(bs, of - k)
                y, t[1] = self._read(loop, p, step, m, decay=False)
                out[:, :m] += y * (1.0 - (k + self._ar[:m]) / float(of)).astype(np.float32)
                t[3] = k + m
                if t[3] < of:
                    keep.append(t)
            self._tails = keep
        return out

    def _voices(self, bs, f0, now, out_lat, pl, anchor, beat_s):
        """block()'s loop itself: started, kept on the clock, ended."""
        out = None
        grid = self._grid(f0, now, out_lat, pl, anchor, beat_s)
        cur = self._cur
        asked, self._asked = self._asked, False
        self.t = now
        was, self._on_sec = self._on_sec, bool(grid) and grid[0] == "sec"
        if was and not self._on_sec and self._run:         # its section stopped: the transport
            self._want = False                             # did, and the loop with it (on the
            self._halt()                                   # same bar); it stays for the start
        if cur is None or not (self._run or self._want):
            self.master, self.err_ms = (grid[0] if grid else ""), 0.0
            return out
        sr = self.sr
        if grid is None:                                   # no clock: the loop at its own speed
            kind, b, bpf, fresh, lead = "", self._p / (cur["n"] / cur["beats"]), cur["beats"] / cur["n"], False, 0
        else:
            kind, b, bpf, fresh, lead = grid
        self.master, self.bps = kind, bpf * sr
        # the next bar line, frames from this block's start (it may lie past it)
        line = (math.ceil(b / 4.0 - 1e-9) * 4.0 - b) / bpf
        start = None                                       # (frame, place, late): a voice begins there
        if not self._run:                                  # asked to play, not sounding yet
            queued = pl.pending is not None and pl.pending[0] != "clear" and not pl.playing
            if not kind:
                start = (0, 0.0, False)
            elif kind == "sec" and fresh:                  # with the section, on its first frame
                start = (min(lead, bs - 1), self._place(cur, kind, b + lead * bpf, True), False)
            elif queued:
                pass                                       # its section is on its way: with it
            elif int(round(line)) < bs:                    # (on the block's very end: the next one's)
                start = (int(round(line)),
                         self._place(cur, kind, round((b + line * bpf) / 4.0) * 4.0, True), False)
            elif asked and (b % 4.0) / bpf <= self.GRACE * sr:
                start = (0, self._place(cur, kind, b, False), True)   # just past the bar: late
            if start is None:
                self.err_ms = 0.0
                return out
            o, p, late = start
            self._run, self._p, self._slew = True, p, False
            self._fadein = 0
            if late:
                self._fade_in(self.FADE_IN)
            self.round = 0
            if out is None:
                out = np.zeros((2, bs), np.float32)
            self._voice(out, cur, o, bs, b + o * bpf, bpf, kind, lock=False)
            return out
        if out is None:
            out = np.zeros((2, bs), np.float32)
        ending = self._stop == "bar" or self._next is not None
        if ending and self._stop == "bar" and not kind:
            self._halt()                                   # no clock to wait for
            return out
        fade_n = max(8, int(self.FADE * sr))
        if ending and line < bs + fade_n:
            # the bar is near: the loop closes over the frames before it,
            # and what follows (nothing, or the next loop) starts on it
            o = max(0, min(bs, int(round(line))))
            if o > 0:
                seg = np.zeros((2, o), np.float32)
                self._voice(seg, cur, 0, o, b, bpf, kind, lock=True)
                seg *= np.clip((line - self._ar[:o]) / float(fade_n), 0.0, 1.0).astype(np.float32)
                out[:, :o] += seg
            if o < bs:
                nxt, self._next = self._next, None
                stopping = self._stop == "bar"
                self._run, self._stop, self._fadein = False, None, 0
                if stopping:
                    if self._forget:
                        self._cur, self._forget = None, False
                        self.dec.tables = {}
                    elif nxt is not None:
                        self._set(nxt)
                elif nxt is not None:                      # the next loop, on the bar
                    self._set(nxt)
                    self._run, self._slew = True, False
                    self._p = self._place(nxt, kind, round((b + line * bpf) / 4.0) * 4.0, True)
                    self.round = 0
                    self._voice(out, nxt, o, bs, b + o * bpf, bpf, kind, lock=False)
            return out
        self._voice(out, cur, 0, bs, b, bpf, kind, lock=True)
        return out

    def _voice(self, out, loop, o, end, b, bpf, kind, lock):
        """The loop into out[:, o:end], the clock's beat at frame `o` being
        `b`. `lock`: its place is held against the clock (a start has just
        been put there)."""
        m = end - o
        if m <= 0:
            return
        sr = self.sr
        n = loop["n"]
        fpb = n / loop["beats"]
        s = bpf * fpb                                      # loop frames a frame, on the clock
        exact = abs(s - 1.0) < self.EXACT
        step = 1.0 if exact else s
        if lock and kind:
            mod = self._mod(loop, kind)
            e = ((b - self._p / fpb + mod / 2.0) % mod - mod / 2.0) / bpf   # frames behind the clock
            if abs(e) > self.JUMP * sr:                    # too far to lean: over there, now
                self._tail(loop, self._p, step)
                self._p = (self._p + e * bpf * fpb) % n
                self._fade_in(self.FADE_IN)
                self._slew, e = False, 0.0
            self.err_ms = 1000.0 * e / sr
            if exact and not self._slew and abs(e) <= self.DEAD * sr:
                step = 1.0
            else:
                self._slew = exact and abs(e) > 0.1 * self.DEAD * sr   # back on the mark: frames again
                if self._slew or not exact:
                    lean = max(-self.SLEW, min(self.SLEW, e / (self.HORIZON * sr)))
                    step = s * (1.0 + lean)
        else:
            self.err_ms = 0.0
        p0 = self._p
        y, self._p = self._read(loop, p0, step, m)
        if self._fadein > 0:
            k0 = self._fadein_n - self._fadein
            g = np.minimum(1.0, (k0 + self._ar[:m] + 1) / float(self._fadein_n)).astype(np.float32)
            y = y * g
            self._fadein = max(0, self._fadein - m)
        out[:, o:end] += y
        if self._p < p0 and step > 0:
            self.round += 1
        self.beat = self._p / fpb
