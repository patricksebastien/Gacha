#!/usr/bin/env python3
"""
gacha_glitch.py — is the stream glitching? A watch on the callbacks' timing,
a tone to hear it by, and an ear on the inputs.

The music this app makes is no judge of its own stream: one click more in a
piece made of clicks. So the question is asked three ways, each on its own
evidence.

Cadence, the timing (always on, on a driver that calls us: ASIO). The
driver asks for a buffer every period, on a grid as steady as its clock,
and wants it back before the period after it ends. The grid is not given,
so it is learnt: the earliest any buffer has started, counted in frames,
is the grid (a lower envelope, let rise 300 ppm for two clocks that drift
apart). From it, for every buffer: how late it started (the thread waited:
for the scheduler, for the interpreter's lock) and how long the work took,
together as a share of the period, `use`. Past 100 % the buffer went back
after its period had ended: `over` counts those stalls, one for a run of
them. That is not a click yet: a driver keeps a margin of its own, and a
stall inside it is not heard. `late` counts the stalls past the margin,
`limit`, in periods: 1.0 until it is measured (every missed deadline then
counts, the cautious reading), and the measured figure once the glitch
test has found it, from which on a late is a click. Measured on a MOTU M6
at 128 frames and 48 kHz (2026-12-01, 154 stalls made on purpose, the tone
read back on its loopback): the sound broke on every stall from a use of
2.2 on and on none under 2.1, whether the callback started late or worked
long; the older count (a start more than a period late) had fired on 26
stalls of 69 that left the sound whole. PortAudio cuts a driver buffer larger than our block
into several callbacks, one after the other: they carry the driver's one
time stamp, so they are counted as the one buffer they are (`host`, its
frames).

ToneTest, the tone (the glitch test button). A steady sine in the place of
the mix, on every output, while the engine goes on computing the whole mix
as before: the load is the show's, the ear gets one pure note, and a buffer
dropped, repeated or late is a click nobody can miss. 220 Hz, low enough
to sit under a long listen (the first take was 440), and on purpose: no
block size holds a whole number of its cycles, so a buffer played twice or
skipped breaks the wave (a tone that fitted the block would hide exactly
that; 16 frames are 0.07 of a cycle, 128 are 0.59, 256 are 1.17, 480 are
2.2, 1024 are 4.69). The phase runs on the frames we were asked for, never
on the clock.

...and the ear. While the tone plays, every open input is fitted, 20 ms at
a time, with a sine of the tone's frequency (least squares, with an offset
term). An input where the fit is clean five windows running, at a steady
phase against the generator, carries the tone: an interface's loopback
pair (a MOTU's comes back in digitally, no cable), or an output patched
into an input. From then on a window that the sine no longer explains
(more than 15 % of its amplitude left over) or whose phase has moved is a
glitch, counted once however long it lasts: what a listener hears, said by
a machine. A phase that stays moved is frames lost for good (an input
block dropped) and becomes the new reference. The tone's own level moving
(the main volume) is not judged for a few windows.

LoopWatch, the sound itself (always on, where the interface has a loopback
pair). No tone, no timing: what was handed to the driver for outputs 1-2
is kept for a moment, and the loopback brings the same samples back a
fixed number of frames later, a digital copy (a MOTU M6's is the samples
cut to 24 bits: off by less than 1.2e-7). So the copy is looked for, the
pair of inputs and the delay at which what comes in is what went out to
within a few millionths, and from then on every block is held against it. A
block that differs is a break in the sound as it left the machine, with
the show's own music: a buffer dropped, played twice, late. It is counted
when the copy is found again (a glitch is over in a few buffers); a
difference that lasts, a second and more, is something else playing on the
same outputs (another program, a system sound) and is not counted, the
watch says so and waits for the copy to come back. Silence proves nothing
either way and is not judged. The delay is looked for only up to what the
driver's latencies allow, and taken only when one delay fits: a wave that
repeats exactly fits at several, and a wrong one would call the next
change of the music a glitch. A stall made on purpose (the margin being
measured) is counted apart.

    cad = Cadence(48000)
    cad.begin(t0, frames, stamp)     # a callback starts (perf_counter; PortAudio's currentTime)
    cad.end(t1)                      # ...and is done
    cad.limit = 2.2                  # the driver's margin, once measured
    cad.late, cad.over, cad.use, cad.gap_ms, cad.host

    tt = ToneTest(48000, 128)
    tt.on = True                     # the button (any thread)
    tt.listen(raw)                   # audio thread, each block: the inputs as they came
    out = tt.mix(out, gain)          # ...then the block to play, the tone in the mix's place
    tt.ch, tt.glitches               # the input it is heard on (None: none), its glitches

    lw = LoopWatch(48000, 128)
    lw.max_lag = 600                 # frames: what the driver's latencies allow, and some
    lw.feed(raw, out)                # audio thread, each block: the inputs, the block played
    lw.state, lw.pair, lw.delay      # "locked" on inputs pair+1, pair+2, that many frames behind
    lw.glitches, lw.last             # the breaks heard, the last one's time.monotonic()
"""
import math
import time

import numpy as np

SLEW = 3e-4            # the grid may rise this fast against our clock (two crystals apart)
SKIP = 0.25            # of a period: every start later than this, REBASE buffers running,
REBASE = 32            # is a period the driver went through without us: the grid moves
TONE_HZ = 220.0
TONE_LEVEL = 0.1       # -20 dBFS, under the main volume
FADE_S = 0.02          # the mix out and the tone in, and back
WIN_S = 0.02           # the ear's window
LOCK = 5               # clean windows running before an input is trusted to carry the tone
ERR_LOCK = 0.05        # what the fit may leave, as a share of the amplitude: to lock
ERR_FLAG = 0.15        # ...and past this a glitch
PH_LOCK = 0.05         # rad between two windows: steady enough to lock
PH_FLAG = 0.15         # rad against the reference: the wave has slipped
LOST = 10              # flagged windows running: the tone is gone (a cable out)
HOLD = 4               # windows not judged after the tone's own level moved
COPY_TOL = 4e-6        # the loopback's copy against what was sent, two channels summed
                       # (24 bits cut and float sums: under 5e-7; a break is thousands of it)
COPY_QUIET = 1e-4      # under this a block says nothing: silence equals silence
COPY_CONFIRM = 3       # blocks with sound that must fit before a copy is trusted
COPY_OTHER_S = 1.0     # a difference this long is other sound on the outputs, not a glitch
COPY_EXCUSE_S = 0.6    # a break this soon after a stall made on purpose is that stall's


class Cadence:
    """The driver's callbacks against the grid they should come on."""

    def __init__(self, sr):
        self.sr = float(sr)
        self.limit = 1.0       # the driver's margin: the use past which the sound breaks
        self.late = 0          # stalls past it: clicks, once the margin is the measured one
        self.over = 0          # stalls: buffers handed back after their period had ended
        self.use = 0.0         # wait + work as a share of the period: the worst, lately
        self.use_max = 0.0     # ...and since mark()
        self.gap_ms = 0.0      # the longest wait between two driver buffers, lately
        self.gap_max = 0.0     # ...and since mark()
        self.host = 0          # frames in a driver buffer, as seen (0: none whole yet)
        self._frames = 0       # frames asked of us before the buffer in hand
        self._base = None      # the grid: when frame 0 would have been asked, at the earliest
        self._t = None         # the buffer in hand: its start,
        self._d = 0.0          # how late that was,
        self._n = 0            # its frames so far,
        self._p = 0.0          # the length of its last piece, s
        self._stamp = None     # the driver's stamp of it
        self._t_cb = None      # the last callback's start
        self._same = 0         # callbacks running on one stamp
        self.last = 0.0        # the use of the buffer just done
        self._in_over = self._in_late = False
        self._lo, self._lo_n = math.inf, 0

    def mark(self):
        """The since-then readings start again (a test begins)."""
        self.use_max = self.gap_max = 0.0

    def begin(self, t0, frames, stamp=None):
        """A callback starts at `t0` (perf_counter) for `frames` frames.
        `stamp` is the driver's own time for its buffer (PortAudio's
        currentTime, the same for every callback cut from one driver
        buffer), None when there is none."""
        p = frames / self.sr
        piece = (stamp is not None and stamp == self._stamp and self._t_cb is not None
                 and t0 - self._t_cb < 0.6 * p)
        self._same = self._same + 1 if piece else 0
        if self._same >= 64:                    # a stamp that never moves says nothing
            piece = False
        self._stamp, self._t_cb, self._p = stamp, t0, p
        if piece:                               # more of the driver buffer in hand
            self._n += frames
            return
        if self._n:                             # the buffer before is whole: its size, its verdict
            self.host = self._n
            self._frames += self._n
            if self.last <= 1.0:
                self._in_over = False
            if self.last <= self.limit:
                self._in_late = False
        period = (self.host or frames) / self.sr
        e = t0 - self._frames / self.sr
        if self._base is None:
            self._base = e
        else:
            gap = t0 - self._t
            self._base = min(e, self._base + SLEW * gap)
            self.gap_ms = max(1000.0 * gap, self.gap_ms * (1.0 - 2.0 * period))
            self.gap_max = max(1000.0 * gap, self.gap_max)
        d = e - self._base
        self._lo = min(self._lo, d)
        self._lo_n += 1
        if self._lo_n >= REBASE:
            if self._lo > SKIP * period:        # the driver skipped us a period: not our lateness
                self._base += self._lo
                d -= self._lo
            self._lo, self._lo_n = math.inf, 0
        self._t, self._d, self._n = t0, d, frames

    def end(self, t1):
        """...and is done at `t1`: the buffer's use so far, the stall counted."""
        if self._t is None:
            return
        period = (self.host or self._n) / self.sr
        use = (self._d + t1 - self._t) / period
        self.last = use
        self.use = max(use, self.use * (1.0 - 4.0 * self._p))     # ~1/e in 250 ms
        self.use_max = max(use, self.use_max)
        if use > 1.0 and not self._in_over:
            self._in_over = True
            self.over += 1
        if use > max(1.0, self.limit) and not self._in_late:
            self._in_late = True
            self.late += 1


class ToneTest:
    """The glitch test: the tone in the mix's place, and the inputs
    listened to for it."""

    def __init__(self, sr, block):
        self.sr, self.block = int(sr), int(block)
        self.on = False                    # the button (any thread)
        self.level = TONE_LEVEL
        self.hz = TONE_HZ
        self.active = False                # sounding: on, or still fading out (audio thread)
        self._om = 2.0 * math.pi * self.hz / self.sr
        self._w = 0.0                      # the tone's share of the output reached
        self._g = 0.0                      # the main volume reached, for it
        self._n = 0                        # frames of it so far: its phase
        self._W = W = max(256, int(round(WIN_S * self.sr)))
        m = np.arange(W)
        self._A = np.stack([np.cos(self._om * m), np.sin(self._om * m), np.ones(W)], axis=1)
        self._P = np.linalg.pinv(self._A)  # (3, W): a window's cosine, sine and offset
        self.begin()

    def begin(self):
        """A test starts: the wave from its zero, the ear from nothing."""
        self._n = 0
        self._acc, self._acc_len, self._acc_n0 = [], 0, 0
        self.ch = None                     # the input the tone is heard on (0-based)
        self.glitches = 0                  # ...and the glitches heard there
        self.level_in = 0.0                # its amplitude there
        self.windows = 0
        self._cand = {}                    # input -> (clean windows running, its phase)
        self._ref = None                   # the phase it should keep (a unit complex)
        self._run = 0                      # flagged windows running
        self._hold = 0

    # ---------------------------------------------------------- the tone
    def mix(self, out, gain):
        """`out` (rows = outputs, float32) with the tone in the mix's
        place: the mix fades out under it over FADE_S as the test comes
        on, and back as it goes. `gain` is the main volume (0 when muted).
        Returns the block to play."""
        bs = out.shape[1]
        step = bs / (FADE_S * self.sr)
        w1 = min(1.0, self._w + step) if self.on else max(0.0, self._w - step)
        g1 = float(gain)
        w = np.linspace(self._w, w1, bs) if w1 != self._w else w1
        g = np.linspace(self._g, g1, bs) if g1 != self._g else g1
        if g1 != self._g:
            self._hold = HOLD              # our own doing: the ear looks away
        tone = np.sin(self._om * (self._n + np.arange(bs)))
        y = out * (1.0 - w) + self.level * tone * g * w
        self._w, self._g = w1, g1
        self._n += bs
        self.active = bool(self.on or w1 > 0.0)
        return y.astype(np.float32)

    # ----------------------------------------------------------- the ear
    def listen(self, raw):
        """`raw` (channels, bs): every input of this block as it came,
        before mix() makes the block's tone."""
        if raw is None or raw.shape[0] == 0:
            return
        if not self._acc:
            self._acc_n0 = self._n
        self._acc.append(np.array(raw, np.float32))        # ours: the engine works on its own
        self._acc_len += raw.shape[1]
        W = self._W
        if self._acc_len < W:
            return
        X = np.concatenate(self._acc, axis=1) if len(self._acc) > 1 else self._acc[0]
        n0 = self._acc_n0
        while X.shape[1] >= W:
            self._window(X[:, :W], n0)
            X, n0 = X[:, W:], n0 + W
        self._acc = [X] if X.shape[1] else []
        self._acc_len, self._acc_n0 = X.shape[1], n0

    def _window(self, X, n0):
        """One window (channels, W) that began at frame `n0` of the tone."""
        self.windows += 1
        coef = self._P @ X.T                               # (3, channels)
        a, b = coef[0], coef[1]
        amp = np.hypot(a, b)
        err = np.abs(X.T - self._A @ coef).max(axis=0) / np.maximum(amp, 1e-12)
        # the wave's phase with the generator's own at n0 taken out: a
        # steady round trip keeps it where it is
        u = (b + 1j * a) / np.maximum(amp, 1e-12) * np.exp(-1j * ((self._om * n0) % (2.0 * math.pi)))
        held = self._hold > 0
        if held:
            self._hold -= 1
        if self.ch is None or self.ch >= len(amp):
            self.ch, best = None, None
            for c in range(len(amp)):
                ok = amp[c] > 1e-7 and err[c] < ERR_LOCK and not held
                run, last = self._cand.get(c, (0, None))
                if ok:
                    run = run + 1 if last is not None and abs(np.angle(u[c] / last)) < PH_LOCK else 1
                else:
                    run = 0
                self._cand[c] = (run, u[c] if ok else None)
                if run >= LOCK and (best is None or err[c] < err[best]):
                    best = c
            if best is not None:                           # the cleanest of those that carry it
                self.ch, self._ref, self._run, self._cand = best, u[best], 0, {}
                self.level_in = float(amp[best])
            return
        c = self.ch
        self.level_in = float(amp[c])
        clean = amp[c] > 1e-7 and err[c] < ERR_LOCK
        moved = abs(np.angle(u[c] / self._ref)) > PH_FLAG
        if held:                                           # our own level moving: not judged
            if clean:
                self._ref, self._run = u[c], 0
            return
        if err[c] > ERR_FLAG or amp[c] <= 1e-7 or moved:
            if self._run == 0:
                self.glitches += 1
            self._run += 1
            if clean:                                      # whole again, elsewhere: frames lost for
                self._ref, self._run = u[c], 0             # good, the wave goes on from here
            elif self._run >= LOST:                        # gone: the cable out, the input down
                self.ch, self._cand, self._run = None, {}, 0
            return
        self._run = 0
        if clean:                                          # the reference follows, slowly
            r = 0.9 * self._ref + 0.1 * u[c]
            self._ref = r / abs(r)


class LoopWatch:
    """What went out on outputs 1-2 against an interface's loopback of it."""

    def __init__(self, sr, block):
        self.sr, self.block = int(sr), int(block)
        self.on = True                     # off: nothing is compared (any thread)
        H = 8192
        while H < 6 * self.block + 4096:
            H *= 2
        self._H = H                        # frames of what was sent that are kept
        self._buf = np.zeros(2 * H, np.float32)   # its two channels summed, written twice over:
        self._n = 0                               # any stretch of it is one slice; frames so far
        self.max_lag = 4 * self.block + 2048      # frames a copy may be behind, at the most
        self.state = "search"              # no copy found (yet) | "locked" | "broken" | "other"
        self.pair = None                   # the copy's first input (0-based), its right the next
        self.delay = 0                     # ...and how far behind it runs, frames
        self.glitches = 0                  # breaks heard
        self.made = 0                      # ...and those of stalls made on purpose
        self.last = None                   # time.monotonic() of the last glitch
        self._excuse = -1                  # a break up to this frame is a made stall's
        self._broke = 0                    # the frame the copy was lost at
        self._try = None                   # (pair, delay) being confirmed
        self._streak = 0
        self._tick = 0
        self._loud = -1                    # the last frame something was sent that can be looked for
        self._misses = 0                   # searches that found nothing, no copy ever found
        self._fast = max(1, int(0.01 * self.sr / self.block))   # blocks between two searches:
        self._slow = max(1, int(0.1 * self.sr / self.block))    # 10 ms, 100 ms behind other sound

    def excuse(self):
        """A stall is being made on purpose: the break it causes is its own."""
        self._excuse = self._n + int(COPY_EXCUSE_S * self.sr)

    def snapshot(self):
        """For the window: the state, the copy's first input (1-based)
        and its delay, the glitches heard, the seconds since the last."""
        return {"state": self.state, "pair": None if self.pair is None else self.pair + 1,
                "delay": self.delay, "glitches": self.glitches, "made": self.made,
                "age": None if self.last is None else time.monotonic() - self.last}

    def feed(self, raw, out):
        """One block: `out` (rows = outputs) as handed to the driver, `raw`
        (channels, bs) every input of the same callback as it came."""
        bs, H, buf = out.shape[1], self._H, self._buf
        m = out[0] + out[1] if out.shape[0] > 1 else out[0] + out[0]
        p = self._n % H
        k = min(bs, H - p)
        buf[p:p + k] = buf[p + H:p + H + k] = m[:k]
        if k < bs:                                         # round the end of the ring
            buf[:bs - k] = buf[H:H + bs - k] = m[k:]
        self._n += bs
        if not self.on or raw is None or raw.shape[0] < 2 or raw.shape[1] != bs:
            return
        st = self.state
        if st == "locked":
            e, _loud = self._diff(raw, self.pair, self.delay)
            if e is not None and e <= COPY_TOL:
                return
            # what came back is not what went out: the copy is looked for
            # again from the next block on, first where it was
            self.state, self._broke = "broken", self._n
            self._try, self._streak, self._tick = (self.pair, self.delay), 0, 0
            return
        if self._try is not None:
            c, d = self._try
            e, loud = self._diff(raw, c, d)
            if e is None or e > COPY_TOL:
                self._try, self._streak = None, 0
            elif loud:                                     # (silence equal to silence: no proof)
                self._streak += 1
                if self._streak >= COPY_CONFIRM:
                    if st == "broken":                     # lost and found again: a glitch
                        if self._broke <= self._excuse:
                            self.made += 1
                        else:
                            self.glitches += 1
                            self.last = time.monotonic()
                    self.state, self.pair, self.delay, self._try = "locked", c, d, None
                    return
        if st == "broken" and self._n - self._broke > COPY_OTHER_S * self.sr:
            self.state = st = "other"                      # no glitch lasts this long: other sound
        if self._try is None:
            # looked for every 10 ms; every 100 ms behind other sound; once
            # a second on an interface that has shown no copy in 300 tries
            # (it has no loopback: the watch must cost it nothing); and not
            # at all while nothing that was sent could be found
            if float(np.abs(m).max()) > COPY_QUIET:
                self._loud = self._n
            if self._n - self._loud > self.max_lag + 2 * bs:
                return
            every = self._slow if st == "other" else self._fast
            if self.pair is None and self._misses >= 300:
                every = 10 * self._slow
            self._tick += 1
            if self._tick % every == 0:
                self._try, self._streak = self._search(raw), 0
                if self._try is None and self.pair is None:
                    self._misses += 1

    def _diff(self, raw, c, d):
        """(the most this block of inputs `c`, `c`+1 differs from what was
        sent `d` frames before, whether there was sound to compare); (None,
        False) where that is not to be had."""
        bs, n = raw.shape[1], self._n
        k0 = n - bs - d
        if c + 1 >= raw.shape[0] or d < 0 or k0 < 0 or k0 < n - self._H:
            return None, False
        i = k0 % self._H
        seg = self._buf[i:i + bs]
        return float(np.abs(raw[c] + raw[c + 1] - seg).max()), float(np.abs(seg).max()) > COPY_QUIET

    def _search(self, raw):
        """The pair of inputs and the delay at which this block is a copy
        of what was sent, or None: the block's loudest sample is looked up
        in what was sent, and each place it is found is tried whole. Taken
        only where one delay fits (or the one in hand does)."""
        bs, n, H = raw.shape[1], self._n, self._H
        lag = max(0, min(int(self.max_lag), H - 2 * bs, n - bs))
        a = n - bs - lag                                   # what was sent from here on can be it
        i = a % H
        hist = self._buf[i:i + lag + bs]
        pairs = list(range(0, raw.shape[0] - 1, 2))
        if self.pair in pairs:                             # where it was, first
            pairs.remove(self.pair)
            pairs.insert(0, self.pair)
        for c in pairs:
            r = raw[c] + raw[c + 1]
            p = int(np.abs(r).argmax())
            v = r[p]
            if abs(v) < COPY_QUIET:
                continue
            at = np.flatnonzero(np.abs(hist - v) <= COPY_TOL)
            if not at.size or at.size > 64:                # nowhere, or a wave too plain to place
                continue
            fits = []
            for t in at[::-1]:                             # the nearest first
                d = (n - bs + p) - (a + int(t))
                if 0 <= d <= lag:
                    e, _loud = self._diff(raw, c, d)
                    if e is not None and e <= COPY_TOL:
                        fits.append(d)
            if c == self.pair and self.delay in fits:
                return c, self.delay
            if len(fits) == 1:
                return c, fits[0]
            if fits:                                       # several delays fit: a wave that repeats
                return None
        return None
