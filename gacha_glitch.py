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

A stall is also told by what made it (stall_kind, Cadence.stalls()), from
the buffer of it that did the most: how late that one started beyond what
the buffer before left it (its wait), how long its work took, and how long
of the work the thread was on a processor at all, by the thread's own
clock (thread_clock()), beside a buffer's usual time there. The largest of
three parts names the stall: waited (it was not woken in time: the system,
the driver, the interpreter's lock), held (it began on time and was off
the processor in the middle: pushed aside, or waiting for a lock), worked
(on the processor longer than usual: a heavy buffer, or a slow core). The
clock costs the audio thread two readings a buffer.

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

LoopWatch, the sound itself (on unless switched off: `on`, the Settings
tab's "report glitches" tick; where the interface has a loopback pair).
It costs the audio thread 3.5 millionths of a second a block while it holds
the copy (0.13 % of a 128-frame block at 48 kHz, timed offline), and
nothing when off. No tone, no timing: what was handed to the driver for outputs 1-2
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
    cad.stalls()                     # the last stall and the last click by what made them, the counts

    tt = ToneTest(48000, 128)
    tt.on = True                     # the button (any thread)
    tt.listen(raw)                   # audio thread, each block: the inputs as they came
    out = tt.mix(out, gain)          # ...then the block to play, the tone in the mix's place
    tt.ch, tt.glitches               # the input it is heard on (None: none), its glitches

    lw = LoopWatch(48000, 128)
    lw.max_lag = 600                 # frames: what the driver's latencies allow, and some
    lw.feed(raw, out)                # audio thread, each block: the inputs, the block played
    lw.on = False                    # any thread: feed() returns at once, nothing is watched
    lw.state, lw.pair, lw.delay      # "locked" on inputs pair+1, pair+2, that many frames behind
    lw.glitches, lw.last             # the breaks heard, the last one's time.monotonic()

SessionLog, the record (the window's, in gacha.py). What the loop watch
hears is kept: each glitch a line of logs/glitches.log the moment the
window learns of it (the time, how far into the session, the stream, the
timing counts then, the stall behind it and what made that one: waited,
held or worked, the show recording running if one is), and when the
app closes a report on the console it was launched from, the session's
own line added to the file. The report's last line is the count.

    log = SessionLog("logs")
    log.stream("ASIO, MOTU M Series, 48000 Hz, block 128")   # a stream opened
    new, made = log.poll(la.stats())   # each look of the window: the new glitches, into the file
    print("\n".join(log.close()))      # at the close: the report, its last line the count
"""
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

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
USUAL = 1.0 / 64       # a buffer's usual time on the processor: how fast it follows the buffers
KINDS = ("waited", "held", "worked")       # what made a stall: stall_kind()
STALL_NEAR = 2.0       # s: a stall that began this long before a glitch was heard is behind it

_cycle_rate = None     # the thread cycle counter's ticks a second, once measured


def thread_clock():
    """The calling thread's own time on a processor, as a clock: a function
    of no argument that returns seconds, or None where the system has none
    fine enough. It tells a callback that computed for 6 ms from one that
    was pushed aside for 6 ms: the wall clock gives both the same length.

    On Windows it is the thread's cycle counter (QueryThreadCycleTime; the
    thread times of GetThreadTimes, time.thread_time there, move a timer
    tick at a time), turned into seconds by a rate measured once, the best
    of four spins of a millisecond on the thread that asks first. It is
    called through a PyDLL, which keeps the interpreter's lock: an ordinary
    ctypes call lets go of it, and the audio thread would have to win it
    back twice a buffer. Each clock has its own cell: one thread a clock."""
    global _cycle_rate
    if sys.platform != "win32":
        try:
            fine = time.get_clock_info("thread_time").resolution <= 1e-6
        except (AttributeError, ValueError):
            fine = False
        return time.thread_time if fine else None
    try:
        import ctypes
        ask = ctypes.PyDLL("kernel32").QueryThreadCycleTime
        ask.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong))
        ask.restype = ctypes.c_int
        me = ctypes.c_void_p(-2)                # GetCurrentThread(): whoever calls
        cell = ctypes.c_ulonglong(0)
        ref = ctypes.byref(cell)
        if not ask(me, ref):
            return None
        if _cycle_rate is None:
            pc, best = time.perf_counter, 0.0
            for _ in range(4):
                t0 = pc()
                ask(me, ref)
                c0 = cell.value
                while pc() - t0 < 0.001:
                    pass
                t1 = pc()
                ask(me, ref)
                best = max(best, (cell.value - c0) / (t1 - t0))
            _cycle_rate = best
        if not 1e8 < _cycle_rate < 2e10:        # no counter that runs like a processor's
            return None
        per = 1.0 / _cycle_rate

        def clock():
            ask(me, ref)
            return cell.value * per
        return clock
    except (OSError, AttributeError, ValueError, ZeroDivisionError):
        return None


def thread_processor():
    """Which logical processor the calling thread is on at this moment, as
    a function of no argument, or None where the system does not tell.
    Windows: GetCurrentProcessorNumber, through a PyDLL like the clock
    above (the lock kept), a tenth of a millionth of a second a call."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        ask = ctypes.PyDLL("kernel32").GetCurrentProcessorNumber
        ask.argtypes = ()
        ask.restype = ctypes.c_ulong
        ask()
        return ask
    except (OSError, AttributeError, ValueError):
        return None


def cpu_sets():
    """Windows' CPU sets, one a logical processor: [(the set's id, the
    processor's number, its core, its efficiency class)], [] where the
    system tells none. Two processors of one core are its two threads
    (hyperthreading); the class is higher for the faster kind of core on a
    processor with two kinds (Intel's since the 12th generation).
    GetSystemCpuSetInformation's Id, LogicalProcessorIndex, CoreIndex and
    EfficiencyClass."""
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32")
        ask = k32.GetSystemCpuSetInformation
        ask.argtypes = (ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
                        ctypes.c_void_p, ctypes.c_ulong)
        ask.restype = ctypes.c_int
        need = ctypes.c_ulong(0)
        ask(None, 0, ctypes.byref(need), None, 0)
        if not need.value:
            return []
        buf = (ctypes.c_ubyte * need.value)()
        if not ask(buf, need.value, ctypes.byref(need), None, 0):
            return []
        raw = bytes(buf)[:need.value]
        found, at = [], 0
        while at + 20 <= len(raw):
            size = int.from_bytes(raw[at:at + 4], "little")         # SYSTEM_CPU_SET_INFORMATION.Size
            if size < 20:
                break
            if int.from_bytes(raw[at + 4:at + 8], "little") == 0:   # .Type: a CPU set
                found.append((int.from_bytes(raw[at + 8:at + 12], "little"),
                              raw[at + 14], raw[at + 15], raw[at + 18]))
            at += size
        return found
    except (OSError, AttributeError, ValueError):
        return []


def processors():
    """What each logical processor is: {its number: (its core, whether
    that is an efficiency core)}, from cpu_sets(). A thread that hops
    between the two processors of one core has not moved. An efficiency
    core: one of the lower class, about half as fast as the others. {}
    where the system does not tell."""
    sets = cpu_sets()
    top = max((k for _i, _n, _c, k in sets), default=0)
    return {n: (c, k < top) for _i, n, c, k in sets}


# What a thread is busy with, by its own word: {the thread's ident: (kind,
# path) or None}. The engine's reader says the command it applies ("call",
# the path of player.replace), so a stall's line can name it (other_threads).
DOING = {}
# A thread in a garbage collection (the lock kept for its length): {the
# thread's ident: (the generation, perf_counter() at its start)}, from the
# collector's own callbacks (gacha_audio.LiveAudio._gc_seen).
COLLECTING = {}
# A thread whose piece of work, begun between two buffers of the audio thread
# (gacha_audio.LiveAudio.between), ran on into one: (that buffer's start, the
# thread's ident, the seconds into the buffer when it came back to wait, where
# the piece began: "prepare:207"). The last few, for the line of a stall.
INTO = deque(maxlen=32)
# the functions of other people's code a thread waits in, the lock let go
# (a pipe's recv is not one: under it _recv_bytes waits, and the message is
# then unpickled in recv itself, the lock kept; nor is send, which pickles,
# but _send_bytes under it is: the write, waiting when the pipe is full)
WAITS = frozenset(("wait", "get", "_recv_bytes", "_get_more_data", "_send_bytes", "select",
                   "_select", "join", "_wait_for_tstate_lock", "accept", "_wait", "poll", "_poll",
                   "_exhaustive_wait", "acquire", "sleep", "communicate", "_readerthread"))


def other_threads(home=None):
    """Where this interpreter's other threads stand at this moment, as a
    function of no argument for the thread that asks: [(thread, function,
    file, line, inner, doing, collecting)], one for each thread that is
    not plainly waiting; [] when they all are. The function, file and line
    are the innermost of our own code (a file named gacha*) the thread is
    in, `inner` the function of other people's code it called from there,
    None when it stands in ours; with none of ours on its stack, the
    innermost whatever it is. `doing` is the thread's own word (DOING), or
    None; `collecting` (the generation, the seconds so far) for a thread
    in a garbage collection (COLLECTING: seen as it comes out of one, that
    is the collection's length), else None.

    A hunting tool, Stages' (2026-12-07): a thread that keeps the
    interpreter's lock holds the audio callback, and one that just had to
    let go of it is stopped near where it kept it (the next place the
    interpreter lets a thread go: a call, a loop's turn). Plainly waiting: in
    one of WAITS, or on a line of ours that sleeps or waits for a buffer of
    the audio thread to end (found once, here, by reading our files:
    nothing is read when asked). A thread in a long
    call that lets go of the lock (a file written, an encoder) is listed
    too, where it stands: the line tells which it is.

    None where the interpreter does not tell (no sys._current_frames).
    `home`: the folder our files are read in (this file's, by default)."""
    import threading
    frames = getattr(sys, "_current_frames", None)
    if frames is None:
        return None
    asleep = set()
    try:
        for p in (Path(home) if home else Path(__file__).resolve().parent).glob("gacha*.py"):
            for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if "sleep(" in ln or "lock.acquire(True" in ln:     # (LiveAudio.between's wait)
                    asleep.add((p.name, i))
    except OSError:
        pass
    names = getattr(threading, "_active", {})
    ident, doing, collecting, pc = threading.get_ident, DOING, COLLECTING, time.perf_counter
    seen = {}                                   # a code object -> (its file's name, whether it is ours)

    def what(code):
        r = seen.get(code)
        if r is None:
            base = os.path.basename(code.co_filename)
            r = seen[code] = (base, base.startswith("gacha"))
        return r

    def look():
        me, out = ident(), []
        for tid, f in frames().items():
            if tid == me:
                continue
            code = f.f_code
            base, ours = what(code)
            inner = None
            col = collecting.get(tid)
            back = col is not None and ours and code.co_name == "_gc_seen"   # in the collector's own
            if back or not ours:                # callback: where the thread was when it began
                if col is None and code.co_name in WAITS:
                    continue
                g = f.f_back
                while g is not None and not what(g.f_code)[1]:
                    g = g.f_back
                if g is not None:
                    if not ours:
                        inner = code.co_name
                    f, code = g, g.f_code
                    base = what(code)[0]
            if col is not None:
                col = (col[0], pc() - col[1])
            line = f.f_lineno
            if col is None and inner is None and (base, line) in asleep:
                continue
            t = names.get(tid)
            name = t.name if t is not None else f"thread {tid}"
            out.append((name, code.co_name, base, line, inner, doing.get(tid), col))
        return out
    return look


def stand_words(stand):
    """One of other_threads()' rows in words, and its key for a count:
    ("reader in prepare (gacha_frag.py:205; call la.player.replace)",
    "reader in prepare"); a thread in a garbage collection: ("reader
    collecting garbage (generation 2, 4.8 ms; in drum_table
    gacha_audio.py:780; call la.player.replace)", "reader collecting
    garbage")."""
    name, fn, base, line, inner, doing = stand[:6]
    col = stand[6] if len(stand) > 6 else None
    for head in ("gacha-engine-", "gacha-"):
        if name.startswith(head):
            name = name[len(head):]
            break
    if col is not None:
        key = f"{name} collecting garbage"
        said = f"generation {col[0]}, {1000 * col[1]:.1f} ms; in {fn} {base}:{line}"
    else:
        key = f"{name} in {fn}"
        said = f"{base}:{line}"
    if inner:
        said += f", in {inner}"
    if doing:
        try:
            said += f"; {doing[0]} " + ".".join(str(k) for _s, k in doing[1] if k is not None)
        except (TypeError, ValueError, IndexError):
            said += f"; {doing}"
    return f"{key} ({said})", key


def stall_kind(wait, work, cpu, usual):
    """What made a stall, as an index into KINDS, from its buffer's
    figures in seconds: how late it started (`wait`), how long the work
    took (`work`), how long of that the thread was on a processor (`cpu`,
    None where no clock tells) and a buffer's usual time there. The largest
    of three parts names it: the wait (waited: the thread was not woken, by
    the system, the driver, or the interpreter's lock), the work's time off
    the processor (held: pushed aside in the middle, or waiting for a
    lock), the time on the processor past the usual (worked: a heavy
    buffer, or a slow core)."""
    parts = (wait, 0.0, work - usual) if cpu is None else (wait, work - cpu, cpu - usual)
    return parts.index(max(parts))


class Stages:
    """Where a buffer's work went, for the line of a stall that worked. A
    hunting tool (2026-12-03), made to be taken out again once the stalls
    are understood: the marks are the lines with `mk((` in gacha_audio.py,
    Rack.took in gacha_fx.py times a rack's effects, and what it tells
    rides in a stall's record as its `stage` and `stages` (Cadence.tell).

    The audio thread marks the end of each stage of its buffer, `mark((name,
    perf_counter()))`, after `begin(t0)`: the time since the mark before is
    that stage's. An unstalled buffer in EVERY teaches each stage's usual
    time (`learn`). `told()`, asked when a buffer becomes a stall's record,
    names the stages that went furthest past their usual, the worst first:
    ("stem layers (delay)", "stem layers 2.9 ms (usually 0.2; delay 2.6),
    section: render 0.5 (0.4), inserts 0.3 (0.3)"). One stage far past its
    usual is that code; every stage a few times its usual is a slow core.
    `names` says a mark's name for the line, `inside(name)` gives (what in
    that stage took the longest, seconds) or None: a rack's effect. `gc`:
    the seconds the garbage collector ran on this thread in the buffer in
    hand, added by whoever watches it (gc.callbacks), and its generation.

    The processor too (the same hunt: is a buffer whose every stage ran
    slow one that sat on a slow core, or had just been moved to a cold
    one?): begin() notes which logical processor the thread is on, told()
    says it in the stall's line, and the buffers are counted, all of them
    (`seen`) and the first of each run handed back late, the one a stall
    begins with (`late`, by late_one()): how many, how many on an
    efficiency core, how many begun on another core than the buffer
    before (the two threads of one core are one place: `core`). The two
    shares side by side are the answer: the same in both, the processor
    is not it.

    And the interpreter's other threads (2026-12-07; the hunt: is a late
    buffer one that waited for the lock another thread kept?): in a buffer
    that is DANGER of its period in, where they stand (other_threads) is
    looked at, at its start when it began that late of its own, after
    each stage that ran LOOK past twice its usual (LOOKS times a buffer at
    most), and at its end when at nothing before; told() says them in the
    stall's line, "the other threads: reader in prepare (gacha_frag.py:205;
    call la.player.replace) at stem layers", or that they all waited, and
    gives their keys for the count ("reader in prepare"). A buffer on time
    pays one comparison a mark for it."""

    EVERY = 32             # an unstalled buffer in this many teaches the usual times,
    FOLLOW = 1.0 / 16      # which follow it this fast (about 1.4 s at 128 frames)
    TOP = 3                # the stages a stall's line names
    DANGER = 0.6           # of its period: a buffer this far in has the other threads looked at,
    LOOK = 0.00025         # s: after a stage this far past twice its usual,
    LOOKS = 4              # this often at most

    def __init__(self, names=None, inside=None, where=True, others=True):
        self.marks = []
        self.usual = {}
        # the other threads (`others`: True this interpreter's, None none, or a function for a test)
        self._others = other_threads() if others is True else (others or None)
        self.looks = []                 # the buffer in hand: (at what, where they stood)
        self._lim = {}                  # a stage -> the time past which they are looked at
        self._due = due = [math.inf]    # the moment the buffer in hand is DANGER of its period in
        if self._others is None:
            self.mark = self.marks.append
        else:
            def mark(m, add=self.marks.append, due=due, late=self._late_mark):
                add(m)
                if m[1] > due[0]:
                    late(m)
            self.mark = mark
        self.names = names or {}
        self.inside = inside
        self.gc, self.gc_gen = 0.0, 0
        self._k = 0
        # the processor (`where`: True the system's, None none, or a function for a test)
        self._where = thread_processor() if where is True else (where or None)
        kinds = processors() if where is True else {}
        self.core = {n: c for n, (c, _slow) in kinds.items()}       # processor -> its core
        self.slow = {n for n, (_c, slow) in kinds.items() if slow}  # the efficiency cores' processors
        self._p0 = self._pp = None      # the processor this buffer began on, and the one before
        self._run = False               # the buffer before went back late: the same stall
        self.seen = [0, 0, 0]           # buffers: all, on an efficiency core, on another core than the one before
        self.late = [0, 0, 0]           # ...and of those, the ones a stall began with

    def begin(self, t0, wait=0.0, due=None):
        """A buffer starts at `t0`. For the look at the other threads:
        `wait`, how late it began of its own, and `due`, the moment it is
        DANGER of its period in (Cadence.danger; None: never looked at)."""
        del self.marks[:]
        self.marks.append(("", t0))
        self.gc = 0.0
        if self._where is not None:
            p = self._where()
            self._pp, self._p0 = self._p0, p
            self._count(self.seen)
        if self._others is not None:
            del self.looks[:]
            self._due[0] = math.inf if due is None else due
            if due is not None and t0 > due and wait > self.LOOK:
                self._look("the start")

    def _late_mark(self, m):
        """A mark in a buffer DANGER of its period in: the others are looked
        at when the stage it ends ran past its limit."""
        if len(self.looks) < self.LOOKS and m[1] - self.marks[-2][1] > self._lim.get(m[0], self.LOOK):
            self._look(self.names.get(m[0], m[0]))

    def _look(self, at):
        try:
            self.looks.append((at, self._others()))
        except Exception:                       # noqa: BLE001  (a hunting tool never breaks a buffer)
            pass

    def _others_told(self):
        """The looks of the buffer in hand: (the words, the keys for the
        count); ("", ()) with none."""
        rows, keys, ats = [], [], []
        for at, stands in self.looks:
            ats.append(at)
            for s in stands:
                words, key = stand_words(s)
                if key not in keys:
                    keys.append(key)
                    rows.append(f"{words} at {at}")
        if not ats:
            return "", ()
        if not rows:
            return ("the other threads all waiting (looked at " + ", ".join(dict.fromkeys(ats)) + ")",
                    ("all waiting",))
        more = len(rows) - 4
        return ("the other threads: " + ", ".join(rows[:4]) + (f", {more} more" if more > 0 else ""),
                tuple(keys))

    def _into_told(self):
        """The threads whose work ran on into the buffer in hand (INTO):
        ("worked on into it: reader 0.8 ms (from prepare:207)", ("reader
        into the buffer",)); ("", ()) with none."""
        if not self.marks:
            return "", ()
        t0 = self.marks[0][1]
        rows = [r for r in list(INTO) if r[0] == t0]
        if not rows:
            return "", ()
        import threading
        names = getattr(threading, "_active", {})
        said, keys = [], []
        for _t, tid, s, where in rows[:4]:
            t = names.get(tid)
            name = t.name if t is not None else f"thread {tid}"
            for head in ("gacha-engine-", "gacha-"):
                if name.startswith(head):
                    name = name[len(head):]
                    break
            said.append(f"{name} {1000 * s:.1f} ms (from {where})")
            if f"{name} into the buffer" not in keys:
                keys.append(f"{name} into the buffer")
        return "worked on into it: " + ", ".join(said), tuple(keys)

    def _count(self, n):
        p, pp, core = self._p0, self._pp, self.core
        n[0] += 1
        if p in self.slow:
            n[1] += 1
        if pp is not None and core.get(p, p) != core.get(pp, pp):
            n[2] += 1

    def late_one(self):
        """The buffer in hand went back after its period: the first of a
        run of them, the one its stall began with, is counted by its
        processor (the ones after it are late because it was)."""
        if not self._run:
            self._run = True
            if self._p0 is not None:
                self._count(self.late)

    def cores(self):
        """The counts for a reader, any thread: {"all": all buffers and
        "late": the ones a stall began with, each [how many, on an
        efficiency core, on another core than the buffer before], "kinds":
        whether this machine has efficiency cores}; None where the
        processor is not told."""
        if self._where is None:
            return None
        return {"all": list(self.seen), "late": list(self.late), "kinds": bool(self.slow)}

    def on(self):
        """The buffer in hand's processor in words, "" where it is not
        told: "on processor 14 (an efficiency core), the buffer before on
        3", "(the same core)" after that for a core's other thread, and
        where the thread is now when that is another processor."""
        p, pp, core = self._p0, self._pp, self.core
        if p is None:
            return ""
        said = f"on processor {p}" + (" (an efficiency core)" if p in self.slow else "")
        if pp is not None:
            said += ", as the buffer before" if pp == p else \
                f", the buffer before on {pp}" + (" (the same core)" if core.get(p, p) == core.get(pp, pp) else "")
        now = self._where()
        if now != p:
            said += f", moved to {now} in it"
        return said

    def spent(self):
        """{stage: seconds} of the buffer in hand."""
        out, prev = {}, None
        for name, t in self.marks:
            if prev is not None:
                out[name] = out.get(name, 0.0) + t - prev
            prev = t
        return out

    def learn(self):
        """After an unstalled buffer: now and then, the usual times follow it."""
        self._run = False                       # a run of late buffers, if there was one, is over
        self._k += 1
        if self._k % self.EVERY:
            return
        usual, f, lim, look = self.usual, self.FOLLOW, self._lim, self.LOOK
        for name, s in self.spent().items():
            u = usual.get(name)
            u = usual[name] = s if u is None else u + (s - u) * f
            lim[name] = 2.0 * u + look

    def told(self):
        """(the heaviest stage, the line's words, the keys of where the
        other threads stood) of the buffer in hand; None with nothing
        marked."""
        usual, names = self.usual, self.names
        rows = sorted(((s - usual.get(n, 0.0), n, s) for n, s in self.spent().items()),
                      reverse=True)[:self.TOP]
        if not rows:
            return None
        floor = max(5e-5, 0.1 * rows[0][0])     # past the first, only the stages that count
        rows = rows[:1] + [r for r in rows[1:] if r[0] > floor]
        said, key = [], None
        for i, (_over, n, s) in enumerate(rows):
            label = names.get(n, n)
            note = ("usually " if i == 0 else "") + f"{1000 * usual.get(n, 0.0):.1f}"
            part = self.inside(n) if self.inside is not None else None
            if part is not None and part[1] > 0.5 * s:
                note += f"; {part[0]} {1000 * part[1]:.1f}"
            else:
                part = None
            if i == 0:
                key = label if part is None else f"{label} ({part[0]})"
            said.append(f"{label} {1000 * s:.1f}" + (" ms" if i == 0 else "") + f" ({note})")
        if self.gc > 0.0002:                    # a collection ran in this buffer, inside those stages
            said.append(f"of which the garbage collector {1000 * self.gc:.1f} "
                        f"(generation {self.gc_gen})")
            if self.gc > 0.5 * rows[0][2]:
                key = "garbage collector"
        on = self.on()
        others, who = "", ()
        if self._others is not None:
            if not self.looks:                  # late with no stage past its limit: looked at now
                self._look("the end")
            others, who = self._others_told()
            into, keys = self._into_told()
            if into:                            # (they wait by now: the look at the end saw nobody)
                if who == ("all waiting",):
                    others, who = "", ()
                others = (others + "; " if others else "") + into
                who = tuple(who) + keys
        return key, ", ".join(said) + (f"; {on}" if on else "") + (f"; {others}" if others else ""), who


class Cadence:
    """The driver's callbacks against the grid they should come on.
    `clock`: the audio thread's own time on a processor (True: the
    system's, thread_clock(); None: none; or a function, for a test)."""

    def __init__(self, sr, clock=True):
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
        # a stall told by what made it (stall_kind), from the buffer that did the most to it
        self._clock = thread_clock() if clock is True else (clock or None)
        self.stall = None      # the last stall: (which, its start, wait, work, cpu, usual, told), s
        self.click = None      # ...and the last one past the margin
        self.why = [0, 0, 0]   # the stalls that are over, by KINDS
        self.why_late = [0, 0, 0]              # ...and those of them past the margin
        self.tell = None       # asked of the caller when a buffer becomes a stall's record: where
                               # its work went, (the heaviest stage, words, where the other
                               # threads stood) or None (Stages.told)
        self.heavy = {}        # the stalls that worked, by their heaviest stage
        self.busy = {}         # the stalls, by where another thread stood in them
        self._c0 = 0.0         # the buffer in hand: the thread's clock at its start,
        self._x = 0.0          # its own wait: its lateness less what the buffer before left it,
        self._w = 0.0          # its work so far,
        self._c = None         # and the thread's time on a processor in that
        self._usual = 0.0      # a buffer's usual time on the processor (its work, with no clock)
        self._own = 0.0        # the stall in hand: the most one buffer did to it (wait + work),
        self._rec = None       # that buffer,
        self._lates = 0        # and how often the stall went past the margin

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
                if self._in_over:               # the stall is over: counted by what made it
                    self._in_over = False
                    _n, _t, x, work, cpu, usual, told = self._rec
                    k = stall_kind(x, work, cpu, usual)
                    self.why[k] += 1
                    self.why_late[k] += self._lates
                    if k == 2 and told is not None:
                        self.heavy[told[0]] = self.heavy.get(told[0], 0) + 1
                    for who in (told[2] if told is not None and len(told) > 2 else ()):
                        self.busy[who] = self.busy.get(who, 0) + 1
                u = self._w if self._c is None else self._c
                self._usual += (u - self._usual) * (USUAL if self._usual else 1.0)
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
        # its own wait: in a stall the buffer before went back late and this
        # one could not start sooner, which is that buffer's doing, not a wait
        back = (self.last - 1.0) * period if self._in_over else 0.0
        self._x = d - back if d > back else 0.0
        self._t, self._d, self._n = t0, d, frames
        if self._clock is not None:
            self._c0 = self._clock()

    def danger(self, share):
        """For Stages.begin: (how late the buffer in hand began of its own,
        the moment it has used `share` of its period, its lateness counted)."""
        return self._x, self._t - self._d + share * (self.host or self._n) / self.sr

    def end(self, t1):
        """...and is done at `t1`: the buffer's use so far, the stall counted."""
        if self._t is None:
            return
        period = (self.host or self._n) / self.sr
        work = t1 - self._t
        use = (self._d + work) / period
        self.last = use
        self.use = max(use, self.use * (1.0 - 4.0 * self._p))     # ~1/e in 250 ms
        self.use_max = max(use, self.use_max)
        self._w = work
        if self._clock is not None:
            cpu = self._clock() - self._c0
            self._c = work if cpu > work else (cpu if cpu > 0.0 else 0.0)
        if use <= 1.0:
            return
        if not self._in_over:
            self._in_over = True
            self.over += 1
            self._own, self._lates = 0.0, 0
        own = self._x + work
        if own > self._own:                     # the buffer that did the most to this stall tells it
            self._own = own
            told = self.tell() if self.tell is not None else None
            self._rec = self.stall = (self.over, self._t, self._x, work, self._c, self._usual, told)
            if self._in_late:
                self.click = self._rec
        if use > self.limit and not self._in_late:
            self._in_late = True
            self.late += 1
            self._lates += 1
            self.click = self._rec

    def stalls(self, now=None):
        """The stalls for a reader, any thread: `last` the last one and
        `click` the last one past the margin, each None or {"n": which
        stall, "age": s since it began, "wait", "work", "cpu" (None with no
        clock), "usual"}, seconds, as stall_kind() takes them, and where
        the caller tells it (`tell`) "stage", the heaviest stage of its
        work, and "stages", the words for its line; `why` and `why_late`
        the stalls that are over, and those of them past the margin,
        counted by KINDS; `heavy` the ones that worked, counted by their
        heaviest stage; `busy` all of them, counted by where another thread
        stood in them ("reader in prepare", "all waiting": Stages); `clock`
        whether the thread's own time is told."""
        now = time.perf_counter() if now is None else now

        def told(rec):
            if rec is None:
                return None
            n, t, x, work, cpu, usual, said = rec
            d = {"n": n, "age": now - t, "wait": x, "work": work, "cpu": cpu, "usual": usual}
            if said is not None:
                d["stage"], d["stages"] = said[0], said[1]
            return d
        return {"last": told(self.stall), "click": told(self.click), "why": list(self.why),
                "why_late": list(self.why_late), "heavy": dict(self.heavy), "busy": dict(self.busy),
                "clock": self._clock is not None}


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
        self.on = True                     # off (any thread): feed() does nothing at all, nothing
                                           # is kept, compared or counted; on again, the copy is
                                           # looked for afresh and finding it is no glitch
        self._live = False                 # feed() has run since the last rest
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
        return {"on": bool(self.on), "state": self.state,
                "pair": None if self.pair is None else self.pair + 1,
                "delay": self.delay, "glitches": self.glitches, "made": self.made,
                "age": None if self.last is None else time.monotonic() - self.last}

    def _rest(self):
        """Switched off: what was kept is dropped, so that nothing sent
        before the pause can be taken for the copy after it, and the copy
        will be looked for from nothing (found from "search", it is no
        glitch). The pair and the delay stay as where to look first, the
        counts as they are."""
        self._buf[:] = 0.0
        self.state, self._try, self._streak, self._tick = "search", None, 0, 0
        self._loud, self._live = -1, False

    def feed(self, raw, out):
        """One block: `out` (rows = outputs) as handed to the driver, `raw`
        (channels, bs) every input of the same callback as it came. Off,
        it returns at once."""
        if not self.on:
            if self._live:
                self._rest()
            return
        self._live = True
        bs, H, buf = out.shape[1], self._H, self._buf
        m = out[0] + out[1] if out.shape[0] > 1 else out[0] + out[0]
        p = self._n % H
        k = min(bs, H - p)
        buf[p:p + k] = buf[p + H:p + H + k] = m[:k]
        if k < bs:                                         # round the end of the ring
            buf[:bs - k] = buf[H:H + bs - k] = m[k:]
        self._n += bs
        if raw is None or raw.shape[0] < 2 or raw.shape[1] != bs:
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


def _clock(seconds):
    """0:17:41 for a moment of a session or of a recording."""
    s = int(max(0.0, seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def _span(seconds):
    """A length said plainly: 38 s, 4 min 12 s, 1 h 06 min."""
    s = int(max(0.0, seconds))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {s // 60 % 60:02d} min"


class SessionLog:
    """The glitches of one launch, kept: each a line of a text file the
    moment the window learns of it, and the lot as a report for the console
    when the app closes, its last line the count."""

    FILE = "glitches.log"
    COUNTS = (("underruns", "underruns"), ("dropped", "overflows"),
              ("late", "late"), ("over", "over"))      # stats() key -> the name it is said by
    SHOWN = 20                                         # glitches listed in the report

    def __init__(self, folder):
        self.path = Path(folder) / self.FILE
        self.t0 = time.time()
        self.events = []                   # one dict a glitch: n, t, late, over, use, note
        self.made = 0                      # stalls made on purpose (the margin being measured)
        self.pair = None                   # the loopback's first input (1-based), once a copy was found
        self.streams = []                  # what was opened, in order
        self.counts = {name: 0 for _k, name in self.COUNTS}
        self.busiest = 0.0
        self.error = None                  # the file could not be written: why
        self._seen = {}                    # the open stream's counts as last read
        self._lw = (0, 0)                  # ...and its glitches and made stalls
        self.watched = 0.0                 # seconds of open stream with the loop watch on,
        self.unwatched = 0.0               # ...and with it switched off: nothing was listened for
        self._t = None                     # time.monotonic() of the last look at a stream
        self.why = [0, 0, 0]               # the stalls (over) by what made them, KINDS,
        self.why_late = [0, 0, 0]          # ...and those of them past the driver's margin (late)
        self.split = False                 # an engine that tells them was heard from,
        self.clock = False                 # ...and one that tells held from worked
        self.heavy = {}                    # the stalls that worked, by their heaviest stage (Stages)
        self.busy = {}                     # the stalls by where another thread of the engine stood (Stages)
        self.done = deque(maxlen=64)       # what was pressed or handed over, lately: (when, what, s it took)
        self.cores = {"all": [0, 0, 0], "late": [0, 0, 0]}   # the buffers by their processor (Stages.cores)
        self.kinds = False                 # ...on a machine with efficiency cores
        self.placed = ""                   # the audio thread's own core, as the engine last said it,
        self.own = 0.0                     # the seconds of open stream it had one,
        self.shared = 0.0                  # ...and those the system placed it
        self.cap_mhz = 0                   # the clock cap as the window last said it (0: none),
        self.cap_last = 0                  # ...the last one there was,
        self.t_capped = 0.0                # the seconds of open stream under one,
        self.t_uncapped = 0.0              # ...and with none

    @property
    def glitches(self):
        return len(self.events)

    def capped_at(self, mhz):
        """The window's word on the clock cap (its Settings tab's tick): the
        MHz the power plan holds the audio thread's cores to, 0 for none."""
        self.cap_mhz = int(mhz or 0)
        self.cap_last = self.cap_mhz or self.cap_last

    def _cap_said(self):
        """The session's clock cap: "capped at 3800 MHz", with the two
        lengths when it was so for a part of the session only; "" when it
        never was."""
        if not self.cap_last or self.t_capped < 1.0:
            return ""
        words = f"capped at {self.cap_last} MHz"
        if self.t_uncapped < 5.0:
            return words
        return f"{words} for {_span(self.t_capped)}, not capped for {_span(self.t_uncapped)}"

    def stream(self, what):
        """A stream was opened ("ASIO, MOTU M Series, 48000 Hz, block
        128"): its counts start from nothing."""
        self._seen, self._lw, self._t = {}, (0, 0), None
        if not self.streams or self.streams[-1] != what:
            self.streams.append(what)

    BEFORE = 5.0           # s before a glitch's stall: what was done in them is said on its line,
    AFTER = 0.15           # ...and this long after it (the stall's moment comes through a snapshot)
    NEAR = 4               # the nearest ones, at most

    def did(self, what, took=None, t=None):
        """Something was pressed, or handed to the engine ("randomize drums
        pressed", "next section handed to the engine"): kept a while, for
        the line of a glitch that follows. `t`: when (time.time(), now by
        default); `took`: how long it lasted, s, for what has a length."""
        self.done.append((time.time() if t is None else t, str(what), took))

    def _near(self, t):
        """What was done around the moment `t` (time.time()), the nearest
        first: "randomize drums handed to the engine (took 0.04 s) 0.01 s
        before, randomize drums pressed 0.62 s before"; a thing with a
        length that `t` falls in is "during"."""
        rows = []
        for when, what, took in self.done:
            d = t - when
            if not -self.AFTER <= d <= self.BEFORE:
                continue
            if took is not None:
                what += f" (took {took:.2f} s)"
            if took is not None and 0.0 <= d <= took:
                rows.append((0.0, f"during {what}"))
            else:
                rows.append((abs(d), f"{what} {abs(d):.2f} s {'before' if d >= 0 else 'after'}"))
        rows.sort(key=lambda r: r[0])
        return ", ".join(w for _d, w in rows[:self.NEAR]) or f"nothing in the {self.BEFORE:.0f} s before"

    def poll(self, s, note=""):
        """The stream's stats(), as often as the window reads them. The
        driver's counts are added up across the streams of the session, and
        each glitch heard since the last look goes into the list and the
        file, `note` at its end. Returns (new glitches, new made stalls)."""
        for key, name in self.COUNTS:
            v, prev = int(s.get(key) or 0), self._seen.get(key, 0)
            self.counts[name] += v - (prev if v >= prev else 0)
            self._seen[key] = v
        self.busiest = max(self.busiest, float(s.get("use") or 0.0))
        st = s.get("stalls") if s.get("host") else None    # None: no timing here, or an older engine
        if st:
            for mine, key in ((self.why, "why"), (self.why_late, "why_late")):
                got = [int(v) for v in (st.get(key) or (0, 0, 0))]
                prev = self._seen.get(key) or [0, 0, 0]
                if any(g < p for g, p in zip(got, prev)):
                    prev = [0, 0, 0]
                for i in range(3):
                    mine[i] += got[i] - prev[i]
                self._seen[key] = got
            self.split, self.clock = True, self.clock or bool(st.get("clock"))
            got, prev = st.get("heavy") or {}, self._seen.get("heavy") or {}
            if any(int(got.get(k, 0)) < n for k, n in prev.items()):
                prev = {}
            for k, n in got.items():        # the worked ones by their heaviest stage (Stages)
                self.heavy[k] = self.heavy.get(k, 0) + int(n) - prev.get(k, 0)
            self._seen["heavy"] = {k: int(n) for k, n in got.items()}
            got, prev = st.get("busy") or {}, self._seen.get("busy") or {}
            if any(int(got.get(k, 0)) < n for k, n in prev.items()):
                prev = {}
            for k, n in got.items():        # all of them by where another thread stood (Stages)
                self.busy[k] = self.busy.get(k, 0) + int(n) - prev.get(k, 0)
            self._seen["busy"] = {k: int(n) for k, n in got.items()}
        co = s.get("cores") if s.get("host") else None     # the buffers by their processor (Stages)
        if co:
            for key, mine in self.cores.items():
                got = [int(v) for v in (co.get(key) or (0, 0, 0))]
                prev = self._seen.get("cores " + key) or [0, 0, 0]
                if any(g < p for g, p in zip(got, prev)):
                    prev = [0, 0, 0]
                for i in range(3):
                    mine[i] += got[i] - prev[i]
                self._seen["cores " + key] = got
            self.kinds = self.kinds or bool(co.get("kinds"))
        lw = s.get("loop") or {}
        now = time.monotonic()             # how long the watch was on, and off, since the last look
        if self._t is not None and 0.0 < now - self._t < 5.0:
            if lw.get("on", True):
                self.watched += now - self._t
            else:
                self.unwatched += now - self._t
            if s.get("placed"):            # ...and the audio thread on a core of its own, or not
                self.own += now - self._t
            else:
                self.shared += now - self._t
            if self.cap_mhz:               # ...and the clock capped, or not
                self.t_capped += now - self._t
            else:
                self.t_uncapped += now - self._t
        self.placed = s.get("placed") or self.placed
        self._t = now
        heard, made = int(lw.get("glitches") or 0), int(lw.get("made") or 0)
        seen, seen_made = self._lw
        self._lw = (heard, made)
        if lw.get("pair"):
            self.pair = int(lw["pair"])
        new = heard - (seen if heard >= seen else 0)
        new_made = made - (seen_made if made >= seen_made else 0)
        self.made += new_made
        if new > 0:
            age = lw.get("age")            # s since the last one, by the engine's clock
            t = time.time() - (age if age is not None and 0 <= age < 30 else 0.0)
            lines = []
            for _ in range(new):
                e = {"n": len(self.events) + 1, "t": t, "late": int(s.get("late") or 0),
                     "over": int(s.get("over") or 0), "use": float(s.get("use") or 0.0),
                     "stall": self._behind(st, age), "note": note}
                r = e["stall"]             # what was pressed around it: around its stall, when it has one
                e["did"] = self._near(time.time() - float(r["age"]) if r else t)
                self.events.append(e)
                lines.append(f"{self._stamp(t)}  glitch {e['n']}  {_clock(t - self.t0)} after launch  "
                             f"{self._where()}  {self.streams[-1] if self.streams else 'no stream'}  "
                             f"{self._timing(e)}" + (f"  {self.cause(e)}" if self.cause(e) else "")
                             + f"  around it: {e['did']}" + (f"  {note}" if note else ""))
            self._append(lines)
        return new, new_made

    @staticmethod
    def _stamp(t):
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))

    @staticmethod
    def _timing(e):
        return f"late {e['late']}  over {e['over']}  busiest {e['use']:.0%}"

    @staticmethod
    def _behind(st, age):
        """The stall behind a glitch heard `age` seconds ago (None: just
        now), from Cadence.stalls(): the last one past the driver's margin,
        else the last one, when it began up to STALL_NEAR before the glitch
        was heard. None when no stall is that near, False when the engine
        tells none."""
        if not st:
            return False
        age = float(age) if age is not None and age >= 0 else 0.0
        for key in ("click", "last"):
            r = st.get(key)
            if r and -0.5 <= float(r.get("age", math.inf)) - age <= STALL_NEAR:
                return r
        return None

    @staticmethod
    def cause(e, stages=True):
        """A glitch's stall in words: what made it (KINDS), then the
        figures that say so, and with `stages` where its work went, when
        the engine tells that (stages()). "" from an engine that tells
        none."""
        r = e.get("stall", False)
        if r is False:
            return ""
        if r is None:
            return "no stall near it: the callbacks were on time"
        wait, work, cpu, usual = r["wait"], r["work"], r.get("cpu"), r.get("usual") or 0.0
        on = f"usually {1000 * usual:.1f}" if cpu is None else \
            f"{1000 * cpu:.1f} on the processor, usually {1000 * usual:.1f}"
        where = SessionLog.stages(e) if stages else ""
        return (f"{KINDS[stall_kind(wait, work, cpu, usual)]}: {1000 * wait:.1f} ms late to start, "
                f"{1000 * work:.1f} ms of work ({on})" + (f"; {where}" if where else ""))

    @staticmethod
    def stages(e):
        """Where the work of a glitch's stall went (Stages.told), or ""."""
        r = e.get("stall") or {}
        return f"heaviest: {r['stages']}" if r.get("stages") else ""

    def _heavy(self, most=8):
        """The stalls that worked by their heaviest stage, the commonest
        first: "stem layers (delay) 210, section: swap 40"; "" with none."""
        rows = sorted(self.heavy.items(), key=lambda kv: (-kv[1], kv[0]))
        more = len(rows) - most
        return ", ".join(f"{k} {n}" for k, n in rows[:most] if n) + (f", {more} more" if more > 0 else "")

    def _busy(self, most=8):
        """The stalls by where another thread of the engine stood in them
        (Stages), the commonest first: "all waiting 610, snap in snapshot
        200, reader in prepare 12"; "" with none. A stall with two threads
        busy counts under both."""
        rows = sorted(self.busy.items(), key=lambda kv: (-kv[1], kv[0]))
        more = len(rows) - most
        return ", ".join(f"{k} {n}" for k, n in rows[:most] if n) + (f", {more} more" if more > 0 else "")

    def _cores(self):
        """The buffers by the processor they ran on (Stages), the ones a
        stall began with against all of them: "of the 466 stalls 31 %
        began on an efficiency core and 64 % just moved to another core;
        of all buffers 2.1 % and 5.3 %"; "" with no stall or nothing
        told. The same shares in both: the processor is not what makes a
        buffer late."""
        late, every = self.cores["late"], self.cores["all"]
        if not late[0] or not every[0]:
            return ""

        def share(n, i):
            p = 100.0 * n[i] / n[0]
            return f"{p:.0f} %" if p >= 10 or p == 0 else f"{p:.1f} %"
        cols = ((1, "began on an efficiency core"),) if self.kinds else ()
        cols += ((2, "just moved to another core"),)
        return (f"of the {late[0]} stalls "
                + " and ".join(f"{share(late, i)} {what}" for i, what in cols)
                + "; of all buffers " + " and ".join(share(every, i) for i, _w in cols))

    def _placed(self):
        """Whether the audio thread had a core of its own (gacha_audio's
        claim_core), in the engine's words: "the audio thread alone on
        processors 10-11", with the two lengths when it was so for a part
        of the session only; "" when it never was."""
        if not self.placed or self.own < 1.0:
            return ""
        if self.shared < 5.0:              # a stream's first moments: not yet said
            return self.placed
        return (f"{self.placed} for {_span(self.own)}, where the system put it for "
                f"{_span(self.shared)}")

    def _processors(self):
        """The session's `processors:` line: the thread's own core, then
        the stalls by their processor; "" with neither."""
        return "; ".join(p for p in (self._placed(), self._cores()) if p)

    def _kinds(self, counts):
        """Stalls by what made them, said: "waited 150, held 12, worked 7"
        (no held where no clock tells it from worked)."""
        return ", ".join(f"{name} {n}" for name, n in zip(KINDS, counts)
                         if self.clock or name != "held")

    def _where(self):
        return f"loopback {self.pair}-{self.pair + 1}" if self.pair else "loopback"

    def _totals(self, split=True):
        """The driver's counts over the session; with `split`, late and
        over are followed by what made them."""
        said = []
        for name, n in self.counts.items():
            why = {"late": self.why_late, "over": self.why}.get(name) if split and self.split else None
            said.append(f"{name} {n}" + (f" ({self._kinds(why)})" if why and n else ""))
        return "  ".join(said) + f"  busiest {self.busiest:.0%}"

    def _append(self, lines):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write("".join(ln + "\n" for ln in lines))
        except OSError as e:
            self.error = str(e)

    def verdict(self):
        """The report's last line: how many glitches, or why that is not known."""
        head = "glitches during the performance: "
        if not self.streams:
            return head + "0 (no audio stream was open)"
        off = self.unwatched >= 1.0        # the watch was switched off, for a while at least
        if self.pair is None:
            return head + (f"not known, {self.counts['underruns']} underruns by the driver's count "
                           + ("(report glitches was unticked)" if off and self.watched < 1.0 else
                              "(no loopback copy of outputs 1-2 to hear them on)"))
        return head + str(self.glitches) + (
            f" (not watched for {_span(self.unwatched)} of it: report glitches was unticked)"
            if off else "")

    def report(self):
        """The session for the console, plain ASCII, the count last."""
        now = time.time()
        out = ["", "  ---- the sound of this session " + "-" * 34,
               f"  {time.strftime('%Y-%m-%d  %H:%M:%S', time.localtime(self.t0))} to "
               f"{time.strftime('%H:%M:%S', time.localtime(now))}  ({_span(now - self.t0)})"]
        for what in self.streams:
            out.append(f"  audio    {what}")
        if self.streams:
            if self.pair:
                out.append(f"  watch    outputs 1-2 against their loopback copy on inputs "
                           f"{self.pair}-{self.pair + 1}"
                           + (f", off for {_span(self.unwatched)}" if self.unwatched >= 1.0 else ""))
            elif self.unwatched >= 1.0 and self.watched < 1.0:
                out.append("  watch    off (the Settings tab's report glitches tick): nothing was "
                           "listened for")
            else:
                out.append("  watch    no loopback copy of outputs 1-2 was found (no loopback on this "
                           "interface, the live input off, or nothing played)")
            for e in self.events[:self.SHOWN]:
                out.append(f"  glitch {e['n']:<3d} {time.strftime('%H:%M:%S', time.localtime(e['t']))}  "
                           f"{_clock(e['t'] - self.t0)} in  {self._timing(e)}"
                           + (f"  {e['note']}" if e["note"] else ""))
                if self.cause(e):
                    out.append(f"             {self.cause(e, stages=False)}")
                if self.stages(e):
                    out.append(f"             {self.stages(e)}")
                if e.get("did"):
                    out.append(f"             around it: {e['did']}")
            if self.glitches > self.SHOWN:
                out.append(f"  ... and {self.glitches - self.SHOWN} more, all of them in the log")
            out.append(f"  driver   {self._totals(split=False)}")
            if self.split and sum(self.why):
                late = sum(self.why_late)
                out.append(f"  stalls   {self._kinds(self.why)}"
                           + (f"; the {late} past the driver's margin: {self._kinds(self.why_late)}"
                              if late else ""))
                out.append("           waited: the callback began late"
                           + ("; held: it was kept off the processor in the middle" if self.clock
                              else "; worked: its work took longer than usual"))
                if self.clock:
                    out.append("           worked: it was on the processor longer than usual")
                if self._heavy():
                    out.append(f"  heaviest stage of the ones that worked: {self._heavy()}")
                if self._busy():
                    out.append(f"  the engine's other threads in the stalls: {self._busy()}")
            if self._processors():
                out.append(f"  processors: {self._processors()}")
            if self._cap_said():
                out.append(f"  clock    {self._cap_said()}")
            if self.made:
                out.append(f"  stalls made on purpose (the margin being measured): {self.made}, not counted")
            out.append(f"  log      {self.path}" + (f"  (not written: {self.error})" if self.error else ""))
        out.append("  " + self.verdict())
        return out

    def close(self):
        """The app closes: the session's own line into the file (when a
        stream was open) and the report's lines back."""
        if self.streams:
            now = time.time()
            self._append([f"{self._stamp(now)}  session of {_span(now - self.t0)}  "
                          f"{self.verdict()}  {self._totals()}  "
                          + " | ".join(self.streams)
                          + (f"  heaviest stage of the worked: {self._heavy()}" if self._heavy() else "")
                          + (f"  other threads in the stalls: {self._busy()}" if self._busy() else "")
                          + (f"  processors: {self._processors()}" if self._processors() else "")
                          + (f"  clock: {self._cap_said()}" if self._cap_said() else "")])
        return self.report()
