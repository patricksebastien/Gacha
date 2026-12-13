#!/usr/bin/env python3
"""
gacha_audio.py — live audio through: an input device plays out of an output
device, through a rack of effects, in realtime. Act one of the VHS show: the
deck's sound goes to the PA through the app, clean, so that later the same
path can carry effects and, later still, the generated material.

Built on PortAudio (the sounddevice package) with Python in the loop:

    inputs 1-2, 3-4, 5-6 --read--> on, volume --+-- with the tape --+
    radio (gacha_radio) ------------------------|-------------------+-> [analysis tap] -> live rack -> sync delay -> pedal --+
                                                +-- straight -------------------------------------------------------------->+
    section player: 7 drum voices x sqrt(A/B) -> mute -> voice racks -+                                                     |
                    layers, chops, one-shots x sqrt(A/B) -------------+                                                     |
    song player (a render's stems) -------------------------+-> 4 stem racks, F1-F4 -------------------------------------->+-> VST3 inserts -> gain -> limiter -->write--> outputs 1-2
    loop player (a file on the clock's bar, gacha_loop) -> loop rack ----------------------------------------------------->+   (gacha_vst)
    a recording listened to again (gacha_showrec.Replay): its master, or its buses held under full scale, under the main volume -->+ after the limiter and the recorder's tap --> outputs 1-2
    the live bus, the stems, each voice, the loop, the click: those ticked for it, in mono -> gain -> its volume -> limiter -->write--> output 3, output 4

The inputs (`in_mix`, IN_MIX): the device's first three stereo pairs are
read where it has them (a deck on 1-2, a drum machine on 3-4, a turntable
on 5-6), each with a switch, a volume, a tick for the takes and one for
the tape. A pair on and with the tape is the tape: summed with the others
of its kind into the analysis, the live rack, the sync delay and the A side
of the pedal, as the one input always was. A pair on and not with the tape
goes straight into the mix after the pedal, dry and on time: a drum machine
that plays our MIDI notes must not fade where the pedal brings the section
in, nor wait for the picture. The takes record the pairs ticked for them, at
their volumes, whether they are on or not (a record sampled with its fader
down). A device of one pair, or of one channel, is that pair alone.

Outputs 3 and 4 (`aux`, `aux_only`, AUX_SOURCES), on a device that has
them: each carries the mono sum of what is ticked for it, picked up where
the mix is made (the live bus after the pedal, a stem after its rack and
its F key, a drum voice after its own rack and under F1, the loop after its
rack, the metronome's click), under the main volume, then a volume of its
own (`aux_gain`, ramped) and a limiter of its own. As a copy outputs 1-2
are as ever; with the output's `aux_only` what
it carries leaves outputs 1-2: the sub alone on output 3 for a subwoofer,
the click on output 4 for a headphone. A voice sent away leaves the kit's
bus with it (its own rack still shapes it, the drums rack does not); the
voices are a section's, a song's kit is its drums stem whole. The
master's inserts and the freeze are outputs 1-2's; the recording's buses
stay whole whatever leaves, its master is outputs 1-2. One source is not a
part of the mix but the whole of it: "main" (AUX_MAIN), the main pair as
outputs 1-2 get it, after the inserts, the freeze, the main volume and the
master's limiter, its left side on output 3 and its right on output 4, so
both ticked are a second pair of outputs 1-2. It is added past the output's
own limiter (it has been through the master's), under the output's volume,
and it is a copy whatever `aux_only` says.

The outputs' EQ (`out_eq`, OUT_EQ; gacha_fx.Eq, the racks' three bands):
the main pair has one after the inserts and before its volume and its
limiter, outputs 3 and 4 one each before their own limiters, which also
shapes the main pair's copy when the output carries it (that copy goes
round the output's limiter, so a boost on it meets only the clip at full
scale). Flat, none of them runs and no sample changes.

The inputs' EQ (`in_eq`, IN_EQ): each pair has one on the sound as it
comes in, before the pair's volume and its three ways into the engine, so
the tape's mix, the straight one and the takes all carry it (as they all
carry the volume), and the analysis hears it; a pair neither on nor in the
takes is not run. The radio has one at its own level, before it joins the
tape. The meters of the inputs and the test listeners (the round trip, the
glitch test, the loopback watch) read the sound before it.

The level meters (`meters`, `levels`, METERS): while the window's mixer is
in view it sets `meters`, and each block leaves a peak per meter in
`levels` (stats()["levels"], in METERS' order): the input pairs as they
come in, before their switch and their volume (the level to set the
interface's gain by), the radio at its own level, every rack's channel as
it goes into the mix (the live bus after the pedal, a stem after its rack,
its volume and its F key, a voice after its own rack, the loop after its
rack), the bursts at their own volume (`burst_gain`) as they go into the
events rack, outputs 3 and 4 and the main pair as the driver gets them, after
their limiters. A meter jumps to a peak and falls METER_FALL_DB a second
from it, here, so whoever reads it at whatever pace misses no peak. With
`meters` off nothing is measured.

Is it glitching (gacha_glitch): on a driver that calls us the callbacks
are timed against the driver's grid (`cad`: `over`, the buffers handed
back after their period had ended, and `late`, those past the driver's own
margin, the ones heard once set_margin() has the measured figure), and the
glitch test (`glitch.on`) puts a steady tone on every output in the mix's
place, the whole mix still made underneath, while every open input is
listened to for it (test_state()). The device's inputs are all opened for
that, IN_OPEN at the most: an interface's loopback pair comes after its
analog inputs, and the tone is found there with no cable. `stall` holds
one block back on purpose, under the test only: how the margin is measured.
And all the time, the show playing, `watch` holds every block handed to
the driver against the copy of outputs 1-2 such a loopback pair brings
back: a block that differs is a break in the sound itself, counted with no
tone and no timing in it (stats()["loop"]).

The radio (gacha_radio.RadioStream, `radio`): a station of the internet,
decoded by an ffmpeg beside us into a ring, is added to the tape's mix
before anything reads it, so it is the tape wherever there is one: the
analysis, the takes' dry sound, the live rack, the A side of the pedal, the
live bus of the recording. With no input device it is the input.

The drum voices (gacha_fx.VOICES: kick, snare, closed and open hat, ride,
hat stutter, sub) each have a rack of their own and a mute and a solo; the
voices' sum is the drums stem, through the drums rack (the kit's bus) and
F1. A mute gates the voice before its rack, so a delay or a reverb on it
rings out after the mute. Mutes, solos, F1-F4, the one-shots and the bursts
land on the quantize grid (`quant`, a fraction of a bar: a sixteenth, an
eighth, a beat, half a bar, the bar) while a section plays, at once with
the grid off or nothing playing; with `midi_follow_mutes` a muted voice's
hits leave the MIDI out too (off by default: the receiver does its own
muting).

The sync delay holds the sound back by a settable number of milliseconds so
it lines up with the picture, which arrives late through the capture
device, the decoder and the display (typically 50 to 150 ms). It changes
live without a click: a block is crossfaded from the old to the new delay.

Two blocking streams, an input and an output, with this loop owning every
sample between them: read a block, process, write it. PortAudio's blocking
calls sleep while they wait (pedalboard's AudioStream, used before, busy-
looped inside read() and write() and burned a whole core doing nothing).
The cost is one Python round per block; measured on 256-frame blocks (5.3 ms)
at 48 kHz the loop runs at 1.00x with a three-plugin rack, all pedalboard
plugins take well under a millisecond per block, and it survived a busy GUI
thread with no drops (the interpreter's switch interval is shortened too,
see _run()). Without an input the output's write paces the loop.

Devices: everything PortAudio lists for the platform's host API (ALSA on
Linux, WASAPI on Windows, CoreAudio on macOS). On Windows ASIO comes
first (the sounddevice wheel ships an ASIO-enabled PortAudio, loaded when
SD_ENABLE_ASIO is set before the import, which this module does): an ASIO
driver takes one client and one full-duplex stream, so on ASIO the input and
the output must be the same device and run in a single blocking duplex
stream, at the buffer the driver's control panel sets. Without ASIO the
stream asks for WASAPI exclusive mode (straight to the driver, no system
mixer) and falls back to shared mode with Windows' converter. WASAPI's engine runs 10 ms
periods, so 480 frames at 48 kHz is the drop-free block there; 256 works in
exclusive mode on good interfaces, 128 or less on ASIO. On Linux the "(hw:x,y)"
entries are the cards themselves, exclusive and lowest latency, and cannot
be opened while PipeWire or another app plays through them; "pipewire" and
"default" go through the desktop's routing, shared, about 11 ms of latency.
Input and output may be different cards; their clocks drift a little, so an
occasional over- or underrun over long runs is normal.

    LiveAudio(in_name, out_name).start()   # opens in a thread (~2 s); in_name None = output only
    la.racks["live"].amounts["reverb"]     # gacha_fx.Rack per channel: live in + 4 stems
    la.switch("stem", "drums", False)      # F1-F4: stems in and out (section and song)
    la.switch("voice", "snare", False)     # a drum voice out (its MIDI notes too)
    la.switch("solo", "kick", True)        # soloed: every other voice out
    la.quant = 1 / 8                       # the switches, events and bursts land on eighths
    la.racks["snare"].amounts["delay"]     # each voice has its own rack
    la.racks["snare"].amounts["decay"]     # how long its hits play: 1 whole, 0 10 ms (below)
    la.fx_set["dly_fb"] = 60.0             # the effects' settings (gacha_fx.FX_SET), by name
    la.song.load(path); la.song.play()     # a generated song, its stems through the racks
    la.replay.open(folder, ("master",))    # a recording of the performance, as it was recorded
    la.beat_s = 0.5                        # the delays' beat
    la.gain, la.mute                       # ramped, click-free
    la.delay_ms = 80                       # audio held back to meet the picture
    la.drain()                             # mono blocks for the analyzer
    la.record_start(10.0); la.record_stop()   # a take: dry input, with pre-roll
    la.player                              # SectionPlayer: stems, next, one-shots
    la.ab = 0.0 .. 1.0                     # A tape through <-> B the section
    la.stats()                             # peaks, load, drops, latency
    la.midi_out = MidiOut()                # the drum hits as notes (gacha_midi)
    la.midi_lead_ms = 25.0                 # sent this early: the receiver's latency
    la.clock_cmd = ("start", t0)           # the clock alone: a MIDI Start on that bar; ("stop",)
    la.loop.load({"loop": y}, beats, key)  # a file looped on the bar (gacha_loop.LoopPlayer),
    la.loop.play(); la.loop.stop()         # through la.racks["loop"], not under A/B
    la.radio.play(url, name, ffmpeg)       # a station into the live input's place (gacha_radio)
    la.radio.gain = 0.8; la.radio.stop()   # its level; la.radio.state() says how it is doing
    la.in_mix = ((True, 1.0, True, True),  # per input pair: on, volume, in the takes, with the tape
                 (True, 0.8, False, False), (False, 1.0, True, True))
    la.aux = (("sub",), ("drums", "layers", "events"))   # what outputs 3 and 4 carry
    la.aux = (("main",), ("main",))        # ...or the main pair: 3-4 a second outputs 1-2
    la.aux_only = (True, False)            # output 3's leaves outputs 1-2, output 4's is a copy
    la.aux_gain = (0.5, 1.0)               # outputs 3 and 4: their own volumes, as gains
    la.burst_gain = 0.5                    # the bursts' own volume, before the events rack
    la.racks["drums"].eq["low"] = -6.0     # a rack's EQ: dB per band (low, mid, high), flat at 0
    la.out_eq["main"]["high"] = 3.0        # ...and the outputs': "main", "out3", "out4"
    la.in_eq["in2"]["low"] = -9.0          # ...and the inputs': "in1", "in2", "in3", "radio"
    la.meters = True; la.levels            # the level meters (METERS): a peak each, falling
    la.glitch.on = True                    # the glitch test: a tone in the mix's place
    la.test_state()                        # ...its counts, the input it is heard on
    la.stall = 2.5; la.set_margin(2.2)     # a block held on purpose; the driver's margin

The decay (gacha_fx.Decay): a rack's decay knob is how long each sample of
its channel plays, and a rack only gets the channel's mix, so the players
apply it where they read the stems, from the starts of the samples: a
section's come with it (queue()'s `onsets`, every placement of the render,
the sub's notes too), a song's from its event timeline (onset_tables). The
gain belongs to the frame read, so a repeat, a break's slices, a rewind,
the stretch and the fragments carry it; a one-shot and a drum pad decay
from their own start. The drums rack's knob shortens every voice, a
voice's own that voice further; the live input has none. An auto fx move
on a decay (set_moves) closes it by its amount for as long as it is on:
the decay in force is the knob's times (1 - the move), so a move of 0.7 on
a knob at 1 is a decay of 0.3, and one of 1 the shortest there is. The
decay random, the knob under it, leaves it to chance sample by sample
(gacha_fx's note): the share of the samples picked is the knob, each
picked one cut short by its own draw, made again every time the loop's
own read comes to it. A move on it (auto fx drums, auto song) raises it
for as long as it is on: the random in force is the larger of the knob and
the move. The decay echo, the pick under that one (gacha_fx's note): a
sample whose decay comes out very short is thrown as the player's read
comes to it (Decay.throws), its blip cut from the stem as it sounds and
brought back a time of the bar apart (DecayEcho, mixed into the stem's
block before its rack); the stem's other samples wait until it has rung
out, or play on. A section landing frees its stems, a stop cuts the echoes.

MIDI out: every drum hit of the section and the song is in their event
timelines (role, time, velocity), rendered before it sounds, so the block
that will carry a hit is known ahead. Each block the players list the hits
of a window `lookahead` frames ahead of what they render, and _dsp_block
hands them to the MidiOut scheduler with the moment they should leave: the
moment the hit will be heard (block start + the driver's output latency +
its offset) minus the lead, the receiver's own latency, so its drum lands
on ours. Section hits are under the A/B pedal like the section (velocity by
sqrt(ab), none at 0); with midi_follow_mutes they follow the drums stem's
F1 and each voice's mute and solo too, from the very frame a switch lands
on (the hits already handed over for the lead's window, a few ms, are the
one exception), otherwise every hit goes out and the receiver does its own
muting; a break sends the retriggered slices' hits as they sound.
"""
import sys
import time
from collections import deque

import contextlib
import bisect
import gc
import math
import os
import random
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import Limiter
from scipy.signal import resample_poly
if sys.platform == "win32":                # the wheel ships an ASIO-enabled
    os.environ.setdefault("SD_ENABLE_ASIO", "1")   # PortAudio too: load that one
try:
    import sounddevice as sd
    SD_ERROR = ""
except (ImportError, OSError) as e:        # no package, or no libportaudio
    sd = None
    SD_ERROR = str(e)
from gacha_frag import FRAGMENTS, Fragments
from gacha_freeze import FREEZE, Freeze
from gacha_glitch import COLLECTING, INTO, Cadence, LoopWatch, Stages, ToneTest, cpu_sets
from gacha_metro import Metronome, VEL as METRO_VEL
from gacha_fx import (ALL_CHANNELS, AT_SOURCE, DECAY_OFF, Decay, DecayEcho, EQ_BANDS, Eq, FX_SET, Gestures,
                      LOOP, Rack, STEM_CHANNELS, VOICES, decay_echo_bars, onset_table)
from gacha_loop import LoopPlayer
from gacha_radio import RadioStream
from gacha_showrec import BUSES as SHOW_BUSES, ROWS as SHOW_ROWS, Replay, ShowRecorder
from gacha_midi import DRUM_NOTES, DRUM_ROLES, ROOT_ROLES, ROOT_VEL, root_shift, style_offset

assert SHOW_BUSES == ("live",) + tuple(STEM_CHANNELS) + (LOOP,)   # the recording's rows, in the mix's order
assert VOICES[:len(DRUM_ROLES)] == DRUM_ROLES      # one voice per MIDI role, then the sub

SR = 48000
PREFERRED_APIS = ("ASIO", "Windows WASAPI", "ALSA", "Core Audio",
                  "Windows DirectSound", "MME")
SWITCH_INTERVAL = 0.0005         # s, while a stream is open; Python's default 5 ms
                                 # lets another thread of the engine process (the
                                 # command reader, the snapshot sender) hold the GIL
                                 # for two whole 128-frame blocks, and a block asks
                                 # for it back many times (every plugin call lets it
                                 # go): measured with a busy Python thread beside
                                 # it, a 128-frame block takes 11 ms at 5 ms, 4 ms
                                 # at 1 ms and under 1 ms at 0.5 ms
MAX_DELAY_MS = 2000              # the sync delay's ring
# the inputs: the first three stereo pairs of the device (1-2, 3-4, 5-6: a
# deck, a drum machine, a turntable), each with a row of LiveAudio.in_mix,
# (on, volume, takes, tape); as shipped the first pair alone is on, in the
# takes and the tape, as ever; the others wait for their switch, straight
# into the mix
IN_PAIRS = 3
IN_OPEN = 16                     # input channels opened at the most: past the pairs above
                                 # nothing is mixed, the glitch test listens there (an
                                 # interface's loopback channels come after its analog ones)
IN_MIX =((True, 1.0, True, True), (False, 1.0, False, False), (False, 1.0, False, False))
# what outputs 3 and 4 can carry (LiveAudio.aux), a mono sum each: the live
# bus, the drums stem, each drum voice, the other stems, the loop, the
# metronome's click
AUX_MAIN = "main"                # ...and the main pair itself: its left side on output 3, its
                                 # right on output 4, as outputs 1-2 get them (a copy, always)
AUX_SOURCES = (AUX_MAIN, "live", "drums") + VOICES + STEM_CHANNELS[1:] + (LOOP, "click")
# the level meters (LiveAudio.levels, measured while `meters` is on), one
# peak each: the input pairs as they come in, the radio at its level, every
# rack's channel as it goes into the mix (after its rack, its volume and
# its switch), outputs 3 and 4 and the main pair as the driver gets them
METERS = tuple(f"in{_k}" for _k in range(1, IN_PAIRS + 1)) + ("radio",) + ALL_CHANNELS \
    + ("burst", "out3", "out4", "main")   # (the bursts: at their own volume, before the events rack)
METER_FALL_DB = 20.0             # a meter falls this many dB a second from its last peak
OUT_EQ = ("main", "out3", "out4")    # the outputs with an EQ of their own (LiveAudio.out_eq)
IN_EQ = METERS[:IN_PAIRS + 1]        # ...and the inputs: the pairs and the radio (LiveAudio.in_eq)


def power_hints(on):
    """Windows, while the stream is open: the process out of power
    throttling (the EcoQoS that parks a process on the efficiency cores
    and lowers its clocks; a hybrid CPU would leave the driver's thread
    there, 10 ms late) and the scheduler's timer at 1 ms. Returns what
    took, for the status; undone with `on` False."""
    if sys.platform != "win32":
        return ""
    import ctypes
    took = []
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p        # a 64-bit handle, not an int
        k32.SetProcessInformation.argtypes = (ctypes.c_void_p, ctypes.c_int,
                                              ctypes.c_void_p, ctypes.c_ulong)

        class Throttling(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                        ("StateMask", ctypes.c_ulong)]
        # PROCESS_POWER_THROTTLING_EXECUTION_SPEED | ..._IGNORE_TIMER_RESOLUTION,
        # both in the control mask and off in the state mask = disabled;
        # an empty control mask hands the choice back to the system
        p = Throttling(1, (0x1 | 0x4) if on else 0, 0)
        if k32.SetProcessInformation(k32.GetCurrentProcess(), 4,   # ProcessPowerThrottling
                                     ctypes.byref(p), ctypes.sizeof(p)):
            took.append("no power throttling")
    except Exception:
        pass
    try:
        winmm = ctypes.windll.winmm
        if (winmm.timeBeginPeriod(1) if on else winmm.timeEndPeriod(1)) == 0:
            took.append("1 ms timer")
    except Exception:
        pass
    return ", ".join(took)


def thread_no_throttle():
    """Windows: this thread out of power throttling (on a hybrid CPU, a
    performance core and full clocks for it), for the audio thread."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadInformation.argtypes = (ctypes.c_void_p, ctypes.c_int,
                                             ctypes.c_void_p, ctypes.c_ulong)

        class Throttling(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                        ("StateMask", ctypes.c_ulong)]
        p = Throttling(1, 0x1, 0)                   # THREAD_POWER_THROTTLING_EXECUTION_SPEED off
        return bool(k32.SetThreadInformation(k32.GetCurrentThread(), 3,   # ThreadPowerThrottling
                                             ctypes.byref(p), ctypes.sizeof(p)))
    except Exception:
        return False


OWN_CORE_MIN = 4          # performance cores a machine must have to give one to the audio thread


def audio_core():
    """The core the audio thread can have to itself: (the CPU set ids of
    its processors, the ids of all the others, its processors' numbers).
    It is the last performance core, both its threads (the first cores
    take most of the system's interrupts). ((), (), ()) where the system
    tells no CPU sets (not Windows) or the machine has fewer than
    OWN_CORE_MIN performance cores: too much of it to give away."""
    sets = cpu_sets()
    top = max((k for _i, _n, _c, k in sets), default=0)
    fast = sorted({c for _i, _n, c, k in sets if k == top})
    if len(fast) < OWN_CORE_MIN:
        return (), (), ()
    own = sorted((n, i) for i, n, c, k in sets if c == fast[-1] and k == top)
    mine = {i for _n, i in own}
    return (tuple(i for _n, i in own), tuple(i for i, _n, _c, _k in sets if i not in mine),
            tuple(n for n, _i in own))


def _cpu_sets_call(name, handle, ids):
    import ctypes
    k32 = ctypes.windll.kernel32
    fn = getattr(k32, name)
    fn.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong)
    fn.restype = ctypes.c_int
    arr = (ctypes.c_ulong * len(ids))(*ids) if ids else None
    return bool(fn(ctypes.c_void_p(handle), arr, len(ids)))


def keep_off_audio_core(on):
    """This process's threads kept off the audio thread's core (`on`), or
    let back onto it: the process's default CPU sets, which every thread
    of it runs by, the ones made later too, but for a thread that has
    chosen its own (the audio thread: take_audio_core). A window that
    decodes video, a section being rendered or a plugin's own threads
    then never take the other half of that core nor push the audio
    thread off it. Returns whether it took (False where there is no such
    core: audio_core)."""
    try:
        _own, others, _n = audio_core()
        if not others:
            return False
        return _cpu_sets_call("SetProcessDefaultCpuSets", -1, others if on else ())   # -1: this process
    except Exception:
        return False


def take_audio_core(on):
    """The calling thread on the audio core and nowhere else (`on`), or
    back wherever its process's threads run: the thread's selected CPU
    sets. Returns the processors it is now kept to, () for none."""
    try:
        own, _others, numbers = audio_core()
        if not own:
            return ()
        ok = _cpu_sets_call("SetThreadSelectedCpuSets", -2, own if on else ())     # -2: this thread
        return numbers if ok and on else ()
    except Exception:
        return ()


def claim_core(on):
    """For the audio thread, called on it: a core of its own. The thread
    is kept to the audio core (take_audio_core) and every other thread of
    this process off it (keep_off_audio_core); the window's process keeps
    its own threads off it the same way. Why: the system moves a thread
    that wakes 375 times a second to whatever processor is free (another
    core for 60 % of the buffers of the set of 2026-12-03, an efficiency
    core for one in a thousand, where a quarter of the stalls began), and
    a heavy thread on the other half of its core slows it as much. Tried
    on a MOTU M6 at 128 frames under eight processes moving memory about:
    254 stalls a minute as the system places it, 900 kept to the
    performance cores or to one core that the others still used, 2 with
    the core kept free. Returns what was done in words, "" for nothing."""
    try:
        numbers = take_audio_core(on)
        keep_off_audio_core(bool(numbers))
        if not numbers:
            return ""
        span = f"{numbers[0]}-{numbers[-1]}" if len(numbers) > 1 else f"{numbers[0]}"
        return f"the audio thread alone on processor{'s' if len(numbers) > 1 else ''} {span}"
    except Exception:
        return ""


def set_process_priority(high):
    """Windows: the whole process in HIGH_PRIORITY_CLASS (what DAWs run
    at: the scheduler takes it before the desktop) or back to normal."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        return bool(k32.SetPriorityClass(k32.GetCurrentProcess(), 0x80 if high else 0x20))
    except Exception:
        return False


def _api_has_devices(idx, devs):
    return any(d["hostapi"] == idx and (d["max_input_channels"] > 0 or
                                        d["max_output_channels"] > 0) for d in devs)


def audio_apis():
    """Names of the host APIs present that have at least one device, best
    first (ASIO, WASAPI, ...). The ASIO build lists an ASIO host API even
    with no ASIO driver installed; empty, it is left out."""
    if sd is None:
        return []
    try:
        apis = sd.query_hostapis()
        devs = sd.query_devices()
    except Exception:
        return []
    names = [a["name"] for i, a in enumerate(apis) if _api_has_devices(i, devs)]
    return [n for n in PREFERRED_APIS if n in names] + \
        [n for n in names if n not in PREFERRED_APIS]


def _hostapi(api=None):
    """Index of the host API to use: `api` by name, else the best present
    that has devices."""
    apis = sd.query_hostapis()
    for i, a in enumerate(apis):
        if api and a["name"] == api:
            return i
    devs = sd.query_devices()
    for want in PREFERRED_APIS:
        for i, a in enumerate(apis):
            if a["name"] == want and _api_has_devices(i, devs):
                return i
    for i, a in enumerate(apis):
        if _api_has_devices(i, devs):
            return i
    return sd.default.hostapi if sd.default.hostapi >= 0 else 0


def audio_status():
    """Why there may be no devices: '' when all is well, else a sentence."""
    if sd is None:
        return ("sounddevice/PortAudio not available: pip install sounddevice "
                f"(Linux: also apt install libportaudio2). [{SD_ERROR}]")
    try:
        if not audio_apis():
            return "PortAudio lists no audio devices on this machine"
    except Exception as e:
        return f"PortAudio: {e}"
    return ""


def audio_devices(api=None):
    """([(short name, device name)], [(short name, device name)]) of the
    inputs and outputs PortAudio can open on host API `api` (the best one
    when None). Short names for combos, full names to open with; on one
    host API the names are unique."""
    if sd is None:
        return [], []
    try:
        idx = _hostapi(api)
        devs = sd.query_devices()
    except Exception:
        return [], []
    ins, outs = [], []
    for d in devs:
        if d["hostapi"] != idx:
            continue
        name = d["name"]
        if d["max_input_channels"] >= 1:
            ins.append((name, name))
        if d["max_output_channels"] >= 2:
            outs.append((name, name))
    return ins, outs


def _device_index(name, kind, api=None):
    """PortAudio device index for an exact name on the host API."""
    idx = _hostapi(api)
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == idx and d["name"] == name and d[f"max_{kind}_channels"] >= 1:
            return i, d
    raise RuntimeError(f"{name}: not found (unplugged?)")


def _in_width(d, wide=True):
    """Input channels to open on device `d`: all of them, IN_OPEN at the
    most (the first IN_PAIRS pairs are the mix's, the rest only listened
    to by the glitch test; a mono device its one channel); the first pair
    alone when not `wide`."""
    n = int(d["max_input_channels"])
    return min(n, IN_OPEN) if wide and n >= 4 else min(2, n)


def _out_width(d, wide=True):
    """Output channels to open on device `d`: 4 when it has outputs 3 and
    4 (and `wide`), else the main pair."""
    return 4 if wide and int(d["max_output_channels"]) >= 4 else 2


def drum_table(events, sr, style=None, bpm=None, root=None, length_s=None, mode=None,
               sub=None):
    """The drum hits of an event timeline ([t, src, off, dur, rate, role,
    (vel)] with t in seconds) as (frames int64 sorted, roles, velocities
    0..1, semitones), for the MIDI out; None when there is none. The
    semitones are the style voicing (gacha_midi.style_offset) of each hit
    from the drum style the hits were patterned in and the tempo, by its
    16th step in the bar, plus the key: `root`, a note name (a section's)
    or a list of (start_s, end_s, name[, mode]) (a song's sections), moves
    every hit into that key (gacha_midi.root_shift); `mode` ("major" or
    "minor", a section's; a song's ride in the list) picks the key's own
    third where a style reaches one. With a root and `length_s` (the
    loop's or the song's length) a "root" row sits on every bar's one as
    well, for the box's tone and chord tracks (ROOT_ROLES): the sub
    bass's note that bar when `sub` ({bar: name}, the loop's bars or the
    song's) has one, else the root itself. Semitones 0 everywhere without
    a style and a tempo."""
    rows = []
    step_s = 60.0 / bpm / 4 if style and bpm else None
    if isinstance(root, str) or root is None:
        spans = [(-1e9, 1e9, root_shift(root), mode or "major")]
    else:
        spans = [(float(sp[0]), float(sp[1]), root_shift(sp[2]),
                  sp[3] if len(sp) > 3 and sp[3] else "major") for sp in root]
    span_of = (lambda t: next((sp for sp in spans if sp[0] <= t < sp[1]), None)) \
        if step_s else (lambda t: None)
    for e in events or ():
        if len(e) < 6 or e[5] not in DRUM_ROLES:
            continue
        vel = min(1.0, max(0.0, float(e[6]) if len(e) > 6 else 1.0))
        t = float(e[0])
        sp = span_of(t)
        key, md = (sp[2], sp[3]) if sp else (0, "major")
        semis = style_offset(style, e[5], int(round(t / step_s)), vel, md) if step_s else 0
        rows.append((int(round(t * sr)), e[5], vel, semis + key))
    if step_s and root and length_s:
        bar_s = step_s * 16
        sub = sub or {}
        for b in range(int(round(length_s / bar_s))):
            sp = span_of(b * bar_s)
            name = sub.get(b, sub.get(str(b)))
            semis = root_shift(name) if name else (sp[2] if sp else 0)
            rows.append((int(round(b * bar_s * sr)), "root", ROOT_VEL, semis))
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    return (np.array([r[0] for r in rows], dtype=np.int64),
            [r[1] for r in rows], np.array([r[2] for r in rows], dtype=np.float32),
            np.array([r[3] for r in rows], dtype=np.int16))


def table_hits(table, lo, hi, shift, out):
    """Append (frame + shift, role, vel, semitones) for the table's hits
    with lo <= frame < hi."""
    if table is None or hi <= lo:
        return
    t, roles, vels, semis = table
    i0, i1 = np.searchsorted(t, lo, "left"), np.searchsorted(t, hi, "left")
    for i in range(int(i0), int(i1)):
        out.append((int(t[i]) + shift, roles[i], float(vels[i]), int(semis[i])))


# the stem a role of the event timeline sounds in, for the decay (the drums:
# their own voice in a section, the drums stem in a song)
ROLE_STEM = {"texture": "layers", "chop": "chops", "oneshot": "events", "swell": "events",
             "collage": "events"}


def onset_tables(onsets, events, sr, stems, n=None):
    """Where the samples of each stem start, for the decay (gacha_fx.Decay):
    {stem: onset_table} for the stems of `stems` (names) with a start.
    `onsets`: {stem: [seconds]}, a section's own (gacha_section, every
    placement of the render); without it they are read off the event
    timeline `events` ([t, src, off, dur, rate, role, ...]), each role in
    its stem (ROLE_STEM; a drum in its voice when that is a stem, else in
    the drums). `n`: the loop's length in frames, None for a song."""
    per = {}
    if onsets:
        for name, ts in onsets.items():
            if name in stems and ts:
                per[name] = [int(round(float(t) * sr)) for t in ts]
    else:
        for e in events or ():
            if len(e) < 6:
                continue
            role = e[5]
            name = role if role in stems else \
                ROLE_STEM.get(role, "drums" if role in DRUM_ROLES else None)
            if name in stems:
                per.setdefault(name, []).append(int(round(float(e[0]) * sr)))
    return {name: onset_table(fr, n) for name, fr in per.items()}


PHRASE_BARS = 4        # a live break lands on these bars' one (the loop's end too)
BREAK_KINDS = ("glitch", "repeat", "roll", "rewind", "echo out", "riser")   # SectionPlayer.fill
HOLD_KINDS = ("glitch", "repeat", "roll")   # breaks whose picture holds the slice's frame
REWIND_SPEED = 2.5     # a rewind's speed at its end, over the transport's
ECHO_FB = 0.68         # an echo out's feedback, a repeat over the one before
ECHO_REPEATS = 10      # ...and how many it rings for (0.68^10 is -33 dB)


def riser_settings(phase, up=12.0):
    """The master freeze's settings `phase` (0..1) into a riser break: the
    cloud smearing out (past the middle it scatters into octaves, fifths
    and reversed grains), the grains shortening, the pitch climbing `up`
    semitones; a quick grab, a quick let-go on the drop."""
    p = max(0.0, min(1.0, float(phase)))
    return {"smear": 0.15 + 0.75 * p ** 1.5, "pitch": up * p, "size_ms": 110.0 - 70.0 * p,
            "attack": 0.02, "release": 0.02}
RATE_MIN, RATE_MAX = 0.25, 4.0    # the transport's rate: a quarter to four times as rendered
GRAIN, HOP = 1024, 512            # the stretch: grain length and spacing in output frames
SEARCH = 256                      # WSOLA: how far a grain may move to line up with the last
OLA_N = 8192                      # its overlap-add ring (longer than a grain plus a block)
WIN = np.hanning(GRAIN).astype(np.float32)   # at half overlap the Hanns sum to 1


def _no_mark(_mark):
    """A stage's mark that nobody keeps (gacha_glitch.Stages.mark otherwise)."""


def _no_wait(need=0.0, wait=0.0, fresh=False):
    """A player's `between` with no LiveAudio around it: nothing to keep
    clear of (LiveAudio.between otherwise)."""
    return 0.0


class SectionPlayer:
    """Looping stems at the stream's rate, swapped on a bar, plus one-shots.
    Everything here is set from the GUI thread and read in the audio
    thread; swaps go through `pending` and happen on a bar boundary.

    A break (`fill()`): on the phrase (PHRASE_BARS bars, or the loop when
    it is shorter), the loop is taken over for the phrase's last bar, and
    a section queued meanwhile drops in on the phrase's one, the loop's
    middle or its end. Asked earlier it waits, armed, for that bar; asked
    inside it, it runs from the next beat to the end, a beat at the least.
    Six kinds (BREAK_KINDS). As in a generated song's run-up to a drop:
    "glitch" throws sixteenths of the bar that was playing about, some
    backwards, a stutter roll on the last beat and a gap right before the
    bar; "repeat" is the song's own transition, a beat-repeat of the bar's
    first slice (accelerating, steady or halving), a gap of silence before
    the drop, and a reverse cymbal swell handed in by the GUI rising under
    it. Then the deck's and the drummer's: "roll" repeats the snare's slice
    (the kick's without one) in 8ths, 16ths and 32nds, rising, over the
    loop running on underneath; "rewind" spins the loop backwards and
    faster to the one and starts it over from bar 1 (a section queued
    drops in instead); "echo out" cuts the last beat and throws the slice
    before the cut into a synced delay that rings over the drop (a tail
    per stem, through the racks); "riser" holds the mix in the master
    freeze and climbs over the bar, let go on the one. With `gap` off none
    leaves silence: the roll, the repeat and the rest run right into the
    one. `fill_state()` tells the picture what is happening.

    A repeat (`repeat`, set from the GUI while a key or a note is held): a
    cell of the bar, a division of it (4 bars, 2 bars, bar, 1/2, ... 1/64), is read in place
    of the transport, the cell playing at the press (the anchor), moved
    some cells earlier or later round the loop, forwards or backwards. The
    transport runs on underneath, so the bar, the clock and a queued
    section are untouched and letting go lands where the loop would have
    been: at once, or, `clear_repeat(quant)` given a fraction of a bar, on
    the transport's next line of that grid (the bar, from the GUI), the
    cells rolling on until then; a press again before it keeps the hold
    and its anchor. The cell edges sit on the bar's own grid, so a change
    of division or offset is in time at once. A break wins over it; a stop
    ends it.
    `heard_s()` and `repeat_state()` tell the picture what sounds.

    The speed, three layers over the transport, set from the GUI:

    `rate` is the transport's own speed, transport frames per output
    frame: the live tempo over the section's (a section rendered at 120
    follows the clock to 126 without a new render) times a nudge (a few
    percent while held, to line up with something on its own clock). The
    bar, the grid, the MIDI clock and a queued section all run at it; the
    picture's clock follows through `loop_t0`, kept per block.

    The head is what is read: the transport itself, or, with `speed` set
    to "half" or "double" (on the quantize grid), the transport's bar (or
    `speed_sync` bars, or the loop) run at that gear from the bar's start
    and resynced there, Gross Beat's way, so the bar and the clock never
    move; or, while `brake` is held, a tape stop: from where it caught
    the transport the head decelerates to a stop over `brake_bars` and,
    let go, spins back up over the same slope, then the transport, which
    ran on underneath, is heard again (a 2 ms fade, like a repeat let
    go), on the grid. A brake wins over a gear, a break over both; the
    repeat composes with all of them (a roll at half speed). The hits
    for the MIDI out and `heard_s()` follow the head, the clock does not.

    With `locked` off the read is varispeed, linear between frames: half
    time is an octave down, double an octave up, a tempo follow a few
    percent sharp or flat, the Looper's way. With `locked` on the rate
    and the gear keep the pitch: grains of GRAIN frames are cut from the
    head every HOP output frames and overlap-added (a Hann at half
    overlap sums to 1, so at rate 1 the sound passes untouched, and the
    stretch can stay on). A brake is always varispeed, the drop in pitch
    is the point; a break too, its slices are too short to stretch.
    `head_state()` tells the picture the head's gear and speed.

    The fragments (`frag`, a gacha_frag.Fragments): the bar playing sliced
    into equal pieces and a slice held sounding as grains, Bitwig's
    Sampler way, in place of the section (ducked by the voice's envelope,
    the transport running on underneath), through the same stems, after
    everything above; the hits stay in while the duck is under half.
    `frag_state()` tells the picture and the status what sounds.

    The decay (`dec`, a gacha_fx.Decay; the module note): each stem's
    samples closing after their start by its rack's decay knob, applied
    to every read of the stems here (the loop, a repeat's cells, a
    break's slices and its echo, the stretch's grains, the fragments) and
    to the one-shots; the bursts and a break's swell are left whole."""

    def __init__(self, sr):
        self.sr = sr
        self.stems = None                    # {name: (2, n) float32 at sr}
        self.events = []                     # the section's timeline (seconds)
        self.bpm = 120.0
        self.bars = 8
        self.n = 0                           # loop length in frames
        self.pos = 0                         # play position in frames
        self.pending = None                  # (stems, events, bpm, bars, bar_t0) for the next bar
        self._lead = 0                       # frames of silence before a timed start
        self.out_lat = 0.0                   # s from a block's `now` to its first frame heard
        self.on = {"drums": True, "layers": True, "chops": True, "events": True}
        self._gain_now = {}                  # stem -> gain reached (ramps)
        self.quant = 0.0                     # the grid, a fraction of a bar; 0 = at once
        self.gap = True                      # a break's silence before the drop (else it runs into it)
        self.grid_off = 0                    # block offset of this block's grid line, or None
        self.shots = []                      # [(clip (2, n), frames played; < 0: starts later)]
        self.shot_queue = []                 # clips waiting for the grid
        self.bursts = []                     # [(clip, played)]: not under A/B
        self.burst_queue = []                # [(clip, number)] waiting for the grid
        self.burst_n = 0                     # bursts asked so far
        self.burst_fired = None              # (number, monotonic start) of the last one out
        self.loop_t0 = None                  # monotonic time the loop last wrapped
        self.swapped = False                 # a pending section just went live
        self.swaps = 0                       # how many went live: the engine's auto fx m:c follows it
        self._replace = None                 # (stems, events, table): the loop's stems anew, on the bar
        self._bar_crossed = False            # the last block crossed a bar line
        self.replaced = False                # a replace just landed (the GUI resets)
        self.beat_frames = 0
        self.fill_armed = None               # (kind, swell): a break asked, next beat
        self._fill_ready = None              # (key, its arrays): that break, built by fill() ahead
        self._fill = None                    # dict: the break playing, see _fill_start
        self.dropped = False                 # a break just ended in a swap (GUI resets)
        self.riser = None                    # a riser break: (phase 0..1, semitones up), LiveAudio drives the freeze
        self._echo = None                    # an echo out's tail: per-stem delay rings, see _echo_block
        self._ev = None                      # drum_table of the section: the MIDI out
        self.lookahead = 0                   # frames ahead of the block the hits are listed
        self.hits = []                       # [(block offset, role, vel, semitones)] listed by block()
        self._covered = 0                    # loop frame up to which hits were listed
        self._pend_covered = 0               # same for the pending section, from its 0
        # the MIDI clock: the loop frame at this block's start (after `grid_lead`
        # frames of silence), None when nothing plays; the transport: the
        # (lead, pos) a section started from silence with, and a stop, both
        # consumed by LiveAudio in the same audio callback
        self.grid_i0 = None
        self.grid_lead = 0
        self.started = None
        self.stopped = False
        # the repeat: (division of a bar, offset in cells, backwards) from
        # the GUI, None = off; the anchor (the cell captured at the press,
        # a loop frame) and what is heard belong to the audio thread
        self.repeat = None
        self._rep_anchor = None
        self._rep_release = None             # a let-go waiting for the grid: its fraction of a bar
        self._heard = None                   # loop frame sounding at the block's end, or None
        self._rep_info = (0, 0.0)            # (cell count, 0..1 into the cell)
        self._resume = False                 # fade the transport back in after a repeat
        # the speed (class note): the transport's rate, the head over it,
        # the stretch that keeps the pitch
        self.rate = 1.0                      # transport frames per output frame
        self.locked = False                  # the stretch keeps the pitch (else varispeed)
        self.speed = None                    # "half", "double" or None: the head's gear
        self.speed_sync = 1.0                # bars the gear resyncs on; 0 = the loop
        self._speed_req = None               # (gear,) waiting for the grid
        self.brake = False                   # held: the head slows to a stop; let go: spins up
        self.brake_bars = 1.0                # bars from full speed to the stop, and back
        self._brake = None                   # audio thread: {"r", "head", "up"}
        self._tfrac = 0.0                    # the transport's fraction of a frame (pos is whole)
        self._head_mode = None               # None, "half", "double" or "brake"
        self._head_rate = 1.0                # the head's speed over the transport
        self._hcov = None                    # head frame the hits are listed up to
        self._ola = {}                       # the stretch: stem -> (2, OLA_N) overlap-add ring
        self._ola_o = 0                      # output frames through the stretch so far
        self._ola_on = False                 # the stretch rendered the last block
        self._ola_prev = None                # where the last grain was cut (WSOLA)
        self._L = 0                          # the lookahead in transport frames this block
        self.frag = Fragments(sr)            # the fragments (class note), after the render
        self.mk = _no_mark                   # LiveAudio's: block()'s stages timed (gacha_glitch.Stages)
        self.between = _no_wait              # LiveAudio's: the audio buffer in hand let go back first
        self.dec = Decay(sr)                 # the decay (class note): LiveAudio sets its values
        self.dec_echo = DecayEcho(sr)        # the decay echo: the blips the decay threw, coming back
        self._grain_fresh = None             # a grain's new ground for the decay random, see _render
        self._grain_at = 0                   # ...and the block frame the stretch's frame 0 sounds at

    @property
    def playing(self):
        return self.stems is not None

    @property
    def filling(self):
        return self._fill is not None

    def phrase_end(self, pos):
        """The loop frame the phrase around `pos` ends on: the next
        PHRASE_BARS boundary, or the loop's end when that comes first."""
        ph = PHRASE_BARS * 4 * self.beat_frames
        return min(self.n, (pos // ph + 1) * ph) if ph else self.n

    def fill(self, kind="glitch", swell=None):
        """A break of `kind` (BREAK_KINDS; "break" still means "repeat"), on
        the phrase's last bar: see the class note. `swell`: a (2, n) float32
        clip at sr to rise into the drop (the repeat kind), its end on the
        bar. No-op with no section. The break is built here, on the
        caller's thread, before it is armed (_fill_ahead): the audio thread
        only starts it."""
        if self.playing:
            kind = "repeat" if kind == "break" else kind
            kind = kind if kind in BREAK_KINDS else "glitch"
            self._fill_ready = self._fill_ahead(kind)
            self.fill_armed = (kind, swell)

    def _fill_key(self, kind, start, beats):
        """What a built break was built for: it fits a start only with all
        of this the same."""
        return (kind, int(start), int(beats), self.n, self.beat_frames, bool(self.gap),
                id(self.stems))

    def _fill_ahead(self, kind):
        """The break of `kind` armed with the loop where it is now, built
        ahead: (its key, _fill_map's answer), or None. Built in the block
        it starts in, a break was the heaviest thing the audio thread ever
        did at once: a bar of index, gain and count arrays, and for an
        echo out the rings of every stem under their decay, 1 to 2 ms and
        7 with the decay on, where a buffer of 128 frames has 2.7 (the
        stalls of 2026-12-03 with one stage alone in their line). So it is
        built here, by whoever arms it, for the start block() will give it:
        the first beat of the phrase's last bar, or the next beat when the
        loop is in that bar already (the phrase after, when that beat is
        the phrase's end). _fill_start takes it when the break does start
        there and builds its own as before otherwise (a beat passed
        meanwhile). An echo out's rings so take the decay as the knobs
        stand when it is armed, up to a phrase before the cut, not at the
        break's first beat."""
        try:
            bf, n, pos = self.beat_frames, self.n, self.pos
            if self.stems is None or bf <= 0 or n <= 0:
                return None
            bar_f = 4 * bf
            end = self.phrase_end(pos)
            beat = max(pos // bf + 1, -(-(end - bar_f) // bf))
            if beat * bf >= end:                      # the phrase ends first: the next one's last bar
                end = self.phrase_end(end % n)
                beat = -(-(end - bar_f) // bf)
            beats = max(1, -(-(end - beat * bf) // bf))
            key = self._fill_key(kind, beat * bf, beats)
            return key, self._fill_map(beat * bf, beats, random.Random(), kind)
        except Exception:                             # the audio thread moved something under it:
            return None                               # no harm, the break is built when it starts

    def fill_state(self):
        """What the break is doing now, for the picture: {kind, k (retrigger
        count so far), frac (0..1 into the slice), gap, swell (0..1 up to the
        drop), hold (the picture holds the slice's frame: glitch, repeat
        and roll; a rewind, an echo out and a riser let it run)}, or None."""
        f = self._fill
        if f is None:
            return None
        k = min(f["k"], len(f["idx"]) - 1)
        sw = 0.0
        if f["swell"] is not None and k >= f["swell_k0"]:
            sw = (k - f["swell_k0"]) / max(1, f["swell"].shape[1])
        elif f["kind"] == "riser":                      # the climb, to white
            sw = k / max(1, len(f["idx"]) - f["gap_n"])
        return {"kind": f["kind"], "k": int(f["retrig"][k]), "frac": float(f["frac"][k]),
                "gap": bool(f["retrig"][k] < 0), "swell": min(1.0, sw),
                "hold": f["kind"] in HOLD_KINDS}

    def set_repeat(self, div, offset=0, rev=False):
        """Hold: repeat `div` of a bar (4.0, 2.0, 1.0, 0.5, ... 1/64) from the cell
        playing now, `offset` cells earlier (< 0) or later round the loop,
        backwards with `rev`; call again to change any of them while held,
        the anchor stays. See the class note. No-op with no section."""
        if self.playing:
            self.repeat = (float(div), int(offset), bool(rev))
            self._rep_release = None         # held again before a let-go landed: it stays

    def clear_repeat(self, quant=0.0):
        """Let go: the transport, which ran on underneath, is heard again,
        at once, or with `quant` (a fraction of a bar, 1.0 the bar) on the
        transport's next line of that grid, the cells rolling until then."""
        if quant > 0 and self.repeat is not None and self.playing:
            self._rep_release = float(quant)
        else:
            self.repeat, self._rep_release = None, None

    # ---- the speed (GUI thread)
    def set_rate(self, r):
        """The transport's rate: the live tempo over the section's, times
        a nudge; 1 = as rendered. The pitch follows unless `locked`."""
        self.rate = max(RATE_MIN, min(RATE_MAX, float(r)))

    def set_speed(self, gear):
        """Half time ("half"), double time ("double") or neither (None),
        from the next line of the quantize grid: the head runs the bar
        at that gear from its start, resynced every `speed_sync` bars."""
        self._speed_req = (gear if gear in ("half", "double") else None,)

    def set_brake(self, on):
        """Hold: the head decelerates to a stop over `brake_bars`; let go:
        it spins back up, then the transport is heard again."""
        self.brake = bool(on)

    def frag_state(self):
        """What the fragments do, for the picture and the status (see
        gacha_frag.Fragments.state), or None while none sounds."""
        return self.frag.state()

    def head_state(self):
        """What the head does, for the picture and the status: {mode,
        rate}, mode None, "half", "double" or "brake", rate the head's
        speed over the transport (0 = stopped)."""
        return {"mode": self._head_mode, "rate": self._head_rate}

    def heard_s(self):
        """Seconds into the loop of what sounds now: the transport, or the
        repeated cell's frame while a repeat is held (a break has `pos`
        follow its slices already)."""
        return (self.pos if self._heard is None else self._heard) / self.sr

    def repeat_state(self):
        """What the repeat is doing, for the picture: {k (cells so far),
        frac (0..1 into the cell), div, rev}, or None while none sounds."""
        if self._heard is None or self.repeat is None:
            return None
        k, frac = self._rep_info
        return {"k": k, "frac": frac, "div": self.repeat[0], "rev": self.repeat[2]}

    def repeat_window(self):
        """The repeat's window for the display: (start, length) in loop
        frames and whether it runs backwards, or None before it sounds."""
        rep, a = self.repeat, self._rep_anchor
        if rep is None or a is None or not self.beat_frames or not self.n:
            return None
        ln, start, rev = self._rep_geom(a, rep)
        return start, ln, rev

    # ---- the repeat (audio thread)
    def _rep_len(self, div):
        """The cell in frames: a division of the bar, or whole bars (2, 4)."""
        bar_f = 4 * self.beat_frames
        return max(1, int(round(bar_f * div)))

    def _rep_phase(self, t, ln):
        """Where frame(s) `t` fall in a cell of `ln` frames: within the bar
        for a cell under a bar (so the cells re-sync on every bar, whatever
        the rounding), over whole bars for a cell of several."""
        bar_f = 4 * self.beat_frames
        return t % ln if ln >= bar_f else (t % bar_f) % ln

    def _rep_cell_start(self, a, ln):
        """The first frame of the cell `a` falls in: cells tile the bar, or
        the bars from the loop's start for a cell of several."""
        bar_f = 4 * self.beat_frames
        if ln >= bar_f:
            return (a // ln) * ln
        return (a // bar_f) * bar_f + (a % bar_f // ln) * ln

    def _rep_geom(self, a, rep):
        """(cell length, window start, backwards) of the repeat `rep` from
        the anchor `a`: a coarser division snaps the anchor down within its
        bar (or to the bars), a finer one keeps it, so the roll tightens
        from the same one; the offset moves the window by cells, round the
        loop (a window past the loop's end reads on from its start)."""
        div, off, rev = rep
        ln = self._rep_len(div)
        start = (self._rep_cell_start(a, ln) + off * ln) % self.n
        return ln, start, rev

    def _rep_cells(self, i0, rep):
        """The repeat's geometry at transport frame `i0`; the anchor, set
        at the first block, is the cell playing then."""
        if self._rep_anchor is None:
            self._rep_anchor = self._rep_cell_start(i0, self._rep_len(rep[0]))
        return self._rep_geom(self._rep_anchor, rep)

    def _rep_map(self, t, rep):
        """The loop frames read for whole transport frames `t` (an int
        array, any frames) under the repeat, a gain with 2 ms fades at the
        cell edges (None when the cells are too short for one), and (cell
        count, 0..1 into the cell) at the last frame. The phase inside the
        cell is the transport's own, within its bar, so the hits land on
        the grid."""
        ln, start, rev = self._rep_cells(int(t[0]), rep)
        n = self.n
        ph = self._rep_phase(t, ln)
        src = start + (ln - 1 - ph if rev else ph)
        f = int(0.002 * self.sr)
        g = None
        if 0 < f <= ln // 2:
            g = np.minimum(np.minimum(ph, ln - 1 - ph) / f, 1.0).astype(np.float32)
        return src % n, g, (int(t[-1] // ln), float(ph[-1]) / ln)

    def _map(self, t, rep):
        """Loop frames for whole transport frames `t` (any ints, the loop
        wrapping) and a gain or None: the loop itself, or the repeat's
        cells."""
        if rep is not None:
            idx, g, _info = self._rep_map(t, rep)
            return idx, g
        return t % self.n, None

    # ---- the head and the read (audio thread)
    def _head(self, tj, r):
        """The head's position for each output sample of this block, over
        the transport frames `tj` (float), or None when the head is the
        transport itself; and a gain or None. A brake runs from where it
        caught the transport at a rate falling to 0 over `brake_bars`
        (of the transport's own time), then rising back; at 1 again the
        transport is heard, faded in. A gear runs the bar (or `speed_sync`
        bars, or the loop) at its speed from the bar's start."""
        bar_f = 4 * self.beat_frames
        b = self._brake
        if self.brake or b is not None:
            T = max(1.0, self.brake_bars * bar_f)
            if b is None:
                b = self._brake = {"r": 1.0, "head": float(tj[0]), "up": False}
            b["up"] = not self.brake
            step = (1.0 if b["up"] else -1.0) * r / T
            rates = np.clip(b["r"] + step * np.arange(1, len(tj) + 1), 0.0, 1.0)
            H = b["head"] + np.cumsum(rates * r)
            b["r"], b["head"] = float(rates[-1]), float(H[-1])
            self._head_mode, self._head_rate = "brake", b["r"]
            if b["up"] and b["r"] >= 1.0:
                self._brake = None
                self._resume = True
            # a stopped tape is silent, not a held sample (a DC step)
            return H, np.minimum(rates / 0.01, 1.0).astype(np.float32)
        gear = self.speed
        if gear is None or not bar_f:
            self._head_mode, self._head_rate = None, 1.0
            return None, None
        k = 0.5 if gear == "half" else 2.0
        S = self.n if self.speed_sync <= 0 else max(1, int(round(self.speed_sync * bar_f)))
        base = np.floor(tj / S) * S
        self._head_mode, self._head_rate = gear, k
        return base + (tj - base) * k, None

    def _plan(self, P, rep):
        """How output samples at transport positions `P` (float) are read
        through the map: (idx, idx1, frac, gain), the whole frame either
        side and the fraction between them (idx1 None when every position
        is whole: the plain read)."""
        lo = np.floor(P).astype(np.int64)
        fr = (P - lo).astype(np.float32)
        if not fr.any():
            idx, g = self._map(lo, rep)
            return idx, None, None, g
        i0, g0 = self._map(lo, rep)
        i1, g1 = self._map(lo + 1, rep)
        g = None if g0 is None else g0 * (1.0 - fr) + g1 * fr
        return i0, i1, fr, g

    @staticmethod
    def _read(data, plan, dg=None):
        """`data` read through `plan`; `dg`: the decay's gain for the
        plan's frames."""
        idx, i1, fr, g = plan
        blk = data[:, idx]
        if i1 is not None:
            blk = blk * (1.0 - fr) + data[:, i1] * fr
        if g is not None:
            blk = blk * g
        if dg is not None:
            blk = blk * dg
        return blk

    def _grains(self, P, o0, rep, fresh):
        """The stretch's grains for this block: [(output frame, loop
        frames, gain)] for every grain starting in [o0, o0 + len(P)), one
        every HOP; `fresh` adds the one before, so the first block has
        both halves of its overlap. Each grain is cut near the head, up
        to SEARCH frames either way, where it best continues the grain
        before (WSOLA: the mix of the stems correlated against what would
        have followed that grain at speed 1), so the overlaps add in
        phase instead of smearing."""
        n_out = len(P)
        first = -(-o0 // HOP) * HOP
        starts = list(range(first, o0 + n_out, HOP))
        if fresh and starts:
            starts.insert(0, starts[0] - HOP)
            self._ola_prev = None
        hr = float(P[1] - P[0]) if n_out > 1 else 1.0
        out = []
        for o in starts:
            j = o - o0
            p = float(P[j]) if j >= 0 else float(P[0]) + j * hr
            s = int(math.floor(p))
            prev = self._ola_prev
            if prev is not None and s != prev + HOP:
                span_idx, _g = self._map(s - SEARCH + np.arange(HOP + 2 * SEARCH), rep)
                want_idx, _g = self._map(prev + HOP + np.arange(HOP), rep)
                span = np.zeros(HOP + 2 * SEARCH, np.float32)
                want = np.zeros(HOP, np.float32)
                for data in self.stems.values():
                    span += data[0, span_idx]
                    want += data[0, want_idx]
                c = np.correlate(span, want, "valid")
                s += int(np.argmax(c)) - SEARCH
            self._ola_prev = s
            idx, g = self._map(s + np.arange(GRAIN), rep)
            out.append((o, idx, g))
        return out

    def _stretch(self, name, data, grains, o0, n_out):
        """`data` through the stretch: the grains overlap-added into the
        stem's ring, the block read out of it."""
        ring = self._ola.get(name)
        if ring is None:
            ring = self._ola[name] = np.zeros((2, OLA_N), np.float32)
        for o, idx, g in grains:
            grain = data[:, idx] * WIN
            if g is not None:
                grain = grain * g
            dg = self.dec.gain(name, idx, None, self._grain_fresh,   # the decay, of the
                               self._grain_at + o)       # frames it is cut from
            if dg is not None:
                grain = grain * dg
            a = o % OLA_N
            if o < o0:                                   # the grain before the first
                cut = o0 - o
                grain, a = grain[:, cut:], (o0 % OLA_N)
            b = a + grain.shape[1]
            if b <= OLA_N:
                ring[:, a:b] += grain
            else:
                ring[:, a:] += grain[:, :OLA_N - a]
                ring[:, :b - OLA_N] += grain[:, OLA_N - a:]
        a = o0 % OLA_N
        b = a + n_out
        if b <= OLA_N:
            out = ring[:, a:b].copy()
            ring[:, a:b] = 0.0
        else:
            out = np.concatenate([ring[:, a:], ring[:, :b - OLA_N]], axis=1)
            ring[:, a:] = 0.0
            ring[:, :b - OLA_N] = 0.0
        return out

    def _render(self, out, P, rep, lead, gain):
        """Every stem read at the head positions `P` into `out`, after
        `lead` frames of silence: varispeed, or the stretch with `locked`
        on and no brake; a change of renderer crossfades over the block,
        and `gain` (a fade, the brake's) goes over everything."""
        n_out = len(P)
        use = self.locked and self._head_mode != "brake"
        was = self._ola_on
        o0 = self._ola_o
        plan = self._plan(P, rep) if (not use or was != use) else None
        grains = self._grains(P, o0, rep, not was) if use else None
        xf = np.linspace(0.0, 1.0, n_out, dtype=np.float32) if was != use else None
        run = None                                       # the plain read: frames in a row
        if plan is not None and self.dec.on and rep is None and plan[1] is None and n_out \
                and int(plan[0][-1]) - int(plan[0][0]) == n_out - 1:
            run = (int(plan[0][0]), n_out)
        # the loop's own forward read (no repeat): the samples it enters draw
        # anew for the decay random; a stretch's grain from its new half on
        fresh = 0 if rep is None else None
        self._grain_fresh = HOP if rep is None else None
        self._grain_at = lead - o0
        for name, data in self.stems.items():
            dg = self.dec.gain(name, plan[0], run, fresh, lead) if plan is not None else None
            if use:
                blk = self._stretch(name, data, grains, o0, n_out)
                if xf is not None:                       # varispeed fading out under it
                    blk = blk * xf + self._read(data, plan, dg) * (1.0 - xf)
            else:
                blk = self._read(data, plan, dg)
                if xf is not None and name in self._ola:   # the stretch's tail fading out
                    tail = self._stretch(name, data, [], o0, n_out)
                    blk = blk * xf + tail * (1.0 - xf)
            if gain is not None:
                blk = blk * gain
            if lead:
                blk = np.concatenate([np.zeros((2, lead), np.float32), blk], axis=1)
            out[name] = blk
        if use:
            self._ola_o = o0 + n_out
        elif was:
            self._ola = {}
        self._ola_on = use

    # ---- the hits under the head and the rate
    def _table_range(self, lo, hi, out):
        """The hits of head frames [lo, hi), past the loop's end as many
        times as needed, in the head's own frames."""
        n = self.n
        while lo < hi and n:
            base = (lo // n) * n
            h2 = min(hi - base, n)
            table_hits(self._ev, lo - base, h2, base, out)
            lo = base + h2

    def _head_hits(self, H, lead):
        """The MIDI window under the head: the frames it crosses this
        block and `lookahead` output frames beyond at its last speed,
        each hit at the output frame the head reaches it; a resync (the
        head jumping back) starts a new run; what was listed before is
        not listed again."""
        L = self.lookahead
        if L and len(H) > 1:
            Hx = np.concatenate([H, H[-1] + float(H[-1] - H[-2]) * np.arange(1, L + 1)])
        else:
            Hx = H
        starts = [0] + (np.flatnonzero(np.diff(Hx) < 0) + 1).tolist()
        cov = self._hcov
        for s_i, s in enumerate(starts):
            e = starts[s_i + 1] if s_i + 1 < len(starts) else len(Hx)
            a, b = float(Hx[s]), float(Hx[e - 1])
            if s_i == 0 and cov is not None and cov > a:
                a = cov
            tmp = []
            self._table_range(int(math.ceil(a)), int(math.ceil(b)), tmp)
            seg = Hx[s:e]
            for fr, role, v, semis in tmp:
                j = s + int(np.searchsorted(seg, fr, "left"))
                self.hits.append((lead + j - L, role, v, semis))
        self._hcov = float(Hx[-1])

    def _scale_hits(self, lead, f0, r):
        """The hits listed in transport frames to output frames: the
        window was `_L` transport frames ahead for `lookahead` output
        frames."""
        if r == 1.0 and f0 == 0.0:
            return
        L, Lt = self.lookahead, self._L
        self.hits = [(lead + int(round((off - lead + Lt - f0) / r)) - L, role, v, semis)
                     for off, role, v, semis in self.hits]

    def _src_hits(self, lo, cnt, off, rev, out=None):
        """The hits of loop frames [lo, lo+cnt) (round the loop's end) to
        the MIDI window (`out`, the block's hits by default), the first
        frame at block offset `off`, the range played backwards with `rev`."""
        n = self.n
        out = self.hits if out is None else out
        lo %= n
        done = 0
        while done < cnt:
            take = min(cnt - done, n - lo)
            tmp = []
            table_hits(self._ev, lo, lo + take, 0, tmp)
            for s, role, v, semis in tmp:
                j = (s - lo) + done
                out.append((off + (cnt - 1 - j if rev else j), role, v, semis))
            done += take
            lo = 0

    def _repeat_hits(self, i0, m, lead, rep):
        """The MIDI out's window under a repeat: cell by cell, the repeated
        slice's hits where they sound (backwards when reversed)."""
        ln, start, rev = self._rep_cells(i0, rep)
        bar_f, n, L = 4 * self.beat_frames, self.n, self._L
        a0, end = i0 + L, i0 + L + m
        t = max(i0, min(a0, self._covered))
        while t < end:
            tb = t % bar_f
            ph = self._rep_phase(t, ln)
            cnt = min(end - t, ln - ph, bar_f - tb)
            off = lead + (t - a0)                     # block offset of transport frame t
            if rev:
                self._src_hits(start + ln - ph - cnt, cnt, off, True)
            else:
                self._src_hits(start + ph, cnt, off, False)
            t += cnt
        self._covered = end - (n if i0 + m >= n else 0)

    # ---- the break's index map, built when it starts (audio thread)
    def _fill_map(self, start, beats, rng, kind):
        """(idx, gain, retrig, frac, extra) for `beats` beats from `start`,
        drawn from the bar `start` sits in. glitch: random sixteenths, some
        reversed, repeats, the last beat a stutter roll, a sixteenth of
        silence. repeat: a beat-repeat of the bar's first slice, per beat
        1/8 1/16 1/32 1/64 (accelerate), 1/16 throughout (stutter) or 1/4
        1/8 1/16 1/32 (halving), then half a beat or a beat of silence.
        roll: the snare's slice (the kick's in a bar without one) repeated
        1/8 1/8 1/16 1/32 a beat, rising in level, over the loop running on
        (extra "bg": the frames the other stems read, "bg_role" the drum
        rolled, "rolled" its stems); a sixteenth of rest at the end with
        `gap`. rewind: the loop read backwards from `start`, faster and
        faster (REWIND_SPEED at the end), a sixteenth of silence with
        `gap`; the loop starts over after it (extra "resume" 0, "mute_hits").
        echo out: the loop on to its last beat, which is cut; the slice
        before the cut (a dotted 8th, an 8th or a beat) goes into delay
        rings (extra "echo", see _echo_block) that ring on past the bar.
        riser: the loop on under the master freeze (`riser` drives it,
        LiveAudio applies it; extra "riser" the semitones climbed, "gap_n"
        the rest at the end). retrig counts the slices (-1 in a gap or a
        cut), frac runs 0..1 in each."""
        bf, n = self.beat_frames, self.n
        sx = max(1, bf // 4)                            # a sixteenth
        bar0 = (start // (4 * bf)) * 4 * bf
        idx, gain, retrig, frac = [], [], [], []
        count = [0]
        extra = {}

        def piece(src, m, rev=False, level=1.0):
            a = np.arange(src, src + m) if not rev else np.arange(src + m - 1, src - 1, -1)
            idx.append(a % n)
            g = np.full(m, level, np.float32)
            f = min(int(0.002 * self.sr), m // 2)      # 2 ms fades: no clicks
            if f:
                g[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
                g[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
            gain.append(g)
            retrig.append(np.full(m, count[0], np.int32))
            frac.append(np.linspace(0.0, 1.0, m, endpoint=False, dtype=np.float32))
            count[0] += 1

        def silence(m):
            if m <= 0:
                return
            idx.append(np.zeros(m, np.int64))
            gain.append(np.zeros(m, np.float32))
            retrig.append(np.full(m, -1, np.int32))
            frac.append(np.zeros(m, np.float32))

        def run(src, m, rid=0):
            """The loop on from `src` for `m` frames as one piece: no fade
            in (it continues what played), a 2 ms fade out."""
            if m <= 0:
                return
            idx.append(np.arange(src, src + m) % n)
            g = np.ones(m, np.float32)
            f = min(int(0.002 * self.sr), m // 2)
            if f:
                g[-f:] = np.linspace(1.0, 0.0, f, dtype=np.float32)
            gain.append(g)
            retrig.append(np.full(m, rid, np.int32))
            frac.append(np.linspace(0.0, 1.0, m, endpoint=False, dtype=np.float32))
            count[0] += 1

        T = beats * bf
        rest = sx if self.gap else 0                    # the breath before the one
        if kind == "roll":
            tmp = []                                    # the drum rolled: the snare, else the kick
            table_hits(self._ev, bar0, bar0 + 4 * bf, 0, tmp)
            src, role = bar0, "snare"
            for want in ("snare", "kick"):
                at = sorted(t for t, r_, _v, _s in tmp if r_ == want)
                if at:
                    src, role = int(at[0]), want
                    break
            rolled = {role} if role in self.stems else set(self.stems)
            plan = [2, 2, 4, 8][-beats:]                # pieces a beat: 1/8 1/8 1/16 1/32
            n_pieces = sum(plan)
            i = 0
            for div in plan:
                m = max(1, bf // div)
                for _ in range(div):
                    if sum(len(a) for a in idx) + m > T - rest:
                        break
                    piece(src, m, level=0.55 + 0.45 * i / max(1, n_pieces - 1))
                    i += 1
            silence(rest)
            if rolled != set(self.stems):               # the rest of the kit and the music go on
                extra = {"bg": (start + np.arange(T)) % n, "bg_role": role, "rolled": rolled}
        elif kind == "rewind":
            move = T - rest
            u = np.arange(1, move + 1, dtype=np.float64) / move
            head = start - np.cumsum(1.0 + (REWIND_SPEED - 1.0) * u * u)
            idx.append(np.floor(head).astype(np.int64) % n)
            g = np.ones(move, np.float32)
            f = min(int(0.002 * self.sr), move // 2)
            if f:
                g[-f:] = np.linspace(1.0, 0.0, f, dtype=np.float32)
            gain.append(g)
            retrig.append(np.zeros(move, np.int32))
            frac.append(np.linspace(0.0, 1.0, move, endpoint=False, dtype=np.float32))
            silence(rest)
            extra = {"resume": 0, "mute_hits": True}
        elif kind == "echo out":
            cut = T - bf if beats >= 2 else 0           # the last beat is cut
            run(start, cut)
            silence(T - cut)
            D = int(rng.choice([3 * sx, 3 * sx, 2 * sx, 4 * sx]))   # a dotted 8th mostly
            C = start + cut                             # the cut, a loop frame
            src_i = (C - D + np.arange(D)) % n
            rings = {}
            for name, data in self.stems.items():
                dg = self.dec.gain(name, src_i)         # the slice as it sounded, decayed
                rings[name] = data[:, src_i] * (ECHO_FB if dg is None else dg * ECHO_FB)
            extra = {"echo": {"rings": rings,
                              "prev": {name: np.zeros(2, np.float32) for name in self.stems},
                              "D": D, "fb": ECHO_FB, "pos": 0, "left": ECHO_REPEATS * D,
                              "at": cut, "on": False}}
        elif kind == "riser":
            run(start, T - rest, rid=-1)                # the mix on, under the freeze
            silence(rest)
            extra = {"riser": float(rng.choice([7.0, 12.0, 12.0])), "gap_n": rest}
        elif kind == "repeat":
            flavour = rng.choice(["accelerate", "accelerate", "stutter", "halving"])
            full = {"accelerate": [1, 2, 4, 8, 16], "halving": [1, 1, 2, 4, 8],
                    "stutter": [4, 4, 4, 4, 4]}[flavour]
            divs = full[-beats:] if beats <= 4 or flavour != "accelerate" else full
            if beats == 2 and flavour == "accelerate":
                divs = [4, 8]                           # two beats: 1/16 then 1/32
            gap = int(bf * (0.5 if beats <= 2 else rng.choice([0.5, 1.0]))) if self.gap else 0
            total = beats * bf - gap
            for div in divs:
                m = max(1, bf // div)
                for _ in range(div):
                    if sum(len(a) for a in idx) + m > total:
                        break
                    piece(bar0, m)
            silence(gap)
        else:
            prev = None
            for _ in range(4 * (beats - 1)):            # every beat but the last
                if prev is not None and rng.random() < 0.35:
                    src = prev                          # stutter: the same slice again
                else:
                    src = bar0 + rng.randrange(16) * sx
                piece(src, sx, rev=rng.random() < 0.3)
                prev = src
            piece(bar0, sx)                             # last beat: the roll
            for _ in range(2):
                piece(bar0, sx // 2)
            for _ in range(4):
                piece(bar0, sx // 4)
            if self.gap:
                silence(sx)                             # the gap before the drop
            else:                                       # or the roll on into it
                for _ in range(8):
                    piece(bar0, sx // 8)
        idx, gain = np.concatenate(idx), np.concatenate(gain)
        retrig, frac = np.concatenate(retrig), np.concatenate(frac)
        want = beats * bf                               # exactly to the bar
        if len(idx) < want:
            pad = want - len(idx)
            idx = np.concatenate([idx, np.zeros(pad, np.int64)])
            gain = np.concatenate([gain, np.zeros(pad, np.float32)])
            retrig = np.concatenate([retrig, np.full(pad, -1, np.int32)])
            frac = np.concatenate([frac, np.zeros(pad, np.float32)])
        return idx[:want], gain[:want], retrig[:want], frac[:want], extra

    def _fill_start(self, i0):
        """A beat has just passed at `i0`, inside a phrase's last bar: the
        break runs from here to the phrase's end."""
        kind, swell = self.fill_armed
        bf = self.beat_frames
        beat = i0 // bf                                 # the beat we are in
        end = self.phrase_end(i0)                       # in loop frames
        beats = max(1, -(-(end - beat * bf) // bf))     # beats to it, this one included
        ready, self._fill_ready = self._fill_ready, None
        if ready is not None and ready[0] == self._fill_key(kind, beat * bf, beats):
            idx, gain, retrig, frac, extra = ready[1]   # built when it was armed (_fill_ahead)
        else:                                           # armed for another start: built here
            idx, gain, retrig, frac, extra = self._fill_map(beat * bf, beats, random.Random(),
                                                            kind)
        late = i0 - beat * bf                           # the block boundary: a few ms in
        idx, gain, retrig, frac = idx[late:], gain[late:], retrig[late:], frac[late:]
        bg = extra.get("bg")
        if bg is not None:
            bg = bg[late:]
        k0 = 0
        if swell is not None:                           # its end on the drop
            if swell.shape[1] > len(idx):
                swell = swell[:, swell.shape[1] - len(idx):]
            k0 = len(idx) - swell.shape[1]
        echo = extra.get("echo")
        if echo is not None:                            # replaces a tail still ringing
            echo["at"] = max(0, echo["at"] - late)
            self._echo = echo
        self._fill = {"idx": idx, "gain": gain, "retrig": retrig, "frac": frac, "k": 0,
                      "end": end, "kind": kind, "swell": swell, "swell_k0": k0, "ko": 0,
                      "covered": 0, "after": 0,       # the MIDI out's window, see _fill_hits
                      "bg": bg, "bg0": int(bg[0]) if bg is not None and len(bg) else 0,
                      "bg_role": extra.get("bg_role"), "rolled": extra.get("rolled") or set(),
                      "resume": int(extra.get("resume", end)),
                      "mute_hits": bool(extra.get("mute_hits")),
                      "gap_n": int(extra.get("gap_n", 0)), "riser": extra.get("riser")}
        self.fill_armed = None

    def queue(self, stems, events, bpm, bars, bar_t0=None, start_bar=0, style=None,
              root=None, mode=None, sub=None, onsets=None):
        """The next section: on the loop's next bar while one plays, else
        from the next block, or, `bar_t0` given (monotonic seconds, the
        Link session's bar), exactly then as heard: the block's `now` is
        when it is rendered, its sound leaves `out_lat` later (the
        driver's output latency, a buffer or two), and the peers put their
        downbeat on the bar as heard, so the bar is placed against the
        heard time: silence up to it inside the block, or, when it has
        just passed, the loop entered that far in.
        `start_bar`: the loop entered that many bars in (an outro, from
        its second half). `style`: the drum style the hits were patterned
        in, `root` the section's note name and `mode` its major or minor,
        for the MIDI out's style voicing; `sub` the sub bass's note per
        bar ({bar: name}) for the root rows. `onsets`: where each stem's
        samples start ({stem: [seconds]}, the section's own), for the
        decay; without it they are read off `events` (onset_tables)."""
        # the tables are plain Python on the caller's thread (the engine's
        # reader), which shares the interpreter's lock with the audio
        # thread: each is begun between two of its buffers (LiveAudio.between)
        self.between(0.0005)
        hits = drum_table(events, self.sr, style, bpm, root, bars * 240.0 / bpm, mode, sub)
        self.between(0.0008)
        starts = onset_tables(onsets, events, self.sr, stems, next(iter(stems.values())).shape[1])
        self.pending = (stems, events, bpm, bars, bar_t0, hits, int(start_bar), starts)
        self._pend_covered = 0
        self.frag.prepare(stems, self.between)   # the fragments' stack, here and not on the audio thread

    def replace(self, stems, events, style=None, root=None, mode=None, sub=None, onsets=None):
        """The playing section's stems and events anew, the loop where it
        is: a shuffle (one part rendered again, the rest the same arrays).
        Lands on the next bar line, a block late at most; the same length
        as the loop or it is dropped. A section queued meanwhile wins, it
        replaces everything anyway; a break waits it out. `style`, `root`,
        `mode`, `sub` and `onsets` as in queue()."""
        self.between(0.0005)                 # (as in queue(): between two buffers)
        hits = drum_table(events, self.sr, style, self.bpm, root, self.bars * 240.0 / self.bpm, mode, sub)
        self.between(0.0008)
        starts = onset_tables(onsets, events, self.sr, stems, next(iter(stems.values())).shape[1])
        self._replace = (stems, events, hits, starts)
        self.frag.prepare(stems, self.between)

    def waiting_for(self):
        """The bar time a queued section waits for, or None."""
        p = self.pending
        return p[4] if p is not None and p[0] != "clear" and self.stems is None else None

    def clear(self):
        self.pending = ("clear",)

    def fire(self, clip, now=False):
        """A one-shot (2, n) float32 at sr, on the next line of the quantize
        grid (at once with the grid off or no section playing). `now`: a
        burst, mixed outside the A/B crossfade, so it is heard over the
        tape too; returns its number, and `burst_fired` tells when it
        started sounding."""
        if now:
            self.burst_n += 1
            self.burst_queue.append((clip, self.burst_n))
            return self.burst_n
        self.shot_queue.append(clip)
        return None

    def _grid_offset(self, i0, m, lead):
        """Block offset of the first quantize grid line inside this block's
        loop frames [i0, i0 + m) (the loop's end is one), None when there
        is none; 0 with the grid off."""
        q, bf = self.quant, self.beat_frames
        if q <= 0 or not bf:
            return 0
        step = max(1, int(round(4 * bf * q)))
        g = -(-i0 // step) * step
        if self.n and i0 + m > self.n:
            g = min(g, self.n)
        return lead + (g - i0) if g < i0 + m else None

    def pos_s(self):
        return self.pos / self.sr

    def _swap(self, now=None, bs=0):
        p, self.pending = self.pending, None
        self._replace = None                      # for the section going, if any
        if p[0] == "clear":
            if self.stems is not None:
                self.stopped = True
            self.stems, self.events, self.n, self.pos = None, [], 0, 0
            self._ev = None
            self.dec.tables = {}
            self.dec.free()
            self.dec_echo.clear()
            self.fill_armed, self._echo, self.riser = None, None, None
            self._fill_ready = None
            self.repeat, self._rep_anchor, self._heard = None, None, None
            self._rep_release = None
            self._brake, self._tfrac, self._hcov = None, 0.0, None
            self._head_mode, self._head_rate = None, 1.0
            self._ola, self._ola_on = {}, False
            self.frag.voices = []
            return
        stems, events, bpm, bars, bar_t0, table, start_bar, starts = p
        self._tfrac, self._hcov = 0.0, None
        self.frag.voices = []
        from_silence = self.stems is None
        self.stems, self.events, self.bpm, self.bars = stems, events, bpm, bars
        self._ev = table
        self.dec.tables = starts
        self.dec.free()                           # the section landing plays its first samples:
        # an echo of the one before rings on over it, but holds nothing back
        self._covered, self._pend_covered = self._pend_covered, 0
        self.n = next(iter(stems.values())).shape[1]
        self.beat_frames = int(round(60.0 / bpm * self.sr))
        start = (start_bar * 4 * self.beat_frames) % max(1, self.n)   # entered this far in
        self.pos, self._lead = start, 0
        self._covered = start
        self.loop_t0 = (time.monotonic() if now is None else now) - start / self.sr
        if bar_t0 is not None and from_silence and now is not None:
            heard = now + self.out_lat                # this block's first frame, at the speaker
            if bar_t0 > heard:                        # inside this block: silence first
                self._lead = min(bs, int(round((bar_t0 - heard) * self.sr)))
            else:                                     # the bar just passed: enter late
                self.pos = (start + int((heard - bar_t0) * self.sr)) % self.n
                self._covered = self.pos
            self.loop_t0 = now + (self._lead - self.pos) / self.sr
        if from_silence:
            self.started = (self._lead, self.pos)
        self.swapped = True
        self.swaps += 1

    # ---- the MIDI out's window: the hits `lookahead` frames ahead of the block
    def _next_table(self):
        """What plays after this loop's end: the pending section's hits,
        our own again, or None once a clear waits."""
        p = self.pending
        if p is None:
            return self._ev
        return None if p[0] == "clear" else p[5]

    def _collect(self, table, pos, m, off, nxt):
        """Hits from loop frame `pos` of `table` for `m` frames, at block
        offset `off` on; past the loop's end `nxt` takes over from 0."""
        n = self.n
        while m > 0 and n:
            take = min(m, n - pos) if pos < n else m
            table_hits(table, pos, pos + take, off - pos, self.hits)
            m, off, pos, table = m - take, off + take, 0, nxt

    def _loop_hits(self, i0, m, lead, breaking, bar_f):
        """The normal path: the window ahead of [i0, i0+m), from where the
        last one ended (a section just started from silence has its first
        frames listed now, late by the lead at worst); a pending section
        starts at the first block after the next bar (as the swap does), so
        its first hits are listed from there."""
        L, n = self._L, self.n
        a0, end = i0 + L, i0 + L + m
        a = max(i0, min(a0, self._covered))
        cut = None
        if self.pending is not None and not breaking and bar_f:
            b = (i0 // bar_f + 1) * bar_f                  # the next bar boundary
            cut = i0 + m * -(-(b - i0) // m)               # the block start after it
        own_end = end if cut is None else min(end, cut)
        if own_end > a:
            self._collect(self._ev, a % n, own_end - a, lead + (a - a0), self._ev)
        if cut is not None and cut < end:
            nxt = self._next_table()
            start = max(a, cut)
            if nxt is not None:
                self._collect(nxt, start - cut, end - start, lead + (start - a0), nxt)
            self._pend_covered = end - cut
        self._covered = end - (n if i0 + m >= n else 0)

    def _fill_hits(self, k, bs):
        """A break: the window over the fill's slice map, each slice's hits
        where they sound (reversed slices reversed; a roll's map gives the
        rolled drum's, the loop running on under it the other roles'; a
        rewind gives none), then what follows the drop: the pending section
        from 0, or the loop on from where it resumes."""
        f = self._fill
        idx, retrig = f["idx"], f["retrig"]
        L = self._L
        a0, b = k + L, k + L + bs
        a = max(k, min(a0, f["covered"]))
        f["covered"] = b
        w1 = min(b, len(idx))
        rolled = f["bg_role"]                              # None: every role from the map
        p = a
        while p < w1 and not f["mute_hits"]:
            r = retrig[p]
            q = p + 1
            while q < w1 and retrig[q] == r:
                q += 1
            if r >= 0:
                src0 = int(idx[p])
                rev = q - p > 1 and idx[q - 1] < src0
                tmp, got = [], []
                if rev:                                    # frames src0, src0-1, ...
                    table_hits(self._ev, src0 - (q - p) + 1, src0 + 1, 0, tmp)
                    got = [(p - a0 + (src0 - t), role, v, semis) for t, role, v, semis in tmp]
                else:
                    table_hits(self._ev, src0, src0 + (q - p), p - a0 - src0, got)
                self.hits.extend(h for h in got if rolled is None or h[1] == rolled)
            p = q
        if f["bg"] is not None and w1 > a and not f["mute_hits"]:   # the loop under a roll
            got = []
            self._src_hits(f["bg0"] + a, w1 - a, a - a0, False, got)
            self.hits.extend(h for h in got if h[1] != rolled)
        if b > len(idx):                                   # past the drop
            start = max(a, len(idx))
            if self.pending is not None:
                nxt = self._next_table()
                if nxt is not None:
                    self._collect(nxt, start - len(idx), b - start, start - a0, nxt)
                self._pend_covered = b - len(idx)
            elif self.n:
                self._collect(self._ev, (f["resume"] + start - len(idx)) % self.n, b - start,
                              start - a0, self._ev)
            f["after"] = b - len(idx)

    def block(self, bs, now, ramp):
        """The next bs frames of the section, {stem: (2, bs) float32}, the
        one-shots in "events". Stem on/off is applied by LiveAudio after the
        racks. Empty dict when nothing plays."""
        out = {}
        mk, pc = self.mk, time.perf_counter           # the stages timed, for a stall's line
        self.hits = []
        self.grid_i0, self.grid_lead = None, 0
        self.grid_off = 0
        self.dec.begin(bs)                            # the decay knobs for this block
        bar_f = 4 * self.beat_frames
        breaking = self.fill_armed or self._fill is not None
        crossed, self._bar_crossed = self._bar_crossed, False
        if self._replace is not None and self.stems is not None and crossed \
                and not breaking and self.pending is None:
            stems, events, table, starts = self._replace
            self._replace = None
            if next(iter(stems.values())).shape[1] == self.n:
                self.stems, self.events, self._ev = stems, events, table
                self.dec.tables = starts
                self.replaced = True
        if self.pending is not None and (self.stems is None or (self.pos == 0 and not breaking)):
            wait = self.waiting_for()
            if wait is None or now + self.out_lat + bs / self.sr >= wait:   # a timed start: not yet
                self._swap(now, bs)
                mk(("section: swap", pc()))
        # a bar in output frames, for the decay echo's time
        self.dec.bar = 4.0 * self.beat_frames / self.rate if self.stems is not None else 0.0
        if self._fill is not None:
            self._rep_anchor, self._heard = None, None   # a break wins; a held repeat re-anchors after
            on_beat = self._fill_block(out, bs)
            mk(("section: break", pc()))
        elif self.stems is not None:
            lead = min(self._lead, bs)                # a timed start: silence up to it
            self._lead -= lead
            n_out = bs - lead
            r = self.rate
            i0, f0 = self.pos, self._tfrac
            tot = f0 + n_out * r
            m = int(tot)                              # transport frames this block
            self._tfrac = tot - m
            self._L = int(math.ceil(self.lookahead * r))
            self.grid_i0, self.grid_lead = i0, lead
            go = self._grid_offset(i0, m, 0)
            self.grid_off = None if go is None else lead + int(round(max(0.0, go - f0) / r))
            if self._speed_req is not None and self.grid_off is not None:
                self.speed = self._speed_req[0]       # a gear lands on the grid
                self._speed_req = None
            rep = self.repeat
            if rep is not None and self._rep_release is not None:
                # a let-go waiting for the grid: the transport's next line
                # of it at or past this block's start ends the hold here
                # (a block early at the most, a few ms)
                step = max(1, int(round(bar_f * self._rep_release)))
                g = -(-i0 // step) * step
                if g < i0 + max(1, m) or (self.n and i0 + m >= self.n):
                    self.repeat, self._rep_release, rep = None, None, None
            tj = i0 + f0 + np.arange(n_out) * r       # the transport under each output frame
            H, gain = self._head(tj, r)
            P = tj if H is None else H
            if rep is not None:                       # a hold: the cells, not the transport
                self._resume = True
            else:
                self._rep_anchor = None
            if H is None and rep is None and self._resume and n_out > 1:
                self._resume = False                  # just let go: no click on the way back
                f = min(n_out, int(0.002 * self.sr))
                if f > 1:
                    gain = np.ones(n_out, np.float32)
                    gain[:f] = np.linspace(0.0, 1.0, f, dtype=np.float32)
            self._render(out, P, rep, lead, gain)
            mk(("section: render", pc()))
            if self._echo is not None and self._echo["on"]:   # an echo out's tail rings on
                self._echo_block(out, bs, lead)
            last = int(math.floor(P[-1])) if n_out else i0
            if rep is not None:
                idx, _g, self._rep_info = self._rep_map(np.array([last]), rep)
                self._heard = int(idx[0])
            else:
                self._heard = last % self.n if H is not None else None
            if self._ev is not None:
                if H is not None:
                    self._head_hits(H, lead)
                    self._covered = i0 + m + self._L - (self.n if i0 + m >= self.n else 0)
                else:
                    if rep is not None:
                        self._repeat_hits(i0, m, lead, rep)
                    else:
                        self._loop_hits(i0, m, lead, breaking, bar_f)
                    self._scale_hits(lead, f0, r)
            if H is None:
                self._hcov = None
            mk(("section: hits", pc()))
            if self.frag.sounding or self.frag._req:
                duck = self.frag.block(self.stems, self.n, 4 * self.beat_frames, i0 + f0, r,
                                       self.locked, out, bs,   # the bar after a swap
                                       self.dec.gain if self.dec.on else None)
                if duck > 0.5:
                    self.hits = []
                mk(("section: fragments", pc()))
            self.pos = (i0 + m) % self.n
            # the loop's start on the clock, from this block: the picture's
            # bar follows the transport, a nudge included
            self.loop_t0 = now + lead / self.sr - (i0 + f0) / (self.sr * r)
            if i0 + m >= self.n:                      # wrapped inside this block
                self.loop_t0 += self.n / (self.sr * r)
            # a bar boundary inside this block: a pending section comes in
            # at the next block (5 ms off at most), its position on the bar;
            # a replace too, the loop going on
            if bar_f and (i0 // bar_f) != ((i0 + m) // bar_f):
                self._bar_crossed = True
                if self.pending is not None and not breaking:
                    self.pos, self._tfrac = 0, 0.0    # so the swap lands on the bar
            on_beat = (i0 // self.beat_frames) != ((i0 + m) // self.beat_frames) \
                if self.beat_frames else True
            # an armed break waits for the phrase's last bar, then starts on
            # the next beat: from the next block, to the phrase's end
            if self.fill_armed and on_beat and self.beat_frames                     and self.pos >= self.phrase_end(self.pos) - bar_f:
                self._fill_start(self.pos)
        else:
            on_beat = True
        o = self.grid_off                             # the grid: one-shots and bursts start there
        if o is not None:
            if self.shot_queue:
                q, self.shot_queue = self.shot_queue, []
                self.shots.extend((c, -o) for c in q)
            if self.burst_queue:
                q, self.burst_queue = self.burst_queue, []
                self.bursts.extend((c, -o) for c, _k in q)
                self.burst_fired = (q[-1][1], now + o / self.sr)
        if self.shots:
            ev = out.get("events")
            ev = np.zeros((2, bs), np.float32) if ev is None else ev.copy()
            _, self.shots = self._sum_clips(self.shots, bs, ev, self.dec.clip("events"))
            out["events"] = ev
        if self.bursts:
            out["burst"], self.bursts = self._sum_clips(self.bursts, bs)
        if self.dec.throws:                           # the samples the decay echo took in this block
            self._throw()
        if self.dec_echo.on:                          # ...and the echoes ringing
            self.dec_echo.mix(out, bs)
        return out

    def _throw(self):
        """The blips Decay threw while this block was read (gacha_fx's
        decay echo) into their echoes: cut from the stems as they sound,
        pitched by the read's speed where the varispeed is heard."""
        rate = 1.0
        if not (self.locked and self._head_mode != "brake"):
            rate = self.rate * (self._head_rate if self._head_mode in ("half", "double") else 1.0)
        throws, self.dec.throws = self.dec.throws, []
        for name, row, k, dj, bars in throws:
            data = self.stems.get(name) if self.stems is not None else None
            self.dec_echo.throw(self.dec, name, data, self.n, row, k, dj, bars, rate)

    def _fill_block(self, out, bs):
        """One block of the break into `out`; `pos` follows the slice that
        sounds, so the picture glitches with it. At the end: the pending
        section, or the loop on from the bar. Returns whether a beat passed.
        The break runs at the transport's rate (varispeed, its slices are
        too short for the stretch); no head over it."""
        f = self._fill
        idx, gain, k, end = f["idx"], f["gain"], f["k"], f["end"]
        r, f0 = self.rate, self._tfrac
        tot = f0 + bs * r
        m = int(tot)                              # transport frames this block
        self._tfrac = tot - m
        self._L = int(math.ceil(self.lookahead * r))
        self._head_mode, self._head_rate, self._hcov = None, 1.0, None
        self.grid_i0 = end - (len(idx) - k)       # the break keeps the bar's grid
        if self._ev is not None:
            self._fill_hits(k, m)
            self._scale_hits(0, f0, r)
        mt = min(m, len(idx) - k)
        go = self._grid_offset(self.grid_i0, mt, 0)
        self.grid_off = None if go is None else int(round(max(0.0, go - f0) / r))
        P = k + f0 + np.arange(bs) * r
        mo = int(np.count_nonzero(P < len(idx)))  # output frames before the fill's end
        if mo:
            lo = np.floor(P[:mo]).astype(np.int64)
            fr = (P[:mo] - lo).astype(np.float32)
            hi = np.minimum(lo + 1, len(idx) - 1)
            g_lo, g_hi = gain[lo] * (1.0 - fr), gain[hi] * fr
            sl, sh = idx[lo], idx[hi]
        bg, rolled = f["bg"], f["rolled"]
        if mo and bg is not None:
            bl, bh = bg[lo], bg[hi]
        for name, data in self.stems.items():
            blk = np.zeros((2, bs), np.float32)
            if mo:
                if bg is not None and name not in rolled:   # the loop on, under a roll
                    seg, src = data[:, bl] * (1.0 - fr) + data[:, bh] * fr, bl
                else:
                    seg, src = data[:, sl] * g_lo + data[:, sh] * g_hi, sl
                dg = self.dec.gain(name, src)         # the decay, of the slice's own frames
                blk[:, :mo] = seg if dg is None else seg * dg
            out[name] = blk
        e = self._echo
        if e is not None:                         # an echo out: its tail from the cut on
            if not e["on"] and k + m > e["at"]:
                e["on"] = True
                self._echo_block(out, bs, min(bs, int(round(max(0.0, e["at"] - k - f0) / r))))
            elif e["on"]:
                self._echo_block(out, bs, 0)
        if f["riser"] is not None:                # the freeze's climb, LiveAudio applies it
            on_n = len(idx) - f["gap_n"]
            self.riser = (min(1.0, k / max(1, on_n)), f["riser"]) if k < on_n else None
        if self.frag.sounding or self.frag._req:  # the fragments over the break too
            duck = self.frag.block(self.stems, self.n, 4 * self.beat_frames, self.grid_i0 + f0,
                                   r, False, out, bs, self.dec.gain if self.dec.on else None)
            if duck > 0.5:
                self.hits = []
        if self._ola:                             # the stretch, if it was on, starts over after
            self._ola, self._ola_on = {}, False
        swell = f["swell"]
        ko = f["ko"]                              # output frames into the break
        sk0 = int(round(f["swell_k0"] / r))       # the swell's start, in output frames
        if swell is not None and ko + bs > sk0:   # the swell, under A/B like the stems
            a = max(0, ko - sk0)
            b = min(swell.shape[1], ko + bs - sk0)
            if b > a:
                ev = out.get("events")
                ev = np.zeros((2, bs), np.float32) if ev is None else ev
                o = max(0, sk0 - ko)
                ev[:, o:o + b - a] += swell[:, a:b]
                out["events"] = ev
        f["ko"] = ko + bs
        on_beat = (k // self.beat_frames) != ((k + mt) // self.beat_frames)
        if k + m < len(idx):
            f["k"] = k + m
            if mo:
                if bg is not None:                    # the picture follows the music
                    self.pos = int(bl[-1])
                elif g_lo[-1] + g_hi[-1] > 0:
                    self.pos = int(sl[-1])
        else:                                         # done: the drop
            self._fill = None
            self.riser = None
            self.pos = f["resume"] % self.n           # the bar, or bar 1 after a rewind
            self._bar_crossed = True                  # the one: a replace lands here
            self._covered = self.pos + f["after"]
            if self.pending is not None:
                self._swap()
                self.dropped = True
            else:
                if self.pos == 0:
                    self.loop_t0 = time.monotonic()
                if f["kind"] == "rewind":             # the same section again: a drop all the same
                    self.dropped = True
            on_beat = True
        return on_beat

    def _echo_block(self, out, bs, off):
        """An echo out's tail into `out` from `off` frames into the block:
        the delay rings (one per stem, the slice before the cut) read out
        and written back a round later at ECHO_FB, averaged two taps per
        round so every repeat comes back darker, until the repeats have
        rung out (ECHO_REPEATS rounds)."""
        e = self._echo
        m = bs - off
        if e is None or m <= 0:
            return
        D, p = e["D"], e["pos"]
        i = (p + np.arange(m)) % D
        for name, ring in e["rings"].items():
            y = ring[:, i]
            blk = out.get(name)
            if blk is None:
                blk = out[name] = np.zeros((2, bs), np.float32)
            blk[:, off:] += y
            prev = e["prev"][name]
            w = np.empty_like(y)
            w[:, 0] = 0.5 * (y[:, 0] + prev)
            w[:, 1:] = 0.5 * (y[:, 1:] + y[:, :-1])
            e["prev"][name] = y[:, -1].copy()
            ring[:, i] = w * e["fb"]
        e["pos"] = (p + m) % D
        e["left"] -= m
        if e["left"] <= 0:
            self._echo = None

    @staticmethod
    def _sum_clips(clips, bs, blk=None, dg=None):
        """Mix the next `bs` frames of every (clip, played) into one (2, bs)
        block (`blk`, added into, or a new one); played < 0 is a clip that
        starts that many frames into the block. `dg`: the decay of the
        channel they go into (Decay.clip), each clip from its own start.
        Returns the block and the clips still sounding."""
        if blk is None:
            blk = np.zeros((2, bs), np.float32)
        keep = []
        for clip, k in clips:
            o, k = max(0, -k), max(0, k)
            n = min(bs - o, clip.shape[1] - k)
            if n > 0:
                blk[:, o:o + n] += clip[:, k:k + n] if dg is None else clip[:, k:k + n] * dg(k, n)
            if k + n < clip.shape[1]:
                keep.append((clip, k + n))
        return blk, keep


class SongPlayer:
    """A generated song into the live mix: its stems file (8 channels, next
    to the wav) or, failing that, the mix as the "layers" stem. Loaded and
    resampled on a thread; play/pause/stop/seek from the GUI thread, block()
    from the audio thread. The racks' decay (`dec`, the module note) cuts
    its stems too, from the starts in its event timeline (set_events; the
    drums one stem, every hit of the kit a start), not the mix alone."""

    STEMS = STEM_CHANNELS

    def __init__(self, sr, on):
        self.sr = int(sr)
        self.on = on                          # shared with SectionPlayer
        self.stems = None                     # {stem: (2, n) float32 at sr}
        self.n = 0
        self.pos = 0
        self.state = "stopped"                # loading / playing / paused / stopped
        self.path = None
        self.error = None
        self.ended = False
        self.has_stems = False
        self._gen = 0
        self._want_play = False
        self._ev = None                       # drum_table of the render: the MIDI out
        self.bpm = None                       # its tempo, for the root notes' length
        self.lookahead = 0
        self.hits = []
        self.dec = Decay(self.sr)             # the decay: LiveAudio sets its values
        self.dec_echo = DecayEcho(self.sr)    # ...and the decay echo's repeats

    def set_events(self, events, style=None, bpm=None, roots=None, sub=None):
        """The render's event timeline (its meta's `events`), for the MIDI
        out; its drum style and tempo (the meta's `style` and `bpm`), its
        sections' keys ([(start_s, end_s, name, mode)]) for the style
        voicing and the sub bass's note per bar ({bar: name}, the meta's
        `sub_notes`) for the root rows."""
        self.bpm = float(bpm) if bpm else None
        end = max((float(sp[1]) for sp in roots or ()), default=0.0)
        self._ev = drum_table(events, self.sr, style, bpm, roots, end or None, None, sub)
        self.dec.tables = onset_tables(None, events, self.sr, self.STEMS)

    def load(self, path, play=True):
        self._gen += 1
        self.state, self.stems, self.pos, self.n = "loading", None, 0, 0
        self.ended, self.error, self.path = False, None, str(path)
        self._want_play = play
        threading.Thread(target=self._load, args=(str(path), self._gen),
                         daemon=True, name="gacha-song").start()

    def _load(self, path, gen):
        try:
            p = Path(path)
            stems_file = p.with_name(p.stem + "_stems.flac")
            if stems_file.is_file():
                data, fsr = sf.read(str(stems_file), dtype="float32", always_2d=True)
                raw = {name: data[:, 2 * i:2 * i + 2] for i, name in enumerate(self.STEMS)
                       if data.shape[1] >= 2 * i + 2}
                has = True
            else:
                data, fsr = sf.read(str(p), dtype="float32", always_2d=True)
                if data.shape[1] == 1:
                    data = np.repeat(data, 2, axis=1)
                raw, has = {"layers": data[:, :2]}, False
            stems = {}
            for name, d in raw.items():
                if fsr != self.sr:
                    g = math.gcd(self.sr, int(fsr))
                    d = resample_poly(d, self.sr // g, int(fsr) // g, axis=0)
                stems[name] = np.ascontiguousarray(d.T.astype(np.float32))
        except Exception as e:
            if gen == self._gen:
                self.error, self.state = str(e), "stopped"
            return
        if gen != self._gen:                  # another load came in meanwhile
            return
        self.n = next(iter(stems.values())).shape[1]
        self.pos = 0
        self.has_stems = has
        self.stems = stems
        self.state = "playing" if self._want_play else "paused"

    @property
    def loaded(self):
        return self.stems is not None

    def play(self):
        if self.stems is None:
            self._want_play = True
            return
        if self.ended or self.pos >= self.n:
            self.pos, self.ended = 0, False
        self.state = "playing"

    def pause(self):
        if self.state == "playing":
            self.state = "paused"
        else:
            self._want_play = False

    def stop(self):
        self.state = "stopped" if self.stems is not None else self.state
        self._want_play = False
        self.pos = 0

    def seek_ms(self, ms):
        self.pos = max(0, min(self.n, int(ms / 1000.0 * self.sr)))
        self.ended = False

    def position_ms(self):
        return self.pos / self.sr * 1000.0

    def duration_ms(self):
        return self.n / self.sr * 1000.0

    def block(self, bs):
        """{stem: (2, bs)} for the next block, or None when not playing."""
        self.hits = []
        if self.state != "playing" or self.stems is None:
            if self.dec_echo.on or self.dec.busy:     # paused or stopped: no echo left hanging
                self.dec_echo.clear()
                self.dec.free()
            return None
        i0 = self.pos
        end = min(self.n, i0 + bs)
        if self._ev is not None:
            a = i0 + self.lookahead
            table_hits(self._ev, a, min(self.n, a + bs), -a, self.hits)
        out = {}
        self.dec.begin(bs)
        self.dec.bar = 240.0 / self.bpm * self.sr if self.bpm else 0.0   # the decay echo's bar
        run = (i0, end - i0) if self.dec.on and self.has_stems and end > i0 else None
        for name, data in self.stems.items():
            blk = np.zeros((2, bs), np.float32)
            dg = self.dec.gain(name, None, run, 0) if run is not None else None
            blk[:, : end - i0] = data[:, i0:end] if dg is None else data[:, i0:end] * dg
            out[name] = blk
        if self.dec.throws:                           # the decay echo, as the section player's
            throws, self.dec.throws = self.dec.throws, []
            for name, row, k, dj, bars in throws:
                self.dec_echo.throw(self.dec, name, self.stems.get(name), 0, row, k, dj, bars)
        if self.dec_echo.on:
            self.dec_echo.mix(out, bs)
        self.pos = end
        if end >= self.n:
            self.state, self.ended = "stopped", True
        return out


class LiveAudio:
    """The through path, on its own thread. Attributes read from any thread:
    running, error, and the stats. Set from any thread: the racks' amounts,
    on, gain, mute, ab, beat_s, delay_ms; song and player have their own
    control methods."""

    def __init__(self, in_name, out_name, block=256, sr=SR, exclusive=True, api=None):
        self.in_name, self.out_name = (in_name or None), out_name   # no input: output only
        self.block, self.sr = int(block), int(sr)
        self.exclusive = bool(exclusive)     # Windows: WASAPI exclusive first
        self.api = api                       # host API name, None = the best present
        self.mode = ""                       # how the devices were opened, for the status
        self.n_in, self.n_out = 0, 2         # channels open (_open_streams): 0 to 6 in, 2 or 4 out
        # the input pairs (IN_MIX): each (on, volume, takes, tape); the GUI
        # writes the whole tuple, _inputs() ramps to it
        self.in_mix = IN_MIX
        self.in_peaks = ()                   # each open pair's peak as it comes in, 0..1
        # outputs 3 and 4, when the device has them: the sources each one
        # carries (AUX_SOURCES), and whether those leave outputs 1-2 for it
        self.aux = ((), ())
        self.aux_only = (False, False)
        self.aux_peak = (0.0, 0.0)           # their last block's peaks
        self.aux_gain = (1.0, 1.0)           # their own volumes, under the main one (ramped)
        # the bursts' own volume (SectionPlayer.fire(now=True)), a gain on
        # them before they join the events stem into its rack (ramped)
        self.burst_gain = 1.0
        # the level meters (METERS): the window asks for them while its
        # mixer is in view (`meters`); nothing is measured otherwise
        self.meters = False
        self.levels = (0.0,) * len(METERS)   # each one's peak, falling METER_FALL_DB a second
        self._lv = None                      # name -> the level reached, while they run
        self._aux_key = None                 # (aux, aux_only, n_out) the plan below was made from
        self._aux_of, self._aux_moved = {}, frozenset()
        self._aux_lim = self._aux_limiters()
        # the outputs' EQ (OUT_EQ; gacha_fx.Eq, three bands each, dB, flat at
        # 0): the main pair's after the inserts and before its volume and
        # its limiter, outputs 3 and 4's before their own limiters and on
        # the main pair's copy when they carry it
        self.out_eq = {name: {k: 0.0 for k, *_ in EQ_BANDS} for name in OUT_EQ}
        # ...and the inputs' (IN_EQ): each pair's as it comes in, before its
        # volume, so it is in what is heard, in the takes and in the
        # analysis alike; the radio's at its own level, before it joins the
        # tape's mix
        self.in_eq = {name: {k: 0.0 for k, *_ in EQ_BANDS} for name in IN_EQ}
        self._out_eqs()
        self.racks = {ch: Rack(self.sr) for ch in ALL_CHANNELS}   # live in, 4 stems, 7 voices
        # the settings the GUI fills, this process's own copies by name (the
        # GUI's process has others): the effects' (gacha_fx.FX_SET), the
        # fragments' (gacha_frag.FRAGMENTS), the freeze's (gacha_freeze.FREEZE)
        self.fx_set, self.frag_set, self.freeze_set = FX_SET, FRAGMENTS, FREEZE
        self.moves = None                    # auto fx moves (gacha_fx.Gestures), set_moves()
        self._dec_moves = None               # ...those on a decay, read ahead of the players
        self.move_values = {}                # knob id -> a move's amount now, for the GUI's grid
        self._moved = set()                  # the racks with moves on them
        # auto fx m:c (set_mc_moves): the box's CCs and retrigs on the loop
        self.mc_moves = None                 # (rows, bars, restore) running
        self._mc_next = None                 # the same armed for the next section to go live
        self._mc_st = None                   # [rows, swaps, loop count, last i0, sent keys]
        self._mc_rt = set()                  # channels with a retrig of ours on
        self.mc_values = {}                  # "channel_cc" -> the tab value auto fx m:c holds now
        self.mc_retrigs = []                 # channels with a retrig of ours on, for the tab
        self.beat_s = 0.5                    # the delays follow this
        self.gain = 1.0
        self.mute = False
        self.delay_ms = 0.0                  # sync: hold the sound back this much
        self.ab = 0.0                        # 0 = tape through only, 1 = section only
        self.hold_tape = False               # the pedal leaves the tape's sound whole
                                             # (the webcam on B has none to bring in)
        self.player = SectionPlayer(self.sr)
        self.on = self.player.on             # stems audible, for section and song alike:
        self.stem_in = dict(self.on)         # each stem's own switch (the M button)...
        self.stem_solo = set()               # ...and the solos: the others out while any is
        self.song = SongPlayer(self.sr, self.on)
        self.loop = LoopPlayer(self.sr)      # a file looped on the clock's bar (gacha_loop)
        self.radio = RadioStream(self.sr)    # a station into the input's place (gacha_radio)
        # the drum voices: in or out, and soloed (then every other voice is
        # out); set through switch(), which lands them on the grid
        self.voice_on = {v: True for v in VOICES}
        # the drum pads (pad_hit): hits waiting for the grid, the samples
        # sounding per voice, the notes for the MIDI out this block
        self.pad_queue = []                   # [(role, clip (2, n) | None, vel)]
        self.pad_shots = {}                   # role -> [(clip, played)]
        self.pad_hits = []                    # [(block offset, role, vel)]
        self.voice_solo = set()
        self.quant = 0.0                     # the grid, a fraction of a bar (1/8 = eighths); 0 = at once
        self._sw_req = []                    # (kind, key, on) asked, under _sw_lock
        self._sw_lock = threading.Lock()
        self._sw_wait = []                   # ...and waiting for the grid (audio thread)
        self._aud_before = frozenset()
        self._limiter = Limiter(threshold_db=-1.0, release_ms=100.0)
        self.freeze = Freeze(self.sr)        # the master freeze (gacha_freeze): .held from any thread
        self.metro = Metronome(self.sr)      # the metronome (gacha_metro): .on, .note, .anchor, .beat_s
        # the clock's transport without a section (the GUI writes it): a
        # ("start", bar_t0) puts a MIDI Start on that bar (monotonic, as
        # heard), ("stop",) a Stop; the ticks follow the live clock's beat
        # meanwhile (metro.anchor, smoothed: the stamp is coarse on Windows)
        self.clock_cmd = None
        self._clk = None                     # [downbeat in the MIDI time base, beat_s, anchor]
        self.inserts = None                  # gacha_vst.InsertChain on the master, or None
        # the drum hits as MIDI notes (see the module note): a gacha_midi.MidiOut
        self.midi_out = None
        self.midi_channel = 10
        self.midi_channels = None            # role -> channel instead (a Model:Cycles), or None
        self.midi_lead_ms = 0.0              # how early a note leaves: the receiver's latency
        self.midi_gate_ms = 50.0             # note on to note off
        self.midi_notes = dict(DRUM_NOTES)   # role -> note, -1 = not sent
        self.midi_drums_only = False         # our own drum voices silent while sending (the sub stays)
        self.midi_follow_mutes = False       # F1, the voice mutes and solos take notes out too;
                                             # off: every hit goes out, the receiver mutes
        self.midi_voicing = False            # the hits' style voicing (gacha_midi.style_offset)
                                             # added to the map's notes
        self.midi_root_oct = {}              # role -> octaves (-5..5) per drum with the voicing on:
                                             # its hits and, on ROOT_ROLES, the root
                                             # notes too
        self.midi_sent = 0
        self.running = False
        self.error = None
        self.ready = threading.Event()       # set once open (or failed)
        self._stop = threading.Event()
        self._thread = None
        self._blocks = deque(maxlen=64)      # (mono float32 block, end time)
        self._lock = threading.Lock()
        self.pre_roll = 12.0                 # s of dry input always kept for takes
        self._pre = deque(maxlen=int(self.pre_roll * self.sr / self.block) + 1)
        self._rec = None                     # [(stereo block, end time)] while recording
        self._rec_req = None                 # pre-roll seconds asked for, once
        self._show = None                    # gacha_showrec.ShowRecorder: the performance to disk
        # stats
        self.in_peak = self.out_peak = 0.0   # last block's peaks, 0..1
        self.load = 0.0                      # DSP time / block time, smoothed
        self.dropped = 0                     # input overflows (blocks lost to late reads)
        self.underruns = 0                   # output underflows (the device starved)
        self.late = 0                        # buffers that started more than a period late
                                             # (the driver's callback stalled: a glitch)
        self.peak = 0.0                      # the worst block of the last second or so
        self.gap_ms = 0.0                    # the longest wait between two buffers, lately
        self.rounds = 0
        self._cb_last = None                 # perf_counter of the last callback's start
        # the other threads of this process keep off the interpreter's lock
        # while the driver's callback runs (between): whether it runs now,
        # the locks of the threads that wait for it to end, and the count
        self._cb_in = False
        self._waiting = deque()              # the locks of the threads waiting for a buffer to end
        self.gate_on = not os.environ.get("GACHA_NO_GATE")   # (a test's switch: as before, nobody waits)
        # how often a thread waited, and how long in all, s; how often a piece
        # of work ran on into a buffer all the same, and how far in all, s
        self.gated = [0, 0.0, 0, 0.0]
        self.gated_by = {}                   # ...those by where the piece began: [how often, s]
        self._passed = {}                    # a thread's ident -> (when it last came through, where)
        self._cb_took = 0.0                  # the last buffer's work, s
        # is it glitching (gacha_glitch): the callbacks' timing against the
        # driver's grid, and the glitch test, a tone in the mix's place with
        # the inputs listened to for it
        self.cad = Cadence(self.sr)
        self.glitch = ToneTest(self.sr, self.block)
        self.watch = LoopWatch(self.sr, self.block)   # outputs 1-2 against a loopback's copy of them:
                                                      # the breaks in the sound itself, the show playing
        # where a buffer's work goes, for the line of a stall that worked
        # (gacha_glitch.Stages, a hunting tool to take out again: its marks
        # are the lines with `mk((`, here and in SectionPlayer.block)
        self._stages = Stages({**{v: f"voice {v}" for v in VOICES},
                               **{s: f"stem {s}" for s in STEM_CHANNELS},
                               "live": "live rack"}, self._stage_inside)
        self.cad.tell = self._stages.told
        self.player.mk = self._stages.mark
        self.player.between = self.between
        # a recording listened to again (gacha_showrec.Replay): its block is
        # added to outputs 1-2 past the master's limiter and the recorder's
        # tap, under the main volume alone, so the master is heard as it
        # was recorded and is never recorded again; a sum of its buses,
        # recorded before that limiter, is held under full scale (its
        # `ceiling`, which leaves a sum that stays under as it is)
        self.replay = Replay(self.sr)
        self.replay.between = self.between   # its reader works between two buffers
        self._audio_tid = None               # the driver's thread, for the collections seen on it
        self.own_core = False                # that thread on a core of its own (claim_core), set from
        self._own_done = None                # any thread: as last asked of the system, by the thread
        self.placed = ""                     # itself, and what that did, in words
        self._gc_t = None                    # a collection running on it: since when
        self.stall = 0.0                    # blocks to hold the next callback for, once: a late
                                             # one made on purpose (the test on only)
        self.stalled = (0, 0.0)              # how many were made, and the use of the last one
        self._test0 = None                   # the counts as the test began
        self._old_switch = None              # the switch interval before start(), callback mode
        self.buffer_ms = 2000.0 * self.block / self.sr
        self.out_latency_ms = 1000.0 * self.block / self.sr   # what is written but not yet heard

    # ------------------------------------------------------------ control
    def switch(self, kind, key, on):
        """A stem ("stem", F1-F4), a stem's solo ("stem_solo"), a drum voice
        ("voice", in or out) or a voice's solo ("solo") switched, from any
        thread: it lands on the next line of the quantize grid while a
        section plays, at once otherwise. The audio gate ramps there, and
        the MIDI out follows from the same frame on."""
        with self._sw_lock:
            self._sw_req.append((kind, key, bool(on)))

    def pad_hit(self, role, clip, vel=1.0):
        """A drum pad (any thread): `clip` ((2, n) float32 at sr, or None
        for the note alone) into voice `role`'s rack on the next line of
        the quantize grid (at once with no section playing), and the
        role's note to the MIDI out then, at `vel` 0..1."""
        self.pad_queue.append((role, clip, max(0.0, min(1.0, float(vel)))))

    def _audible(self):
        """The roles whose hits go out: every role unless the notes follow
        the mutes, then the drums stem in, the voice in, and not soloed out."""
        if not self.midi_follow_mutes:
            return frozenset(VOICES)
        if not self.on.get("drums", True):
            return frozenset()
        solo = self.voice_solo
        return frozenset(v for v in VOICES
                         if self.voice_on.get(v, True) and (not solo or v in solo))

    def _land_switches(self, grid_off):
        """The switches asked for land at `grid_off`, the player's grid line
        in this block (None: none this block, they keep waiting; 0: at
        once). Returns the offset they landed at, or None. What was audible
        before is kept for the hits before that frame."""
        with self._sw_lock:
            if self._sw_req:
                self._sw_wait.extend(self._sw_req)
                self._sw_req = []
        self._derive_stems()
        self._aud_before = self._audible()
        if not self._sw_wait or grid_off is None:
            return None
        for kind, key, on in self._sw_wait:
            if kind == "stem":
                self.stem_in[key] = on
            elif kind == "stem_solo":
                if on:
                    self.stem_solo.add(key)
                else:
                    self.stem_solo.discard(key)
            elif kind == "voice":
                self.voice_on[key] = on
            elif kind == "solo":
                if on:
                    self.voice_solo.add(key)
                else:
                    self.voice_solo.discard(key)
        self._sw_wait = []
        self._derive_stems()
        return int(grid_off)

    def _derive_stems(self):
        """The stems audible (`on`, the dict the players read, kept in
        place) from each one's switch and the solos: in, and not soloed
        out. Every block: the GUI writes the switches and the solos
        straight in at a stream's start."""
        solo = self.stem_solo
        for stem in list(self.on):
            self.on[stem] = bool(self.stem_in.get(stem, True)) and (not solo or stem in solo)

    def start(self):
        """Open the devices. On ASIO the driver drives us: the stream is
        opened and started here, on the calling thread (ASIO drivers are COM
        objects wanting the thread that made them, and its message loop),
        and every buffer arrives in a callback on the driver's thread; the
        blocking read/write layer, which timed out on real drivers (-9987),
        is not used. Other host APIs keep the blocking loop on a thread."""
        self._cb_stream = None
        if sd is not None and self._api_name() == "ASIO":
            try:
                src, snk = self._open(callback=True)
                self._dsp_init()
                # the driver's thread fights the GUI for the GIL on every
                # block: a short switch interval, as the blocking loop sets
                # (process-wide; put back in stop())
                self._old_switch = sys.getswitchinterval()
                sys.setswitchinterval(SWITCH_INTERVAL)
                self._own_done = None                # this stream's thread: placed on its first buffer
                hints = power_hints(True)
                snk.start()
                lat = snk.latency
                self.out_latency_ms = 1000.0 * float(lat[1] if isinstance(lat, tuple) else lat)
                self.buffer_ms = 1000.0 * float(sum(lat) if isinstance(lat, tuple) else lat)
                self._cb_stream = snk
                self.mode += " callback" + (f", {hints}" if hints else "")
                gc.callbacks.append(self._gc_seen)   # a collection on the driver's thread: timed
                self.running = True
            except Exception as e:
                self.error = self._explain(e)
            self.ready.set()
            return
        self._thread = threading.Thread(target=self._run, name="gacha-audio",
                                        daemon=True)
        self._thread.start()

    def _cb_duplex(self, indata, outdata, frames, tinfo, status):
        self._cb_process(indata, outdata, frames, status, tinfo)

    def _cb_out(self, outdata, frames, tinfo, status):
        self._cb_process(None, outdata, frames, status, tinfo)

    def _cb_process(self, indata, outdata, frames, status, tinfo=None):
        """One driver buffer in, one out, on the driver's thread."""
        self._cb_in = True                           # the other threads keep off until it ends (between)
        relay = None
        try:
            relay = getattr(self.midi_out, "hold", None)  # the engine's MIDI relay: its thread
            if relay is not None:                         # woken when this buffer has gone back
                relay(True)
            if self._cb_last is None:                # the driver's thread, named for the logs
                threading.current_thread().name = "gacha-asio"
                thread_no_throttle()                 # and on a performance core, full clocks
                self._audio_tid = threading.get_ident()
                self._own_done = None
            if self.own_core != self._own_done:      # a core of its own, or not: asked of the system
                was, self._own_done = self._own_done, self.own_core   # by the thread itself, when
                if self.own_core or was:             # the tick changes (nothing to undo before)
                    self.placed = claim_core(bool(self.own_core))
            if status:
                if status.input_overflow:
                    self.dropped += 1
                if status.output_underflow:
                    self.underruns += 1
            now = time.monotonic()
            t0 = time.perf_counter()
            # the cadence (gacha_glitch.Cadence): this buffer against the
            # driver's grid. One that started more than a period late, or
            # went back after its period had ended, the driver has played
            # as a gap unless its own margin took it; ASIO reports no
            # underflow flag, so these are the counts to watch
            self._cb_last = t0
            cad = self.cad
            try:
                stamp = tinfo.currentTime if tinfo is not None else None
            except Exception:
                stamp = None
            cad.begin(t0, frames, stamp)
            self.gap_ms = cad.gap_ms
            st = self._stages                        # the buffer's stages, timed, and once it is
            st.begin(t0, *cad.danger(st.DANGER))     # far into its period, the other threads looked at
            mk = st.mark
            made = False
            if self.stall:                           # a late one made on purpose, under the test
                hold, self.stall = float(self.stall), 0.0
                if self.glitch.on:
                    self.watch.excuse()              # the break it makes is not the machine's
                    time.sleep(min(hold, 64.0) * frames / self.sr)
                    made = True
            if indata is None:
                x = np.zeros((2, frames), np.float32)
            else:                                    # (frames, channels): a mono device twice
                x = np.repeat(indata.T, 2, axis=0) if indata.shape[1] == 1 else indata.T
                x = np.ascontiguousarray(x, dtype=np.float32)
            mk(("from the driver", time.perf_counter()))
            if frames != self.block:                 # a driver handing odd sizes
                y = np.zeros((self.n_out, frames), np.float32)
                n = min(frames, self.block)
                xb = np.zeros((x.shape[0], self.block), np.float32)
                xb[:, :n] = x[:, :n]
                y[:, :n] = self._dsp_block(xb, now)[:, :n]
            else:
                y = self._dsp_block(x, now)
            outdata[:] = y.T
            t1 = time.perf_counter()
            mk(("to the driver", t1))
            cad.end(t1)
            self._cb_took = t1 - t0
            if cad.last <= 1.0:
                st.learn()                           # each stage's usual time, from the buffers on time
            else:
                st.late_one()                        # ...and the late ones counted by their processor
            self.late = cad.late
            if made:
                self.stalled = (self.stalled[0] + 1, cad.last)
            r = (t1 - t0) / (frames / self.sr)
            self.load = 0.9 * self.load + 0.1 * r
            self.peak = max(r, self.peak * (1.0 - 4.0 * frames / self.sr))   # ~1/e in 250 ms
            self.rounds += 1
        except Exception as e:                       # never let the driver see one
            self.error = f"audio callback: {e}"
            outdata.fill(0)
        self._cb_in = False                          # the buffer goes back: the threads that waited
        waiting = self._waiting                      # for that (between) are let go, and have the
        while waiting:                               # time to the next one
            try:
                waiting.popleft().release()
            except (IndexError, RuntimeError):
                pass
        if relay is not None:
            try:
                relay(False)
            except Exception as e:                   # (never let the driver see one: it stops the stream)
                self.error = f"audio callback: {e}"

    def between(self, need=0.0003, wait=0.008, fresh=False):
        """For any other thread of this process, before work that keeps the
        interpreter's lock for about `need` seconds: come back when the
        driver's callback is not running and the next one is not due within
        `need`. At once when that is so now; else right after a buffer has
        gone back with that much room left before the next (the one in
        hand, or the one after it when that one ran long: let go into no
        room, the work falls into the next buffer, which runs long in its
        turn, and so on for as long as there is work, forty buffers in a
        row on the M6), `wait` seconds at the longest. `fresh`: the thread
        comes from a wait of its own, not from a piece of work begun here.
        Returns the seconds waited.

        Why: the audio callback needs the lock for every buffer, and at the
        engine's switch interval a thread that wants it asks for it at once
        and spins: two threads then hand it to and fro every few
        instructions, and a buffer of 0.9 ms takes 4 or 5 (a snapshot built,
        a section handed over, the recording's writer, in the glitch log's
        `the other threads:` of 2026-12-07; a click when one went past the
        driver's margin). A buffer takes a third of its period: the rest
        is theirs. Work longer than that gap is cut in pieces, each begun
        here (Fragments.prepare), or overlaps the next buffer as before.
        Nothing to keep clear of with no callback running (no stream, or
        the blocking loop)."""
        t = self._cb_last
        if t is None or not self.gate_on:
            return 0.0
        period = (self.cad.host or self.block) / self.sr
        t_in = now = time.perf_counter()
        me = threading.get_ident()
        was = self._passed.get(me)
        if was is not None and not fresh and was[0] < t and now - t < 2.0 * period:
            # the piece begun at the last pass ran on into a buffer (the one in
            # hand, or one that came and went meanwhile): counted, and told in
            # that buffer's line if it stalls (gacha_glitch.INTO, the hunt's)
            into = now - t if self._cb_in else min(now - t, self._cb_took)
            g = self.gated
            g[2] += 1
            g[3] += into
            by = self.gated_by.get(was[1])
            if by is None:
                by = self.gated_by[was[1]] = [0, 0.0]
            by[0] += 1
            by[1] += into
            INTO.append((t, me, into, was[1]))
        if need > 0.5 * period:                      # longer than the gap whatever is done: begun
            need = 0.5 * period                      # as a buffer goes back, the best there is
        while True:
            since = now - self._cb_last
            if since > 2.0 * period:                 # no buffer is being asked for
                break
            if not self._cb_in and since + need < period:
                break                                # in the gap, with room
            left = wait - (now - t_in)
            if left < 0.001:                         # the audio thread leaves no room: as before
                break
            lock = threading.Lock()
            lock.acquire()
            self._waiting.append(lock)
            lock.acquire(True, left)                 # let go by the callback as it ends
            now = time.perf_counter()
        f = sys._getframe(1)
        self._passed[me] = (now, f"{f.f_code.co_name}:{f.f_lineno}")
        if now == t_in:
            return 0.0
        self.gated[0] += 1
        self.gated[1] += now - t_in
        return now - t_in

    def _api_name(self):
        try:
            return sd.query_hostapis(_hostapi(self.api))["name"]
        except Exception:
            return ""

    @staticmethod
    def _explain(e):
        msg = str(e)
        low = msg.lower()
        if "unavailable" in low or "busy" in low:
            msg += (" (in use by PipeWire or another app? the 'pipewire' or "
                    "'default' device is shared)")
        if "-9999" in msg or "unanticipated" in low:
            msg += (" (the ASIO driver refused: is it open in another app or in its "
                    "control panel? set the interface to 48 kHz there, or pick the "
                    "WASAPI driver)")
        return msg

    def _set_sr(self, sr):
        """Run at another rate than asked (an ASIO interface locked to 44.1
        kHz): the racks, the players and the limiter are rebuilt for it, the
        knob values kept. Sections and songs are resampled to `self.sr`."""
        sr = int(sr)
        if sr == self.sr:
            return
        old_racks = self.racks
        self.sr = sr
        self.racks = {ch: Rack(sr) for ch in ALL_CHANNELS}
        self._moved = set()                           # the new racks carry no moves yet
        for ch, r in self.racks.items():
            r.amounts.update(old_racks[ch].amounts)
            r.vol = old_racks[ch].vol
            r.eq.update(old_racks[ch].eq)
        old_player = self.player
        self.player = SectionPlayer(sr)
        self.player.mk = self._stages.mark
        self.player.between = self.between
        self.player.on = self.on
        self.player.gap = old_player.gap
        self.song = SongPlayer(sr, self.on)
        self.loop = LoopPlayer(sr)                    # the window loads its loop again, at this rate
        self.radio.set_sr(sr)                         # the station on: decoded again, at this rate
        self.replay.close()                           # a recording listened to: asked for again, at
        self.replay = Replay(sr)                      # this rate, by the window
        self.replay.between = self.between
        self._limiter = Limiter(threshold_db=-1.0, release_ms=100.0)
        self._aux_lim = self._aux_limiters()
        self._out_eqs()                               # the same gains (out_eq), filters at this rate
        limit, level, watching = self.cad.limit, self.glitch.level, self.watch.on
        self.cad = Cadence(sr)
        self.cad.tell = self._stages.told
        self.glitch = ToneTest(sr, self.block)
        self.watch = LoopWatch(sr, self.block)
        self.cad.limit, self.glitch.level, self.watch.on = limit, level, watching
        self.buffer_ms = 2000.0 * self.block / sr
        self.out_latency_ms = 1000.0 * self.block / sr

    def _out_eqs(self):
        """The outputs' EQs for this rate, on the gains of out_eq: the main
        pair's (stereo), and for each of outputs 3 and 4 two of one channel
        that share the output's gains, one for what its limiter carries and
        one for the main pair's copy, which goes round that limiter."""
        g = self.out_eq
        self._eq_main = Eq(self.sr, g["main"])
        self._eq_aux = tuple(Eq(self.sr, g[n], channels=1) for n in OUT_EQ[1:])
        self._eq_copy = tuple(Eq(self.sr, g[n], channels=1) for n in OUT_EQ[1:])
        # the inputs' with them (in_eq): a pair each, then the radio
        self._eq_in = tuple(Eq(self.sr, self.in_eq[n]) for n in IN_EQ[:IN_PAIRS])
        self._eq_radio = Eq(self.sr, self.in_eq[IN_EQ[IN_PAIRS]])

    @staticmethod
    def _aux_limiters():
        """Outputs 3 and 4 each have the master's limiter to themselves: a
        sub on one does not duck what the other carries."""
        return tuple(Limiter(threshold_db=-1.0, release_ms=100.0) for _ in range(2))

    def stop(self):
        self._stop.set()
        self.radio.stop()                            # the station's ffmpeg goes with the stream
        self.show_rec_stop()                         # a recording running: its files closed
        self.replay.close()                          # ...and one listened to: its files let go
        st = getattr(self, "_cb_stream", None)
        if st is not None:                           # ASIO: same thread as start()
            self._cb_stream = None
            for op in (st.stop, st.close):
                try:
                    op()
                except Exception:
                    pass
            if self._gc_seen in gc.callbacks:
                gc.callbacks.remove(self._gc_seen)
            if self._old_switch is not None:
                sys.setswitchinterval(self._old_switch)
                self._old_switch = None
                power_hints(False)
        if self._thread is not None:
            self._thread.join(3.0)
        self.running = False

    def drain(self):
        """[(mono float32 block, monotonic end time)] captured since the
        last call, oldest first, for the analyzer."""
        with self._lock:
            items = list(self._blocks)
            self._blocks.clear()
        return items

    def record_start(self, pre_roll_s):
        """Start collecting the dry input, beginning `pre_roll_s` seconds
        ago (as far as kept). The audio thread picks it up on its next block."""
        self._rec_req = min(float(pre_roll_s), self.pre_roll)

    def record_stop(self):
        """Stop and return [(stereo (2, bs) float32 block, monotonic end
        time)] oldest first; [] if nothing was recording."""
        with self._lock:
            blocks, self._rec = self._rec, None
            self._rec_req = None
        return blocks or []

    def show_rec_start(self, folder):
        """Record the performance into `folder` (gacha_showrec): the
        master and the five buses from the next block on. Returns an error
        text, or None."""
        if self._show is not None:
            return "already recording"
        try:
            rec = ShowRecorder(folder, self.sr)
            rec.between = self.between               # its writer works between two buffers
            self._show = rec
        except Exception as e:
            return str(e)
        return None

    def show_rec_stop(self):
        """Stop the performance recording, its files closed; returns
        ShowRecorder.close()'s dict, None if nothing was recording."""
        rec, self._show = self._show, None
        return None if rec is None else rec.close()

    def show_rec_state(self):
        rec = self._show
        return None if rec is None else rec.state()

    def ping(self):
        """Arm the round-trip test: the next block puts a short 1 kHz burst
        on the output, and the input is watched for a second for it to come
        back through a cable (output -> input). The result lands in
        `ping_result`: {"ok", "ms", "frames", "msg"}."""
        self.ping_result = None
        self._ping = {"state": "armed", "pos": 0, "buf": []}

    def _ping_finish(self, pg):
        """Where did the burst come back? Cross-correlation against the
        template, per channel, the stronger one wins. The capture began one
        block after the block that carried the burst's start."""
        bs, sr = self.block, self.sr
        cap = np.concatenate(pg["buf"], axis=1)             # (2, n)
        tpl = self._ping_tpl
        best = None
        for ch in range(cap.shape[0]):
            corr = np.correlate(cap[ch], tpl, "valid")
            if not corr.size:
                continue
            a = np.abs(corr)
            idx = int(a.argmax())          # the one copy: the input is muted meanwhile
            peak = float(a[idx])
            floor = float(np.median(a)) + 1e-9
            if best is None or peak / floor > best[0]:
                best = (peak / floor, idx, peak)
        if best is None or best[0] < 12.0 or best[2] < 1e-3:
            self.ping_result = {"ok": False, "ms": None, "frames": None,
                                "msg": "no burst came back: loop an output into the "
                                       "live input with a cable, and turn its level up"}
            return
        frames = bs + best[1]
        self.ping_result = {"ok": True, "frames": frames, "ms": 1000.0 * frames / sr,
                            "msg": f"round trip {1000.0 * frames / sr:.1f} ms "
                                   f"({frames} frames at {sr} Hz, block {bs})"}

    def _stage_inside(self, name):
        """For a stall's line (gacha_glitch.Stages): what in the stage
        `name` took the longest, (what, seconds); a rack's slowest effect
        of its last block. None for a stage that is no rack's."""
        r = self.racks.get(name)
        return None if r is None else r.took

    def _gc_seen(self, phase, info):
        """gc.callbacks: a collection that runs on the driver's thread is
        timed into the buffer in hand (Stages.gc), to be named in a stall's
        line; the other threads' are not this thread's time, but they
        keep the interpreter's lock as long: noted for a stall that falls
        on one (gacha_glitch.COLLECTING, said by other_threads)."""
        tid = threading.get_ident()
        if tid != self._audio_tid:
            if phase == "start":
                COLLECTING[tid] = (info.get("generation", 0), time.perf_counter())
            else:
                COLLECTING.pop(tid, None)
            return
        if phase == "start":
            self._gc_t = time.perf_counter()
        elif self._gc_t is not None:
            st = self._stages
            st.gc += time.perf_counter() - self._gc_t
            st.gc_gen = info.get("generation", 0)
            self._gc_t = None

    def stats(self):
        cad = self.cad
        return {"in_peak": self.in_peak, "out_peak": self.out_peak,
                "in_peaks": self.in_peaks, "aux_peak": self.aux_peak,
                "levels": self.levels,
                "n_in": self.n_in, "n_out": self.n_out,
                "over": cad.over, "use": cad.use, "host": cad.host, "limit": cad.limit,
                "stalls": cad.stalls(),              # each told by what made it: waited, held, worked
                "cores": self._stages.cores(),       # the buffers by the processor they ran on
                "placed": self.placed,               # the audio thread's own core, when it has one
                "gate": list(self.gated), "gate_by": {k: list(v) for k, v in self.gated_by.items()},            # the other threads' waits for a buffer to end
                "loop": self.watch.snapshot(),
                "load": self.load, "peak": self.peak, "gap_ms": self.gap_ms,
                "dropped": self.dropped, "late": self.late,
                "underruns": self.underruns, "buffer_ms": self.buffer_ms,
                "delay_ms": float(self.delay_ms), "mode": self.mode}

    def set_margin(self, limit):
        """The driver's margin, in periods (gacha_glitch.Cadence.limit):
        from here on `late` counts the stalls past it. A glitch test
        running starts its counts again, so the stalls made to measure the
        margin, and those counted against the old one, are not in its
        verdict; the tone and the input it is heard on stay."""
        self.cad.limit = max(1.0, float(limit))
        if self._test0 is not None and (self.glitch.on or self.glitch.active):
            self.cad.mark()
            self.glitch.glitches = 0
            self._test0 = {"t": time.monotonic(), "late": self.late, "over": self.cad.over,
                           "xruns": self.dropped + self.underruns}

    def test_state(self):
        """The glitch test as it stands, for the window; None while it is
        off. The counts are since it began: `over` the stalls the timing
        saw (gacha_glitch.Cadence; `timed` False where no driver calls us
        and only the xruns speak) and `late` those past the driver's
        margin `limit`, `use` the busiest buffer as a share of its period,
        `gap_ms` the longest wait, `xruns` what the driver itself
        reported; `heard` the input the tone comes back on (1-based, None:
        on none) with `glitches` counted there and its `level`; `inputs`
        how many are open; `stalled` (how many stalls were made on
        purpose, the use of the last)."""
        gt, b = self.glitch, self._test0
        if b is None or not (gt.on or gt.active):
            return None
        cad = self.cad
        return {"secs": time.monotonic() - b["t"], "late": self.late - b["late"],
                "over": cad.over - b["over"], "use": cad.use_max, "gap_ms": cad.gap_max,
                "timed": bool(cad.host), "host": cad.host, "limit": cad.limit,
                "stalled": self.stalled,
                "xruns": self.dropped + self.underruns - b["xruns"],
                "heard": None if gt.ch is None else gt.ch + 1, "glitches": gt.glitches,
                "level": gt.level_in, "inputs": self.n_in, "hz": gt.hz}

    # ------------------------------------------------------------ thread
    def _delay_frames(self):
        ms = min(MAX_DELAY_MS, max(0.0, float(self.delay_ms)))
        return int(round(ms / 1000.0 * self.sr))

    def _open(self, callback=False):
        """(src, snk): two blocking streams, or one duplex stream on ASIO
        (src is snk then), with our callbacks attached when `callback`.
        Raises with every mode's error when none opens."""
        if sd is None:
            raise RuntimeError("sounddevice/PortAudio missing: pip install sounddevice "
                               f"(Linux: apt install libportaudio2) [{SD_ERROR}]")
        api_name = sd.query_hostapis(_hostapi(self.api))["name"]
        if api_name == "ASIO":
            if self.in_name and self.in_name != self.out_name:
                raise RuntimeError("ASIO: the input and the output must be the same "
                                   "device (one driver, one stream)")
            modes = [("ASIO", None)]
        elif api_name == "Windows WASAPI":
            modes = []
            if self.exclusive:
                modes.append(("WASAPI exclusive", sd.WasapiSettings(exclusive=True)))
            modes.append(("WASAPI shared", sd.WasapiSettings(exclusive=False, auto_convert=True)))
        else:
            modes = [(api_name, None)]
        errors = []
        asked = self.sr
        rates = [self.sr]
        widths = [False]                      # the first pair in, outputs 1-2: what every device has
        try:                                  # the device's own rate as a fallback
            _j, d = _device_index(self.out_name, "output", self.api)
            native = int(d["default_samplerate"])
            if native and native != self.sr:
                rates.append(native)
            more = _out_width(d) > 2          # more to open: inputs 3-4 and 5-6, outputs 3-4
            if self.in_name:
                more = more or _in_width(_device_index(self.in_name, "input", self.api)[1]) > 2
            if more:
                widths.insert(0, True)        # first; a driver that refuses gets the pair alone
        except Exception:
            pass
        for sr in rates:
            for label, extra in modes:
                for wide in widths:
                    try:
                        if sr != self.sr:
                            self._set_sr(sr)
                        src, snk = self._open_streams(extra, duplex=(api_name == "ASIO"),
                                                      callback=callback, wide=wide)
                        self.mode = f"{label} @ {sr} Hz"
                        if self.n_in > 2 or self.n_out > 2:
                            self.mode += f", {self.n_in} in {self.n_out} out"
                        if sr != asked:
                            self.mode += f" (the device's own, {asked} refused)"
                        if errors:
                            self.mode += f" ({errors[-1]})"
                        return src, snk
                    except Exception as e:
                        errors.append(f"{label} {sr} Hz{', every channel' if wide else ''}: "
                                      f"{str(e).strip()[:90]}")
        raise RuntimeError("; ".join(errors))

    def _open_streams(self, extra, duplex=False, callback=False, wide=True):
        """The stream or streams, n_in and n_out set to what they carry:
        with `wide` the device's first three input pairs and its outputs 3
        and 4 as well, where it has them; else the first pair and 1-2."""
        # two blocks of device buffer for the blocking loop; on ASIO the
        # suggested latency becomes the driver's buffer size, so one block
        # there, or the control panel shows twice what was asked
        lat = (1 if duplex else 2) * self.block / self.sr
        # in callback mode PortAudio adapts the driver's buffer to our block
        # size; in blocking mode on ASIO the driver's size is taken as is
        bs = 0 if (duplex and not callback) else self.block
        j, dj = _device_index(self.out_name, "output", self.api)
        n_out = _out_width(dj, wide)
        if duplex and self.in_name:                    # ASIO: one stream, in and out
            i, d = _device_index(self.in_name, "input", self.api)
            n_in = _in_width(d, wide)
            st = sd.Stream(device=(i, j), samplerate=self.sr, blocksize=bs,
                           channels=(n_in, n_out),
                           dtype="float32", latency=lat, extra_settings=extra,
                           callback=self._cb_duplex if callback else None)
            self.n_in, self.n_out = n_in, n_out
            return st, st
        src, n_in = None, 0
        if self.in_name:
            i, d = _device_index(self.in_name, "input", self.api)
            n_in = _in_width(d, wide)
            src = sd.InputStream(device=i, samplerate=self.sr, blocksize=bs,
                                 channels=n_in,
                                 dtype="float32", latency=lat, extra_settings=extra)
        try:
            snk = sd.OutputStream(device=j, samplerate=self.sr, blocksize=bs,
                                  channels=n_out, dtype="float32", latency=lat,
                                  extra_settings=extra,
                                  callback=self._cb_out if callback else None)
        except Exception:
            if src is not None:
                src.close()
            raise
        self.n_in, self.n_out = n_in, n_out
        return src, snk

    @staticmethod
    def _realtime_linux():
        """Best effort on Linux: SCHED_FIFO for the audio thread if the
        user may (rtkit / limits.conf), else nothing. On Windows the
        driver's thread comes at the class the driver gave it (ASIO drivers
        run theirs time-critical, PortAudio's WASAPI thread is in MMCSS)."""
        try:
            if sys.platform != "win32" and hasattr(os, "sched_setscheduler"):
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(50))
        except Exception:
            pass

    def _run(self):
        old_switch = sys.getswitchinterval()
        try:
            src, snk = self._open()
        except Exception as e:
            self.error = self._explain(e)
            self.ready.set()
            return
        sys.setswitchinterval(SWITCH_INTERVAL)
        self._realtime_linux()
        thread_no_throttle()
        self._own_done = self.own_core
        self.placed = claim_core(bool(self.own_core))   # (this loop's thread: as asked when it starts)
        hints = power_hints(True)
        if hints:
            self.mode += f", {hints}"
        bs, sr = self.block, self.sr
        block_s = bs / sr
        self._dsp_init()
        silence = np.zeros((2, bs), np.float32)
        try:
            with contextlib.ExitStack() as stack:
                if src is not None and src is not snk:
                    stack.enter_context(src)
                stack.enter_context(snk)
                if src is snk:                        # duplex: (in, out) latencies
                    self.out_latency_ms = 1000.0 * float(snk.latency[1])
                    self.buffer_ms = 1000.0 * float(sum(snk.latency))
                else:
                    self.out_latency_ms = 1000.0 * float(snk.latency)
                    self.buffer_ms = 1000.0 * ((src.latency if src is not None else 0.0) + snk.latency)
                self.running = True
                self.ready.set()
                last = time.monotonic()
                while not self._stop.is_set():
                    # with an input the read paces the loop; without one the
                    # output's write does. Both sleep while they wait.
                    if src is not None:
                        data, overflowed = src.read(bs)     # (bs, ch) float32
                        if overflowed:
                            self.dropped += 1
                        x = np.repeat(data.T, 2, axis=0) if data.shape[1] == 1 else data.T
                    else:
                        x = silence
                    if self.stall:                    # a late one made on purpose, under the test
                        hold, self.stall = float(self.stall), 0.0
                        if self.glitch.on:
                            self.watch.excuse()
                            time.sleep(min(hold, 64.0) * block_s)
                            self.stalled = (self.stalled[0] + 1, 0.0)   # (not timed here)
                    now = time.monotonic()
                    t0 = time.perf_counter()
                    y = self._dsp_block(x, now)
                    r = (time.perf_counter() - t0) / block_s
                    self.load = 0.9 * self.load + 0.1 * r
                    self.peak = max(r, self.peak * (1.0 - 4.0 * block_s))
                    if snk.write(np.ascontiguousarray(y.T)):
                        self.underruns += 1
                    self.rounds += 1
                    # `late` only means something when the input paces the
                    # loop; a write-paced loop returns in device-period
                    # bursts, which are not lateness (underruns are)
                    if src is not None and now - last > 2 * block_s:
                        self.late += 1
                    last = now
        except Exception as e:
            self.error = f"audio stream stopped: {e}"
        finally:
            self.running = False
            self.ready.set()
            sys.setswitchinterval(old_switch)
            power_hints(False)
            for st in ({id(x): x for x in (src, snk) if x is not None}.values()):
                try:
                    st.close()
                except Exception:
                    pass

    # ------------------------------------------------------------ DSP
    def _dsp_init(self):
        """State of the per-block processing: the rack in use, the gain
        reached, the sync ring (processed stereo audio, read `delay` frames
        behind the write position) and the block ramp for crossfades."""
        bs, sr = self.block, self.sr
        self._stem_gain = {}                      # stem -> on/off gain reached
        self._voice_gain = {}                     # voice -> the same
        self._gain_now = 0.0                      # fade in from silence
        # the round-trip test: a 4 ms 1 kHz burst at -10 dBFS, Hann-windowed
        n = int(0.004 * self.sr)
        t = np.arange(n) / self.sr
        self._ping_tpl = (0.3 * np.sin(2 * np.pi * 1000.0 * t) * np.hanning(n)).astype(np.float32)
        self._ping = None
        self._ring_n = int(MAX_DELAY_MS / 1000.0 * sr) + bs
        self._ring = np.zeros((2, self._ring_n), dtype=np.float32)
        self._wpos = 0
        self._delay_now = self._delay_frames()
        self._ramp = np.linspace(0.0, 1.0, bs, dtype=np.float32)
        self._ar = np.arange(bs)
        self._ab_now = float(self.ab)
        self._tw_now = self._tape_weight(self._ab_now)
        self._in_g = [None] * IN_PAIRS            # each input pair's three gains reached (_inputs)
        self._aux_g = [None, None]                # outputs 3 and 4: the volume each has reached
        self._burst_g = None                      # the bursts': the volume reached
        self._lv_fall = 10.0 ** (-METER_FALL_DB / 20.0 * bs / sr)   # a meter's fall per block

    def _inputs(self, x):
        """The block's input pairs (`x`, two rows a pair) mixed three ways
        by their rows of in_mix, (on, volume, takes, tape): the tape's mix
        (the pairs on and with the tape: the analysis, the live rack, the
        sync delay, the pedal's A side), the straight one (on and not with
        the tape: into the mix after the pedal, dry, no delay) and the
        takes' (the pairs ticked for the takes at their volume, on or
        not); None for a mix nothing is in. A gain that changed is ramped
        over the block. A pair at its volume of 1 passes as it came."""
        bs, rows, reached = self.block, self.in_mix, self._in_g
        mixes = [None, None, None]
        peaks = []
        for k in range(min(IN_PAIRS, x.shape[0] // 2)):
            p = x[2 * k:2 * k + 2]
            peaks.append(float(np.abs(p).max()) if p.size else 0.0)
            on, vol, take, tape = rows[k] if k < len(rows) else IN_MIX[k]
            vol = max(0.0, float(vol))
            want = (vol if on and tape else 0.0, vol if on and not tape else 0.0,
                    vol if take else 0.0)
            cur = reached[k] or want                  # the first block: there already
            reached[k] = want
            if any(want) or any(cur):                 # heard or recorded: through its EQ (in_eq)
                p = self._eq_in[k].process(p)         # first, so the three mixes all have it
            for j in range(3):
                g0, g1 = cur[j], want[j]
                if g0 != g1:
                    part = p * np.linspace(g0, g1, bs, dtype=np.float32)
                elif not g1:
                    continue
                else:
                    part = p if g1 == 1.0 else p * np.float32(g1)
                mixes[j] = part if mixes[j] is None else mixes[j] + part
        self.in_peaks = tuple(peaks)
        return mixes

    def _aux_plan(self):
        """What outputs 3 and 4 carry, from aux and aux_only: (source ->
        the outputs it is sent to, 0 for output 3 and 1 for output 4; the
        sources that leave outputs 1-2). Nothing while the device has no
        outputs 3 and 4 open: every sound stays on 1-2 then. A voice is not
        sent to an output the drums stem it is part of already goes to. The
        main pair (AUX_MAIN) is a copy whatever the output's tick says: it
        cannot leave outputs 1-2."""
        key = (self.aux, self.aux_only, self.n_out)
        if key != self._aux_key:
            of, moved = {}, set()
            if self.n_out >= 4:
                for o in (0, 1):
                    only = o < len(key[1]) and bool(key[1][o])
                    for s in (key[0][o] if o < len(key[0]) else ()):
                        if s in AUX_SOURCES and o not in of.setdefault(s, []):
                            of[s].append(o)
                            if only and s != AUX_MAIN:
                                moved.add(s)
                for v in VOICES:
                    if v in of and v not in moved:
                        of[v] = [o for o in of[v] if o not in of.get("drums", ())]
                        if not of[v]:
                            del of[v]
            self._aux_of, self._aux_moved, self._aux_key = of, frozenset(moved), key
        return self._aux_of, self._aux_moved

    def set_moves(self, gestures=None, bars=8):
        """The playing section's auto fx moves (gacha_fx.Gestures rows,
        from the GUI's auto fx), run per block on the player's own loop
        position; None or empty, no moves. The moves on a decay knob are
        kept apart as well: the players need them before they render the
        block (_decay_values), the racks' after (_apply_moves)."""
        self.moves = Gestures(gestures, bars) if gestures else None
        dec = [g for g in gestures or () if g[0].rsplit("_", 1)[-1] in AT_SOURCE]
        self._dec_moves = Gestures(dec, bars) if dec else None

    def set_mc_moves(self, rows=None, bars=8, restore=(), on_swap=False):
        """Auto fx m:c (gacha_autofx.compile_mc): `rows` of (beat, order,
        kind, args) on the loop, kind "cc" (channel, cc, value), "rt"
        (channel, role, note, velocity, rate in bars, curve in 16ths,
        fade) or "rx" (channel,), sent to the MIDI out ahead of the block
        on the hits' time base; `restore` (channel, cc, value) sent once as
        they start. `on_swap`: armed for the next section to go live (the
        one queued), the running ones kept until then; else at once.
        None: off, now and armed (`restore` still sent)."""
        rows = tuple(tuple(r) for r in rows or ())
        restore = tuple(tuple(x) for x in restore or ())
        mv = (rows, float(bars), restore) if rows or restore else None   # no rows: a restore alone
        if on_swap:
            self._mc_next = (self.player.swaps + 1, mv)
        else:
            self._mc_next = None
            self.mc_moves = mv

    def _run_mc(self, mo, base, bs, L, sr):
        """The audio thread, every block with the MIDI out open: the auto fx
        m:c rows whose moment falls in this block's window, `L` frames
        ahead like the hits, out at `base` + their offset; a section going
        live takes the rows armed for it. On a start (new rows, a section
        in) each controller first gets the value it holds at that point of
        the loop. A row never stops the sound."""
        pl = self.player
        try:
            nxt = self._mc_next
            if nxt is not None and pl.swaps >= nxt[0]:
                self._mc_next, self.mc_moves = None, nxt[1]
            mv = self.mc_moves
            playing = pl.playing and pl.grid_i0 is not None and pl.beat_frames and pl.n
            if mv is None or not mv[0] or not playing:
                if self._mc_rt:                       # stopped: our retrigs with it
                    for ch in self._mc_rt:
                        mo.retrig_stop_at(ch, base)
                    self._mc_rt = set()
                if mv is not None and not mv[0]:      # a restore alone: sent, done
                    for ch, cc, v in mv[2]:
                        mo.cc_at(ch, cc, v, base)
                    self.mc_moves = None
                self._mc_st = None
                if self.mc_values or self.mc_retrigs:
                    self.mc_values, self.mc_retrigs = {}, []
                return
            rows, bars, restore = mv
            n, bf, r, i0, start = pl.n, pl.beat_frames, pl.rate, pl.grid_i0, pl.grid_lead
            fpb = n / (bars * 4.0)                    # loop frames a beat
            st = self._mc_st
            if st is None or st[0] is not rows:       # a start: old retrigs off, the state now
                for ch in self._mc_rt:
                    mo.retrig_stop_at(ch, base)
                self._mc_rt = set()
                for ch, cc, v in restore:
                    mo.cc_at(ch, cc, v, base)
                cur = i0 + (L - start) * r            # the window's first loop frame
                now_v = {}                            # controller -> its value at `cur`; every
                for beat, _o, kind, args in rows:     # one has a row on beat 1, so before it
                    if kind == "cc" and beat * fpb < cur:   # (a fresh start) the window
                        now_v[(args[0], args[1])] = args[2]   # sends that row itself
                for (ch, cc), v in now_v.items():
                    mo.cc_at(ch, cc, v, base)
                sent = set()
                for i, (beat, _o, kind, args) in enumerate(rows):
                    if beat * fpb >= cur:
                        continue
                    sent.add((i, 0))
                    if beat * fpb >= i0 and kind == "rx":     # the window's lag: a retrig
                        mo.retrig_stop_at(args[0], base)      # starting or ending under it
                        self._mc_rt.discard(args[0])          # goes out now, late by
                    elif beat * fpb >= i0 and kind == "rt":   # less than the lead
                        self._mc_retrig(mo, args, base, bf, r, sr)
                shown = {}                            # "ch_cc" -> ([loop frames], [tab values])
                for beat, _o, kind, args in rows:
                    if kind == "cc" and len(args) > 3:
                        fr, vs = shown.setdefault(f"{args[0]}_{args[1]}", ([], []))
                        fr.append(beat * fpb)
                        vs.append(args[3])
                st = self._mc_st = [rows, 0, i0, sent, [row[0] * fpb for row in rows], shown]
            if i0 < st[2] - n / 2:                    # the loop came round
                st[1] += 1
                st[3] = {k for k in st[3] if k[1] >= st[1]}
            st[2] = i0
            loop, sent, frames = st[1], st[3], st[4]
            lo = i0 + (L - 2 - start) * r             # the window in loop frames
            hi = i0 + (bs + L - start) * r
            for j in (0, 1):                          # this loop and the next one's start
                a = bisect.bisect_left(frames, lo - j * n)
                b = bisect.bisect_left(frames, hi - j * n)
                for i in range(a, b):
                    beat, _o, kind, args = rows[i]
                    f = start + (frames[i] + j * n - i0) / r   # output frames from the block
                    key = (i, loop + j)
                    if key in sent:
                        continue
                    sent.add(key)
                    due = base + max(0.0, f - L) / sr
                    if kind == "cc":
                        mo.cc_at(args[0], args[1], args[2], due)
                    elif kind == "rt":
                        self._mc_retrig(mo, args, due, bf, r, sr)
                    elif kind == "rx":
                        mo.retrig_stop_at(args[0], due)
                        self._mc_rt.discard(args[0])
            vals = {}                                 # what the box holds at the loop's place now
            for key, (fr, vs) in st[5].items():
                k = bisect.bisect_right(fr, i0) - 1
                vals[key] = vs[k] if k >= 0 else vs[-1]   # before the first: the loop's last
            if vals != self.mc_values:
                self.mc_values = vals
            rts = sorted(self._mc_rt)
            if rts != self.mc_retrigs:
                self.mc_retrigs = rts
        except Exception:                             # never stop the sound over a row
            self.mc_moves, self._mc_st = None, None
            self.mc_values, self.mc_retrigs = {}, []

    def _mc_retrig(self, mo, args, due, bf, r, sr):
        """An "rt" row out: the retrig at `due`, its rate and curve at the
        section's tempo (the gears included); not while its drum is muted,
        the section is under the pedal or the freeze holds."""
        ch, role, note, vel, rate, steps, fade = args
        if role not in self._audible() or float(self.ab) < 0.05 or self.freeze.active:
            return
        beat_s = bf / (sr * r)
        mo.retrig_at(ch, note, vel, rate * 4 * beat_s, steps * beat_s / 4, fade, due)
        self._mc_rt.add(ch)

    def _apply_moves(self):
        """The audio thread, every block, after the player: the moves on at
        this block's beat of the loop onto their racks (Rack.moves), the
        racks a move left cleared; move_values for the GUI's grid."""
        g, pl = self.moves, self.player
        vals = None
        try:
            if g is not None and pl.playing and pl.grid_i0 is not None and pl.n and pl.bars:
                vals = g.active(pl.grid_i0 / pl.n * pl.bars * 4.0)
        except Exception:                             # never stop the sound over a move
            self.moves, vals = None, None
        if not vals and not self._moved:
            if self.move_values:
                self.move_values = {}
            return
        per, shown = {}, {}
        for dest, v in (vals or {}).items():
            ch, key = dest[4:].split("_", 1)
            if ch not in self.racks:
                continue
            if key == "decayrnd":                     # the players' too: the grid shows the
                knob = float(self.racks[ch].amounts.get(key, 0.0))   # random in force
                shown[dest] = round(max(knob, v), 3)
                continue
            if key in AT_SOURCE:                      # a decay: the players' (_decay_values);
                knob = float(self.racks[ch].amounts.get(key, 1.0))   # the grid shows the
                shown[dest] = round(knob * max(0.0, 1.0 - v), 3)     # decay in force
            else:
                per.setdefault(ch, {})[key] = v
                shown[dest] = round(v, 3)
        for ch in self._moved - per.keys():
            self.racks[ch].moves = {}
        for ch, d in per.items():
            self.racks[ch].moves = d
        self._moved = set(per)
        self.move_values = shown

    CLK_EMA = 0.02                 # the clock's downbeat smoothing: ~50 blocks to settle

    def _midi_sync(self, mo, heard, sr, now, out_lat):
        """The MIDI clock's grid and the transport from this block: `heard`
        is when the block's first frame is heard, less the lead, the time
        base the notes leave in; `now` the block's monotonic stamp (the
        clock's and a Link bar's base), `out_lat` the output latency. The
        section's beat grid while one plays (a break included), the live
        clock's beat otherwise (its downbeat as heard, smoothed); Start on
        a section's downbeat from silence (or the next bar, entered late)
        and on the clock's bar when the GUI starts the clock alone, Stop on
        a clear and on the clock's stop."""
        pl = self.player
        bf = pl.beat_frames
        bar_perf = heard - out_lat - now        # + a monotonic instant as heard = its MIDI due
        if pl.playing and bf and pl.grid_i0 is not None:
            r = pl.rate                               # the transport's rate: its beat
            beat_s = bf / (sr * r)
            b = (pl.grid_i0 // bf) * bf               # the beat this block sits in
            mo.grid(heard + pl.grid_lead / sr + (b - pl.grid_i0) / (sr * r), beat_s)
            self._clk = None
        else:
            beat_s = float(self.metro.beat_s)         # the live clock (the GUI keeps it)
            anchor = self.metro.anchor
            if anchor is None or beat_s <= 0:
                beat_s = float(self.beat_s)
                mo.grid(None, beat_s)
            else:
                meas = bar_perf + anchor              # the clock's downbeat, this block's reading
                c = self._clk
                if c is None or c[1] != beat_s or c[2] != anchor:
                    self._clk = c = [meas, beat_s, anchor]   # snapped: a tempo change, a tap,
                else:                                 # a downbeat, the clock's start
                    c[0] += self.CLK_EMA * (meas - c[0])
                mo.grid(c[0], beat_s)
        cmd, self.clock_cmd = self.clock_cmd, None
        if cmd is not None:
            if cmd[0] == "start" and beat_s > 0:
                due = bar_perf + float(cmd[1])
                while due < heard - beat_s:           # a bar gone by: the next one
                    due += 4 * beat_s
                mo.start(due)                         # a little late: sent at once, the
            elif cmd[0] == "stop":                    # ticks catch up within the beat
                mo.stop()
        if pl.started is not None:
            lead, pos = pl.started
            pl.started = None
            due = heard + (lead - pos) / sr
            bar_s = 4 * beat_s
            while due < heard - 0.001 and bar_s > 0:   # entered late: the next bar
                due += bar_s
            mo.start(due)
        if pl.stopped:
            pl.stopped = False
            mo.stop()

    def _decay_values(self):
        """The racks' decay knobs for the players, the ones below 1 only:
        the section's ({stem or voice: knob}; the drums rack's knob is every
        voice's, a voice's own knob that voice's when it is shorter) and
        the song's (its drums are one stem), then their decay randoms the
        same way, the ones above 0 (a move on one raises it: the larger of
        the knob and the move), then their decay echoes, the ones picked,
        as bars (the drums rack's pick is every voice's, a voice's own
        wins). An auto fx move on a decay
        closes it by its amount (the knob times 1 - the move), read here
        for the block about to be rendered, from the loop frame the player
        starts it at (the bar's own grid under a break) to the one it ends
        at, the less closed of the two: a block a move starts or ends in
        is open, so the hit on the line a move ends on is whole from its
        first frame at any block size (Decay gives a sample that starts in
        such a block the new knob at once), and the one on the line it
        starts on is cut a block later at the most."""
        racks = self.racks
        moves, g, pl = None, self._dec_moves, self.player
        try:
            if g is not None and pl.playing and pl.n and pl.bars:
                f = pl._fill
                at = pl.pos if f is None else f["end"] - (len(f["idx"]) - f["k"])
                beat = pl.bars * 4.0 / pl.n
                ends = g.active((at + self.block * pl.rate) * beat)
                moves = {k: min(v, ends[k]) for k, v in g.active(at * beat).items() if k in ends}
        except Exception:                             # never stop the sound over a move
            self._dec_moves = None

        def knob(ch):
            d = float(racks[ch].amounts.get("decay", 1.0))
            m = moves.get(f"afx_{ch}_decay") if moves else None
            return d * max(0.0, 1.0 - m) if m else d

        def rnd(ch):                                  # the knob, or a move on it when larger
            r = float(racks[ch].amounts.get("decayrnd", 0.0))
            m = moves.get(f"afx_{ch}_decayrnd") if moves else None
            return max(r, m) if m else r
        def echo(ch):                                 # the decay echo's pick, as bars
            return decay_echo_bars(racks[ch].amounts.get("decayecho", 0.0))
        sec, song, rsec, rsong, esec, esong = {}, {}, {}, {}, {}, {}
        for s in STEM_CHANNELS:
            d = knob(s)
            if d < DECAY_OFF:
                song[s] = d
                if s != "drums":
                    sec[s] = d
            r = rnd(s)                                # the decay random: the drums rack's is
            if r > 0.0:                               # every voice's, a voice's own when it
                rsong[s] = r                          # is higher
                if s != "drums":
                    rsec[s] = r
            e = echo(s)
            if e > 0.0:
                esong[s] = e
                if s != "drums":
                    esec[s] = e
        bus, rbus, ebus = song.get("drums", 1.0), rsong.get("drums", 0.0), esong.get("drums", 0.0)
        for v in VOICES:
            d = min(bus, knob(v))
            if d < DECAY_OFF:
                sec[v] = d
            r = max(rbus, rnd(v))
            if r > 0.0:
                rsec[v] = r
            e = echo(v) or ebus
            if e > 0.0:
                esec[v] = e
        return sec, song, rsec, rsong, esec, esong

    def _tape_weight(self, ab):
        """The tape's gain under the pedal: equal power against the section,
        or 1 while hold_tape keeps its sound whole."""
        return 1.0 if self.hold_tape else float(np.sqrt(1.0 - ab))

    def _ring_read(self, delay):
        idx = (self._ar + self._wpos - self.block - delay) % self._ring_n
        return self._ring[:, idx]

    @staticmethod
    def _gate(cur, target, bs, off):
        """A gain ramp over the block from `cur` to `target`, from frame
        `off` on (None or 0: the whole block), 32 frames long at the least
        so it never clicks."""
        o = 0 if not off else min(int(off), bs)
        o = min(o, max(0, bs - 32))
        r = np.full(bs, cur, np.float32)
        r[o:] = np.linspace(cur, target, bs - o, dtype=np.float32)
        return r

    def _dsp_block(self, x, now):
        """One block in (two rows per input pair), one block out (2, bs),
        or (4, bs) with outputs 3 and 4 open: the input pairs mixed
        (_inputs), the radio into the tape's, analysis tap, the live rack,
        sync delay (changed with a one-block crossfade), the pedal, the
        straight inputs, the section and the song through the stem racks
        with F1-F4 gates, the loop through its own, gain (ramped), limiter;
        what outputs 3 and 4 carry is picked up on the way (_aux_plan)."""
        bs, sr, ramp = self.block, self.sr, self._ramp
        # the block's stages timed, for the line of a stall that worked
        # (gacha_glitch.Stages): each `mk((` ends a stage. The callback
        # clears the marks per buffer; any other caller's are let go here
        mk, pc = self._stages.mark, time.perf_counter
        if len(self._stages.marks) > 96:
            del self._stages.marks[:]
        pg = self._ping
        raw = x
        x, direct, dry = self._inputs(raw)
        # the radio (gacha_radio): added to the tape's mix before anything
        # reads it, so it is the tape from here on, in the takes as well (out
        # of the round-trip test)
        rb = self.radio.block(bs) if pg is None else None
        # the meters (METERS), while the window asks for them: this block's
        # peaks gathered as the sounds pass, set against the fall at the end
        pk = {} if self.meters else None
        if rb is not None:
            if pk is not None:
                pk["radio"] = float(np.abs(rb).max())
            rb = self._eq_radio.process(rb)           # its EQ (in_eq), before it joins the tape
            x = rb if x is None else x + rb
            dry = rb if dry is None else dry + rb
        if x is None:
            x = np.zeros((2, bs), np.float32)
        self.in_peak = float(np.abs(x).max()) if x.size else 0.0
        if direct is not None:
            self.in_peak = max(self.in_peak, float(np.abs(direct).max()))
        mono = x.mean(axis=0).astype(np.float32, copy=False)
        dry = np.zeros((2, bs), np.float32) if dry is None else dry.copy()
        if pg is not None and pg["state"] in ("sending", "listen"):   # the echo: every input
            echo = raw[:2].copy()          # as it came, whichever pair the cable is in
            for k in range(1, min(IN_PAIRS, raw.shape[0] // 2)):   # (not a loopback's copy)
                echo += raw[2 * k:2 * k + 2]
            pg["buf"].append(echo)         # from the block after the burst's first one
            if len(pg["buf"]) * bs >= sr:                 # a second is plenty
                self._ping = None
                self._ping_finish(pg)
        with self._lock:
            self._blocks.append((mono, now))
            self._pre.append((dry, now))
            if self._rec_req is not None:         # take starts: pre-roll first
                since = now - self._rec_req
                self._rec = [b for b in self._pre if b[1] >= since]
                self._rec_req = None
            elif self._rec is not None:
                self._rec.append((dry, now))
        mk(("inputs", pc()))
        for r in self.racks.values():
            r.beat_s = self.beat_s
        y = self.racks["live"].process(x)
        idx = (self._ar + self._wpos) % self._ring_n
        self._ring[:, idx] = y
        self._wpos = (self._wpos + bs) % self._ring_n
        delay = self._delay_frames()
        if delay != self._delay_now:
            y = self._ring_read(self._delay_now) * (1 - ramp) + self._ring_read(delay) * ramp
            self._delay_now = delay
        elif delay:
            y = self._ring_read(delay)
        # A/B: the tape through against the section, equal power, ramped;
        # the section's share is applied before its racks, the song (a
        # render playing through the app) is not under A/B at all
        ab = min(1.0, max(0.0, float(self.ab)))
        if ab != self._ab_now:
            a = np.linspace(self._ab_now, ab, bs, dtype=np.float32)
            self._ab_now = ab
        else:
            a = ab
        # the tape's share: the pedal's, or whole while the pedal only moves
        # the picture (hold_tape: the webcam on B); ramped over the block
        tw = self._tape_weight(ab)
        if tw != self._tw_now:
            y = y * np.linspace(self._tw_now, tw, bs, dtype=np.float32)
            self._tw_now = tw
        else:
            y = y * tw
        if pg is not None:
            y = y * 0.0          # round-trip test: no input to the output, or the
                                 # cable feeds the burst back round and round
        elif direct is not None:
            y = y + direct       # the inputs not with the tape: after the pedal, as they are
        # the performance recording (gacha_showrec): the master and the
        # buses of this block, gathered as they pass, handed over at the end
        show = self._show
        cap = np.zeros((SHOW_ROWS, bs), np.float32) if show is not None else None
        if cap is not None:
            cap[2:4] = y
        if pk is not None:
            pk["live"] = float(np.abs(y).max())
        # outputs 3 and 4: each source ticked for one is added to it as it
        # passes, in mono, and stays out of outputs 1-2 when that output
        # takes it away (`moved`); the recording's buses are whole either way
        of, moved = self._aux_plan()
        aux = np.zeros((2, bs), np.float32) if self.n_out >= 4 else None

        def send(name, blk):
            for o in of[name]:
                aux[o] += 0.5 * (blk[0] + blk[1])
        vsend = []                                    # the voices sent: (voice, block, moved)
        if "live" in of:
            send("live", y)
            if "live" in moved:
                y = np.zeros((2, bs), np.float32)
        mk(("live", pc()))
        # the MIDI out's window: hits are listed this far ahead of the block,
        # so a note can leave before the block it sits in is even rendered
        mo = self.midi_out
        midi = mo is not None and mo.is_open
        out_lat = self.out_latency_ms / 1000.0
        lead_s = self.midi_lead_ms / 1000.0
        L = int(math.ceil(max(0.0, lead_s - out_lat) * sr)) if midi else 0
        self.player.lookahead = self.song.lookahead = L
        self.player.quant = self.quant
        self.player.out_lat = out_lat                 # a Link bar is placed as heard
        pd, sd = self.player.dec, self.song.dec
        pd.values, sd.values, pd.rand, sd.rand, pd.echo, sd.echo = self._decay_values()
        t_block = time.perf_counter()
        sec = self.player.block(bs, now, ramp)
        mk(("section: one-shots, decay echo", pc()))  # (the player marks its own stages before)
        rz, fz = self.player.riser, self.freeze       # a riser break: the master freeze, driven
        if rz is not None:
            fz.override, fz.auto = riser_settings(*rz), True
        elif fz.auto:
            fz.auto, fz.override = False, None
        self._apply_moves()                           # auto fx moves for this block, before the racks
        mk(("auto fx moves", pc()))
        song = self.song.block(bs)
        mk(("song", pc()))
        # the drum pads: on the quantize grid like a one-shot while a
        # section plays, at once otherwise; the sample into its voice below,
        # the note to the MIDI out at the same instant
        self.pad_hits = []
        if self.pad_queue:
            q, self.pad_queue = self.pad_queue, []
            o = self.player.grid_off if self.player.playing else 0
            if o is None:                          # no grid line this block: wait
                self.pad_queue = q + self.pad_queue
            else:
                for role, clip, vel in q:
                    if clip is not None:
                        self.pad_shots.setdefault(role, []).append((clip, -o))
                    self.pad_hits.append((o - L, role, vel))
        sec_w = np.sqrt(a)
        # the switches land on the grid line of this block, if any; the hits
        # before it keep what was audible, those from it on take the new state
        sw_off = self._land_switches(self.player.grid_off)
        if midi or (mo is not None and mo.mirrored):   # a mirror (the Erae) wants the grid too
            self._midi_sync(mo, t_block + out_lat - lead_s, sr, now, out_lat)
        elif self.clock_cmd is not None:
            self.clock_cmd = None                     # no port: a Start kept would fire stale
        if midi and (self.mc_moves is not None or self._mc_next is not None or self._mc_rt):
            self._run_mc(mo, t_block + out_lat - lead_s + L / sr, bs, L, sr)   # auto fx m:c
        if midi and (self.player.hits or self.song.hits or self.pad_hits):
            aud_after, aud_before = self._audible(), self._aud_before
            base = t_block + out_lat - lead_s + L / sr        # >= t_block by the choice of L
            gate = self.midi_gate_ms / 1000.0
            ch, notes = int(self.midi_channel), self.midi_notes
            chans = self.midi_channels or {}
            voicing = self.midi_voicing
            octs = self.midi_root_oct if voicing else {}
            w = float(np.sqrt(ab))                            # the section under the pedal
            frozen = self.freeze.active                       # the hits pause under the freeze
            for hits, scale, bpm in ((self.player.hits, w, self.player.bpm),
                                     (self.song.hits, 1.0, self.song.bpm)):
                if scale < 0.05 or frozen:
                    continue
                for off, role, vel, semis in hits:
                    aud = aud_after if sw_off is None or off >= sw_off else aud_before
                    if role == "root":                # the key itself, on the box's
                        if not voicing or not chans:  # tone and chord tracks, a bar long
                            continue
                        for r in ROOT_ROLES:
                            note = notes.get(r, -1)
                            if r not in aud or note is None or note < 0:
                                continue
                            note = note + semis + 12 * int(octs.get(r, 0))
                            mo.note(chans[r], min(127, max(0, note)),
                                    round(127 * vel * scale), base + off / sr,
                                    0.9 * 240.0 / bpm if bpm else gate)
                            self.midi_sent += 1
                        continue
                    note = notes.get(role, -1)
                    if role not in aud or note is None or note < 0:
                        continue
                    if voicing:
                        note = min(127, max(0, note + semis + 12 * int(octs.get(role, 0))))
                    mo.note(chans.get(role, ch), note, round(127 * vel * scale),
                            base + off / sr, gate)
                    self.midi_sent += 1
            for off, role, vel in self.pad_hits:          # the pads: muted or not, the hit was asked
                note = notes.get(role, -1)
                if frozen or note is None or note < 0:
                    continue
                mo.note(chans.get(role, ch), note, max(1, round(127 * vel)), base + off / sr, gate)
                self.midi_sent += 1
        mk(("midi out, pads", pc()))
        # the drum voices: each gated (mute, solo; the receiver's kit
        # replacing ours leaves the sub) before its own rack, summed into
        # the drums stem; a rack with a tail rings on after its mute
        drums_only = midi and self.midi_drums_only
        solo = self.voice_solo
        bus = None
        for v in VOICES:
            blk = sec.get(v)
            on = self.voice_on.get(v, True) and (not solo or v in solo)
            if drums_only and v != "sub":
                on = False
            g = 1.0 if on else 0.0
            cur = self._voice_gain.get(v, 1.0)        # every voice starts in
            rack = self.racks[v]
            pad = None                                # the pads' hits: after the mute, not
            ps = self.pad_shots.get(v)                # under the pedal (a hit over the tape)
            if ps:
                pad, ps = self.player._sum_clips(ps, bs, None, self.player.dec.clip(v))
                self.pad_shots[v] = ps
                if drums_only and v != "sub":         # the box plays the kit: the note went
                    pad = None
            if g != cur:
                blk = np.zeros((2, bs), np.float32) if blk is None else blk * sec_w
                blk = blk * self._gate(cur, g, bs, sw_off)
                self._voice_gain[v] = g
            elif blk is None or not g:
                if rack.idle and pad is None:
                    continue
                blk = np.zeros((2, bs), np.float32)
            else:
                blk = blk * sec_w
            if pad is not None:
                blk = blk + pad
            blk = rack.process(blk)
            mk((v, pc()))
            if pk is not None:
                pk[v] = float(np.abs(blk).max())
            if v in of:                               # to output 3 or 4, under F1 below
                vsend.append((v, blk, v in moved))
                if v in moved:                        # ...and out of the kit's bus for it
                    continue
            bus = blk if bus is None else bus + blk
        burst = sec.get("burst")                    # the bursts: into the events
        # rack, but not under A/B, at a volume of their own (burst_gain):
        # ramped over the block it changes in, nothing done at 1
        g = max(0.0, float(self.burst_gain))
        cur, self._burst_g = (g if self._burst_g is None else self._burst_g), g
        if burst is not None:
            if g != cur:
                burst = burst * np.linspace(cur, g, bs, dtype=np.float32)
            elif g != 1.0:
                burst = burst * np.float32(g)
            if pk is not None:
                pk["burst"] = float(np.abs(burst).max())
        for si, stem in enumerate(STEM_CHANNELS):
            if stem == "drums":
                blk = bus
            else:
                blk = sec.get(stem)
                blk = None if blk is None else blk * sec_w
            if burst is not None and stem == "events":
                blk = burst if blk is None else blk + burst
            if song is not None and stem in song and not (stem == "drums" and drums_only):
                blk = song[stem] if blk is None else blk + song[stem]
            if blk is None:
                blk = np.zeros((2, bs), np.float32)     # tails keep ringing
            blk = self.racks[stem].process(blk)
            mk((stem, pc()))
            on = 1.0 if self.on.get(stem, True) else 0.0
            cur = self._stem_gain.get(stem, on)
            gate = None
            if cur != on:                                # F1-F4: a ramp, no click
                gate = self._gate(cur, on, bs, sw_off)
                blk = blk * gate
                self._stem_gain[stem] = on
            away = None                                  # the voices gone to outputs 3 and 4
            if vsend and stem == "drums" and (on or gate is not None):
                for v, vb, gone in vsend:                # under F1 like the kit they belong to
                    if gate is not None:
                        vb = vb * gate
                    send(v, vb)
                    if gone:
                        away = vb if away is None else away + vb
            if gate is None and not on:
                continue
            if pk is not None:
                pk[stem] = float(np.abs(blk).max())
            if cap is not None:
                cap[4 + 2 * si:6 + 2 * si] = blk if away is None else blk + away
            if stem in of:
                send(stem, blk)
                if stem in moved:
                    continue
            y = y + blk
        # the loop (gacha_loop): a file from the disk kept on the section's
        # bar, or the live clock's with no section, through its own rack;
        # not under A/B and no F key, its volume is its rack's
        lp, rack = self.loop, self.racks[LOOP]
        lp.decay = rack.amounts.get("decay", 1.0)
        blk = lp.block(bs, now, out_lat, self.player, self.metro.anchor, self.metro.beat_s)
        if blk is not None or not rack.idle:               # a tail rings on after a stop
            blk = rack.process(np.zeros((2, bs), np.float32) if blk is None else blk)
            if pk is not None:
                pk[LOOP] = float(np.abs(blk).max())
            if cap is not None:
                cap[4 + 2 * len(STEM_CHANNELS):6 + 2 * len(STEM_CHANNELS)] = blk
            if LOOP in of:
                send(LOOP, blk)
            if LOOP not in moved:
                y = y + blk
        mk((LOOP, pc()))
        # the freeze (gacha_freeze): the whole mix held on the instant of the
        # press, the live mix crossfaded out under the cloud and back on the
        # let-go; a ring write while idle, out of the round-trip test
        if pg is None:
            y = self.freeze.process(y)
        mk(("freeze", pc()))
        # the metronome (gacha_metro): the beats of this block on the
        # section's grid or the live clock's, a click into the mix and a
        # note per beat on the MIDI out under the hits' lead (one note for
        # the one, another for the rest), out of the round-trip test
        mt = self.metro
        pl = self.player
        bf = pl.beat_frames
        grid = ((pl.grid_i0, bf, pl.rate, pl.grid_lead)
                if pl.playing and bf and pl.grid_i0 is not None else None)
        beats = mt.block(bs, grid, now, L)
        if beats and midi and (mt.note >= 0 or mt.note_one >= 0):
            base = t_block + out_lat - lead_s + L / sr
            gate = self.midi_gate_ms / 1000.0
            for off, acc in beats:
                note = mt.note_one if acc else mt.note
                if note < 0:
                    continue
                mo.note(int(self.midi_channel), int(note), METRO_VEL[1 if acc else 0],
                        base + off / sr, gate)
                self.midi_sent += 1
        if pg is None:
            if "click" in of:                         # the click to output 3 or 4: a headphone's
                blk = np.zeros((2, bs), np.float32)
                mt.render(blk)
                send("click", blk)
                if "click" not in moved:
                    y = y + blk
            else:
                mt.render(y)
        mk(("metronome", pc()))
        # master inserts (VST3 plugins): after the racks, before the gain and
        # the limiter, kept out of the round-trip test so its burst stays clean;
        # nothing at all is done here while no plugin is loaded
        ins = self.inserts
        if ins is not None and ins.items and pg is None:
            y = ins.process(y, sr)
            mk(("inserts (plugins)", pc()))
        # the main pair's EQ (out_eq["main"]): after the inserts, before the
        # main volume and the limiter, which holds what a boost adds; flat,
        # nothing is run. Out of the round-trip test like the inserts
        if pg is None:
            y = self._eq_main.process(y)
        target = 0.0 if self.mute else float(self.gain)
        vol = None                                    # the main volume's ramp, in a block it moves in
        if target != self._gain_now:                  # the main volume: outputs 3 and 4 too
            g = vol = np.linspace(self._gain_now, target, bs, dtype=np.float32)
            y = y * g
            if aux is not None:
                aux *= g
            self._gain_now = target
        elif self._gain_now != 1.0:
            y = y * self._gain_now
            if aux is not None:
                aux *= np.float32(self._gain_now)
        y = np.ascontiguousarray(y, dtype=np.float32)
        if pg is not None and pg["state"] in ("armed", "sending"):
            # the burst, spread over as many blocks as it needs; listening
            # starts with the block after the one that carried its start
            tpl, p0 = self._ping_tpl, pg["pos"]
            n = min(bs, len(tpl) - p0)
            y[:, :n] += tpl[p0:p0 + n]
            pg["pos"] = p0 + n
            pg["state"] = "sending" if pg["pos"] < len(tpl) else "listen"
        y = self._limiter.process(y, sr, reset=False)      # the racks can get loud
        np.clip(y, -1.0, 1.0, out=y)
        self.out_peak = float(np.abs(y).max()) if y.size else 0.0
        mk(("main eq, volume, limiter", pc()))
        if cap is not None:
            cap[0:2] = y
            show.push(cap, t_block + out_lat, now)
            mk(("recording", pc()))
        # a recording listened to again (gacha_showrec.Replay): added here,
        # past the limiter and past the recorder's tap, under the main
        # volume and nothing else. Its master was through all of this when
        # it was made: alone on the outputs at a volume of 1 it is the
        # file's own samples. Its buses were recorded before the limiter:
        # their sum is held under full scale (Replay.ceiling: a gain that
        # comes down where the sum would pass it, and is 1 otherwise, so
        # one bus alone is its file's samples too). What the show adds at
        # the same time meets only the clip. Out of the round-trip test
        rp = self.replay.block(bs) if pg is None else None
        if rp is not None:
            if vol is not None:
                rp *= vol
            elif self._gain_now != 1.0:
                rp *= np.float32(self._gain_now)
            if self.replay.raw:
                rp = self.replay.ceiling.process(rp)
            y = y + rp
            np.clip(y, -1.0, 1.0, out=y)
            self.out_peak = float(np.abs(y).max())
            mk(("a recording played", pc()))
        out = y
        if aux is not None:
            out = np.empty((4, bs), np.float32)       # outputs 1-2, then 3 and 4
            out[:2] = y
            used = {o for s, outs in of.items() if s != AUX_MAIN for o in outs}
            mains = of.get(AUX_MAIN, ())              # the outputs that carry the main pair
            ag, reached = self.aux_gain, self._aux_g
            for o in (0, 1):
                # the output's own volume, under the main one: ramped over
                # the block it changes in, nothing done at 1
                g = max(0.0, float(ag[o])) if o < len(ag) else 1.0
                cur = g if reached[o] is None else reached[o]
                reached[o] = g
                gr = np.linspace(cur, g, bs, dtype=np.float32) if g != cur else None
                if gr is not None:
                    aux[o] *= gr
                elif g != 1.0:
                    aux[o] *= np.float32(g)
                a = aux[o:o + 1]                      # each through its EQ (out_eq), then a
                if o in used:                         # limiter of its own
                    a = self._eq_aux[o].process(a)
                    a = self._aux_lim[o].process(a, sr, reset=False)
                    np.clip(a, -1.0, 1.0, out=a)
                row = a[0]
                if o in mains:
                    # the main pair's own side (3 the left, 4 the right) as
                    # outputs 1-2 get it: past the output's limiter, it has
                    # been through the master's; at a volume of 1 and with
                    # the output's EQ flat, the same samples. The output's
                    # EQ shapes this copy too (a second filter on the same
                    # gains): what a boost adds here has no limiter after
                    # it, only the clip
                    m = y[o]
                    m = m * gr if gr is not None else m if g == 1.0 else m * np.float32(g)
                    row = row + self._eq_copy[o].process(m[None, :])[0]
                    np.clip(row, -1.0, 1.0, out=row)
                out[2 + o] = row
            self.aux_peak = (float(np.abs(out[2]).max()), float(np.abs(out[3]).max()))
        if pk is not None:
            # the meters: the pairs as they came in (_inputs), the outputs as
            # the driver gets them; each one this block's peak, or its fall
            lv = self._lv
            if lv is None:
                lv = self._lv = dict.fromkeys(METERS, 0.0)
            pk.update(zip(METERS, self.in_peaks))
            pk["main"] = self.out_peak
            if aux is not None:
                pk["out3"], pk["out4"] = self.aux_peak
            fall = self._lv_fall
            for name in METERS:
                p, v = pk.get(name, 0.0), lv[name] * fall
                lv[name] = p if p > v else v if v > 1e-6 else 0.0
            self.levels = tuple(lv[name] for name in METERS)
        elif self._lv is not None:                    # no longer asked for: at rest
            self._lv, self.levels = None, (0.0,) * len(METERS)
        mk(("outputs 3-4, meters", pc()))
        # the glitch test (gacha_glitch.ToneTest): everything above was made
        # as ever, the load is the show's, and a steady tone goes out in its
        # place on every output, under the main volume; the inputs are
        # listened to for it coming back
        gt = self.glitch
        if gt.on or gt.active:
            if gt.on and not gt.active:
                self._test_begin()
            gt.listen(raw)
            out = gt.mix(out, target)
        # the sound itself, watched (gacha_glitch.LoopWatch): this block as
        # the driver gets it, against the copy of outputs 1-2 an interface's
        # loopback pair brings back; it cannot lag by more than the
        # driver's own latencies, and a little
        lw = self.watch                               # (the Settings tab's tick: off, nothing runs)
        if lw.on:
            lw.max_lag = int(0.0015 * self.buffer_ms * sr) + 2 * bs
        lw.feed(raw, out)
        mk(("glitch watch", pc()))
        return out

    def _test_begin(self):
        """The glitch test starts: the tone from its zero, the counts from here."""
        self.glitch.begin()
        self.cad.mark()
        self._test0 = {"t": time.monotonic(), "late": self.late, "over": self.cad.over,
                       "xruns": self.dropped + self.underruns}


if __name__ == "__main__":                      # quick check from a terminal
    ins, outs = audio_devices()
    print("inputs:", [s for s, _ in ins])
    print("outputs:", [s for s, _ in outs])
    if len(sys.argv) >= 3:
        la = LiveAudio(sys.argv[1], sys.argv[2],
                       int(sys.argv[3]) if len(sys.argv) > 3 else 256)
        la.start()
        la.ready.wait(10)
        print("error:", la.error, "running:", la.running)
        try:
            while la.running:
                time.sleep(1.0)
                s = la.stats()
                print(f"in {s['in_peak']:.3f} out {s['out_peak']:.3f} load {s['load']:.2f} "
                      f"dropped {s['dropped']} late {s['late']} buffers {s['buffer_ms']:.1f} ms")
        except KeyboardInterrupt:
            pass
        la.stop()
