#!/usr/bin/env python3
"""
gacha_fx.py — the realtime audio racks, one per channel of the live mix.

Five channels: the live input through and the four generated stems (drums, layers,
chops, events; a section from the section engine and a generated song both
come as these stems), plus one per drum voice of a section (VOICES: kick,
snare, closed and open hat, ride, hat stutter, sub bass), summed into the
drums channel after their racks, so the drums channel is the kit's bus,
plus one for the looped file (LOOP: gacha_loop, a drum loop or a video's
sound on the clock's bar).
Each channel has a decay, eleven effects, a pan and a volume, every one a
knob from 0 to 1 (a MIDI CC 0..127 spread over it); for the effects:

    0          bypassed, no CPU spent
    small      a little of the effect on top of the dry sound
    1 (127)    fully wet: the dry sound is gone, only the effect remains
               (a reverb wash, only repeats, the filter fully closed)

Pitch and pan are the bipolar knobs: -1..1, off in the middle; pitch -12 to
+12 semitones, pan hard left to hard right. The pan is no effect in the
chain: it moves the channel's picture after the effects (pan_gains, an
equal-power law that narrows the stereo image towards the side it goes, so
a stereo stem never loses one of its channels), before the volume, and an
auto fx move on it wins over the knob while it is on (1/8 left, 1/8 right,
back to the centre), where the effects take the larger of the two.

The decay is the other knob that is no effect in the chain, and the one
that rests at 1: how long each sample of the channel plays, a Model:Cycles
track's decay. At 1 the samples are whole and nothing is done; below it
every sample (a drum hit, a chop, a one-shot, a layer's loop coming round)
closes over a time from its start, the longest setting (4 s) just under 1
down to the shortest (10 ms) at 0, each step of the knob the same ratio.
A rack only sees the mix of its channel, not where the samples start, so
the players apply it where they read the stems (Decay below, gacha_audio's
SectionPlayer and SongPlayer), before the rack: a delay or a reverb rings
on after the cut. An auto fx move on a decay knob (auto fx drums on the
voices, auto song's ride on the stems) closes it by its amount for as
long as it is on: the decay in force is the knob's times (1 - the move).

The decay random, the knob under it, is the decay left to chance, by
hand: at 0 nothing, at 1 a lot. Every sample draws at its start whether
it is picked (the knob is the share of the samples that are, none at 0,
every one at 1) and how far its decay closes then (to between 0.6 of the
decay knob and nothing: 360 ms down to the shortest with the decay at
rest), and draws again each time the loop brings it round, so no two
passes are the same and nothing ever changes inside a sample: it is in
time because the samples are. The drums rack's knob is every voice's, a
voice's own counts when it is higher; one-shots and pads fired by hand
are left alone.

The decay echo, the row under that one, is a pick and no amount: the dub
throw on what the decay cuts very short. A sample whose decay comes out at
or under the "short under" setting (60 ms: the shorter half of what the
decay random cuts, or a decay knob held that low) is caught as it starts,
the blip as it sounds, and comes back at the picked time of the bar
(DECAY_ECHO_TIMES: a 64th, a buzz, to 8 bars), "repeats" times, each
quieter and by "tone" darker than the one before. One echo at a time per
channel, and until it has rung out the channel's other samples wait (the
ones that would start meanwhile stay silent, whole: the echo alone in
their place) or, by the "others" setting, play on under it. Decay decides
at each sample's start (Decay._enter), DecayEcho below holds the repeats,
the players cut the blip and mix them in before the rack, so the rack's
delay, reverb and filter work on the echo like on the hit.

The EQ is a mixing desk's, three bands after the effects and before the
pan and the volume (EQ_BANDS, Rack.eq): a low shelf at 120 Hz, a wide bell
at 1 kHz, a high shelf at 6 kHz, each a gain from -15 to +15 dB, flat at 0.
It shapes the channel as it goes into the mix, its delays and reverbs with
it. A flat band is not run, so an EQ left alone costs nothing; a band in
use is one pedalboard filter (about 6 microseconds a block, 10 for the
three in a chain) whose gain follows the knob EQ_SLEW dB a second.
eq_response() is the same curve as numbers, for the window to draw.

Built on pedalboard plugins streamed block by block (`reset=False`) plus the
engine's tanh saturator (gain-compensated, so drive gets denser, not louder)
and a two-head delay-line pitch shifter of our own (pedalboard's PitchShift
takes a second to start producing sound in streaming mode; this one is a
tape-style shifter with 25 ms of latency and a little warble), and a phone
codec imitation (pedalboard's GSM codec needs 40 ms blocks to produce any
sound when streamed: a 3.4 kHz lowpass, 8 kHz sample-and-hold and 8-bit
mu-law give the same flavour at zero latency), and a reverse delay of our
own (ReverseDelay below: the typical pedal, a beat at a time backwards,
its echo fed back). A plugin handing back blocks
of varying length goes through a FIFO. Every amount is ramped over the
block it changes in, so knobs never zip. Delay time follows the beat
(`Rack.beat_s`, set from the song or the live clock): a dotted eighth, the
dub classic. What a knob does not say (the delay's time and feedback, the
reverb's room, the chorus rate...) is a setting shared by every rack,
FX_SETTINGS / FX_SET below, set from the GUI thread and read per block.

    rack = Rack(48000)
    rack.amounts["reverb"] = 0.4      # from any thread
    rack.vol = 0.8
    y = rack.process(x)               # (2, bs) float32 in, same out; audio thread
"""
import random
import time
from bisect import bisect_right

import numpy as np
from scipy.signal import lfilter
from pedalboard import (Bitcrush, Chorus, Delay, HighShelfFilter, LadderFilter, LowpassFilter,
                        LowShelfFilter, PeakFilter, Pedalboard, Phaser, Reverb)

# key, label, default, tooltip. Order = the chain order: the decay where the
# samples are read, then filters first, then the tone shapers, then the
# modulations, then time effects.
AUDIO_FX = [
    ("decay", "decay", 1.0, "How long each sample plays, a Model:Cycles track's decay: 1 the "
                            "samples whole (off), below it every hit, chop, one-shot and "
                            "layer loop closes over a time from its start, the longest "
                            "setting (4 s) just under 1 down to the shortest (10 ms) at 0; "
                            "before the effects, so a delay or a reverb rings on after the "
                            "cut. The drums knob shortens every voice, a voice's own knob "
                            "that voice further"),
    ("decayrnd", "decay random", 0.0, "The decay left to chance, in time: 0 nothing; higher, "
                                      "that share of the samples (every one at 1) is cut short "
                                      "at random, each drawing at its start how short (from "
                                      "0.6 of the decay knob down to the shortest, 10 ms) and "
                                      "again each time the loop comes round, never inside a "
                                      "sample. The drums knob is every voice's, a voice's own "
                                      "counts when it is higher; one-shots and pads are left "
                                      "alone"),
    ("decayecho", "decay echo", 0.0, "The dub throw on what the decay cuts very short (the decay "
                                     "random's shortest, or a decay knob held that low): such a "
                                     "blip is caught as it starts and comes back at this time of "
                                     "the bar, following the tempo (1/64 a buzz, 3/16 the dotted "
                                     "eighth, up to 8 bars), each repeat quieter and darker, one "
                                     "echo at a time; until it has rung out the channel's other "
                                     "samples wait (or play on: the settings, with how short is "
                                     "short, the repeats and the tone). Before the effects. The "
                                     "drums pick is every voice's, a voice's own wins"),
    ("highpass", "highpass", 0.0, "Ladder highpass sweeping up from 20 Hz to 8 kHz; "
                                  "thins the sound to a whisper at full"),
    ("lowpass", "lowpass", 0.0, "Ladder lowpass sweeping down from 20 kHz to 150 Hz, "
                                "resonance rising with it; the club door closing"),
    ("drive", "drive", 0.0, "The engine's tanh saturator, gain-compensated: denser, "
                            "not louder; up to the gain setting (30 dB) into the shaper "
                            "at full, a lowpass (tone) on the driven sound"),
    ("crush", "bitcrush", 0.0, "Bit depth from 16 down to the bits setting (3) at full, "
                               "crossfaded in"),
    ("lofi", "lo-fi codec", 0.0, "Phone codec: 3.4 kHz lowpass, a sample-and-hold at the "
                                 "rate setting (8 kHz), mu-law at the bits setting (8), "
                                 "crossfaded in"),
    ("chorus", "chorus", 0.0, "Chorus, depth and mix rising together; rate, delay and "
                              "feedback in the settings"),
    ("phaser", "phaser", 0.0, "Phaser, depth, feedback and mix rising together; rate and "
                              "centre in the settings"),
    ("pitch", "pitch", 0.0, "Pitch shift: off in the middle, down by the range setting "
                            "(12 semitones) at the bottom, up by it at the top; the shift "
                            "fades in over the first semitones"),
    ("delay", "delay", 0.0, "Tempo-synced delay at the time setting (a dotted eighth), "
                            "the feedback setting its repeats; this knob the wet mix, only "
                            "repeats at full"),
    ("reverse", "reverse delay", 0.0, "Reverse delay: the time's worth of sound played "
                                      "backwards, that much late, the reversed echo fed back "
                                      "so the repeats come backwards, forwards, backwards; "
                                      "the time and the feedback in the settings, this knob "
                                      "the wet mix, only echoes at full"),
    ("reverb", "reverb", 0.0, "Reverb at the size, damping and width settings; this knob "
                              "the wet mix, gentle over its first half, a wash at full"),
    ("pan", "pan", 0.0, "Pan after the effects: the centre in the middle, hard left at the "
                        "bottom, hard right at the top; equal power, the stereo picture "
                        "narrowing towards the side it goes"),
]
BIPOLAR = {"pitch", "pan"}               # -1..1 knobs, off at 0 in the middle
AT_SOURCE = {"decay", "decayrnd", "decayecho"}   # knobs the players apply where the samples
                                         # are read (Decay below), off at their default
PICKS = {"decayecho"}                    # ...of which a pick from a list (DECAY_ECHO_TIMES), the
                                         # knob's value the row picked, 0 the first (off)
NOT_IN_CHAIN = {"pan"} | AT_SOURCE       # knobs of the rack that are no effect in its chain
                                         # (the pan is applied after the effects)
CHANNELS = ("live", "drums", "layers", "chops", "events")   # live = the input through
STEM_CHANNELS = CHANNELS[1:]
# the drum voices of a section, each a stem of its own with its own rack,
# summed into the drums channel (the bus) above; the first six are the MIDI
# out's roles (gacha_midi.DRUM_ROLES), the sub bass has no note
VOICES = ("kick", "snare", "hihat", "ohat", "ride", "glitch", "sub")
VOICE_LABELS = {"kick": "kick", "snare": "snare", "hihat": "closed hat", "ohat": "open hat",
                "ride": "ride", "glitch": "hat stutter", "sub": "sub bass"}
LOOP = "loop"                            # the looped file's channel (gacha_loop): a rack of its
                                         # own, no stem (not under A/B, no F key)
ALL_CHANNELS = CHANNELS + VOICES + (LOOP,)   # every rack there is
PITCH_DEAD = 0.04                        # |pitch| below this = off (knob centre)
# the EQ of a rack (Rack.eq, a gain in dB per band, flat at 0), a mixing
# desk's three bands after the effects: (key, label, kind, Hz, Q), a shelf's
# frequency the middle of its slope
EQ_BANDS = (("low", "low", "lowshelf", 120.0, 0.7071),
            ("mid", "mid", "peak", 1000.0, 0.7071),
            ("high", "high", "highshelf", 6000.0, 0.7071))
EQ_DB = 15.0                             # a band's reach, up or down
EQ_DEAD = 0.25                           # |dB| below this is flat: the band is not run at all
EQ_SLEW = 300.0                          # dB a second: how fast a band follows its knob (the
                                         # whole reach in 50 ms), so a jump never clicks
EQ_CHUNK = 32                            # frames between two steps of a gain on its way
EQ_TAIL = 0.05                           # s a band runs on at 0 dB before it is left out
EQ_PRIME = 8192                          # frames: longer than any block a filter will be given


def eq_response(gains, freqs, sr=48000):
    """What the EQ does to each of `freqs` (Hz), in dB, with the bands at
    `gains` ({band: dB}): the curve the window draws. The filters are the
    cookbook's biquads (R. Bristow-Johnson), the ones pedalboard's shelves
    and bell are made from, so this is the sound's own curve."""
    z = np.exp(-2j * np.pi * np.asarray(freqs, dtype=np.float64) / sr)
    h = np.ones(z.shape, dtype=np.complex128)
    for key, _l, kind, hz, q in EQ_BANDS:
        db = float(gains.get(key, 0.0))
        if abs(db) < EQ_DEAD:
            continue
        a = 10.0 ** (db / 40.0)
        w = 2.0 * np.pi * hz / sr
        cs, al = np.cos(w), np.sin(w) / (2.0 * q)
        if kind == "peak":
            b = (1.0 + al * a, -2.0 * cs, 1.0 - al * a)
            d = (1.0 + al / a, -2.0 * cs, 1.0 - al / a)
        else:
            s = 1.0 if kind == "lowshelf" else -1.0     # the high shelf: the low one mirrored
            r = 2.0 * np.sqrt(a) * al
            b = (a * ((a + 1) - s * (a - 1) * cs + r), s * 2.0 * a * ((a - 1) - s * (a + 1) * cs),
                 a * ((a + 1) - s * (a - 1) * cs - r))
            d = ((a + 1) + s * (a - 1) * cs + r, -s * 2.0 * ((a - 1) + s * (a + 1) * cs),
                 (a + 1) + s * (a - 1) * cs - r)
        h *= (b[0] + b[1] * z + b[2] * z * z) / (d[0] + d[1] * z + d[2] * z * z)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-9))


def pan_gains(p):
    """The four gains of a pan at `p` (-1..1): (mid to left, mid to right,
    side kept). The mid (L+R)/2 goes through an equal-power law (unity in
    the middle, +3 dB on one side at the end), the side (L-R)/2 shrinks
    with |p|, so a stereo stem narrows towards where it goes and a mono
    one moves whole."""
    p = max(-1.0, min(1.0, float(p)))
    th = (p + 1.0) * np.pi / 4.0
    return np.sqrt(2.0) * np.cos(th), np.sqrt(2.0) * np.sin(th), 1.0 - abs(p)


def _tanh_drive(x, amount, db=30.0, bias=0.15):
    """Soft saturation, RMS matched by a fixed curve so the level holds;
    `db` the push into the shaper at amount 1."""
    d = 10 ** (amount * db / 20)                              # up to +db
    y = np.tanh(x * d + bias) - np.tanh(bias)
    return y * (0.3 / max(1e-6, np.tanh(0.3 * d)))            # compensate


class LoFi:
    """A phone line: the band above 3.4 kHz gone, 8 kHz sample-and-hold
    (the decimation phase carries across blocks), 8-bit mu-law companding."""

    def __init__(self, sr, rate=8000.0):
        self.sr = int(sr)
        self.step = self.sr / rate                           # 6 at 48 kHz, set per block
        self.lp = LowpassFilter(cutoff_frequency_hz=3400.0)
        self.phase = 0.0                                     # next sample to hold
        self.held = np.zeros((2, 1), np.float32)

    def reset(self):
        self.lp.reset()
        self.phase = 0.0
        self.held[:] = 0.0

    def process(self, x, rate=8000.0, bits=8):
        """The line at `rate` Hz of sample-and-hold and `bits` of mu-law."""
        bs = x.shape[1]
        self.step = self.sr / max(100.0, float(rate))
        y = self.lp.process(x, self.sr, reset=False)
        # hold points: every `step` frames from the carried phase
        k = np.arange(bs)
        holds = np.floor((k - self.phase) / self.step + 1e-9) >= 0
        # index of the most recent hold point at or before each frame
        n_new = int(np.floor((bs - 1 - self.phase) / self.step)) + 1 if self.phase <= bs - 1 else 0
        out = np.empty_like(y)
        if n_new <= 0:
            out[:] = self.held
        else:
            pts = (self.phase + self.step * np.arange(n_new)).astype(np.int64)
            pts = np.clip(pts, 0, bs - 1)
            vals = y[:, pts]
            idx = np.searchsorted(pts, k, side="right") - 1        # -1 before the first
            out[:] = np.where(idx[None, :] >= 0, vals[:, np.clip(idx, 0, None)], self.held)
            self.held = vals[:, -1:].copy()
            self.phase = self.phase + self.step * n_new - bs
        mu = 255.0
        q = float(2 ** (max(2, int(bits)) - 1) - 1)                      # 127 at 8 bits
        c = np.sign(out) * np.log1p(mu * np.abs(out)) / np.log1p(mu)   # compress
        c = np.round(c * q) / q                                          # the word
        return (np.sign(c) * (np.expm1(np.abs(c) * np.log1p(mu)) / mu)).astype(np.float32)


class PitchShifter:
    """Two read heads sweeping a ring buffer at a rate of 2^(semitones/12)
    relative to the write head, each fading in and out over a window and
    offset by half of it so one is always loud: the granular / doppler
    shifter of old rack units. Latency is half the window."""

    def __init__(self, sr, window_s=0.05):
        self.sr = int(sr)
        self.win = max(64, int(window_s * sr))               # frames
        self.n = 1 << (self.win * 4).bit_length()            # ring, power of 2
        self.ring = np.zeros((2, self.n), np.float32)
        self.wpos = 0
        self.phase = 0.0                                     # head A, 0..1

    def reset(self):
        self.ring[:] = 0.0
        self.phase = 0.0

    def process(self, x, semitones):
        bs = x.shape[1]
        idx = (self.wpos + np.arange(bs)) % self.n
        self.ring[:, idx] = x
        ratio = 2.0 ** (semitones / 12.0)
        # the heads move against the write head by (1 - ratio) frames per
        # frame; their delay runs over 0..win and wraps, cross-faded
        step = (1.0 - ratio) / self.win
        ph_a = (self.phase + step * np.arange(bs)) % 1.0
        self.phase = float((self.phase + step * bs) % 1.0)
        out = np.zeros_like(x)
        for ph in (ph_a, (ph_a + 0.5) % 1.0):
            delay = ph * self.win
            pos = (self.wpos + np.arange(bs) - delay) % self.n
            i0 = np.floor(pos).astype(np.int64)
            fr = (pos - i0).astype(np.float32)
            i1 = (i0 + 1) % self.n
            g = (0.5 - 0.5 * np.cos(2.0 * np.pi * ph)).astype(np.float32)   # Hann
            out += (self.ring[:, i0] * (1.0 - fr) + self.ring[:, i1] * fr) * g
        self.wpos = (self.wpos + bs) % self.n
        return out


# the effects' settings, one for every channel's rack (the AudioFX tab's
# block under the racks): what the knob in the grid does not say. A row:
# (ident, effect key, label, kind, lo, hi, default, suffix, what); kind
# "int" a whole number, "dbl" one decimal, "list" a menu, lo the (name,
# value) pairs and default a name. FX_SET holds the values (a menu's as its
# number), set from the GUI thread and read per block.
DELAY_TIMES = [("1/32", 1 / 32), ("1/16", 1 / 16), ("1/12", 1 / 12), ("1/8", 1 / 8),
               ("3/16", 3 / 16), ("1/4", 1 / 4), ("3/8", 3 / 8), ("1/2", 1 / 2),
               ("1 bar", 1.0)]
REV_TIMES = [("1/64", 1 / 64), ("1/32", 1 / 32), ("1/16", 1 / 16), ("1/8", 1 / 8),
             ("1/4", 1 / 4), ("1/2", 1 / 2), ("1 bar", 1.0)]
# the decay echo row's picks: the echo's time as a fraction of the bar (bars past 1)
DECAY_ECHO_TIMES = [("off", 0.0), ("1/64", 1 / 64), ("1/32", 1 / 32), ("1/16", 1 / 16),
                    ("1/8", 1 / 8), ("3/16", 3 / 16), ("1/4", 1 / 4), ("3/8", 3 / 8),
                    ("1/2", 1 / 2), ("1 bar", 1.0), ("2 bars", 2.0), ("4 bars", 4.0),
                    ("8 bars", 8.0)]
ECHO_OTHERS = [("wait", 1.0), ("play on", 0.0)]
FX_SETTINGS = [
    ("hp_res", "highpass", "resonance", "int", 0, 100, 60, " %",
     "how much the ladder rings at its cutoff with the knob up; 0 none, 100 a whistle"),
    ("hp_drive", "highpass", "drive", "dbl", 1.0, 10.0, 1.0, "",
     "the ladder's input gain: 1 clean, up to 10 for a filter that saturates"),
    ("lp_res", "lowpass", "resonance", "int", 0, 100, 75, " %",
     "how much the ladder rings at its cutoff with the knob up; 0 none, 100 a whistle"),
    ("lp_drive", "lowpass", "drive", "dbl", 1.0, 10.0, 1.0, "",
     "the ladder's input gain: 1 clean, up to 10 for a filter that saturates"),
    ("drv_gain", "drive", "gain", "int", 6, 40, 30, " dB",
     "the push into the shaper with the knob at full: 6 a warm edge, 40 a fuzz"),
    ("drv_tone", "drive", "tone", "dbl", 1.0, 16.0, 8.0, " kHz",
     "a lowpass on the driven sound: low dark and woolly, high open and fizzy"),
    ("crush_bits", "crush", "bits at full", "int", 1, 12, 3, " bits",
     "the bit depth the knob reaches at full, down from 16: 1 a square buzz, 8 a sampler"),
    ("lofi_rate", "lofi", "rate", "dbl", 2.0, 16.0, 8.0, " kHz",
     "the sample-and-hold rate of the phone line: 2 kHz a growl of aliasing, 8 a phone"),
    ("lofi_bits", "lofi", "bits", "int", 3, 12, 8, " bits",
     "the mu-law word: 3 crackles, 8 a phone, 12 nearly clean"),
    ("cho_rate", "chorus", "rate", "dbl", 0.1, 5.0, 0.8, " Hz",
     "the modulation's speed: slow a wide shimmer, fast a wobble"),
    ("cho_delay", "chorus", "delay", "dbl", 1.0, 20.0, 7.0, " ms",
     "the centre delay: short a flange, long a doubling"),
    ("cho_fb", "chorus", "feedback", "int", 0, 90, 0, " %",
     "the delayed sound fed back: 0 a chorus, high a flanger's metal"),
    ("pha_rate", "phaser", "rate", "dbl", 0.1, 5.0, 0.6, " Hz",
     "the sweep's speed: slow a slow swirl, fast a tremolo"),
    ("pha_centre", "phaser", "centre", "int", 200, 5000, 1300, " Hz",
     "the centre of the sweep: low in the body, high in the air"),
    ("pitch_range", "pitch", "range", "int", 1, 24, 12, " st",
     "the semitones at the knob's ends: 12 an octave each way, 1 a fine detune, 24 two"),
    ("dly_time", "delay", "time", "list", DELAY_TIMES, None, "3/16", "",
     "the delay's time as a fraction of the bar, following the tempo: 3/16 the dotted "
     "eighth, 1/12 a triplet, 1 bar a whole one"),
    ("dly_fb", "delay", "feedback", "int", 0, 95, 45, " %",
     "the echo fed back: 0 one repeat, 95 % a long tail"),
    ("rev_time", "reverse", "time", "list", REV_TIMES, None, "1/4", "",
     "the reverse delay's time as a fraction of the bar, following the tempo: that much "
     "sound is played backwards that much late (a beat by default; a 64th is a buzz at "
     "the grain of the tempo, a bar a whole phrase turned round)"),
    ("rev_fb", "reverse", "feedback", "int", 0, 95, 50, " %",
     "the reversed echo's share fed back into the line, so the repeats alternate "
     "backwards and forwards; 0 one echo, 95 % a long tail (soft-clipped, it cannot run "
     "away)"),
    ("rvb_size", "reverb", "size", "int", 0, 100, 65, " %",
     "the room: small a closet, 100 a hall that hardly decays"),
    ("rvb_damp", "reverb", "damping", "int", 0, 100, 50, " %",
     "how fast the highs die in the tail: 0 bright and metallic, 100 dark and soft"),
    ("rvb_width", "reverb", "width", "int", 0, 100, 100, " %",
     "the stereo spread of the tail: 0 mono, 100 wide"),
    # the decay's, last in the table (the stock MIDI map gives the rows above their CCs)
    ("dec_min", "decay", "shortest", "int", 1, 200, 10, " ms",
     "how long a sample plays with the knob at 0: 10 ms a click of its attack, 50 a blip"),
    ("dec_max", "decay", "longest", "dbl", 0.5, 30.0, 4.0, " s",
     "how long a sample plays with the knob just under 1 (at 1 it is whole): the knob runs "
     "from the shortest to this, each step the same ratio, so half way is 200 ms"),
    ("dec_shape", "decay", "shape", "int", 0, 100, 50, " %",
     "how the sample closes over that time: 0 a pluck, falling from the start; 50 a "
     "straight fade; 100 a gate, held full and cut at the end"),
    # the decay echo's (their MIDI rows are at the table's end: gacha.ECHO_SETTINGS)
    ("echo_short", "decayecho", "short under", "int", 10, 500, 60, " ms",
     "how short a sample's decay must come out for the echo to catch it: 60 ms is the shorter "
     "half of what the decay random cuts, 10 only its clicks, 500 nearly anything a decay "
     "touches"),
    ("echo_reps", "decayecho", "repeats", "int", 1, 16, 4, "",
     "how many times the blip comes back, each quieter down to a faint last one; the channel "
     "is free again after that many times the echo's time (8 bars at the most, so a long "
     "time has fewer)"),
    ("echo_tone", "decayecho", "tone", "int", 0, 100, 30, " %",
     "how much darker each repeat is than the one before: 0 every repeat as bright as the "
     "blip, 100 a tape echo sinking into the floor"),
    ("echo_others", "decayecho", "others", "list", ECHO_OTHERS, None, "wait", "",
     "what the channel's other samples do while an echo rings: wait (the ones that would "
     "start meanwhile stay silent, the echo alone in their place, back whole once it has "
     "rung out) or play on (the echo over the pattern; still one echo at a time)"),
]
FX_SET = {ident: (dict(lo)[default] if kind == "list" else float(default))
          for ident, _fx, _l, kind, lo, _hi, default, _s, _w in FX_SETTINGS}


# ------------------------------------------------------------------- the decay

DECAY_OFF = 0.999        # the knob at or above this: the samples whole, nothing done
DECAY_REOPEN = 0.001     # s: the gain is back at 1 this long before the next sample starts
DECAY_FAR = 1 << 40      # frames: no sample before / after, in a table that does not loop
DECAY_RAND_OFF = 0.005   # the decay random under this: off
DECAY_RAND_MIN = 0.4     # a sample the decay random picks closes by this share of the decay knob
                         # at the least (so it is heard on a drum: 0.6 of a knob at rest is
                         # 360 ms) and by all of it at the most (the shortest there is)


def decay_time(d):
    """Seconds a sample plays with the knob at `d` (0..1; a number, or an
    array of them): the shortest setting at 0 to the longest at 1, each
    step the same ratio."""
    lo = max(0.001, float(FX_SET.get("dec_min", 10.0)) / 1000.0)
    hi = max(lo, float(FX_SET.get("dec_max", 4.0)))
    if isinstance(d, np.ndarray):
        return lo * (hi / lo) ** np.clip(d, 0.0, 1.0)
    return lo * (hi / lo) ** max(0.0, min(1.0, float(d)))


def decay_env(age, until, d, sr):
    """The gain of a sample `age` frames after its start (an array, any
    shape) with the knob at `d`: 1 at the start, 0 from decay_time(d) on,
    the fall between them the shape setting's (a power of the time left:
    4 a pluck, 1 a straight fade, 1/4 a gate). `until`, the frames to the
    next sample's start (the same shape, or None for a sample alone),
    brings the gain back to 1 over the last DECAY_REOPEN before it, so the
    next attack is whole and nothing steps. `d` may be an array, the knob
    frame by frame (each sample its own: the decay random); a frame whose
    knob is at 1 is whole."""
    each = isinstance(d, np.ndarray)
    if each:
        g = np.maximum(1.0 - age / np.maximum(decay_time(d) * sr, 1.0), 0.0)
    else:
        T = max(1.0, decay_time(d) * sr)
        g = np.maximum(1.0 - age * (1.0 / T), 0.0)        # the ages are never negative
    c = 4.0 ** ((50.0 - max(0.0, min(100.0, float(FX_SET.get("dec_shape", 50.0))))) / 50.0)
    if c != 1.0:
        g = g ** c
    if until is not None:
        a = max(1.0, DECAY_REOPEN * sr)
        if until.min() < a:                               # a start close ahead (few blocks have one)
            g += (1.0 - g) * np.maximum(1.0 - until * (1.0 / a), 0.0)
    if each:
        g = np.where(d >= DECAY_OFF, 1.0, g)
    return g.astype(np.float32)


DECAY_ECHO_MAX = 8.0     # bars: an echo never rings (nor keeps its channel waiting) longer
DECAY_ECHO_FIRST = 0.7   # the first repeat's level against the blip's...
DECAY_ECHO_LAST = 0.12   # ...and the last one's, the ones between at even ratios
DECAY_ECHO_START = 0.002 # s: a read that comes into a sample this far in at the most caught its start
DECAY_ECHO_AGAIN = 0.06  # s: the same sample come into again this soon is the same hit (the
                         # stretch reads a start in two grains)
DECAY_ECHO_KEEP = 1.0    # s (and four times the sample's length) a waiting sample's mark outlives
                         # its echo: it stays silent to its end, then the mark is void
PLAYS, WAITS, THROWN = 0, 1, 2   # a sample under the decay echo: as ever; silent, an echo rings;
                                 # the one the echo took (it closes for good, no reopening)


def decay_echo_bars(v):
    """The decay echo row's pick (a rack's amounts["decayecho"]: the index
    into DECAY_ECHO_TIMES) as bars; 0 off."""
    i = int(round(float(v)))
    return DECAY_ECHO_TIMES[i][1] if 0 < i < len(DECAY_ECHO_TIMES) else 0.0


def decay_echo_levels(bars):
    """The repeats of an echo `bars` long a time: their levels against the
    blip, as many as the repeats setting says and DECAY_ECHO_MAX has room
    for, from DECAY_ECHO_FIRST down to DECAY_ECHO_LAST at even ratios."""
    reps = int(max(1, min(16, round(float(FX_SET.get("echo_reps", 4.0))))))
    reps = max(1, min(reps, int(DECAY_ECHO_MAX / max(1e-6, bars) + 1e-9)))
    if reps == 1:
        return [DECAY_ECHO_FIRST]
    q = (DECAY_ECHO_LAST / DECAY_ECHO_FIRST) ** (1.0 / (reps - 1))
    return [DECAY_ECHO_FIRST * q ** k for k in range(reps)]


class Onsets:
    """Where a stem's samples start, as Decay reads it: for the frames from
    one start up to the next, `lo` that start and `hi` the next, row by row
    (arrays, and the same as lists for a lookup of one frame). And each
    row's draw for the decay random: `c`, under the knob the sample is
    picked, and `u`, how far its decay closes then; `wrap` is the row of a
    loop's last sample, whose ringing round the loop's end is row 0 (the
    two rows one sample, one draw), None in a table that does not loop;
    `last` the row the plain read was in when it was last asked. The decay
    echo's marks, None until one is made: `b` a row's (PLAYS, WAITS,
    THROWN) and `e` the frame of the player's clock it is void from."""
    __slots__ = ("lo", "hi", "lol", "hil", "c", "u", "wrap", "last", "b", "e")

    def __init__(self, starts, loop=False):
        self.lo = np.ascontiguousarray(starts[:-1], np.int64)
        self.hi = np.ascontiguousarray(starts[1:], np.int64)
        self.lol, self.hil = self.lo.tolist(), self.hi.tolist()
        k = len(self.lol)
        self.c = np.random.random(k)
        self.u = DECAY_RAND_MIN + (1.0 - DECAY_RAND_MIN) * np.random.random(k)
        self.wrap = k - 1 if loop else None
        if loop:
            self.c[0], self.u[0] = self.c[k - 1], self.u[k - 1]
        self.last = None
        self.b = self.e = None


def onset_table(frames, n=None):
    """Sample starts (frames, any order) as the table Decay reads (Onsets):
    sorted, each once, with a start before the first and one after the
    last, the loop's own round its ends (`n`, its length), or none at all
    (a song); None when there is no start."""
    a = np.asarray(list(frames), np.int64)
    if not a.size:
        return None
    if n:
        a = np.unique(a % int(n))
        return Onsets(np.concatenate([[a[-1] - int(n)], a, [a[0] + int(n)]]), loop=True)
    a = np.unique(a)
    return Onsets(np.concatenate([[-DECAY_FAR], a, [DECAY_FAR]]))


class Decay:
    """The decay knobs of a player's stems, applied where the stems are
    read. `values` ({stem: knob}, a stem left out is at 1) is set per block
    by LiveAudio from the racks, `tables` ({stem: onset_table}) by the
    player from what it plays. begin() once per block, then gain(stem,
    frames) for the frames read (loop frames, any shape: the gain follows
    what is read, so a repeated or reversed slice carries its own decay)
    and clip(stem) for a one-shot; a knob that moved is ramped over the
    block, as the racks do. None wherever nothing is to be done. The
    plain read, a run of frames in a row (`run`), is the cheap one: with
    no start inside it the gain is one sample's envelope, and nothing at
    all once that sample has closed (0.0, most blocks of a short decay).

    The decay random (`rand`, {stem: knob}, set per block like `values`):
    each sample has a draw (Onsets.c, .u), picked when c is under the
    knob, its decay then the knob's times (1 - u). A draw is made again
    when a forward read of the loop enters the sample (`fresh`: the
    player's own read, a stretch's grain from its new half on, a song),
    so each pass is another; a repeat, a break's slices, the fragments
    read the draws as they are. A stretch's grains are followed row by
    row (_cross), so each sample is entered once per pass at any speed.

    The decay echo (`echo`, {stem: its time in bars}, set per block too;
    `bar`, a bar in output frames, by the player): the same forward read
    coming into a sample at its start decides (_enter, with `at`, the
    output frame of the block the read's first frame sounds at): its decay
    short enough and no echo ringing on the stem, it is thrown (`throws`,
    for the player to cut the blip and start DecayEcho; `busy`, the frame
    of the clock the echo has rung out at); an echo ringing, it waits,
    silent to its end (Onsets.b, .e), or plays on by the others setting.
    The clock is output frames, counted by begin(bs)."""

    def __init__(self, sr):
        self.sr = int(sr)
        self._reopen = max(1.0, DECAY_REOPEN * self.sr)
        self._ar = np.arange(4096)        # frames into a run
        self.values = {}                  # stem -> knob 0..1, set by LiveAudio per block
        self.rand = {}                    # stem -> its decay random knob, the same way
        self.tables = {}                  # stem -> its samples' starts (onset_table)
        self._now = {}                    # stem -> (knob, random) reached, while either is on
        self._blk = {}                    # stem -> (knob at the block's start, at its end,
                                          #          random at its start, at its end)
        self.echo = {}                    # stem -> its decay echo's time in bars, set per block
        self.bar = 0.0                    # a bar in output frames (the player's, per block)
        self.clock = 0                    # output frames before this block's first
        self._bs = 0
        self.busy = {}                    # stem -> the frame of the clock its echo has rung out at
        self.throws = []                  # this block's: (stem, row, output frame of the block
                                          #                its sample starts at, decay, bars)
        self._thrown = {}                 # stem -> (row, frame of the clock): its last throw
        self._marked = {}                 # stem -> the frame its table's last mark is void from

    def begin(self, bs=0):
        """Once per block (`bs` its frames, the clock's), before the reads:
        the stems the decay or its random is on for, or still on its way
        off, or that an echo holds."""
        self.clock += self._bs
        self._bs = int(bs)
        if self.throws:
            self.throws = []
        if self.busy:
            for name in [n for n, end in self.busy.items() if end <= self.clock]:
                del self.busy[name]
        if self._marked:
            for name in [n for n, end in self._marked.items() if end <= self.clock]:
                del self._marked[name]
                t = self.tables.get(name)
                if t is not None:
                    t.b = t.e = None
        vals, rnd, now = self.values, self.rand, self._now
        held = self.busy or self._marked
        if not vals and not rnd and not now and not held:
            if self._blk:
                self._blk = {}
            return
        blk = {}
        for name in set(vals) | set(rnd) | set(now) | set(self.busy) | set(self._marked):
            d = float(vals.get(name, 1.0))
            d = 1.0 if d >= DECAY_OFF else max(0.0, d)
            r = min(1.0, float(rnd.get(name, 0.0)))
            r = r if r >= DECAY_RAND_OFF else 0.0
            d0, r0 = now.get(name, (1.0, 0.0))
            if d < 1.0 or r > 0.0 or d0 < 1.0 or r0 > 0.0 or name in self.busy \
                    or name in self._marked:
                blk[name] = (d0, d, r0, r)
        self._blk = blk
        self._now = {name: (d, r) for name, (_d0, d, _r0, r) in blk.items() if d < 1.0 or r > 0.0}

    @property
    def on(self):
        return bool(self._blk)

    @staticmethod
    def _knob(t, j, d, r):
        """The decay of the samples in rows `j` (a row, or an array of
        them) of table `t` with the knob at `d` and the random at `r`: the
        knob, closed by its depth for a sample the random picked."""
        if r <= 0.0 or t is None:
            return d
        if isinstance(j, np.ndarray):
            return np.where(t.c[j] < r, d * (1.0 - t.u[j]), d)
        return d * (1.0 - float(t.u[j])) if t.c[j] < r else d

    @staticmethod
    def _draw(t, j):
        """Row `j` of `t` draws anew (the decay random): the loop's last
        sample for its ringing round the loop's end too, which never draws
        of its own."""
        if t.wrap is not None and j == 0:
            return
        t.c[j] = random.random()
        t.u[j] = DECAY_RAND_MIN + (1.0 - DECAY_RAND_MIN) * random.random()
        if j == t.wrap:
            t.c[0], t.u[0] = t.c[j], t.u[j]

    def _cross(self, name, t, j, k0, idx, at, st):
        """The rows `j` of a forward read's frames `idx`: every sample it
        comes into is entered, from where the read before it left off
        (`t.last`). `k0` 0: the plain read, frames in a row from block to
        block. Above 0: a stretch's grain, whose frames overlap the grain
        before's (slower than the section) or leave a gap after it
        (faster), so its rows are followed by name: the ones past the last
        row entered, each once, none missed."""
        if k0 <= 0:
            ref = t.last
            t.last = int(j[-1])
            first = int(j[0])
            if first != ref:
                self._enter(name, t, first, int(idx[0]) - t.lol[first], at, st)
            if first != t.last:
                for p in (np.flatnonzero(j[1:] != j[:-1]) + 1).tolist():
                    row = int(j[p])
                    self._enter(name, t, row, int(idx[p]) - t.lol[row], at + p, st)
            return
        pos = [0]
        if int(j[0]) != int(j[-1]):
            pos += (np.flatnonzero(j[1:] != j[:-1]) + 1).tolist()
        rows = [int(j[p]) for p in pos]
        if t.last in rows:                # the rows up to it were entered by the grains before
            i = len(rows) - rows[::-1].index(t.last)
            pos, rows = pos[i:], rows[i:]
        for p, row in zip(pos, rows):
            self._enter(name, t, row, int(idx[p]) - t.lol[row], at + p, st)
        if rows:
            t.last = rows[-1]

    def _enter(self, name, t, j, age, k, st):
        """A forward read comes into row `j` of stem `name`, `age` frames
        into the sample, at output frame `k` of the block. The sample draws
        anew (the decay random), then the decay echo decides what it is:
        thrown (at its start, its decay short, no echo ringing), waiting
        (an echo ringing and the others waiting), or a sample as ever."""
        if t.wrap is not None and j == 0:
            return                        # the last sample ringing round the loop's end: no new one
        now = self.clock + k
        end = self.busy.get(name)
        ringing = end is not None and end > now
        if ringing:                       # the hit the echo took, read again (a second grain)?
            th = self._thrown.get(name)
            if th is not None and th[0] == j and now - th[1] < DECAY_ECHO_AGAIN * self.sr:
                return
        if st[2] > 0.0 or st[3] > 0.0:
            self._draw(t, j)
        bars = self.echo.get(name, 0.0)
        if not ringing and bars <= 0.0:
            if t.b is not None:
                self._mark(name, t, j, PLAYS, 0)
            return
        wait = float(FX_SET.get("echo_others", 1.0)) >= 0.5
        mark = PLAYS
        if ringing:
            mark = WAITS if wait else PLAYS
        elif self.bar > 0.0 and age <= DECAY_ECHO_START * self.sr:
            dj = self._knob(t, j, st[1], st[3])
            T = decay_time(dj)
            if dj < DECAY_OFF and T <= float(FX_SET.get("echo_short", 60.0)) / 1000.0:
                n = len(decay_echo_levels(bars))
                blip = min(int(T * self.sr) + 1, t.hil[j] - t.lol[j])
                end = self.busy[name] = now + int(n * bars * self.bar) + blip
                self._thrown[name] = (j, now)
                self.throws.append((name, j, k, dj, bars))
                mark = THROWN if wait else PLAYS
        if mark != PLAYS or t.b is not None:
            keep = 4 * (t.hil[j] - t.lol[j]) + int(DECAY_ECHO_KEEP * self.sr)
            self._mark(name, t, j, mark, (end or now) + keep)

    def _mark(self, name, t, j, mark, until):
        """Row `j` of `t` is `mark` until frame `until` of the clock."""
        if t.b is None:
            t.b = np.zeros(len(t.lol), np.int8)
            t.e = np.zeros(len(t.lol), np.int64)
        t.b[j], t.e[j] = mark, until
        if j == t.wrap:                   # its ringing round the loop's end with it
            t.b[0], t.e[0] = mark, until
        if mark != PLAYS and until > self._marked.get(name, 0):
            self._marked[name] = until

    def _held(self, g, t, j, age, until, st, m, rnd):
        """The gain `g` of rows `j` with the decay echo's marks on it: a
        waiting sample silent; the one an echo took closing for good, no
        reopening before the next start (it waits) but shut by it."""
        f = np.where(t.e[j] > self.clock, t.b[j], PLAYS)
        if not f.any():
            return g
        th = f == THROWN
        if th.any():
            shut = np.minimum(until * (1.0 / self._reopen), 1.0)
            g = np.where(th, self._env(age, None, st, m, t if rnd else None, j) * shut, g)
        return np.where(f == WAITS, 0.0, g).astype(np.float32, copy=False)

    def _one(self, age, until, d, r, t, j):
        dj = self._knob(t, j, d, r)
        if isinstance(dj, np.ndarray):
            return decay_env(age, until, dj, self.sr)
        return decay_env(age, until, dj, self.sr) if dj < DECAY_OFF else 1.0

    def _env(self, age, until, st, m, t=None, j=None):
        d0, d1, r0, r1 = st
        g = self._one(age, until, d1, r1, t, j)
        if d0 != d1 or r0 != r1:          # a knob moved: across the frames asked for; a
            # sample that starts inside them was never heard under the old
            # knob and takes the new one from its first frame (the hit on the
            # line a move ends on is whole, the one a move starts on is cut)
            g0 = self._one(age, until, d0, r0, t, j)
            mix = g0 + (g - g0) * np.linspace(0.0, 1.0, m, dtype=np.float32)
            g = np.where(age <= np.arange(m), g, mix).astype(np.float32, copy=False)
        return g

    def gain(self, name, idx, run=None, fresh=None, at=0):
        """The gain for stem `name` read at frames `idx` (ints inside the
        table's span), or None: nothing to do (the knobs at rest, no start
        known, a sample left whole). `run`: (first frame, count) when the
        frames are that many in a row (`idx` may then be None); the answer
        is the same, sooner. `fresh`: the frames are a forward read of new
        ground from that one on (0: the whole read, going on from the one
        before), so the samples it enters draw anew for the decay random
        and the decay echo decides on them, `at` the output frame of the
        block the read's first frame sounds at; None: any other read, the
        draws and the marks as they are."""
        st = self._blk.get(name)
        t = self.tables.get(name) if st is not None else None
        if t is None:
            return None
        d0, d1, r0, r1 = st
        rnd = r0 > 0.0 or r1 > 0.0
        if not rnd and name not in self.echo and name not in self.busy and t.b is None:
            fresh = None                               # nothing is decided at a start
        if run is not None:
            i0, m = run
            if m > len(self._ar):
                self._ar = np.arange(2 * m)
            ar = self._ar[:m]
            j = bisect_right(t.hil, i0)
            ahead = t.hil[j] - (i0 + m - 1)            # the next start, from the run's last frame
            if ahead > 0:                              # no start inside: one sample
                if fresh is not None:                  # ...entered at the run's first frame?
                    if j != t.last:
                        self._enter(name, t, j, i0 - t.lol[j], at, st)
                    t.last = j
                    fresh = None
                if d0 == d1 and r0 == r1:              # the knobs at rest
                    mark = int(t.b[j]) if t.b is not None and t.e[j] > self.clock else PLAYS
                    if mark == WAITS:
                        return 0.0                     # that sample waits for an echo
                    dj = self._knob(t, j, d1, r1)
                    if dj >= DECAY_OFF:
                        return None                    # that sample is whole
                    age0 = i0 - t.lol[j]
                    near = ahead < self._reopen
                    if not near and age0 >= decay_time(dj) * self.sr:
                        return 0.0                     # that sample has closed
                    if mark == THROWN:                 # the echo's: no reopening, shut by the next start
                        g = decay_env(age0 + ar, None, dj, self.sr)
                        if near:
                            g *= np.minimum(((t.hil[j] - i0) - ar) * (1.0 / self._reopen),
                                            1.0).astype(np.float32)
                        return g
                    return decay_env(age0 + ar, (t.hil[j] - i0) - ar if near else None,
                                     dj, self.sr)
            if idx is None:
                idx = i0 + ar
        j = np.searchsorted(t.hi, idx, "right")
        if fresh is not None:
            self._cross(name, t, j, fresh, idx, at, st)
        age, until, m = idx - t.lo[j], t.hi[j] - idx, idx.shape[-1]
        g = self._env(age, until, st, m, t if rnd else None, j)
        if t.b is not None:
            g = self._held(g, t, j, age, until, st, m, rnd)
        return g

    def free(self):
        """No echo holds a stem any more (a section landing: its first
        samples play; the echoes themselves ring on in DecayEcho)."""
        self.busy, self._thrown = {}, {}

    def clip(self, name):
        """For a one-shot into stem `name`: f(played, m) -> the gain of its
        next m frames, `played` frames in; None with the knob at 1 (the
        decay random leaves what is fired by hand alone)."""
        st = self._blk.get(name)
        if st is None or (st[0] >= 1.0 and st[1] >= 1.0):
            return None
        return lambda played, m: self._env(played + np.arange(m), None, st, m)


class DecayEcho:
    """The decay echo of one player: the blips Decay threw, coming back.
    throw() cuts the blip out of the stem (the sample's first frames under
    its decay, as it sounds) and plans its repeats, a time apart, at
    decay_echo_levels(); mix() adds the ones due into the player's block,
    each made from the one before through a one-pole lowpass (the tone
    setting), so the echo sinks as it fades."""

    def __init__(self, sr):
        self.sr = int(sr)
        self.voices = []                  # an echo with repeats to come: {name, clip, levels, k, at, D}
        self.clips = {}                   # stem -> [(clip, played)]: the repeats sounding (played
                                          #         < 0: it starts that many frames into the block)

    @property
    def on(self):
        return bool(self.voices or self.clips)

    def clear(self):
        self.voices, self.clips = [], {}

    def throw(self, dec, name, data, n, row, k, dj, bars, rate=1.0):
        """The sample in `row` of stem `name` (`data`, (2, frames), a loop
        `n` long or 0), starting at output frame `k` of this block with its
        decay at `dj`, thrown into an echo `bars` a time (dec.bar output
        frames a bar); `rate`: how fast the stem is read where it is heard
        pitched by it (varispeed), 1 otherwise."""
        t = dec.tables.get(name)
        if t is None or data is None or dec.bar <= 0.0:
            dec.busy.pop(name, None)
            return
        lo, hi = t.lol[row], t.hil[row]
        full = int(decay_time(dj) * self.sr) + 1       # the blip to its last frame
        L = max(1, min(full, hi - lo))
        src = lo + np.arange(L)
        src = src % n if n else np.clip(src, 0, data.shape[1] - 1)
        blip = data[:, src] * decay_env(np.arange(L), None, dj, self.sr)
        if L < full:                      # the next start came first: shut there, as the hit is
            f = int(min(L, max(1.0, DECAY_REOPEN * self.sr)))
            blip[:, L - f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
        if abs(rate - 1.0) > 1e-3 and L > 1:
            p = np.arange(max(1, int(L / rate))) * rate
            i = np.minimum(p.astype(np.int64), L - 2)
            fr = (p - i).astype(np.float32)
            blip = blip[:, i] * (1.0 - fr) + blip[:, i + 1] * fr
        D = max(1.0, bars * dec.bar)
        self.voices.append({"name": name, "clip": np.ascontiguousarray(blip, np.float32),
                            "levels": decay_echo_levels(bars), "k": 0, "at": k + D, "D": D})

    def mix(self, out, bs):
        """This block's share of the echoes into `out` ({stem: (2, bs)}; a
        stem without a block gets one)."""
        if self.voices:
            tone = max(0.0, min(1.0, float(FX_SET.get("echo_tone", 30.0)) / 100.0))
            a = 0.0
            if tone > 0.0:                # each repeat through a lowpass, 16 kHz down to 500 Hz
                a = 1.0 - np.exp(-2.0 * np.pi * 16000.0 * (500.0 / 16000.0) ** tone / self.sr)
            keep = []
            for v in self.voices:
                levels = v["levels"]
                while v["k"] < len(levels) and v["at"] < bs:
                    clip = v["clip"]
                    if 0.0 < a < 1.0:
                        clip = v["clip"] = lfilter([a], [1.0, a - 1.0], clip, axis=1).astype(np.float32)
                    self.clips.setdefault(v["name"], []).append(
                        (clip * np.float32(levels[v["k"]]), -int(v["at"])))
                    v["k"] += 1
                    v["at"] += v["D"]
                v["at"] -= bs
                if v["k"] < len(levels):
                    keep.append(v)
            self.voices = keep
        for name in list(self.clips):
            blk = out.get(name)
            blk = np.zeros((2, bs), np.float32) if blk is None else blk.copy()
            rest = []
            for clip, k in self.clips[name]:
                o, k = max(0, -k), max(0, k)
                n = min(bs - o, clip.shape[1] - k)
                if n > 0:
                    blk[:, o:o + n] += clip[:, k:k + n]
                if o >= bs:
                    rest.append((clip, bs - o))           # still to start: that much nearer
                elif k + n < clip.shape[1]:
                    rest.append((clip, k + n))
            out[name] = blk
            if rest:
                self.clips[name] = rest
            else:
                del self.clips[name]


class ReverseDelay:
    """The typical reverse delay: the input is cut into chunks a delay
    time D long (FX_SET["rev_time"] of the bar, a beat by default, following
    the tempo) and each chunk is played
    back backwards during the next D, so what went in during a beat is
    heard a beat later, reversed, its tail first (a 10 ms fade at each
    chunk's ends keeps the seam clean). The wet output is fed back into
    the line, so the second echo is the reversed echo reversed again,
    forwards, two beats late, the third backwards once more, the pedal's
    alternating repeats; the fed-back share (FX_SET["rev_fb"], a percent) is
    soft-clipped so it cannot run away. A change of D (a tempo change, the
    row) crossfades over the block it lands in."""

    def __init__(self, sr):
        self.sr = int(sr)
        self.n = 1 << int(8.5 * sr).bit_length()             # ring, > 2 x 4 s + a block
        self.ring = np.zeros((2, self.n), np.float32)
        self.t = 0                                             # frames written in all
        self._D = None                                         # the chunk, frames
        self._fb = 0.0

    def reset(self):
        self.ring[:] = 0.0
        self._D = None

    def _read(self, t0, bs, D):
        """The reversed read for frames t0..t0+bs at chunk length D: each
        frame plays the previous chunk of the D grid backwards, faded at
        the chunk's ends."""
        t = t0 + np.arange(bs)
        c = t // D                                             # the window's chunk
        p = t - c * D                                          # 0..D-1 into it
        src = (2 * c * D - 1 - t) % self.n                     # the chunk before, backwards
        f = max(1, min(int(0.01 * self.sr), D // 8))
        g = (np.minimum(np.minimum(p, D - 1 - p), f) / f).astype(np.float32)
        return self.ring[:, src] * g

    def process(self, x, a, beat_s):
        """(2, bs) in, the fully wet echoes (2, bs) out (the amount `a` is
        the rack's mix), the chunk FX_SET["rev_time"] of a bar of `beat_s`."""
        bs = x.shape[1]
        secs = float(FX_SET.get("rev_time", 0.25)) * 4.0 * float(beat_s)
        D = int(round(max(0.01, min(4.0, secs)) * self.sr))   # 10 ms: a buzz, up to a bar
        t0 = self.t
        idx = (t0 + np.arange(bs)) % self.n
        self.ring[:, idx] = x                                  # written first: the seam reads
        if self._D is None:                                    # this block's own frames
            self._D = D
        D0 = self._D
        fb = max(0.0, min(0.95, float(FX_SET.get("rev_fb", 50.0)) / 100.0))
        xf = np.linspace(0.0, 1.0, bs, dtype=np.float32) if D != D0 else None
        # a chunk boundary inside the block: the frames after it read the
        # frames before it (the seam), so those get their echo written
        # first; the block goes in pieces at every boundary of either grid
        cuts = sorted({c for DD in {D0, D}
                       for c in range(-(-t0 // DD) * DD, t0 + bs, DD) if t0 < c < t0 + bs})
        y = np.empty((2, bs), np.float32)
        a0 = 0
        for cut in cuts + [t0 + bs]:
            a1 = cut - t0
            seg = self._read(t0 + a0, a1 - a0, D0)
            if xf is not None:
                seg = seg * (1.0 - xf[a0:a1]) + self._read(t0 + a0, a1 - a0, D) * xf[a0:a1]
            y[:, a0:a1] = seg
            self.ring[:, idx[a0:a1]] += np.tanh(seg * fb).astype(np.float32)   # the echo's echo
            a0 = a1
        self._D = D
        self.t = t0 + bs
        return y


class Eq:
    """Three bands of EQ (EQ_BANDS) on a stream of blocks: a low shelf, a
    bell, a high shelf, each at the gain of its entry in `gains` (dB, set
    from any thread). A rack has one after its effects and before its pan;
    the main pair and outputs 3 and 4 have theirs in gacha_audio.

    A band at 0 (within EQ_DEAD) is not run at all, so a flat EQ costs
    nothing and changes no sample. One in use follows its knob EQ_SLEW dB
    a second, its gain stepped every EQ_CHUNK frames while it moves
    (whatever the block size: a step a block would be heard as a zipper
    under a bass note); it comes in at 0 dB, where it is the wire, and
    goes out through 0 dB, kept running EQ_TAIL seconds more until its
    memory of the sound has died away, so it is clean for the next time:
    no click either way. The bands running go as one chain, one call for
    the three. `channels` is the stream's width (2, or 1 for an output of
    its own): the filters are made for it."""

    def __init__(self, sr, gains=None, channels=2):
        self.sr, self.channels = int(sr), int(channels)
        self.gains = gains if gains is not None else {k: 0.0 for k, *_ in EQ_BANDS}
        self._now = {k: 0.0 for k, *_ in EQ_BANDS}    # the gain each band has reached
        self._want = dict(self._now)                  # ...and is on its way to, this block
        self._run = {}                                # the bands running -> frames left once at 0
        self._plug = {}                               # band -> its filter, built on first use
        self._chain = {}                              # the bands in use -> those filters in a row

    def process(self, y):
        """(channels, n) float32 in, the same out; `y` itself while flat."""
        run = self._run
        if not run and not any(self.gains.values()):
            return y                                       # flat, and no band on its way out
        now, want, n = self._now, self._want, y.shape[1]
        live, moving = (), False
        for key, _l, kind, hz, q in EQ_BANDS:
            w = float(self.gains.get(key, 0.0))
            w = 0.0 if abs(w) < EQ_DEAD else max(-EQ_DB, min(EQ_DB, w))
            if key not in run:
                if w == 0.0:
                    continue
                p = self._plug.get(key)
                if p is None:
                    cls = {"lowshelf": LowShelfFilter, "peak": PeakFilter,
                           "highshelf": HighShelfFilter}
                    p = self._plug[key] = cls[kind](cutoff_frequency_hz=hz, gain_db=0.0, q=q)
                    # pedalboard prepares a plugin again, and with that wipes
                    # its state, each time a block is longer than any it has
                    # had since it was made or reset (or of another width):
                    # one long block of nothing first, so the short chunks of
                    # a move and the whole blocks after them are one unbroken
                    # stream. And no reset() ever after: a band left out has
                    # run on at 0 dB until its state was nothing (EQ_TAIL),
                    # so it comes back in clean as it is
                    p.process(np.zeros((self.channels, EQ_PRIME), np.float32), self.sr,
                              reset=False)
            if w != 0.0 or now[key] != 0.0:
                run[key] = int(EQ_TAIL * self.sr)
            else:                                          # at 0 dB: the wire, its state dying away
                run[key] = run[key] - n
                if run[key] <= 0:
                    del run[key]
                    continue
            want[key] = w
            moving = moving or w != now[key]
            live += (key,)
        if not live:
            return y
        y = np.ascontiguousarray(y, dtype=np.float32)
        if len(live) == 1:
            proc = self._plug[live[0]].process
        else:
            chain = self._chain.get(live)
            if chain is None:
                chain = self._chain[live] = Pedalboard([self._plug[k] for k in live])
            proc = chain.process
        if not moving:
            return proc(y, self.sr, reset=False)
        out = np.empty_like(y)
        for a in range(0, n, EQ_CHUNK):
            b = min(n, a + EQ_CHUNK)
            step = EQ_SLEW * (b - a) / self.sr
            for key in live:
                cur, w = now[key], want[key]
                if cur != w:
                    cur = w if abs(w - cur) <= step else cur + (step if w > cur else -step)
                    self._plug[key].gain_db = cur
                    now[key] = cur
            out[:, a:b] = proc(np.ascontiguousarray(y[:, a:b]), self.sr, reset=False)
        return out


class Rack:
    """One channel's effects and volume, streamed block by block."""

    def __init__(self, sr):
        self.sr = int(sr)
        self.amounts = {k: d for k, _l, d, _t in AUDIO_FX}   # set from any thread
        self.moves = {}                                       # knob -> an auto fx move's amount now,
                                                              # set by the audio thread per block
        self.vol = 1.0                                        # 0..1, unity at 1
        self._eq = Eq(self.sr)                                # the EQ, after the effects
        self.eq = self._eq.gains                              # ...its dB per band, set from any thread
        self.beat_s = 0.5                                     # delay time base
        self._now = {k: v for k, v in self.amounts.items()    # ramp state (the decay is the
                     if k not in AT_SOURCE}                   # players': Decay)
        self._vol_now = 1.0
        self._plug = {}                                       # lazily built plugins
        self._fifo = {}                                       # key -> (2, n) pending output
        self._delay_s = None
        self.took = None                                      # the last block's slowest effect, (key, s):
                                                              # for a stall's line (gacha_glitch.Stages)

    @property
    def idle(self):
        """No effect on and none fading out: zeros in would be zeros out,
        so a silent channel can skip the rack (the decay, at rest at 1 and
        applied before the rack, is none of its business)."""
        return not any(self._now.values()) \
            and not any(v for k, v in self.amounts.items() if k not in AT_SOURCE) \
            and not any(self.moves.values())

    # ---- plugins, built on first use ----
    def _get(self, key):
        p = self._plug.get(key)
        if p is None:
            sr = self.sr
            if key == "highpass":
                p = LadderFilter(mode=LadderFilter.Mode.HPF12, cutoff_hz=20.0, resonance=0.1)
            elif key == "lowpass":
                p = LadderFilter(mode=LadderFilter.Mode.LPF24, cutoff_hz=20000.0, resonance=0.1)
            elif key == "drive":
                p = LowpassFilter(cutoff_frequency_hz=8000.0)     # tone on the wet path
            elif key == "crush":
                p = Bitcrush(bit_depth=16.0)
            elif key == "lofi":
                p = LoFi(sr)
            elif key == "chorus":
                p = Chorus(rate_hz=0.8, depth=0.5, centre_delay_ms=7.0, feedback=0.0, mix=1.0)
            elif key == "phaser":
                p = Phaser(rate_hz=0.6, depth=0.7, centre_frequency_hz=1300.0,
                           feedback=0.3, mix=1.0)
            elif key == "pitch":
                p = PitchShifter(sr)
            elif key == "delay":
                p = Delay(delay_seconds=0.75 * self.beat_s, feedback=0.3, mix=1.0)
                self._delay_s = None                             # set on the first block
            elif key == "reverse":
                p = ReverseDelay(sr)
            elif key == "reverb":
                # wet_level 1 is Freeverb's +3.5 dB on noise and +8 dB on a kick
                # pattern (the tail fills the gaps): 0.3 puts the full wash
                # about 3 dB under the dry
                p = Reverb(room_size=0.6, damping=0.5, wet_level=0.3, dry_level=0.0, width=1.0)
            self._plug[key] = p
        return p

    def _wet(self, key, x, a):
        """The fully wet signal of effect `key` at amount `a` (0..1, or
        -1..1 for pitch), parameters following the knob."""
        sr = self.sr
        p = self._get(key)
        s = FX_SET
        if key == "highpass":
            p.cutoff_hz = 20.0 * (8000.0 / 20.0) ** a
            p.resonance = 0.1 + 0.8 * (s["hp_res"] / 100.0) * a
            p.drive = max(1.0, s["hp_drive"])
            return p.process(x, sr, reset=False)
        if key == "lowpass":
            p.cutoff_hz = 20000.0 * (150.0 / 20000.0) ** a
            p.resonance = 0.1 + 0.8 * (s["lp_res"] / 100.0) * a
            p.drive = max(1.0, s["lp_drive"])
            return p.process(x, sr, reset=False)
        if key == "drive":
            p.cutoff_frequency_hz = max(200.0, s["drv_tone"] * 1000.0)
            return p.process(_tanh_drive(x, a, s["drv_gain"]), sr, reset=False)
        if key == "crush":
            p.bit_depth = 16.0 - (16.0 - max(1.0, s["crush_bits"])) * a
            return p.process(x, sr, reset=False)
        if key == "lofi":
            return p.process(x, s["lofi_rate"] * 1000.0, int(s["lofi_bits"]))
        if key == "chorus":
            p.depth = 0.2 + 0.7 * a
            p.rate_hz = s["cho_rate"]
            p.centre_delay_ms = s["cho_delay"]
            p.feedback = s["cho_fb"] / 100.0
            return p.process(x, sr, reset=False)
        if key == "phaser":
            p.depth = 0.3 + 0.7 * a
            p.feedback = 0.2 + 0.5 * a
            p.rate_hz = s["pha_rate"]
            p.centre_frequency_hz = s["pha_centre"]
            return p.process(x, sr, reset=False)
        if key == "pitch":
            return p.process(x, s["pitch_range"] * a)
        if key == "delay":
            want = max(0.02, min(4.0, s["dly_time"] * 4.0 * self.beat_s))
            if self._delay_s is None or abs(want - self._delay_s) > 1e-3:
                p.delay_seconds = want
                self._delay_s = want
            p.feedback = max(0.0, min(0.95, s["dly_fb"] / 100.0))
            return p.process(x, sr, reset=False)
        if key == "reverse":
            return p.process(x, a, self.beat_s)
        if key == "reverb":
            p.room_size = s["rvb_size"] / 100.0
            p.damping = s["rvb_damp"] / 100.0
            p.width = s["rvb_width"] / 100.0
            return p.process(x, sr, reset=False)
        return x

    def _fit(self, key, y, x):
        """Plugins with latency (the codec) hand back 0 to bs+ frames per
        block: queue what comes and emit exactly bs, zeros while filling."""
        n = x.shape[1]
        if y.shape[1] == n and key not in self._fifo:
            return y
        q = self._fifo.get(key)
        q = y if q is None or q.shape[1] == 0 else np.concatenate([q, y], axis=1)
        if q.shape[1] >= n:
            out, self._fifo[key] = q[:, :n], q[:, n:]
            return np.ascontiguousarray(out)
        self._fifo[key] = q
        return np.zeros_like(x)

    def _pan(self, y, moves):
        """The pan, after the effects: the knob, or an auto fx move on it
        while one is (a move wins, either way); ramped over the block."""
        m = moves.get("pan")
        target = float(m) if m is not None else float(self.amounts.get("pan", 0.0))
        target = max(-1.0, min(1.0, target))
        if abs(target) < 0.005:
            target = 0.0
        now = self._now.get("pan", 0.0)
        if target == 0.0 and now == 0.0:
            return y
        bs = y.shape[1]
        mid = (y[0] + y[1]) * 0.5
        side = (y[0] - y[1]) * 0.5
        if target != now:
            g0, g1 = pan_gains(now), pan_gains(target)
            r = np.linspace(0.0, 1.0, bs, dtype=np.float32)
            gl, gr, gs = (a + (b - a) * r for a, b in zip(g0, g1))
        else:
            gl, gr, gs = pan_gains(target)
        self._now["pan"] = target
        return np.stack([mid * gl + side * gs, mid * gr - side * gs]).astype(np.float32)

    def process(self, x):
        """(2, bs) float32 in, (2, bs) float32 out. Bypassed effects cost
        nothing; an effect coming back from 0 starts from a clean state."""
        bs = x.shape[1]
        y = x
        moves = self.moves
        pc, slow, slowest = time.perf_counter, 0.0, None      # (Stages: the slowest effect, timed)
        for key, _l, _d, _t in AUDIO_FX:
            if key in NOT_IN_CHAIN:
                continue
            target = float(self.amounts.get(key, 0.0))
            m = moves.get(key)
            if m is not None and abs(m) > abs(target):    # an auto fx move on it, larger
                target = float(m)
            bipolar = key in BIPOLAR
            if bipolar:
                target = max(-1.0, min(1.0, target))
                if abs(target) < PITCH_DEAD:
                    target = 0.0
            else:
                target = max(0.0, min(1.0, target))
            now = self._now[key]
            if target == 0.0 and now == 0.0:
                continue
            t_fx = pc()
            if now == 0.0 and key in self._plug:
                if key == "delay":
                    # a new one, not this one reset: pedalboard's reset() clears
                    # the delay's whole line, its longest time's worth, 0.2 ms
                    # and up to 2 (a stall at 128 frames: the delays coming on
                    # in the glitch log of 2026-12-03); a new one is 0.04 ms
                    # and the same sound, _get() makes it as on the first use
                    del self._plug[key]
                else:
                    self._plug[key].reset()                # fresh tail
                self._fifo.pop(key, None)
            a = target if target != 0.0 else now          # params while fading out
            wet = self._fit(key, self._wet(key, np.ascontiguousarray(y, dtype=np.float32), a), y)
            if bipolar:                                    # wet share fades in over ~3 st
                w_t, w_n = min(1.0, abs(target) * 4.0), min(1.0, abs(now) * 4.0)
            elif key == "reverb":                          # squared: the first half of the
                w_t, w_n = target * target, now * now      # knob a room, not a wash
            else:
                w_t, w_n = target, now
            if w_t != w_n:
                w = np.linspace(w_n, w_t, bs, dtype=np.float32)
            else:
                w = w_t
            y = y * (1.0 - w) + wet * w
            self._now[key] = target
            t_fx = pc() - t_fx
            if t_fx > slow:
                slow, slowest = t_fx, key
        self.took = None if slowest is None else (slowest, slow)
        y = self._eq.process(y)
        y = self._pan(y, moves)
        vol = max(0.0, min(1.0, float(self.vol))) ** 2      # a gentle taper
        if vol != self._vol_now:
            y = y * np.linspace(self._vol_now, vol, bs, dtype=np.float32)
            self._vol_now = vol
        elif vol != 1.0:
            y = y * vol
        return np.ascontiguousarray(y, dtype=np.float32)


if __name__ == "__main__":                       # cost check from a terminal
    import time
    sr, bs = 48000, 256
    rack = Rack(sr)
    x = (np.random.default_rng(1).standard_normal((2, bs)) * 0.1).astype(np.float32)
    for k, *_ in AUDIO_FX:
        rack.amounts[k] = 0.5
    for _ in range(20):
        rack.process(x)
    t = time.perf_counter()
    for _ in range(200):
        rack.process(x)
    ms = (time.perf_counter() - t) / 200 * 1000
    print(f"all eleven on: {ms:.2f} ms per {bs}-frame block ({1000 * bs / sr:.1f} ms of audio)")


# ---------------------------------------------------------------- auto fx moves

class Gestures:
    """A section's auto fx moves on its loop clock (gacha_autofx draws
    them): (dest, start_beat, length_beats, amount, shape), dest a knob id
    "afx_<channel>_<knob>". values(beat) gives every knob with a move its
    value now, the static plan's (`base`) when no move is on it, the
    largest move when several are; active(beat) only the moves on. The
    audio engine runs them per block (LiveAudio.set_moves), so they land
    within a block of the grid."""

    def __init__(self, gestures, bars, base=None):
        self.gestures = list(gestures)
        self.loop = bars * 4.0
        self.base = dict(base or {})
        self.dests = sorted({g[0] for g in self.gestures})

    def values(self, beat):
        beat = beat % self.loop if self.loop > 0 else 0.0
        out = {d: self.base.get(d, 0.0) for d in self.dests}
        for dest, start, length, amount, shape in self.gestures:
            t = beat - start
            if t < 0 or t >= length or length <= 0:
                continue
            f = t / length
            v = amount * (f if shape == "in" else (1.0 - f) if shape == "out" else 1.0)
            if abs(v) > abs(out[dest]):
                out[dest] = round(v, 3)
        return out

    def rest(self):
        """Every knob back to its base: the section stopped."""
        return {d: self.base.get(d, 0.0) for d in self.dests}

    def active(self, beat):
        """The knobs a move is on at `beat`: {dest: amount}, the largest
        when several are; the audio engine's per-block read, the knob's
        own value (the rack's amount) wins where it is larger."""
        beat = beat % self.loop if self.loop > 0 else 0.0
        out = {}
        for dest, start, length, amount, shape in self.gestures:
            t = beat - start
            if t < 0 or t >= length or length <= 0:
                continue
            f = t / length
            v = amount * (f if shape == "in" else (1.0 - f) if shape == "out" else 1.0)
            if abs(v) > abs(out.get(dest, 0.0)):
                out[dest] = v
        return out
