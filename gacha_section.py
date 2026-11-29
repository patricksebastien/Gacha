#!/usr/bin/env python3
"""
gacha_section.py — one section at a time, from material in memory, for the
live show. Where gacha_engine.compose() writes a whole song to disk, this
renders a single 8-bar loop out of the takes (or any bank of stereo arrays)
as separate stems the performer switches on stage: layers, chops, events,
and the drums as one stem per voice (gacha_fx.VOICES: kick, snare, closed
and open hat, ride, hat stutter, sub), each through its own rack and mute
on stage, summed into the drums channel there. The sub bass the songs
carry is here too, one note per bar on the first kick, on the root the
layers land on. Every stem loops seamlessly (tails wrap around to the start), and
the same event timeline the songs carry is kept, so the picture can show
the frames each sound was cut from.

    mat = Material(bank, seed)                    # carves the drum kits once
    mat.k = knobs.sanitized()                     # the Generate tab, as of this press
    sec = render_section(mat, seed=1, bpm=124, bars=8, kind="groove")
    sec = render_section(mat, seed=2, bpm=124, kind="intro", intro_style="filtered")
    sec = render_section(mat, seed=3, bpm=124, kind="outro", outro_style="tape_stop")
    sec.stems["kick"]                             # (n, 2) float32 at 44.1 kHz
    sec.events                                    # [t, src, off, dur, rate, role, vel]
    sec.onsets["kick"]                            # [s]: where each sample of the stem starts
    shot = render_oneshot(mat, seed)              # a single hit/chop for a footswitch

Everything musical is borrowed from the engine: patterns, humanising, the
drum carving, the random effect chains, the texture windows, the drum
style's feel for the parts the patterns do not reach (gacha_engine.Feel:
how the textures loop, where the chops land, how long the one-shots are,
the swing, the fills, the sub), and the songs'
intros and outros as two more kinds: "intro" shaped by the Generate tab's
intro style (ambient, sparse, build, drums-first, filtered, reverse-swell,
collage; none is a groove) and "outro", a groove whose ending effect
(the outro style, random picks one) blends in over the last bars and rings
out inside the loop, so bar 8 ends in silence; the GUI stops the sections
there. Measured: a
groove of 8 bars renders in about a second on a 2-take bank once the
material is carved.
"""
import random
from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import resample_poly

import gacha_engine as E
from gacha_engine import SR
from gacha_fx import VOICES

KINDS = ("groove", "break", "build", "sparse", "dense", "heavy", "insane", "overload")   # what "random" picks from


@dataclass(frozen=True)
class Rung:
    """A kind above groove: the feel turned up by so much. The ladder is
    sparse, groove, then these (RUNGS), each a clear step over the last;
    every number bends the feel and the knobs, none replaces them."""
    ratchet: float            # at least this chance of a roll per hit
    glitch: float             # x the stutter chance
    rolls: int                # stutter rolls drawn per bar
    mutation: float           # x the mutation chance
    fill: float               # at least this chance of a fill on the last bar
    sub: float                # x the sub's per-bar chance
    hats: tuple               # the hat pattern's rests filled: (chance, velocity lo, hi)
    ghosts: float             # a ghost on each of the snare's rests, chance
    layers: tuple             # textures over the knobs' max, and at least
    level: float              # x the texture level
    chops: float              # x the chop density (capped at 1); the chops always in
    sources: tuple            # more chop samples, short pieces on any step: (density, gain)
    events: tuple             # one-shots over the feel's most: (lo, hi)
    grid: str | None = None   # the one-shots' grid, None: the feel's
    counts: tuple | None = None   # the roll's hits, None: the feel's
    kick: bool = False        # the kick doubled on the offbeat 8ths
    ohat: float = 0.0         # more hats opened, chance per closed step
    rev: float = 0.0          # at least this chance of a backwards chop in the added sources
    short: tuple | None = None   # the one-shots' length, None: the feel's


RUNGS = {
    "dense": Rung(ratchet=0.15, glitch=2.5, rolls=1, mutation=1.2, fill=0.8, sub=1.3,
                  hats=(0.4, 0.3, 0.5), ghosts=0.2, layers=(1, 2), level=1.1, chops=1.5,
                  sources=(), events=(1, 3)),
    "heavy": Rung(ratchet=0.25, glitch=4.0, rolls=2, mutation=1.5, fill=1.0, sub=2.0,
                  hats=(1.0, 0.35, 0.6), ghosts=0.35, layers=(2, 3), level=1.2, chops=2.0,
                  sources=((0.5, 0.7),), events=(3, 5), grid="16th", ohat=0.15),
    "insane": Rung(ratchet=0.35, glitch=6.0, rolls=2, mutation=2.0, fill=1.0, sub=3.0,
                   hats=(1.0, 0.4, 0.7), ghosts=0.5, layers=(3, 4), level=1.3, chops=3.0,
                   sources=((0.6, 0.8), (0.4, 0.6)), events=(5, 8), grid="16th", ohat=0.25),
    "overload": Rung(ratchet=0.6, glitch=12.0, rolls=3, mutation=3.0, fill=1.0, sub=3.0,
                     hats=(1.0, 0.6, 0.9), ghosts=0.9, layers=(5, 6), level=1.5, chops=3.0,
                     sources=((0.8, 0.8), (0.6, 0.7), (0.5, 0.6), (0.4, 0.5)), events=(10, 16),
                     grid="16th", counts=(2, 3, 4, 4), kick=True, ohat=0.35, rev=0.3,
                     short=(0.2, 2.0)),
}
EXTRA_KINDS = ("intro", "outro")                      # picked by name only
# the drums' own kind (the Perform tab's drums box): the drums can sit on
# another rung than the layers, chops and events; "same as style" is the
# section's kind for all of them, as before
DRUM_SAME = "same as style"
DRUM_KINDS = (DRUM_SAME, "random") + KINDS
INTRO_STYLES = ("random", "ambient", "sparse", "none", "build", "drums-first",
                "reverse-swell", "collage", "filtered")
OUTRO_TAIL_MAX_BARS = 4        # the ring-out never takes more than half the loop
STEMS = ("drums", "layers", "chops", "events")      # the live mix's channels (F1-F4)
SECTION_STEMS = ("layers", "chops", "events") + VOICES   # what a section is rendered as
# a shuffle (render_section's `salts`): the rendered stems and the event
# roles each of the four parts owns; the sub goes with the drums (it sits
# on the kicks), the layers (it takes their root) and the chops (its level
# is set against their mix)
SHUFFLE_STEMS = {"drums": VOICES, "layers": ("layers", "sub"),
                 "chops": ("chops", "sub"), "events": ("events",)}
SHUFFLE_ROLES = {"drums": ("kick", "snare", "hihat", "ohat", "ride", "glitch"),
                 "layers": ("texture",), "chops": ("chop",),
                 "events": ("oneshot", "swell", "collage")}
# a voice's sound shuffle (render_section's `kit_salts`): the drum carved
# again from other samples, its pattern kept; the sub's level follows the
# kit's mix, so it goes with each
KIT_PARTS = ("kick", "snare", "hihat", "ohat", "ride", "glitch")
for _v in KIT_PARTS:
    SHUFFLE_STEMS[_v] = (_v, "sub")
    SHUFFLE_ROLES[_v] = (_v,)


class Material:
    """A bank of samples with the drum kits already carved: the slow part,
    done once per set of takes. `bank` is {name: (n, 2) float32 @ 44.1 kHz}."""

    def __init__(self, bank, seed=0, knobs=None):
        # short or silent material is no material (a take of tape hiss is)
        self.bank = {n: c for n, c in bank.items()
                     if len(c) > SR // 4 and float(np.abs(c).max()) > 1e-3}
        self.names = list(self.bank.keys())
        self.long_names = [n for n in self.names if len(self.bank[n]) > SR]
        self.k = (knobs or E.Knobs()).sanitized()
        self.seed = seed
        self._kits = {}                 # (role, salt) -> (variants, sources), see kit_for
        rng = random.Random(seed)
        self.kit, self.kit_src = {}, {}
        kit_sources, hat_sources = set(), []
        for role in ("kick", "snare", "hihat", "ride"):
            variants, srcs = [], []
            for _ in range(1 if role == "ride" else 2):
                if not self.names:
                    break
                pool = [n for n in self.names if n not in kit_sources] or self.names
                src, hit = self._draw(rng, pool, role)
                kit_sources.add(src)
                variants.append(E.velocity_layers(E.carve_drum(rng, self.bank[src], role, hit)))
                srcs.append((src, E.hit_start(self.bank[src], hit)))
                if role == "hihat":
                    hat_sources.append((src, hit))
            self.kit[role], self.kit_src[role] = variants, srcs
        self.kit["ohat"] = [E.velocity_layers(E.carve_drum(rng, self.bank[s], "ohat", hit))
                            for s, hit in hat_sources]
        self.kit_src["ohat"] = [(s, E.hit_start(self.bank[s], hit)) for s, hit in hat_sources]

    def _draw(self, rng, pool, role):
        """A sample for `role` out of `pool`, as (name, hit): by listening
        (the knobs' kit_listen, see gacha_engine.sample_hits) the one that
        sounds like the drum and where; else any, cut at its loudest."""
        if self.k.kit_listen:
            return E.pick_source(rng, self.bank, pool, role)
        return rng.choice(pool), None

    @property
    def ok(self):
        return bool(self.names)

    def kit_for(self, role, salt=0):
        """`role`'s carved drum as (variants, sources): the kit's own at salt
        0, else carved again from other samples drawn by the salt, cached.
        The same number of variants, so a section's draws stay in step and
        only the sound changes: a voice's R in the Perform tab, the groove
        kept. "glitch" asks for a hat of its own, the stutter's."""
        base = self.kit.get(role) or []
        base_src = self.kit_src.get(role) or []
        salt = int(salt or 0)
        if salt <= 0:
            return base, base_src
        key = (role, salt)
        got = self._kits.get(key)
        if got is None:
            if not base or not self.names:
                got = ([], [])
            else:
                rng = random.Random(f"{self.seed}:{role}:{salt}")
                current = {src for src, _onset in base_src}
                pool = [n for n in self.names if n not in current] or self.names
                variants, srcs = [], []
                for _ in range(len(base)):
                    src, hit = self._draw(rng, pool, role)
                    pool = [n for n in pool if n != src] or pool   # the variants apart, as the kit's
                    variants.append(E.velocity_layers(E.carve_drum(rng, self.bank[src], role, hit)))
                    srcs.append((src, E.hit_start(self.bank[src], hit)))
                got = (variants, srcs)
            self._kits[key] = got
        return got


class Section:
    def __init__(self, kind, bpm, bars, seed, stems, events, notes, root=None,
                 drum_style=None, style=None, salts=None, force=(), kit_salts=None,
                 mode=None, sub_notes=None, feel=None, drum_kind=None, onsets=None):
        self.kind, self.bpm, self.bars, self.seed = kind, bpm, bars, seed
        self.salts = dict(salts or {})  # {stem: int}: each part's stream of chance (a shuffle)
        self.kit_salts = dict(kit_salts or {})   # {voice: int}: the drum carved again (its sound)
        self.force = set(force)         # the parts rendered whatever the kind (shuffled once)
        self.drum_style = drum_style    # the style the drums were patterned in
        self.feel = feel                # the style whose feel the other parts follow
        self.drum_kind = drum_kind      # the drums' own kind when not the section's, else None
        self.style = style              # an intro's or an outro's style, else None
        self.stems = stems              # {stem: (n, 2) float32 @ SR}, all n equal (SECTION_STEMS)
        self.events = events            # [[t, src, off, dur, rate, role]] t in s
        # {stem: [s]}: where each sample placed in the stem starts (a hit, a
        # chop, a one-shot, a layer's loop coming round, a sub note), sorted;
        # the racks' decay counts from these (gacha_audio.SectionPlayer)
        self.onsets = dict(onsets or {})
        self.notes = notes              # human-readable what-went-in
        self.root = root                # note name of the layers ("A#"), for the sub and the tint
        self.mode = mode                # its key's "major" or "minor", for the voicing
        self.sub_notes = dict(sub_notes or {})   # bar -> the sub's note name, for the MIDI out
        self.n = len(next(iter(stems.values())))

    @property
    def seconds(self):
        return self.n / SR


def _place_wrap(buf, clip, start, gain=1.0):
    """Mix clip into a loop buffer at `start`, tails wrapping to the front."""
    n = len(buf)
    start %= n
    i = 0
    while i < len(clip):
        room = n - start
        k = min(room, len(clip) - i)
        buf[start:start + k] += clip[i:i + k] * gain
        i += k
        start = 0


def _loopify(x, n, fade_s=0.05):
    """First n samples of x as a seamless loop: what spills past n is
    crossfaded onto the start, so a texture's last echo meets its first."""
    out = x[:n].copy()
    if len(out) < n:
        out = np.vstack([out, np.zeros((n - len(out), 2), np.float32)])
    fade = min(int(fade_s * SR), len(x) - n, n // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        out[:fade] = out[:fade] * ramp + x[n:n + fade] * (1 - ramp)
    return out


def render_section(mat, seed, bpm, bars=8, kind="groove", pan_drums=0.3,
                   pan_layers=0.6, pan_events=0.5, drum_style="random",
                   intro_style="ambient", outro_style="random", salts=None, force=(),
                   kit_salts=None, feel=E.FEEL_SAME, drum_kind=DRUM_SAME):
    """One looping section as stems + events. `kind`: groove (full kit, one
    to three layers, maybe chops), break (one or two drum voices, more
    layers), build (voices stack up bar by bar), sparse (one voice, one
    layer), then the rungs above groove (RUNGS, each the feel turned up
    by so much): dense (the ride, some hats and ghosts added, a layer
    over the knobs' max, chops for sure and thicker, more one-shots,
    rolls), heavy (hats on every 16th, two layers over, a second chop
    sample, two stutter rolls a bar, the sub most bars), insane (ghosts
    under half the snare's rests, three layers over and louder, chops
    from three samples, one-shots by the handful on the 16ths, the sub
    every bar), overload (past the limit: the kick doubled on the offbeat
    8ths, the snare nearly everywhere, hats hard and more of them open,
    three stutter rolls a bar, five layers over, chops from five samples,
    one-shots by the dozen, most hits ratcheted), intro (the song intro of `intro_style`, see the module note),
    outro (a groove ending in `outro_style`, silent by the last bar).

    The four parts (STEMS: the drums, the layers, the chops, the events)
    are each drawn from their own stream of chance, seeded by `seed` and
    the part's salt (`salts`, {stem: int}, 0 where not given); the shape
    of the section (an intro's or an outro's style) from the seed alone.
    So the section rendered again with one salt changed has that part
    new and the other three the same: a shuffle. The sub follows the
    drums (it sits on the kicks), the layers (it takes their root) and
    the chops (its level is set against the mix of the three).
    `force`: parts rendered even where the kind would leave them out
    (chops outside a groove, layers or drums in an intro without them),
    so a shuffle of a part always gives one to hear. The drum style is
    the section's shape too (`random` is drawn from the seed, not the
    drums' stream): its Feel reaches every part, so a shuffle keeps it.
    `feel` (the Feel box, gacha_engine.resolve_feel) plays the other
    parts in another style's feel: its own by default, or random. `kit_salts` ({voice:
    int}, KIT_PARTS) take a drum's sound from another carving of the
    material (Material.kit_for), the pattern and every draw the same: a
    voice's sound shuffled, the groove kept. `drum_kind` (DRUM_KINDS)
    plays the drums and the sub on a kind of their own (sparse drums
    under insane layers, say): DRUM_SAME is `kind`, random one of KINDS
    from the seed (so a shuffle draws it again the same); the layers,
    chops and events keep `kind`. An intro keeps its own drums."""
    k = mat.k
    salts = {s: int((salts or {}).get(s, 0)) for s in STEMS}
    kit_salts = {v: int((kit_salts or {}).get(v, 0)) for v in KIT_PARTS}
    kits = {r: mat.kit_for(r, kit_salts[r]) for r in ("kick", "snare", "hihat", "ohat", "ride")}
    kits["glitch"] = mat.kit_for("hihat", kit_salts["glitch"])   # the stutter's own hat
    force = set(force)
    rng = random.Random(seed)                         # the section's shape
    rngs = {s: random.Random(f"{seed}:{s}:{salts[s]}") for s in STEMS}
    rd, rl, rc, rx = (rngs[s] for s in STEMS)        # the drums', the layers', the chops', the events'
    if drum_style == "random" or drum_style not in E.DRUM_STYLES:
        drum_style = rng.choice(E.DRUM_STYLES)        # the shape: every part follows it
    feel_name = E.resolve_feel(feel, drum_style, rng)
    feel = E.style_feel(feel_name)
    # the drums' kind: its own stream, so the shape's draws stay as they were
    if kind == "intro" or drum_kind in (None, DRUM_SAME) or drum_kind == kind:
        dkind = kind
    elif drum_kind == "random":
        dkind = random.Random(f"{seed}:drum_kind").choice(KINDS)
    else:
        dkind = drum_kind if drum_kind in KINDS else kind
    rung = RUNGS.get(kind)                            # a kind above groove: the feel turned up
    drung = RUNGS.get(dkind)                          # the drums' own rung (the same by default)
    dfeel = feel                                      # the drums and the sub play this one
    if drung is not None:
        dfeel = replace(feel, ride=1.0, fill=max(feel.fill, drung.fill),
                        glitch=feel.glitch * drung.glitch, mutation=feel.mutation * drung.mutation,
                        sub=feel.sub * drung.sub, ratchet=max(feel.ratchet, drung.ratchet),
                        ratchet_counts=drung.counts or feel.ratchet_counts)
    if rung is not None:                              # the layers, chops and events
        feel = replace(feel, layer_level=feel.layer_level * rung.level,
                       chop_density=min(1.0, feel.chop_density * rung.chops),
                       events=(feel.events[1] + rung.events[0], feel.events[1] + rung.events[1]),
                       event_grid=rung.grid or feel.event_grid,
                       event_len=rung.short or feel.event_len)
    humanize = min(1.0, k.humanize * dfeel.humanize)
    intro_kind = intro_style if kind == "intro" and intro_style in INTRO_STYLES else None
    if intro_kind == "random":
        intro_kind = rng.choice(E.INTRO_STYLES)
    if intro_kind == "none":
        intro_kind = None                             # a plain groove to start on
    style = None
    if kind == "intro":
        style = intro_kind or "none"
    elif kind == "outro":
        style = rng.choice(E.OUTRO_STYLES) if outro_style == "random" else outro_style
        if style not in E.OUTRO_STYLES:
            style = "none"
    beat = 60.0 / bpm
    bar = 4 * beat
    step_len = beat / 4
    n = int(round(bars * bar * SR))
    stems = {s: np.zeros((n, 2), np.float32) for s in SECTION_STEMS}
    events, notes = [], []
    onsets = {s: [] for s in SECTION_STEMS}           # the frame each sample placed starts at

    def mark(stem, t):
        # where the sound itself starts in the stem (an event's time is the
        # hit's own, before the clamp to the loop's start, rounded for the MIDI out)
        onsets[stem].append(int(t) % n)

    def drums_mix():
        return sum(stems[v] for v in VOICES)

    def ev(t, src, off, dur, rate, role, vel=1.0):
        # the seventh field, the hit's velocity 0..1, is what the MIDI out sends
        events.append([round((t % n) / SR, 4), src, round(max(0, off) / SR, 4),
                       round(dur / SR, 4), round(rate, 4), role, round(vel, 3)])

    gains = {"kick": k.gain_kick, "snare": k.gain_snare, "hihat": k.gain_hihat,
             "ohat": k.gain_ohat, "ride": k.gain_ride}
    # the swing is the section's time, not the drums' alone (the chops take it
    # in some styles): the shape's draw, so a shuffle of either keeps it
    swing = (k.swing if k.swing is not None else rng.uniform(*feel.swing)) * step_len * SR

    # ---- drums ----
    if dfeel.kick_drive > 0 and kits["kick"][0]:      # the kick driven (gabber)
        kits["kick"] = (E.drive_layers(kits["kick"][0], dfeel.kick_drive), kits["kick"][1])
    pats = {r: E.make_pattern(rd, r, drum_style) for r in ("kick", "snare", "hihat", "ride")}
    tiles = E.polymeter_tiles(rd, drum_style)         # the voices on a short cycle of their own
    if drung is not None:                             # the drums' rung: extra hits
        chance, lo, hi = drung.hats                   # hats on the pattern's rests
        pats["hihat"] = [v if v > 0 else (rd.uniform(lo, hi) if rd.random() < chance else 0.0)
                         for v in pats["hihat"]]
        pats["snare"] = [v if v > 0 else (rd.uniform(0.2, 0.45) if rd.random() < drung.ghosts else 0.0)
                         for v in pats["snare"]]      # ghosts under the snare
        if drung.kick:                                # the kick doubled on the offbeat 8ths
            pats["kick"] = [v if v > 0 else (rd.uniform(0.6, 0.8) if st % 4 == 2 else 0.0)
                            for st, v in enumerate(pats["kick"])]
    pats["hihat"], pats["ohat"] = E.open_hat_pattern(rd, pats["hihat"], drum_style)
    if drung is not None and drung.ohat > 0:          # more of the hats open, any step
        for st in range(16):
            if pats["hihat"][st] > 0 and pats["ohat"][st] == 0 and rd.random() < drung.ohat:
                pats["ohat"][st], pats["hihat"][st] = max(pats["hihat"][st], 0.8), 0.0
    active = ["kick", "snare", "hihat"]
    build_from = {}
    # an intro the songs drop the drums from: ambient now and then, the
    # swell and the collage always
    drop_drums = (intro_kind == "ambient" and rd.random() < 0.6) \
        or intro_kind in ("reverse-swell", "collage")
    if drop_drums:
        active = []
    elif dkind == "break":
        active = rd.sample(active, rd.randint(1, 2))
    elif dkind == "sparse" or intro_kind == "sparse":
        active = [rd.choice(["hihat", "kick"])]
    elif dkind == "build" or intro_kind == "build":
        build_from = {"hihat": 0, "kick": max(1, bars // 3), "snare": max(2, (2 * bars) // 3)}
    if not active and "drums" in force:               # shuffled into an intro without them
        active = ["kick", "snare", "hihat"]
    if (dkind in ("groove", "outro") or drung is not None) and rd.random() < dfeel.ride:
        active.append("ride")
    if dkind not in ("intro", "build") and rd.random() >= dfeel.drums and "drums" not in force:
        active = []                                   # a style with hardly a beat (ambient)
    if "hihat" in active and dkind != "sparse" and intro_kind != "sparse":
        active.append("ohat")
        build_from.setdefault("ohat", build_from.get("hihat", 0))
    active = [r for r in active if gains[r] > 0 and kits[r][0]]
    kick_hits = []                                    # (pos, bar, step) for the sub
    for bi in range(bars):
        bar_start = int(bi * bar * SR)
        base = {r: (E.tile_bar(tiles[r], bi) if r in tiles else pats[r]) for r in active}
        bar_pats = {r: (E.mutate(rd, base[r], k.mutation_amount)
                        if rd.random() < k.mutation_chance * dfeel.mutation else base[r])
                    for r in active}
        if bi == bars - 1 and rd.random() < dfeel.fill and "snare" in active:
            p = list(bar_pats["snare"])
            for s in range(12, 16):
                p[s] = rd.uniform(0.5, 1.0)
            bar_pats["snare"] = p
        ohat_pat = bar_pats.get("ohat", [0.0] * 16)
        closed_pat = bar_pats.get("hihat", [0.0] * 16)
        rolls = {r: E.ratchet_steps(rd, bar_pats[r], r, dfeel.ratchet, dfeel.ratchet_counts)
                 for r in active}                     # the steps that ratchet this bar
        for role in active:
            if bi < build_from.get(role, 0):
                continue
            for s, vel in enumerate(bar_pats[role]):
                if vel <= 0 or (role == "hihat" and ohat_pat[s] > 0):
                    continue
                pos = bar_start + int(s * step_len * SR)
                if E.swung(s, dfeel):
                    pos += int(swing * E.swing_steps(dfeel))
                pos += E.humanize_time(rd, humanize)
                vel = E.humanize_vel(rd, vel, s, humanize)
                reps = E.ratchet_hits(pos, vel, rolls[role].get(s, 1), step_len * SR)
                if role == "kick":
                    kick_hits.append((max(0, pos), bi, s))
                kv, ksr = kits[role]
                vi = rd.randrange(len(kv))
                hit = E.pick_layer(kv[vi], vel)
                ksrc, onset = ksr[vi]
                for rp, rv in reps:
                    ev(rp, ksrc, onset, len(kv[vi][1]), 1.0, role, rv)
                if role == "ohat":
                    nxt = next((t for t in range(s + 1, 16) if closed_pat[t] > 0), 16)
                    hit = E.choke(hit, int((nxt - s) * step_len * SR))
                if role != "kick" and pan_drums > 0:
                    hit = E.panned(hit, rd.uniform(-pan_drums, pan_drums))
                for rp, rv in reps:
                    _place_wrap(stems[role], hit, max(0, rp), rv * gains[role])
                    mark(role, max(0, rp))
        for _roll in range(drung.rolls if drung is not None else 1):
            if "hihat" not in active or rd.random() >= k.glitch_chance * dfeel.glitch:
                continue
            s = rd.randrange(16)
            n_rep = rd.choice([6, 8, 12, 16])
            spacing = max(1, int(step_len * SR / rd.choice([2, 3, 4, 6])))
            gv, gsr = kits["glitch"]
            vi = rd.randrange(len(gv))
            hit, gsrc = gv[vi][1], gsr[vi]
            ramp = rd.choice([-1, 1])
            for i in range(n_rep):
                t = i / max(1, n_rep - 1)
                gv = 1.0 - 0.7 * (t if ramp < 0 else 1 - t)
                g = gains["hihat"] * gv
                h = E.panned(hit, np.sin(t * np.pi * 2) * 0.7) if pan_drums > 0 else hit
                gpos = bar_start + int(s * step_len * SR) + i * spacing
                _place_wrap(stems["glitch"], h, gpos, g)
                mark("glitch", gpos)
                ev(gpos, gsrc[0], gsrc[1], spacing, 1.0, "glitch", gv)
    notes.append(f"drums {drum_style}: {', '.join(active) or 'none'}"
                 + (f", the {feel_name} feel" if feel_name != drum_style else "")
                 + (f", {dkind}" if dkind != kind else ""))

    # ---- special intro content, as in the songs ----
    if intro_kind == "reverse-swell" and mat.names:
        # a long reversed sample crescendos straight into the loop's end:
        # the drop is the next section
        src = rx.choice(mat.long_names or mat.names)
        clip = mat.bank[src][::-1].copy()
        board = E.Pedalboard([
            E.Reverb(room_size=0.9, wet_level=0.5, dry_level=0.5, width=1.0),
            E.Compressor(threshold_db=-18, ratio=3),
        ])
        clip = E.apply_fx(clip, board, tail=0.5)
        L = len(mat.bank[src])
        j0 = len(clip) - n                            # first clip sample in the swell
        if j0 >= 0:                                   # reversed: index j <- source L-1-j
            ev(0, src, L - j0, min(n, L - j0), -1.0, "swell")
        else:
            ev(-j0, src, L, L, -1.0, "swell")
        if len(clip) >= n:
            swell = clip[-n:].copy()                  # the end lands on the loop's end
        else:
            swell = np.vstack([np.zeros((n - len(clip), 2), np.float32), clip])
        ramp = (np.linspace(0.15, 1.0, len(swell)) ** 2)[:, None]
        stems["events"] += swell * ramp * 0.55
        mark("events", max(0, n - len(clip)))
        notes.append(f"swell <- {src}")
    elif intro_kind == "collage" and mat.names:
        # scattered one-shots: a field-recording scene, no beat
        for _ in range(rx.randint(6, 12)):
            src = rx.choice(mat.names)
            cut = int(rx.uniform(0.5, 3.0) * SR)
            clip = E.random_window(rx, mat.bank[src], cut, k.random_start == "all")
            c_off = len(mat.bank[src]) - len(clip)
            clip = clip[:cut].copy()
            c_dur = len(clip)
            clip = clip * E.envelope(len(clip), attack=0.02, decay_curve=1.5)
            board, tail = E.random_texture_board(rx, beat, k.fx_min, k.fx_max, k.saturation, feel)
            clip = E.apply_fx(clip, board, tail=min(tail, 2.0))
            spread = max(pan_events, 0.6)
            clip = E.panned(clip, rx.uniform(-spread, spread))
            pos = rx.randint(0, max(1, n - len(clip)))
            _place_wrap(stems["events"], clip, pos, rx.uniform(0.3, 0.5))
            mark("events", pos)
            ev(pos, src, c_off, c_dur, 1.0, "collage")
        notes.append("collage intro")

    # ---- layers: looped / reversed / stretched textures ----
    if intro_kind in ("drums-first", "collage", "reverse-swell"):
        n_layers = 0
    elif intro_kind == "build":
        n_layers = min(1, k.layers_max)
    elif kind == "break" or intro_kind is not None:
        n_layers = min(max(2, k.layers_min), k.layers_max)
    elif kind in ("build", "sparse"):
        n_layers = 1
    elif rung is not None:                            # over the top of the range, by the rung
        over, least = rung.layers
        n_layers = max(least, E.layer_range(k, feel)[1] + over) if k.layers_max > 0 else 0
    else:
        n_layers = rl.randint(*E.layer_range(k, feel))
    if "layers" in force:                             # shuffled into a section without them
        n_layers = max(1, n_layers)
    for _ in range(n_layers if mat.names else 0):
        src = rl.choice(mat.long_names or mat.names)
        clip = E.random_window(rl, mat.bank[src], n, k.random_start == "all").copy()
        w_off = len(mat.bank[src]) - len(clip)        # the window is a suffix of the take
        ops, rev, rate = [], False, 1.0
        if feel.layer_bars:                           # the style's loop length
            cut = int(rl.choice(feel.layer_bars) * bar * SR)
            if len(clip) > cut:
                clip = clip[:cut].copy(); ops.append(f"{round(cut / (bar * SR))}bar")
        w_len = len(clip)
        if rl.random() < k.reverse_chance * feel.reverse:
            clip = clip[::-1].copy(); ops.append("rev"); rev = True
        if rl.random() < k.stretch_chance * feel.stretch and len(clip) > SR:
            import librosa
            import warnings
            warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")   # librosa 1.0's own deprecations, inside phase_vocoder
            n_target_bars = rl.choice(feel.stretch_bars)
            target = int(n_target_bars * bar * SR)
            chunk = clip[: min(len(clip), target * 2)]
            rate = len(chunk) / target
            st = np.stack([librosa.effects.time_stretch(chunk[:, c], rate=rate)
                           for c in range(2)], axis=1)
            clip = st.astype("float32"); ops.append(f"stretch{n_target_bars}bar")
        mat_n = len(clip)
        board, tail = E.random_texture_board(rl, beat, k.fx_min, k.fx_max, k.saturation, feel)
        clip = E.apply_fx(clip, board, tail=tail)
        loop = _loopify(E.crossfade_loop(clip, n + int(0.1 * SR)), n)
        if rl.random() < feel.breathe:                # a filter opening and closing over the loop
            loop = E.breathe(rl, loop); ops.append("breathe")
        n_fade = min(int(0.05 * SR), len(clip) // 4)
        step_n = (len(clip) - n_fade) or len(clip)
        lp = 0
        while lp < n:
            ev(lp, src, w_off + w_len if rev else w_off, min(mat_n, n - lp),
               -rate if rev else rate, "texture")
            mark("layers", lp)
            lp += step_n
        lvl = rl.uniform(k.layer_level_min, k.layer_level_max) * (1.4 if kind == "break" else 1.0) \
            * feel.layer_level
        if pan_layers > 0:
            loop = E.panned(loop, rl.uniform(-pan_layers, pan_layers))
        stems["layers"] += loop * lvl
        notes.append(f"layer <- {src} [{','.join(ops) or 'loop'}]")

    # ---- chops: slice a sample, replay on the grid (never in an intro) ----
    chop_roll = rc.random()                           # drawn either way: the stream stays in step
    chops_in = (kind in ("groove", "outro") and chop_roll < k.chop_chance * feel.chop
                or kind == "break" and chop_roll < 0.5 * feel.chop
                or rung is not None and k.chop_chance > 0)
    if mat.names and (chops_in or "chops" in force):
        chop_feels = [feel]
        for dens, gain in (rung.sources if rung is not None else ()):   # more samples, short, any step
            chop_feels.append(replace(feel, chop_steps=None, chop_period=None, chop_density=dens,
                                      chop_len=(1, 1, 2), chop_gain=feel.chop_gain * gain,
                                      chop_rev=max(feel.chop_rev, rung.rev)))
        for cf in chop_feels:
            src = rc.choice(mat.names)
            clip = mat.bank[src]
            n_slices = 8
            sl = max(1, len(clip) // n_slices)
            slices = [clip[i * sl:(i + 1) * sl] for i in range(n_slices)]
            board, tail = E.random_texture_board(rc, beat, k.fx_min, k.fx_max, k.saturation, cf)
            tail = min(tail, 4 * beat)
            chop_pat, piece_steps, spb = E.chop_pattern(rc, cf, bars, n_slices)   # the style's steps
            cstep = bar * SR / spb                        # the chops' own step (triplets: 12 a bar)
            max_slice = int(cstep * piece_steps)
            pieces = {}                                   # (slice index, pitch) -> processed piece
            for st, idx, semis in chop_pat:
                if (idx, semis) not in pieces:
                    piece = slices[idx][:max_slice]
                    p_off, p_rate = idx * sl, 1.0
                    if rc.random() < cf.chop_rev:
                        piece = piece[::-1]
                        p_off, p_rate = idx * sl + len(piece), -1.0
                    p_dur = len(piece)
                    if semis:                             # the line's pitch, the sampler's way
                        piece = E.pitch_clip(piece, semis)
                        p_rate *= 2 ** (semis / 12)
                    piece = piece * E.envelope(len(piece), decay_curve=2.0)
                    piece = E.apply_fx(piece, board, tail=tail)
                    if pan_events > 0:
                        piece = E.panned(piece, rc.uniform(-pan_events, pan_events))
                    pieces[(idx, semis)] = (piece, p_off, p_dur, p_rate)
                piece, p_off, p_dur, p_rate = pieces[(idx, semis)]
                cpos = int(st * cstep)
                if cf.chop_swing and spb == 16 and E.swung(st, cf):   # swung with the drums
                    cpos += int(swing * E.swing_steps(cf))
                _place_wrap(stems["chops"], piece, cpos, k.chop_gain * cf.chop_gain)
                mark("chops", cpos)
                ev(cpos, src, p_off, p_dur, p_rate, "chop")
            notes.append(f"chops <- {src}")

    # ---- events: a few one-shots scattered on the beat ----
    grid = E.event_grid_beats(feel) * beat * SR      # the style's grid for them
    n_events = rx.randint(*feel.events) if mat.names else 0
    if "events" in force and mat.names:               # shuffled: one to hear whatever the style
        n_events = max(1, n_events)
    for _ in range(n_events):
        shot = render_oneshot(mat, rx.randrange(1 << 30), beat, pan_events, feel)
        pos = int(round(rx.uniform(0.0, n / grid - 1)) * grid)
        _place_wrap(stems["events"], shot["clip"], pos, shot["gain"])
        mark("events", pos)
        ev(pos, shot["src"], shot["off"] * SR, shot["dur"] * SR, shot["rate"], "oneshot")   # ev takes frames
        notes.append(f"event <- {shot['src']}")

    # ---- root of the section (from the layers), then the sub bass: one
    #      note per bar on its first kick, as in a song. Its own rng, so
    #      toggling the sub leaves the rest of the section unchanged ----
    root_rng = random.Random(seed ^ 0x5B)
    chroma = section_chroma(stems["layers"], whole=k.sub_follow)
    pc, mode = E.chroma_key(chroma) if chroma is not None else (root_rng.randrange(12), "major")
    root = E.NOTE_NAMES[pc]
    sub_notes = {}                                   # bar -> the note's name (the MIDI out)
    if not kick_hits and dfeel.drums < 1.0:           # a style whose drums sit out (ambient):
        kick_hits = [(int(b * bar * SR), b, 0) for b in range(bars)]   # the sub on the one
    if k.sub_level > 0 and (kick_hits or dfeel.sub_line):
        bar_pc = E.bar_pcs(chroma, bars, int(bar * SR), pc, mode) if k.sub_follow else None
        note_len = int((dfeel.sub_hold * beat + k.sub_release) * SR)   # the hold + release
        if dfeel.sub_line:                           # a 16th line on each bar's root (acid)
            bar_midi = [E.sub_midi(bar_pc[b] if bar_pc is not None else pc) for b in range(bars)]
            hits, sub_notes = E.sub_line_hits(root_rng, bars, int(bar * SR), int(step_len * SR),
                                              bar_midi, dfeel, k.sub_chance * dfeel.sub)
        else:
            first_kick = {}                          # bar -> (pos, step)
            for pos, bar_i, s in kick_hits:
                if bar_i not in first_kick or s < first_kick[bar_i][1]:
                    first_kick[bar_i] = (pos, s)
            starts = []
            for bar_i in sorted(first_kick):
                if root_rng.random() < k.sub_chance * dfeel.sub:   # weighted occurrence
                    if bar_pc is not None:           # the bar's own pitch
                        midi = E.sub_midi(bar_pc[bar_i])
                    else:
                        midi = E.sub_midi(pc)
                        if root_rng.random() < 0.2:  # some bars sit on the fifth
                            midi = midi + 7 if midi + 7 <= E.SUB_HI else midi - 5
                    starts.append((first_kick[bar_i][0], midi))
                    sub_notes[bar_i] = E.NOTE_NAMES[(midi - E.SUB_LO) % 12]
            hits = []
            for i, (pos, midi) in enumerate(starts):
                # the next note (the first one again, a loop later) cuts this one
                nxt = starts[i + 1][0] if i + 1 < len(starts) else starts[0][0] + n
                length = min(note_len, nxt - pos - int(0.01 * SR))
                if length > int(0.05 * SR):
                    hits.append((pos, midi, length))
        if hits:
            # rendered a note longer than the loop, the tail folds onto the start
            sub = E.render_sub(hits, n + note_len, k.sub_phaser, k.sub_pan, k.sub_release)
            sub[:note_len] += sub[n:n + note_len]
            sub = sub[:n]
            active = np.abs(sub).sum(axis=1) > 1e-6
            if active.any():
                drums = drums_mix()
                mix = drums + stems["layers"] + stems["chops"]
                ref = E.rms(mix) or E.rms(drums)
                sub *= k.sub_level * ref / E.rms(sub[active])
                stems["sub"] += sub
                for h in hits:                       # (pos, midi, length): each note a start
                    mark("sub", h[0])
                played = " ".join(sub_notes[b] for b in sorted(sub_notes))
                notes.append(f"sub {root} {mode}: {len(hits)} notes over {len(sub_notes)} "
                             f"bars ({played})")

    # ---- filtered intro: a lowpass opens bar by bar (the club door) ----
    if intro_kind == "filtered":
        cutoffs = np.geomspace(250, 12000, bars)
        for bi in range(bars):
            a = int(bi * bar * SR)
            b = min(n, a + int(bar * SR))
            pre = max(0, a - 2048)                    # context so the filter settles
            lp = E.Pedalboard([E.LowpassFilter(cutoff_frequency_hz=float(cutoffs[bi]))])
            for s in SECTION_STEMS:
                if not np.any(stems[s][pre:b]):
                    continue
                seg = lp(stems[s][pre:b].T, SR).T
                stems[s][a:b] = seg[a - pre:]
        notes.append("filtered intro")
    if intro_kind is not None:
        notes.append(f"intro {intro_kind}")

    # ---- outro: the ending effect blends in over the last bars of a
    #      shorter body and rings out to silence inside the loop ----
    if kind == "outro" and style != "none":
        tail_s = k.outro_tail if k.outro_tail is not None else E.OUTRO_TAIL[style]
        tail_s = min(tail_s, OUTRO_TAIL_MAX_BARS * bar)
        tail_n = int(tail_s * SR)
        body_n = max(int(bar * SR), n - tail_n)
        tail_n = n - body_n
        onset_n = min(body_n, int(k.outro_bars * bar * SR))
        for s in SECTION_STEMS:
            if not np.any(stems[s]):
                continue
            out = E.apply_outro(stems[s][:body_n], style, beat, tail_sec=tail_n / SR,
                                onset_n=onset_n, wet=k.outro_wet, amount=k.outro_amount)
            if len(out) < n:
                out = np.vstack([out, np.zeros((n - len(out), 2), np.float32)])
            stems[s] = np.ascontiguousarray(out[:n], dtype=np.float32)
        events = [e for e in events if e[0] * SR < body_n]
        onsets = {s: [t for t in ts if t < body_n] for s, ts in onsets.items()}
        notes.append(f"outro {style}: {body_n / SR / bar:.1f} bars then {tail_n / SR:.1f} s out")

    kit = [v for v in VOICES if v != "sub"]
    for s in SECTION_STEMS:                          # headroom, no clipping
        if s in kit:
            continue
        peak = float(np.abs(stems[s]).max()) if stems[s].size else 0.0
        if peak > 0.98:
            stems[s] *= 0.98 / peak
    peak = float(np.abs(sum(stems[v] for v in kit)).max()) if n else 0.0   # the kit, one scale
    if peak > 0.98:                                  # (the sub apart: it follows the mix)
        for v in kit:
            stems[v] *= 0.98 / peak
    events.sort(key=lambda e: e[0])
    return Section(kind, bpm, bars, seed, stems, events, notes, root=root,
                   drum_style=drum_style, style=style, salts=salts, force=force,
                   kit_salts=kit_salts, mode=mode, sub_notes=sub_notes, feel=feel_name,
                   drum_kind=dkind if dkind != kind else None,
                   onsets={s: [t / SR for t in sorted(set(ts))] for s, ts in onsets.items()})


SECTION_ROOT_MAX_S = 8.0     # the chroma looks at this much of the layers at most


def section_chroma(layers, whole=False):
    """The chroma of the layers stem (E.section_chroma, on no more than
    SECTION_ROOT_MAX_S seconds so a render stays quick, or the whole loop
    for the per-bar follow), or None when the layers are silent."""
    return E.section_chroma(layers if whole else layers[: int(SECTION_ROOT_MAX_S * SR)])


def cut_burst(audio, sr, off_s, len_s, out_sr=None, fade_s=0.003):
    """`len_s` seconds of `audio` ((n, 2) float32 at `sr`) from `off_s`,
    short fades on both ends so it never clicks, as a (2, n) float32 block
    at `out_sr` (default `sr`). The tape at its own level: no gain, no fx."""
    n = max(2, int(round(len_s * sr)))
    i0 = int(min(max(0.0, off_s) * sr, max(0, len(audio) - n)))
    clip = np.array(audio[i0:i0 + n], dtype=np.float32, copy=True)
    f = int(min(fade_s * sr, len(clip) // 2))
    if f > 0:
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
        clip[:f] *= ramp
        clip[-f:] *= ramp[::-1]
    if out_sr and out_sr != sr:
        from math import gcd
        g = gcd(int(out_sr), int(sr))
        clip = resample_poly(clip, int(out_sr) // g, int(sr) // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(clip.T)


def render_swell(mat, seed, bpm, bars=1, gain=0.36):
    """The song's reverse cymbal swell for a live break: a bar long at
    `bpm`, from the kit's ride when there is one, else from half a second
    of a random bank clip; (n, 2) float32 at SR, or None with no material.
    `gain` sits under the stems (0.45 was too loud as the sweep opens up)."""
    rng = random.Random(seed)
    length = int(bars * 4 * 60.0 / bpm * SR)
    if mat.kit.get("ride"):
        hit = E.pick_layer(rng.choice(mat.kit["ride"]), 1.0)
    elif mat.names:
        clip = mat.bank[rng.choice(mat.names)]
        hit = E.random_window(rng, clip, min(len(clip), SR // 2), True)
    else:
        return None
    return (E.cymbal_swell(rng, hit, length) * gain).astype(np.float32)


def render_oneshot(mat, seed, beat=0.5, pan_events=0.5, feel=None):
    """A single event from the bank: a 1 to 4 s window (the style's
    length with a `feel`, gacha_engine.Feel), maybe reversed, through a
    random chain. {clip, gain, src, off, dur, rate}."""
    rng = random.Random(seed)
    k = mat.k
    feel = feel or E.DEFAULT_FEEL
    src = rng.choice(mat.names)
    clip = mat.bank[src]
    L, rev = len(clip), False
    if rng.random() < feel.event_rev:
        clip = clip[::-1].copy(); rev = True
    cut = int(min(len(clip), rng.uniform(*feel.event_len) * SR))
    clip = E.random_window(rng, clip, cut, k.random_start != "off")
    o_off = L - len(clip)
    clip = clip[:cut]
    clip = clip * E.envelope(len(clip), attack=0.05, decay_curve=1.5)
    board, tail = E.random_texture_board(rng, beat, k.fx_min, k.fx_max, k.saturation, feel)
    clip = E.apply_fx(clip, board, tail=min(tail, 3.0))
    if pan_events > 0:
        clip = E.panned(clip, rng.uniform(-pan_events, pan_events))
    return {"clip": clip.astype(np.float32), "gain": rng.uniform(0.35, 0.55) * feel.event_gain,
            "src": src,
            "off": (L - o_off) / SR if rev else o_off / SR, "dur": cut / SR,
            "rate": -1.0 if rev else 1.0}
