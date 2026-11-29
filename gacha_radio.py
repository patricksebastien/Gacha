#!/usr/bin/env python3
"""
gacha_radio.py — internet radio as a live source: the stations of
radio-browser.info, one of them played into the place of the live input.

A station is another tape. Its sound enters the audio engine where the
grabber's does (gacha_audio.LiveAudio._dsp_block, added to the input block),
so everything the tape has, the radio has: the live rack, the A side of the
A/B pedal against the section on B, the takes with their pre-roll (R), the
analysis (tempo, root) and the live bus of the show recording. With a
hardware input open as well the two are summed.

Two halves, in two processes, and no Qt in either:

  RadioBrowser   the GUI's: the directory's API over https, plain urllib,
                 called from worker threads. The genres are its tags
                 (tags()), the countries its ISO codes (countries()), and
                 search() takes a name, a tag and a country, each optional.
                 The directory is a handful of mirrors behind one DNS name;
                 they are asked for once (hosts()) and a mirror that fails
                 goes to the back of the list.
  RadioStream    the audio engine's (LiveAudio.radio): one station playing.
                 ffmpeg, a subprocess, decodes the URL to stereo float PCM
                 at the stream's rate (mp3, aac, ogg, HLS: whatever it
                 reads, no resampling here); a thread of the engine process
                 reads its pipe into a ring, and the audio thread takes its
                 blocks from the ring. Nothing on the audio thread waits:
                 one writer and one reader, each owning its own counter.

The ring is long (RING_S). A server sends the last seconds of the programme
in one burst on connect (20 s is common), then at the programme's own pace:
the burst is the cushion against the network, so the station sounds START_S
after its first samples and plays that far behind the air from then on.
Should the ring run dry anyway (the network stalled) the sound fades out
over a block and comes back, faded in, once REFILL_S are in; a ring that
is full (our clock slower than the station's, after days) makes the reader
wait, which holds ffmpeg and the server back. A stream that ends is opened
again, RETRIES times, before the station is given up as an error.

    rb = RadioBrowser()
    rb.tags(300)                         # [(name, stations)] the most used first
    rb.countries()                       # [(name, "DE", stations)] by name
    rb.search(tag="techno", country="DE", order="popular")   # [station dicts]
    rb.click(st["uuid"])                 # the directory counts a listener (its etiquette)

    rs = RadioStream(48000)              # la.radio
    rs.play(url, name, ffmpeg)           # any thread: this station, in place of the one on
    rs.block(256)                        # audio thread: (2, 256) float32, or None
    rs.gain = 0.8                        # ramped over a block
    rs.state()                           # {"url", "name", "status", "buffer_s", "title", ...}
    rs.stop()

    python gacha_radio.py techno DE      # the stations found, from a terminal
"""
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

import numpy as np

API_ANY = "all.api.radio-browser.info"      # every mirror, by round-robin DNS
# what the app calls itself to the directory and to the stations. The
# directory asks for a name of the app's own ("AppName/1.0") so its admins
# can tell clients apart: change it here once the app goes out under a name
USER_AGENT = "radio-client/1.0"
# the search's orders: label -> (the API's field, descending)
ORDERS = {"popular": ("clickcount", True), "trending": ("clicktrend", True),
          "votes": ("votes", True), "bitrate": ("bitrate", True),
          "name": ("name", False), "random": ("random", False)}
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}

RING_S = 60.0           # s of sound the ring holds (23 MB at 48 kHz)
START_S = 0.5           # s buffered before a station sounds
REFILL_S = 2.0          # ...and before it sounds again after running dry
CHUNK = 2048            # frames per read of ffmpeg's pipe (43 ms at 48 kHz)
RETRIES = 3             # a stream that ended is opened again this many times
RETRY_S = 2.0           # s between two tries


# ------------------------------------------------------------- the directory
def slim(st):
    """A station as the app keeps it (the list, the favourites, the
    settings): the few fields of the directory's forty that are used."""
    tags = [t.strip() for t in str(st.get("tags") or "").split(",") if t.strip()]
    try:
        kbps = int(st.get("bitrate") or 0)
    except (TypeError, ValueError):
        kbps = 0
    return {"uuid": str(st.get("stationuuid") or ""),
            "name": " ".join(str(st.get("name") or "").split()) or "(no name)",
            "url": str(st.get("url_resolved") or st.get("url") or "").strip(),
            "cc": str(st.get("countrycode") or "").upper(),
            "country": str(st.get("country") or ""),
            "codec": str(st.get("codec") or "").upper(),
            "kbps": kbps,
            "tags": ", ".join(tags),
            "hls": bool(st.get("hls"))}


class RadioBrowser:
    """The directory's API. Every call blocks for as long as the network
    takes (at most `timeout` per mirror) and raises RuntimeError with a
    line for the log when no mirror answers: call it from a thread."""

    def __init__(self, timeout=8.0):
        self.timeout = float(timeout)
        self._hosts = []
        self._lock = threading.Lock()

    def hosts(self):
        """The mirrors, asked for once per run and shuffled (the load is
        spread by the clients); the round-robin name itself comes last."""
        with self._lock:
            if self._hosts:
                return list(self._hosts)
        names = []
        try:
            names = sorted({str(s["name"]) for s in self._fetch(API_ANY, "/json/servers")
                            if s.get("name")})
        except Exception:                        # no list: the one name does it
            pass
        random.shuffle(names)
        names.append(API_ANY)
        with self._lock:
            self._hosts = names
        return list(names)

    def _fetch(self, host, path, params=None):
        url = f"https://{host}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def get(self, path, params=None):
        err = None
        for host in self.hosts():
            try:
                return self._fetch(host, path, params)
            except Exception as e:               # this mirror is down: the next, and it
                err = e                          # goes to the back of the list
                with self._lock:
                    if host in self._hosts and len(self._hosts) > 1:
                        self._hosts.remove(host)
                        self._hosts.append(host)
        reason = getattr(err, "reason", None) or err
        raise RuntimeError(f"radio-browser.info did not answer ({reason})")

    def tags(self, limit=300):
        """[(tag, stations)] the genres, the most used first."""
        rows = self.get("/json/tags", {"order": "stationcount", "reverse": "true",
                                       "hidebroken": "true", "limit": int(limit)})
        return [(str(r.get("name") or "").strip(), int(r.get("stationcount") or 0))
                for r in rows if str(r.get("name") or "").strip()]

    def countries(self):
        """[(name, ISO 3166-1 code, stations)] by name."""
        rows = self.get("/json/countries", {"order": "name", "hidebroken": "true"})
        out = [(str(r.get("name") or "").strip(), str(r.get("iso_3166_1") or "").upper(),
                int(r.get("stationcount") or 0)) for r in rows]
        return [r for r in out if r[0] and r[1]]

    def search(self, name="", tag="", country="", order="popular", limit=200):
        """The stations (slim() dicts) whose name holds `name`, with a tag
        holding `tag` (several, comma-separated: every one of them, whole)
        from the country of that ISO code; each filter is optional. Only
        the ones the directory's own checks found playing."""
        field, desc = ORDERS.get(order, ORDERS["popular"])
        q = {"hidebroken": "true", "order": field, "reverse": "true" if desc else "false",
             "limit": int(limit)}
        if name.strip():
            q["name"] = name.strip()
        tags = [t.strip().lower() for t in tag.split(",") if t.strip()]
        if len(tags) == 1:
            q["tag"] = tags[0]
        elif tags:
            q["tagList"] = ",".join(tags)
        if country.strip():
            q["countrycode"] = country.strip().upper()
        out, seen = [], set()
        for st in self.get("/json/stations/search", q):
            s = slim(st)
            if s["url"] and s["url"] not in seen:    # a station listed twice: once
                seen.add(s["url"])
                out.append(s)
        return out

    def click(self, uuid):
        """Tell the directory this station is being played (it asks its
        clients to: the count is its 'popular' order). Errors are nothing."""
        if not uuid:
            return
        try:
            self.get(f"/json/url/{urllib.parse.quote(str(uuid))}")
        except Exception:
            pass


# ---------------------------------------------------------------- the stream
def stream_cmd(ffmpeg, url, sr, user_agent=USER_AGENT):
    """The ffmpeg call: `url` (a stream, a playlist, a file) decoded to
    stereo float32 at `sr` on its stdout, until killed. An http source that
    drops is opened again by ffmpeg itself, and one that says nothing for
    15 s is given up (the feed then tries anew)."""
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]
    if re.match(r"^https?://", str(url), re.I):
        cmd += ["-user_agent", user_agent, "-reconnect", "1", "-reconnect_streamed", "1",
                "-reconnect_on_network_error", "1", "-reconnect_delay_max", "5",
                "-rw_timeout", "15000000"]
    return cmd + ["-i", str(url), "-vn", "-sn", "-dn", "-ac", "2", "-ar", str(int(sr)),
                  "-f", "f32le", "-"]


_META = re.compile(r"^\s*(StreamTitle|icy-name)\s*:\s*(.*?)\s*$")
_PREFIX = re.compile(r"^\[[^\]]*\]\s*")          # ffmpeg's "[https @ 000001...] "


class _Feed:
    """One station on its way in: the ffmpeg process, the thread reading it
    and the ring between that thread (which writes, counting in `w`) and
    the audio thread (which reads, counting in `r`)."""

    def __init__(self, url, name, ffmpeg, sr, user_agent):
        self.url, self.name = str(url), str(name)
        self.ffmpeg, self.sr, self.user_agent = str(ffmpeg), int(sr), user_agent
        self.n = int(RING_S * self.sr)
        self.ring = np.zeros((2, self.n), np.float32)
        self.w = 0                       # frames written, ever
        self.r = 0                       # frames read, ever
        self.live = False                # sounding (the audio thread's)
        self.need = int(START_S * self.sr)   # frames wanted in the ring before it sounds
        self.dropouts = 0                # times it ran dry
        self.title = ""                  # the station's own words: what plays (as of tuning in)
        self.station = ""                # ...and its name
        self.error = ""                  # why it failed, once it has
        self.failed = False              # given up: no more tries
        self.retrying = False            # between two tries
        self.dead = False                # let go: the thread and ffmpeg end
        self._proc = None
        self._last = ""                  # ffmpeg's last line, the reason when it exits
        self._lock = threading.Lock()
        threading.Thread(target=self._run, name="gacha-radio", daemon=True).start()

    # ---- the reader thread
    def _run(self):
        tries = 0
        while not self.dead:
            got = self._decode()
            if self.dead:
                return
            tries = 1 if got > self.sr else tries + 1    # a run that played starts the count over
            if tries > RETRIES or self.w == 0:           # (never a frame: a dead address, said at once)
                self.error = self.error or self._last or "the stream ended"
                self.failed = True
                return
            self.retrying = True
            end = time.monotonic() + RETRY_S
            while not self.dead and time.monotonic() < end:
                time.sleep(0.05)
            self.retrying = False

    def _decode(self):
        """One run of ffmpeg, its sound into the ring until it ends or the
        feed is let go; returns the frames it gave."""
        try:
            proc = subprocess.Popen(stream_cmd(self.ffmpeg, self.url, self.sr, self.user_agent),
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, **NO_WINDOW)
        except OSError as e:
            self.error, self.failed, self.dead = f"ffmpeg not found ({e})", True, True
            return 0
        with self._lock:
            self._proc = proc
            if self.dead:                        # let go while it was starting
                proc.kill()
        threading.Thread(target=self._errors, args=(proc,), name="gacha-radio-log",
                         daemon=True).start()
        got, out, n = 0, proc.stdout, self.n
        try:
            while not self.dead:
                b = out.read(8 * CHUNK)          # sleeps in the read, the lock let go
                k = len(b) // 8
                if k == 0:
                    break                        # ffmpeg is gone
                x = np.frombuffer(b, np.float32, 2 * k).reshape(k, 2)
                while self.w - self.r + k > n and not self.dead:
                    time.sleep(0.02)             # the ring is full: the station waits
                i = self.w % n
                e = min(k, n - i)
                self.ring[:, i:i + e] = x[:e].T
                if e < k:
                    self.ring[:, :k - e] = x[e:].T
                self.w += k                      # the audio thread may read them now
                got += k
        except (OSError, ValueError):
            pass
        finally:
            try:
                proc.kill()
            except OSError:
                pass
            for pipe in (proc.stdout, proc.stderr):
                try:
                    pipe.close()
                except OSError:
                    pass
            try:
                proc.wait(3.0)
            except Exception:
                pass
        return got

    def _errors(self, proc):
        """ffmpeg's own lines: the station's name and title, and the last
        line it said, which is the reason when it gives up."""
        try:
            for raw in proc.stderr:
                ln = raw.decode("utf-8", "replace").strip()
                if not ln:
                    continue
                m = _META.match(ln)
                if m:
                    if m.group(1) == "StreamTitle":
                        self.title = m.group(2)
                    else:
                        self.station = m.group(2)
                elif "rror" in ln or "ailed" in ln or "returned" in ln or "nvalid" in ln:
                    self._last = _PREFIX.sub("", ln)[:200]
        except (OSError, ValueError):
            pass

    def kill(self):
        self.dead = True
        with self._lock:
            proc = self._proc
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass

    # ---- the audio thread
    def take(self, bs):
        """The next `bs` frames, (2, bs) float32 of its own."""
        out = np.empty((2, bs), np.float32)
        i = self.r % self.n
        e = min(bs, self.n - i)
        out[:, :e] = self.ring[:, i:i + e]
        if e < bs:
            out[:, e:] = self.ring[:, :bs - e]
        self.r += bs
        return out


class RadioStream:
    """The radio of an audio stream: play() and stop() from any thread,
    block() from the audio thread, state() for whoever asks."""

    def __init__(self, sr):
        self.sr = int(sr)
        self.gain = 1.0                  # the station's level, ramped over a block
        self._feed = None                # the station asked for
        self._cur = None                 # ...and the one the audio thread is on
        self._g = 0.0                    # the gain the last block ended on
        self._args = None                # play()'s, for another rate (set_sr)

    def play(self, url, name="", ffmpeg="ffmpeg", user_agent=USER_AGENT):
        """This station, in place of the one playing: the old one fades out
        over a block, the new one sounds once its first half second is in."""
        old = self._feed
        self._args = (url, name, ffmpeg, user_agent)
        self._feed = _Feed(url, name, ffmpeg, self.sr, user_agent)
        if old is not None:
            old.kill()

    def stop(self):
        """The radio off (a fade over a block while the stream runs)."""
        old, self._feed, self._args = self._feed, None, None
        if old is not None:
            old.kill()

    def set_sr(self, sr):
        """The stream runs at another rate than asked: the station again,
        decoded at that rate."""
        sr = int(sr)
        if sr == self.sr:
            return
        self.sr = sr
        if self._feed is not None and self._args is not None:
            self.play(*self._args)

    def state(self):
        """None with the radio off, else what the station is doing: status
        "connecting" (no sound has come yet), "buffering" (some has, not
        enough), "playing", "reconnecting" or "error"."""
        f = self._feed
        if f is None:
            return None
        if f.failed and not f.live:
            status = "error"
        elif f.live:
            status = "playing"
        elif f.retrying:
            status = "reconnecting"
        else:
            status = "buffering" if f.w else "connecting"
        return {"url": f.url, "name": f.name, "status": status,
                "buffer_s": round(max(0, f.w - f.r) / f.sr, 1), "title": f.title,
                "station": f.station, "error": f.error if f.failed else "",
                "dropouts": f.dropouts}

    def block(self, bs):
        """The station's next block, (2, bs) float32 at its gain, or None
        while there is nothing to play. The audio thread's, once a block."""
        f, cur = self._feed, self._cur
        if f is not cur:                         # another station, or none: the one that
            self._cur = f                        # was on goes out over this block
            g0, self._g = self._g, 0.0
            if cur is not None and cur.live and cur.w - cur.r >= bs and g0 > 0.0:
                cur.live = False
                return cur.take(bs) * np.linspace(g0, 0.0, bs, dtype=np.float32)
            return None
        if f is None:
            return None
        have = f.w - f.r
        if not f.live:
            if have < max(f.need, 2 * bs):
                return None
            f.live = True                        # in, from silence
            self._g = 0.0
        out = f.take(bs)
        g0, g1 = self._g, float(self.gain)
        if have - bs < bs:                       # the last whole block there is: out over
            g1 = 0.0                             # it, and silent until the cushion is back
            f.live = False
            f.need = int(REFILL_S * f.sr)
            f.dropouts += 1
        if g0 != g1:
            out *= np.linspace(g0, g1, bs, dtype=np.float32)
        elif g1 != 1.0:
            out *= g1
        self._g = g1
        return out


if __name__ == "__main__":                       # the directory from a terminal
    rb = RadioBrowser()
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    cc = sys.argv[2] if len(sys.argv) > 2 else ""
    if not tag and not cc:
        print(__doc__)
        print("genres:", ", ".join(f"{t} ({n})" for t, n in rb.tags(40)))
        sys.exit(0)
    for s in rb.search(tag=tag, country=cc, limit=40):
        print(f"{s['cc']:2}  {s['codec']:4} {s['kbps']:4}  {s['name'][:44]:44}  {s['url']}")
