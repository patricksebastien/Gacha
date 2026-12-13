#!/usr/bin/env python3
"""
gacha_power.py — core parking held off while Gacha is open (Windows).

Windows parks the processor cores it thinks are not needed and wakes one
when work turns up. The waking takes long enough to break the sound at a
small buffer: an audio driver's callback, due every 2.7 ms at 128 frames,
waits behind it. Measured on a 20-thread laptop (High performance plan, 19
of 20 logical processors parked) with a stream open on ASIO at 128 frames
and nothing playing: 14 to 25 stalls of 8 to 19 ms in 45 seconds, 124 to
183 with a light program waking beside it, and not one with parking off, at
a cost of 0.4 W at idle. No buffer size cures it (a fifth of those stalls
would break 256 frames too), so the Settings tab has a tick for it (Main.
unpark in gacha.py, "no core parking", on as shipped) and this is what the
tick does.

The parking is a value of the power plan, "processor performance core
parking min cores": the percentage of the cores that stay awake, one for
the machine plugged in and one on battery. At 100 nothing is parked. It is
what these two commands set, and like them this needs no administrator:

    powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR CPMINCORES 100
    powercfg /setactive SCHEME_CURRENT

The value belongs to a plan and a machine has several: a fan and power tool
switching modes may bring another plan, with its own value. So the hold is
asked again every few seconds (Unpark.hold costs three reads when there is
nothing to do) and each plan touched has its own values put back at the
end. No Qt here.

  available()     can it be done here? (Windows, with its power library)
  active()        the active plan, as its GUID's text
  name(plan)      what Windows calls it ("High performance")
  read(plan)      its two values, (plugged in, on battery), in percent
  write(plan, ac, dc)   set them; applied at once when the plan is the
                  active one
  parked()        (parked, all): the logical processors parked right now,
                  to see whether the hold took (it follows within a second
                  or two)
  Unpark          the hold itself: hold() brings the active plan to 100 and
                  remembers what it had, release() puts every plan back,
                  dump() and Unpark(text) carry what is owed across a
                  crash: an app that died holding the value gives it back
                  at its next launch

The clock cap is the second thing held here, by the same road. A processor
that runs one core as fast as it can go takes its clock down the moment the
other cores have work, and at its heat limit it does so in steps, each a
short stop: the audio thread, alone on its core, runs a buffer in 1.0 ms
with the rest of the machine idle and in 1.5 ms with it busy, and now and
then one buffer many times slower. Measured on the same laptop with the
other eighteen logical processors working: the audio core's clock from 190
to 145 % of nominal within a fifth of a second, the chip at its 95 C limit;
with the performance cores capped at 3800 MHz, 142 % idle and 137 % loaded,
80 to 90 C. A clock that never goes up has nowhere to fall from. (It does
not make a busy machine faster: a buffer then takes 1.4 ms idle and 1.6
loaded, and under a steady full load as many came back late as without the
cap. What it takes away is the swing; a set says whether that is what
clicks.) The cap is
the plan's "maximum processor frequency", in MHz, 0 for no limit, kept per
class of core: on a processor with performance and efficiency cores the
performance ones are class 1 (the audio thread runs there), on any other
there is one class, 0. What these set, the first for class 1:

    powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR 75b0ae3f-bce0-45a7-8c89-c9611c25e101 3800
    powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR 75b0ae3f-bce0-45a7-8c89-c9611c25e100 3800

  top_class()     the highest class of core on this machine (1 with
                  performance and efficiency cores, else 0)
  cap_key()       the plan value that caps the cores the audio thread
                  runs on, cap_cores() what to call them
  can_cap()       can the active plan's cap be read here?
  clock_seen()    the fastest any of those cores really ran over a moment,
                  in MHz, to see whether a cap took (the system's own
                  per-processor limit does not follow one; this is the
                  performance counter "% Processor Performance" times the
                  nominal clock, and it takes the moment: call it from a
                  thread)
  Cap             the hold: hold() brings the active plan's cap to .mhz,
                  release() gives every plan its own back, dump() and
                  Cap(text) as Unpark's

    python gacha_power.py            # the plan, its values, what is parked
    python gacha_power.py hold 20    # hold it for 20 seconds, then put it back
    python gacha_power.py cap 3800 20   # the clock capped for 20 seconds
"""
import json
import sys
import time
import uuid

SUB_PROCESSOR = "54533251-82be-4824-96c1-47b60b740d00"
CPMINCORES = "0cc5b647-c1df-4637-891a-dec35c318583"     # core parking min cores, in percent
PROCFREQMAX = "75b0ae3f-bce0-45a7-8c89-c9611c25e100"    # maximum processor frequency, MHz, 0 = none
PROCFREQMAX1 = "75b0ae3f-bce0-45a7-8c89-c9611c25e101"   # ...of the cores of efficiency class 1
AWAKE = 100                                            # every core: nothing parked
CAP_MHZ = 3800                                         # the cap as shipped (the one measured)
CAP_RANGE = (1000, 8000)                               # what a cap may be, MHz
_WHAT = {CPMINCORES: "core parking", PROCFREQMAX: "clock limit", PROCFREQMAX1: "clock limit"}

_lib = None


def _api():
    """The power library and kernel32 with their signatures, loaded once
    (handles and pointers are 64 bits wide, ctypes' default int is not)."""
    global _lib
    if _lib is None:
        import ctypes
        c = ctypes

        class Guid(c.Structure):
            _fields_ = [("d1", c.c_ulong), ("d2", c.c_ushort), ("d3", c.c_ushort),
                        ("d4", c.c_ubyte * 8)]

        gp, dw = c.POINTER(Guid), c.c_ulong
        pw = c.WinDLL("powrprof")
        k32 = c.WinDLL("kernel32", use_last_error=True)
        pw.PowerGetActiveScheme.argtypes = (c.c_void_p, c.POINTER(gp))
        pw.PowerSetActiveScheme.argtypes = (c.c_void_p, gp)
        for fn in (pw.PowerReadACValueIndex, pw.PowerReadDCValueIndex):
            fn.argtypes = (c.c_void_p, gp, gp, gp, c.POINTER(dw))
        for fn in (pw.PowerWriteACValueIndex, pw.PowerWriteDCValueIndex):
            fn.argtypes = (c.c_void_p, gp, gp, gp, dw)
        pw.PowerReadFriendlyName.argtypes = (c.c_void_p, gp, gp, gp, c.c_void_p, c.POINTER(dw))
        for fn in (pw.PowerGetActiveScheme, pw.PowerSetActiveScheme, pw.PowerReadACValueIndex,
                   pw.PowerReadDCValueIndex, pw.PowerWriteACValueIndex,
                   pw.PowerWriteDCValueIndex, pw.PowerReadFriendlyName):
            fn.restype = dw
        k32.LocalFree.argtypes = (c.c_void_p,)
        k32.LocalFree.restype = c.c_void_p
        k32.GetCurrentProcess.restype = c.c_void_p
        k32.GetSystemCpuSetInformation.argtypes = (c.c_void_p, dw, c.POINTER(dw),
                                                   c.c_void_p, dw)
        k32.GetSystemCpuSetInformation.restype = c.c_int
        pw.CallNtPowerInformation.argtypes = (c.c_int, c.c_void_p, dw, c.c_void_p, dw)
        pw.CallNtPowerInformation.restype = c.c_long
        _lib = (c, Guid, pw, k32)
    return _lib


def available():
    if sys.platform != "win32":
        return False
    try:
        _api()
        return True
    except (OSError, AttributeError):
        return False


def _guid(text):
    return _api()[1].from_buffer_copy(uuid.UUID(text).bytes_le)


def _check(code, what):
    if code:
        import ctypes
        raise OSError(code, f"{what}: {ctypes.FormatError(code).strip()}")


def active():
    """The active power plan's GUID, as text."""
    c, Guid, pw, k32 = _api()
    p = c.POINTER(Guid)()
    _check(pw.PowerGetActiveScheme(None, c.byref(p)), "the active power plan")
    try:
        return str(uuid.UUID(bytes_le=bytes(p.contents)))
    finally:
        k32.LocalFree(c.cast(p, c.c_void_p))


def name(plan):
    """The plan's name as the system shows it; its GUID when it has none."""
    try:
        c, _Guid, pw, _k32 = _api()
        g, size = _guid(plan), c.c_ulong(0)
        pw.PowerReadFriendlyName(None, c.byref(g), None, None, None, c.byref(size))
        if size.value:
            buf = c.create_string_buffer(size.value)
            if pw.PowerReadFriendlyName(None, c.byref(g), None, None, buf, c.byref(size)) == 0:
                text = buf.raw[:size.value].decode("utf-16-le", "replace").rstrip("\0")
                if text:
                    return text
    except (OSError, ValueError):
        pass
    return plan


def read(plan, what=CPMINCORES):
    """(plugged in, on battery): the share of the cores the plan keeps
    awake, in percent; with `what` another of the plan's processor values
    (PROCFREQMAX, PROCFREQMAX1: the clock's limit in MHz, 0 for none)."""
    c, _Guid, pw, _k32 = _api()
    g, sub, key = _guid(plan), _guid(SUB_PROCESSOR), _guid(what)
    out = []
    for fn in (pw.PowerReadACValueIndex, pw.PowerReadDCValueIndex):
        v = c.c_ulong(0)
        _check(fn(None, c.byref(g), c.byref(sub), c.byref(key), c.byref(v)),
               f"reading the plan's {_WHAT.get(what, 'value')}")
        out.append(int(v.value))
    return tuple(out)


def write(plan, ac, dc, what=CPMINCORES):
    """Set the plan's two values. A plan's values are read by the system
    when the plan is made the active one, so the active plan is made active
    again: that is what applies them."""
    c, _Guid, pw, _k32 = _api()
    g, sub, key = _guid(plan), _guid(SUB_PROCESSOR), _guid(what)
    for fn, v in ((pw.PowerWriteACValueIndex, ac), (pw.PowerWriteDCValueIndex, dc)):
        _check(fn(None, c.byref(g), c.byref(sub), c.byref(key), int(v)),
               f"setting the plan's {_WHAT.get(what, 'value')}")
    if plan == active():
        _check(pw.PowerSetActiveScheme(None, c.byref(g)), "applying the power plan")


def _cpu_sets():
    """The system's CPU sets as (group, number, efficiency class, flags)
    per logical processor; [] where it cannot be told."""
    try:
        c, _Guid, _pw, k32 = _api()
        need = c.c_ulong(0)
        k32.GetSystemCpuSetInformation(None, 0, c.byref(need), k32.GetCurrentProcess(), 0)
        if not need.value:
            return []
        buf = (c.c_ubyte * need.value)()
        if not k32.GetSystemCpuSetInformation(buf, need.value, c.byref(need),
                                              k32.GetCurrentProcess(), 0):
            return []
        raw = bytes(buf)[:need.value]
        out, at = [], 0
        while at + 20 <= len(raw):
            size = int.from_bytes(raw[at:at + 4], "little")     # SYSTEM_CPU_SET_INFORMATION.Size
            if size < 20:
                break
            if int.from_bytes(raw[at + 4:at + 8], "little") == 0:   # .Type: a CPU set
                out.append((int.from_bytes(raw[at + 12:at + 14], "little"), raw[at + 14],
                            raw[at + 18], raw[at + 19]))        # .Group, .LogicalProcessorIndex,
                                                                # .EfficiencyClass, .AllFlags
            at += size
        return out
    except (OSError, AttributeError, ValueError):
        return []


def top_class():
    """The highest efficiency class among this machine's processors: 1
    where it has performance and efficiency cores (the performance ones),
    0 where all are alike or it cannot be told."""
    return max((k for _g, _n, k, _f in _cpu_sets()), default=0)


def cap_key():
    """The plan value that caps the clock of the cores the audio thread
    runs on: the class 1 one where there are two classes (the plan keeps
    a limit for class 0 and one for class 1, no more), else the plain one."""
    return PROCFREQMAX1 if top_class() >= 1 else PROCFREQMAX


def cap_cores():
    """What a cap here holds back, for a log line."""
    return "the performance cores" if top_class() >= 1 else "the processor"


def can_cap():
    """Can the active plan's clock limit be read on this machine?"""
    if not available():
        return False
    try:
        read(active(), cap_key())
        return True
    except (OSError, ValueError):
        return False


def nominal():
    """The processor's nominal clock in MHz (what the system calls its
    maximum: the performance counters count from it); 0 when not told."""
    try:
        c, _Guid, pw, _k32 = _api()
        n = max(len(_cpu_sets()), 1)
        buf = (c.c_ulong * (6 * n))()                   # PROCESSOR_POWER_INFORMATION: six numbers each
        if pw.CallNtPowerInformation(11, None, 0, buf, c.sizeof(buf)) != 0:    # ProcessorInformation
            return 0
        return int(buf[1])                              # the first processor's .MaxMhz
    except (OSError, AttributeError, ValueError):
        return 0


def clock_seen(seconds=1.5):
    """The fastest any core of the capped class really ran over `seconds`,
    in MHz: each of its processors' "% Processor Performance" (the clock
    it had while it ran, against the nominal one) read twice, `seconds`
    apart. None where the counters or the nominal clock cannot be read.
    It waits `seconds` and the counters take a moment to open: call it
    from a thread."""
    try:
        c, _Guid, _pw, _k32 = _api()
        sets, base = _cpu_sets(), nominal()
        top = max((k for _g, _n, k, _f in sets), default=0)
        mine = [(g, n) for g, n, k, _f in sets if k == top]
        if not mine or not base:
            return None
        pdh = c.WinDLL("pdh")

        class Value(c.Structure):
            _fields_ = [("status", c.c_ulong), ("value", c.c_double)]

        pdh.PdhOpenQueryW.argtypes = (c.c_wchar_p, c.c_void_p, c.POINTER(c.c_void_p))
        pdh.PdhAddEnglishCounterW.argtypes = (c.c_void_p, c.c_wchar_p, c.c_void_p,
                                              c.POINTER(c.c_void_p))
        pdh.PdhCollectQueryData.argtypes = (c.c_void_p,)
        pdh.PdhGetFormattedCounterValue.argtypes = (c.c_void_p, c.c_ulong, c.c_void_p,
                                                    c.POINTER(Value))
        pdh.PdhCloseQuery.argtypes = (c.c_void_p,)
        q = c.c_void_p()
        if pdh.PdhOpenQueryW(None, None, c.byref(q)) != 0:
            return None
        try:
            counters = []
            for g, n in mine:
                h = c.c_void_p()
                if pdh.PdhAddEnglishCounterW(
                        q, rf"\Processor Information({g},{n})\% Processor Performance",
                        None, c.byref(h)) == 0:
                    counters.append(h)
            if not counters or pdh.PdhCollectQueryData(q) != 0:
                return None
            time.sleep(seconds)
            if pdh.PdhCollectQueryData(q) != 0:
                return None
            best, v = 0.0, Value()
            for h in counters:                          # 0x200: as a double, 0x1000: not cut at 100
                if pdh.PdhGetFormattedCounterValue(h, 0x200 | 0x1000, None, c.byref(v)) == 0:
                    best = max(best, float(v.value))
        finally:
            pdh.PdhCloseQuery(q)
        return best * base / 100.0 if best > 0.0 else None
    except (OSError, AttributeError, ValueError):
        return None


def said_clock(mhz, cap=0):
    """clock_seen()'s figure as a few words for a log line, set against
    the cap asked for (0: none)."""
    if mhz is None:
        return "the clock the cores run at cannot be read here"
    words = f"{cap_cores()} ran at {mhz:.0f} MHz at the most just now"
    if cap and mhz > 1.04 * cap:
        return words + f": the cap of {cap} MHz did not take"
    return words


def parked():
    """(parked, all): how many logical processors the system holds parked
    at this moment, of how many. (None, None) where it cannot be told."""
    sets = _cpu_sets()
    if not sets:
        return None, None
    return sum(flags & 1 for _g, _n, _k, flags in sets), len(sets)     # .AllFlags, bit 0: Parked


def said_parked():
    """parked() as a few words for a log line."""
    asleep, n = parked()
    if n is None:
        return "the parked processors cannot be counted here"
    return (f"none of the {n} logical processors is parked" if not asleep else
            f"{asleep} of the {n} logical processors are parked")


class Unpark:
    """Core parking held off, plan by plan.

    hold() looks at the active plan: when either of its values is under 100
    it remembers them (once per plan: what the plan had before Gacha), sets
    both to 100 and returns a line for the log; None when there was nothing
    to do. Call it at the start and every few seconds after: a plan switched
    to meanwhile is taken too. release() puts every plan touched back and
    returns the lines. `owed` is what remains to give back, {plan: (ac,
    dc)}; dump() is it as text for the settings, written after every hold
    and release, and Unpark(text) starts from it, so a Gacha that died
    holding a plan knows at its next launch what the plan had (hold() keeps
    that, release() gives it back). hold() and release() raise OSError when
    the system refuses."""

    def __init__(self, text=""):
        self.owed = {}
        try:
            data = json.loads(text) if text else {}
        except (TypeError, ValueError):
            data = {}
        for plan, pair in (data.items() if isinstance(data, dict) else ()):
            try:
                uuid.UUID(plan)
                ac, dc = (max(0, min(100, int(v))) for v in pair)
            except (TypeError, ValueError):
                continue
            self.owed[plan.lower()] = (ac, dc)

    def dump(self):
        return json.dumps({plan: list(pair) for plan, pair in self.owed.items()}) \
            if self.owed else ""

    def hold(self):
        plan = active()
        ac, dc = read(plan)
        if ac >= AWAKE and dc >= AWAKE:
            return None
        again = plan in self.owed
        self.owed.setdefault(plan, (ac, dc))
        write(plan, AWAKE, AWAKE)
        was = f"plugged in {ac} %, on battery {dc} %"
        return (f"power: core parking off again on the {name(plan)} plan (something set "
                f"it back: {was})" if again else
                f"power: core parking off on the {name(plan)} plan while Gacha is open "
                f"(it had: {was})")

    def release(self):
        said, first = [], None
        for plan, (ac, dc) in list(self.owed.items()):
            try:
                write(plan, ac, dc)
                said.append(f"power: the {name(plan)} plan has its core parking back "
                            f"(plugged in {ac} %, on battery {dc} %)")
                del self.owed[plan]
            except OSError as err:
                if err.errno == 2:              # the plan is gone: nothing to give back
                    del self.owed[plan]
                else:
                    first = first or err
        if first is not None:
            raise first
        return said


def _mhz(v):
    return f"{v} MHz" if v else "no limit"


class Cap:
    """The clock of the cores the audio thread runs on capped, plan by plan.

    hold() looks at the active plan: when either of its two limits (plugged
    in, on battery) is not .mhz it remembers them (once per plan: what the
    plan had before Gacha), sets both and returns a line for the log; None
    when there was nothing to do. Call it at the start, every few seconds
    after (a plan switched to meanwhile is taken too) and when .mhz was
    changed. release() gives every plan touched its own limits back and
    returns the lines. `owed`, dump() and Cap(text) as Unpark's: what a
    Gacha that died holding a plan still owes it. hold() and release()
    raise OSError when the system refuses."""

    def __init__(self, text="", mhz=CAP_MHZ):
        self.mhz = self.fit(mhz)
        self.owed = {}
        try:
            data = json.loads(text) if text else {}
        except (TypeError, ValueError):
            data = {}
        for plan, pair in (data.items() if isinstance(data, dict) else ()):
            try:
                uuid.UUID(plan)
                ac, dc = (max(0, min(100000, int(v))) for v in pair)
            except (TypeError, ValueError):
                continue
            self.owed[plan.lower()] = (ac, dc)

    @staticmethod
    def fit(mhz):
        """A cap inside what one may be (CAP_RANGE); the shipped one for
        anything that is no number."""
        try:
            return max(CAP_RANGE[0], min(CAP_RANGE[1], int(mhz)))
        except (TypeError, ValueError):
            return CAP_MHZ

    def dump(self):
        return json.dumps({plan: list(pair) for plan, pair in self.owed.items()}) \
            if self.owed else ""

    def hold(self):
        key, plan = cap_key(), active()
        ac, dc = read(plan, key)
        if ac == self.mhz and dc == self.mhz:
            return None
        again = plan in self.owed
        back = again and (ac, dc) == self.owed[plan]    # the plan's own values: something set them back
        self.owed.setdefault(plan, (ac, dc))
        write(plan, self.mhz, self.mhz, key)
        was = f"plugged in {_mhz(ac)}, on battery {_mhz(dc)}"
        if back:
            return (f"power: {cap_cores()}' clock capped at {self.mhz} MHz again on the "
                    f"{name(plan)} plan (something set it back: {was})")
        if again:
            return f"power: the clock cap is now {self.mhz} MHz on the {name(plan)} plan (it was: {was})"
        return (f"power: {cap_cores()}' clock capped at {self.mhz} MHz on the {name(plan)} plan "
                f"while Gacha is open (it had: {was})")

    def release(self):
        said, first = [], None
        for plan, (ac, dc) in list(self.owed.items()):
            try:
                write(plan, ac, dc, cap_key())
                said.append(f"power: the {name(plan)} plan has its clock limit back "
                            f"(plugged in {_mhz(ac)}, on battery {_mhz(dc)})")
                del self.owed[plan]
            except OSError as err:
                if err.errno == 2:              # the plan is gone: nothing to give back
                    del self.owed[plan]
                else:
                    first = first or err
        if first is not None:
            raise first
        return said


if __name__ == "__main__":
    if not available():
        sys.exit("core parking is a Windows power plan value: nothing to do here")
    plan = active()
    ac, dc = read(plan)
    print(f"{name(plan)} ({plan}): cores kept awake plugged in {ac} %, on battery {dc} %")
    print(said_parked())
    if can_cap():
        ac, dc = read(plan, cap_key())
        print(f"{cap_cores()}' clock limit: plugged in {_mhz(ac)}, on battery {_mhz(dc)}; "
              f"{said_clock(clock_seen(1.0))}")
    else:
        print("this plan's clock limit cannot be read here")
    if len(sys.argv) > 3 and sys.argv[1] == "cap":
        u = Cap(mhz=sys.argv[2])
        try:
            print(u.hold() or f"power: the plan caps the clock at {u.mhz} MHz already, nothing to do")
            for _ in range(int(float(sys.argv[3]))):
                time.sleep(1.0)
                line = u.hold()
                if line:
                    print(line)
            print(said_clock(clock_seen(1.0), u.mhz))
        finally:
            for line in u.release():
                print(line)
        print(said_clock(clock_seen(1.0)))
    elif len(sys.argv) > 2 and sys.argv[1] == "hold":
        u = Unpark()
        try:
            print(u.hold() or "power: nothing parked by this plan, nothing to do")
            for _ in range(int(float(sys.argv[2]))):
                time.sleep(1.0)
                line = u.hold()
                if line:
                    print(line)
            print(said_parked())
        finally:
            for line in u.release():
                print(line)
