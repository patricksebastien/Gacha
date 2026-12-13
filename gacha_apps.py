#!/usr/bin/env python3
"""
gacha_apps.py — the programs started with Gacha.

A show machine often wants a helper up before the first note: a fan and
power tool (G-Helper on an ASUS laptop), a virtual MIDI cable, the
interface's mixer panel, a DAW. The Settings tab keeps a list of them (the
"start with Gacha" menu, Main._apps_button in gacha.py) and every ticked
one is started when the window opens, the way a double-click in the file
manager starts it. The list may be empty, and it is this machine's: no set
file carries it. No Qt here.

An entry is a file and, if wanted, arguments; `once` is "only if it is not
running already":

    {"path": "C:/Tools/GHelper.exe", "args": "", "on": True, "once": False}

A ticked entry is started at every launch, running or not, because that is
what a double-click does and what such tools expect: a single-instance
program brings its window up (G-Helper replaces its running copy and shows
its panel). Where a second copy would be one too many, `once` leaves a
running program alone.

  load(text)         the settings' JSON into a clean list of entries
  dump(entries)      and back
  start(path, args)  open one. Windows: through the shell (os.startfile),
                     so an .exe, a shortcut, a .bat or a document all work
                     and a program that asks for administrator rights gets
                     its prompt. macOS: `open` for an .app and for anything
                     that is not executable. Elsewhere: the file itself when
                     it is executable, xdg-open when not. Started in the
                     file's own folder and on its own: it stays when Gacha
                     quits.
  running(path)      is that program up already? Read from the processes'
                     executables (psutil), for the entries marked `once`. A
                     shortcut or a document cannot be told (which process is
                     it?): never "running". Without psutil nothing can be
                     told, and `once` starts the program all the same.
  launch(entries)    every ticked entry in turn: [(entry, status, detail)],
                     status "started", "running" (a `once` entry left
                     alone), "missing" or "error"

    python gacha_apps.py /path/to/program [arguments]     # try one from a terminal
"""
import json
import os
import shlex
import subprocess
import sys

try:
    import psutil
except ImportError:                  # pragma: no cover
    psutil = None

# what the file dialog offers first, per system (all files is always there)
PICK_FILTER = {"win32": "Programs and shortcuts (*.exe *.lnk *.bat *.cmd *.com);;All files (*)",
               "darwin": "Applications (*.app);;All files (*)"}.get(sys.platform, "All files (*)")
PICK_FOLDER = {"win32": os.environ.get("ProgramFiles", ""),
               "darwin": "/Applications"}.get(sys.platform, "")


def load(text):
    """The settings' JSON into entries; anything malformed is dropped, a
    bare path is taken as a ticked entry with no arguments."""
    try:
        data = json.loads(text) if text else []
    except (TypeError, ValueError):
        return []
    out = []
    for e in data if isinstance(data, list) else []:
        if isinstance(e, str):
            e = {"path": e}
        if isinstance(e, dict) and isinstance(e.get("path"), str) and e["path"].strip():
            out.append({"path": e["path"].strip(), "args": str(e.get("args") or "").strip(),
                        "on": bool(e.get("on", True)), "once": bool(e.get("once", False))})
    return out


def dump(entries):
    return json.dumps([{"path": e["path"], "args": e.get("args", ""),
                        "on": bool(e.get("on", True)), "once": bool(e.get("once", False))}
                       for e in entries])


def label(entry):
    """What a list shows: the file's name and its arguments."""
    name = os.path.basename(entry["path"].rstrip("/\\")) or entry["path"]
    return f"{name}  {entry['args']}" if entry.get("args") else name


def _real(path):
    try:
        return os.path.normcase(os.path.realpath(path))
    except OSError:
        return os.path.normcase(os.path.abspath(path))


def running(path):
    """True when a process of the program at `path` is up. The process's
    executable is compared (an .app bundle: any executable inside it); a
    process that hides its executable from us (another user's, an elevated
    one) is taken by its name; and on Linux and macOS a script is found by
    its path on an interpreter's command line."""
    if psutil is None or not path:
        return False
    want = _real(path)
    name = os.path.normcase(os.path.basename(path.rstrip("/\\")))
    posix = os.name != "nt"
    attrs = ["exe", "name"] + (["cmdline"] if posix else [])
    me = os.getpid()
    for p in psutil.process_iter(attrs):
        if p.pid == me:
            continue
        info = p.info
        exe = info.get("exe")
        if exe:
            exe = _real(exe)
            if exe == want or exe.startswith(want + os.sep):
                return True
        elif info.get("name") and os.path.normcase(info["name"]) == name:
            return True
        if posix:
            for arg in (info.get("cmdline") or [])[1:3]:
                if arg and _real(arg) == want:
                    return True
    return False


def start(path, args=""):
    """Open the file as a double-click would, with `args` after it. Raises
    OSError (or ValueError for arguments that do not parse) when it cannot."""
    path = os.path.abspath(os.path.expanduser(path))
    folder = os.path.dirname(path)
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
             "stderr": subprocess.DEVNULL}
    if sys.platform == "win32":
        if args:
            os.startfile(path, arguments=args, cwd=folder)
        else:
            os.startfile(path, cwd=folder)
        return
    words = shlex.split(args) if args else []
    runs = os.path.isfile(path) and os.access(path, os.X_OK)
    if sys.platform == "darwin" and not runs:
        cmd = ["open", path] + (["--args", *words] if words else [])
    elif runs:
        cmd = [path, *words]
    else:
        cmd = ["xdg-open", path]
    subprocess.Popen(cmd, cwd=folder or None, start_new_session=True, **quiet)


def launch(entries):
    """Start every ticked entry, in the list's order; one marked `once` is
    left alone when its program is running already. Never raises: each
    entry's fate is in the list returned."""
    out = []
    for e in entries:
        if not e.get("on", True):
            continue
        path = os.path.expanduser(e["path"])
        try:
            if not os.path.exists(path):
                out.append((e, "missing", "not found"))
            elif e.get("once") and running(path):
                out.append((e, "running", ""))
            else:
                start(path, e.get("args", ""))
                out.append((e, "started", ""))
        except Exception as err:                     # noqa: BLE001 - said in the log
            out.append((e, "error", str(err) or type(err).__name__))
    return out


def say(result):
    """One log line for a launch() row."""
    e, status, detail = result
    name = label(e)
    return {"started": f"apps: {name} started",
            "running": f"apps: {name} is already running, left alone",
            "missing": f"apps: {e['path']} is not there any more",
            "error": f"apps: {name} did not start: {detail}"}[status]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    entry = {"path": sys.argv[1], "args": " ".join(sys.argv[2:]), "on": True, "once": False}
    print("running already" if running(entry["path"]) else "not running")
    for row in launch([entry]):
        print(say(row))
