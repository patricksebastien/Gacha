#!/usr/bin/env python3
"""
gacha.py — Qt front-end for the gacha_engine.py render engine.

Left side: all generation parameters in tabs (Perform / Drums / ... / Settings /
Sections, the layers & effects on the same page / Video / AudioFX / VideoFX /
Controls) and the live render log in a tab of its own.
Right side: the sample library (samples/, one subfolder per set, with
checkboxes picking what a render may use), the video library (videos/,
same tree, picking the backdrop clips), past renders
(output/), the performances recorded with Ctrl+R (recordings/) and the
section mixer — double-click anything to listen. New
renders start playing automatically when generation finishes.

Usage:  python3 gacha.py
"""

import bisect
import html
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from PySide6.QtCore import (QEvent, QFile, QObject, QPoint, QPointF, QSize, Qt, QRectF, QSettings,
                            QThread, QTimer, QUrl, Signal, qInstallMessageHandler)
from PySide6.QtGui import (QBrush, QColor, QDesktopServices, QEventPoint, QFont, QIcon, QImage,
                           QKeySequence,
                           QPainter, QPalette, QPen, QPixmap, QPolygonF,
                           QRegularExpressionValidator, QShortcut)
from PySide6.QtCore import QLoggingCategory, QRegularExpression
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer
from PySide6.QtWidgets import (
    QColorDialog, QFileDialog, QFrame,
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QCompleter, QDoubleSpinBox,
    QFormLayout, QGridLayout,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QProgressDialog, QPushButton,
    QSlider, QSpinBox,
    QStyle,
    QScrollArea, QSizePolicy, QSplitter, QTabWidget, QTextBrowser, QToolButton, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout,
    QWidget, QWidgetAction,
)

from gacha_gl import (BG_MODES, BLEND_MODES, CANVAS_FITS, GLBackdrop, KEEP_FX, PIC_BLENDS,
                      SLIT_N, gl_available, shader_files)
from gacha_engine import (AUDIO_EXTS, RANDOM_START_MODES, SYNTH_STYLES,
                          sample_name)
from gacha_live import NOTE_NAMES, LiveInput, TapTempo, audio_inputs
from gacha_link import INSTALL_HINT as LINK_INSTALL_HINT, LINK_AVAILABLE, LinkClock
from gacha_audio import (audio_apis, audio_devices, audio_status, AUX_MAIN, AUX_SOURCES,
                         BREAK_KINDS, IN_EQ, IN_MIX, METERS, OUT_EQ, PHRASE_BARS,
                         audio_core, keep_off_audio_core)
from gacha_audioproc import AudioProxy, audio_host      # the engine, in its own process
from gacha_glitch import TONE_HZ as GLITCH_HZ           # the glitch test's tone
from gacha_glitch import SessionLog                     # the glitches kept, the report at the close
from gacha_takes import TakeStore
from gacha_showrec import new_folder as show_rec_folder, write_meta as show_rec_meta, \
    write_midi as show_rec_midi
import gacha_showrec                                    # the recordings listened to again
from gacha_section import (DRUM_KINDS, DRUM_SAME, EXTRA_KINDS, Material, cut_burst, render_section, render_oneshot,
                           render_swell, KINDS, STEMS, SHUFFLE_STEMS, SHUFFLE_ROLES, KIT_PARTS)
import gacha_engine as E
from scipy.signal import resample_poly
import threading
from collections import deque
from gacha_video import VideoSource, video_has_audio, video_input_modes, video_inputs
from gacha_fetch import (INSTALL_HINT as FETCH_INSTALL_HINT, FetchWorker,
                         fetch_available, looks_like_url)
from gacha_split import DEFAULT_SECONDS as SPLIT_SECONDS, SplitWorker
from gacha_midi import (CYCLES_CHANNELS, CYCLES_FX_PARAMS, CYCLES_LISTS, CYCLES_MACHINES,
                        CYCLES_PARAMS, CYCLES_RANGES, CYCLES_RETRIG_LENS, CYCLES_RETRIG_RATES,
                        CYCLES_ROOT, CYCLES_SAMPLER_KNOBS, CYCLES_SAMPLER_MODES, CYCLES_SLICE_NOTE,
                        DRUM_LABELS, DRUM_NOTES, DRUM_ROLES, MIDI_AVAILABLE, MidiIn, MidiOut,
                        STYLE_VOICING, cycles_cc_value, format_binding, midi_inputs, root_shift,
                        midi_outputs, parse_binding)
from gacha_freeze import FREEZE
from gacha_frag import (FRAG_DIRS, FRAG_DIVS, FRAG_PLAYS, FRAG_RATES, FRAG_UNITS, FRAGMENTS,
                        MAX_VOICES)
import gacha_autofx
from gacha_fx import (ALL_CHANNELS, AT_SOURCE, AUDIO_FX, BIPOLAR, CHANNELS, DECAY_ECHO_TIMES,
                      EQ_BANDS, EQ_DB, FX_SET, FX_SETTINGS, LOOP, PICKS, VOICE_LABELS, VOICES,
                      eq_response)
import gacha_apps
import gacha_loop
import gacha_power
import gacha_radio
from gacha_erae import (ERAE_AVAILABLE, PORT as ERAE_PORT, EraeSurface, PAGES as ERAE_PAGES,
                        DEFAULT_PAGES as ERAE_DEFAULT_PAGES, SETUP_DOC as ERAE_SETUP_DOC,
                        make_page as erae_make_page, W as ERAE_W, H as ERAE_H)
from gacha_vst import KNOBS as VST_KNOBS, scan_plugins
from gacha_lfo import (LfoEngine, SHAPES as LFO_SHAPES, RATES as LFO_RATES,
                       RATE_DEFAULT as LFO_RATE_DEFAULT, MODES as LFO_MODES, N_SLOTS as LFO_SLOTS)
from gacha_scene import (SceneBank, Morph, GROUPS as SCENE_GROUPS,
                         GROUP_LABELS as SCENE_GROUP_LABELS, MORPH_BARS, MORPH_DEFAULT,
                         N_SLOTS as SCENE_SLOTS)
from gacha_macro import MacroEngine, N_SLOTS as MACRO_SLOTS, N_DESTS as MACRO_ROWS
try:
    import psutil                    # cpu and memory for the stats HUD
except ImportError:                  # pragma: no cover
    psutil = None

BASE = Path(__file__).parent
GACHA = BASE / "gacha_engine.py"
SAMPLES_DIR = BASE / "samples"
OUT_DIR = BASE / "output"
VIDEOS_DIR = BASE / "videos"
RECORDINGS_DIR = BASE / "recordings"         # the performances (gacha_showrec), a folder each
LOGS_DIR = BASE / "logs"                     # glitches.log: every glitch heard, every session
DEFAULT_VIDEO = VIDEOS_DIR / "gacha.mp4"     # shipped with the repo, shown at start
VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".webm", ".mkv")


def video_files():
    """Backdrop candidates: every video in videos/ (any extension case, so
    camera files like .MP4 count), plus any gacha*.mp4 left next to the
    scripts for backwards compatibility."""
    files = [p for p in VIDEOS_DIR.iterdir()
             if p.is_file() and p.suffix.lower() in VIDEO_EXTS] \
        if VIDEOS_DIR.is_dir() else []
    files += list(BASE.glob("gacha*.mp4"))
    return sorted(set(files))

STYLE = """
QWidget { color: rgba(242, 233, 229, 167); font-size: 15px;
          font-family: "Noto Sans Mono", "Ubuntu Mono", monospace; }
QGroupBox {
    background: rgba(28, 11, 9, 117); border: 1px solid rgba(255,255,255,40);
    border-radius: 10px; margin-top: 0px; padding-top: 0px;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }
QListWidget, QTreeWidget, QPlainTextEdit, QTextBrowser {
    background: rgba(28, 11, 9, 117); border: 1px solid rgba(255,255,255,35);
    border-radius: 8px;
}
QTabWidget::pane {
    background: rgba(28, 11, 9, 90); border: 1px solid rgba(255,255,255,35);
    border-radius: 8px;
}
QTabBar::tab {
    background: rgba(28, 11, 9, 99); padding: 6px 14px;
    border-top-left-radius: 8px; border-top-right-radius: 8px;
}
QTabBar::tab:selected { background: rgba(188, 38, 26, 171); }
QPushButton {
    background: rgba(134, 28, 20, 144); border: 1px solid rgba(255,255,255,50);
    border-radius: 8px; padding: 6px 14px;
}
QPushButton:hover { background: rgba(212, 48, 30, 189); }
QPushButton:disabled { color: rgba(242,233,229,72); }
QPushButton:checked {
    background: rgba(255, 120, 60, 215); border: 1px solid rgba(255, 210, 170, 240);
    color: rgb(28, 11, 9); font-weight: bold;
}
QPushButton:checked:hover { background: rgba(255, 150, 90, 230); }
QPushButton#solo { padding: 2px 2px; }
QPushButton#generate {
    background: rgba(212, 48, 30, 198); border: 1px solid rgba(255, 120, 90, 240);
    font-weight: bold;
}
QPushButton#generate:hover { background: rgba(255, 96, 70, 220); }
QPushButton#next { font-weight: bold; font-size: 20px; padding: 4px 14px;
                   background: rgb(0, 0, 0); color: rgb(255, 255, 255); }
QPushButton#next:hover { background: rgb(30, 30, 30); }
QPushButton#next:pressed { background: rgb(60, 60, 60); }
QPushButton#small { padding: 2px 10px; font-size: 12px; }
QPushButton#part { padding: 2px 2px; font-size: 12px; font-weight: bold; border-radius: 6px; }
QPushButton#mix { padding: 2px 0px; font-size: 14px; font-weight: bold; border-radius: 6px; }
QPushButton#mixpick {
    background: rgba(28, 11, 9, 117); border: 1px solid rgba(212, 48, 30, 170);
    border-radius: 6px; padding: 2px 2px; font-size: 13px;
}
QPushButton#mixpick:hover { border-color: rgba(255, 96, 70, 240); }
QPushButton#mixpick::menu-indicator { image: none; width: 0px; }
QCheckBox[role="mixpick"] { font-size: 16px; spacing: 10px; padding: 7px 18px 7px 10px; }
QCheckBox[role="mixpick"]::indicator { width: 22px; height: 22px; border-radius: 5px; }
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {
    background: rgba(28, 11, 9, 117); border: 1px solid rgba(212, 48, 30, 170);
    border-radius: 6px; padding: 2px 6px;
}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {
    border: 1px solid rgba(255, 96, 70, 240);
}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled,
QLineEdit:disabled { border-color: rgba(212, 48, 30, 70); }
QToolButton[role="pick"] {
    background: rgba(28, 11, 9, 117); border: 1px solid rgba(212, 48, 30, 170);
    border-radius: 6px; padding: 2px 20px 2px 6px;
}
QToolButton[role="pick"]:disabled { border-color: rgba(212, 48, 30, 70); }
QToolButton[role="pick"]::menu-indicator {
    subcontrol-origin: padding; subcontrol-position: center right; right: 6px;
}
QMenu[role="pick"] {
    background: rgb(42, 18, 14); border: 1px solid rgba(212, 48, 30, 170); padding: 4px 0;
}
QCheckBox::indicator {
    width: 16px; height: 16px; border-radius: 4px;
    border: 1px solid rgba(212, 48, 30, 190); background: rgba(28, 11, 9, 144);
}
QCheckBox::indicator:hover { border-color: rgba(255, 96, 70, 240); }
QCheckBox::indicator:checked {
    background: rgba(212, 48, 30, 198); border-color: rgba(255, 120, 90, 240);
}
QLabel[role="sub"] { color: rgba(242,233,229,99); font-size: 13px; }
QFrame#info {
    background: rgba(255, 255, 255, 10); border: 1px solid rgba(255, 255, 255, 22);
    border-radius: 8px;
}
QLabel#info_icon { color: rgba(242,233,229,77); font-size: 16px; }
QCheckBox[role="pool"] { font-size: 19px; spacing: 10px; padding: 3px 0; }
QCheckBox[role="pool"]::indicator { width: 28px; height: 28px; border-radius: 6px; }
QComboBox QAbstractItemView { background: rgb(42, 18, 14); }
QComboBox QLineEdit { background: transparent; border: none; padding: 0; }
QLabel, QCheckBox { background: transparent; }
QSplitter::handle { background: transparent; }
"""


FX_WIDTH = 480      # frames are shrunk to this width before pixel effects
SHOW_AFTER_PX = 30      # hidden interface comes back after this much mouse travel
FX_INTERVAL = 0.025     # process at most one video frame per 25 ms (~40 fps)


def hue_matrix(turns):
    """3x3 RGB hue-rotation matrix, `turns` in 0..1 (SVG hueRotate)."""
    a = 2 * np.pi * turns
    c, s_ = np.cos(a), np.sin(a)
    return np.array([
        [0.213 + 0.787 * c - 0.213 * s_, 0.715 - 0.715 * c - 0.715 * s_,
         0.072 - 0.072 * c + 0.928 * s_],
        [0.213 - 0.213 * c + 0.143 * s_, 0.715 + 0.285 * c + 0.140 * s_,
         0.072 - 0.072 * c - 0.283 * s_],
        [0.213 - 0.213 * c - 0.787 * s_, 0.715 - 0.715 * c + 0.715 * s_,
         0.072 + 0.928 * c + 0.072 * s_],
    ], dtype="float32")


BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6],
                   [3, 11, 1, 9], [15, 7, 13, 5]], dtype="float32") / 16.0

# every effect the Video tab exposes: key, label, default strength, tooltip

# source grade: colour correction of the picture itself (the VHS input above
# all), applied before every effect and kept in "video only" mode.
# key, label, (min, max, step, neutral), tooltip
VIDEO_GRADE = [
    ("exposure", "exposure", (0.25, 3.0, 0.05, 1.0), "Overall light: multiplies the picture"),
    ("black", "black", (-0.25, 0.25, 0.01, 0.0), "Black level: negative pulls VHS's grey "
                                                  "blacks down, positive lifts them"),
    ("gamma", "gamma", (0.4, 2.5, 0.05, 1.0), "Mid-tones: above 1 brightens the middle "
                                              "without touching black or white"),
    ("contrast", "contrast", (0.25, 2.5, 0.05, 1.0), "Contrast around mid grey"),
    ("saturation", "saturation", (0.0, 2.5, 0.05, 1.0), "Colour strength; 0 is black and white"),
    ("warmth", "warmth", (-1.0, 1.0, 0.02, 0.0), "Colour temperature: positive warmer "
                                                 "(amber), negative cooler (blue)"),
    ("tint", "tint", (-1.0, 1.0, 0.02, 0.0), "Green (negative) to magenta (positive)"),
    ("sharpen", "sharpen", (-10.0, 10.0, 0.1, 0.0), "Positive: unsharp mask on the source "
                                                   "pixels, lifts the detail a tape or a "
                                                   "soft grabber lost (0.3 to 0.8 is gentle, "
                                                   "10 is pure grit). Negative: blur, a box "
                                                   "that widens up to 10 source pixels"),
    ("react", "react", (0.0, 1.0, 0.05, 0.0), "How much the grade breathes with the music, "
                                              "very subtly: exposure and saturation with "
                                              "loudness, warmth toward the root note's colour"),
]

VIDEO_EFFECTS = [
    ("color", "color", 0.6, "Saturation and hue per section; intros bloom in, "
                            "breaks wash out"),
    ("tint", "tint", 0.5, "Tint toward the colour of the section's root note"),
    ("pump", "pump", 0.6, "Brightness follows the song's loudness"),
    ("flash", "flash", 0.7, "Drop FX in sync with the audio: the frame freezes "
                            "and stutters with a beat-repeat, builds to white "
                            "under a cymbal swell, holds still in a gap and "
                            "inverts on the drop"),
    ("pixel", "pixel", 0.5, "Pixelate during breaks"),
    ("bits", "bits", 0.5, "Colour depth: 1.0 = 1 bit, 0.75 = 2 bits, "
                          "0.5 = 3 bits, 0.25 = 4 bits"),
    ("dither", "dither", 0.4, "1-bit ordered (Bayer) dithering, blended in"),
    ("mono", "mono", 0.4, "Grayscale. Each section rolls its tone count: "
                          "smooth gray, or 2 (black & white at a random "
                          "threshold), 3, 4, 6 or 8 tones. Strength = how "
                          "often the hard tones win"),
    ("solar", "solarize", 0.3, "Solarize: bright areas flip negative"),
    ("edges", "edges", 0.3, "Edge detection, blended in"),
    ("lines", "scanlines", 0.4, "CRT scanlines"),
    ("grain", "grain", 0.3, "Film grain"),
    ("zoom", "zoom", 0.5, "Zoom punches in with the loudness"),
    ("trails", "trails", 0.4, "Motion trails: bright parts linger"),
    ("slit", "slit-scan", 0.4, "Slit-scan (time displacement): every line of the "
                               "picture comes from a different moment, a ramp "
                               "over the last 48 frames (about a second and a "
                               "half), so anything that moves smears into "
                               "time-sliced streaks. Each section picks the "
                               "ramp: down the picture (the top now, the bottom "
                               "the past), across it, out from the centre, or "
                               "by brightness (the bright parts now, the dark "
                               "ones the past), and its direction. Strength = "
                               "how deep in time, breathing with the loudness; "
                               "a drop dives all the way"),
    ("glitch", "glitch", 0.4, "Horizontal glitch tears, more when loud. Per "
     "section: thin sharp lines (0.4-1% of the frame), medium bands (4-14%) "
     "or anything from 4% up to 38% slabs"),
    ("rgb", "rgb shift", 0.4, "Chromatic aberration pulsing with loudness"),
    ("reverse", "reverse", 0.3, "Rewind: on a downbeat, with probability = "
                                "strength, the video runs backwards for the "
                                "length set next to it at a random speed "
                                "(1x to 3x), then carries on forwards from "
                                "there; a live video input fast-forwards "
                                "back to live. Every clean flash jogs the "
                                "same way. A cymbal swell also rewinds "
                                "faster and faster into the drop. 0 = "
                                "never, 1 = every bar"),
    ("vign", "vignette", 0.5, "Dark corners"),
    ("kaleido", "kaleido", 0.15, "Kaleidoscope with 4, 6 or 8 mirrored "
                                 "segments, upright. Strength = how often a "
                                 "section gets it"),
    ("clean", "clean", 0.3, "Clean video: on a downbeat, with probability = "
                            "strength, a 1/16-note flash of the video as it "
                            "is, with no effects and no shader layer. "
                            "0 = never, 1 = every bar"),
]
# the Canvas tab's knobs: (key, label, (lo, hi, step, default), suffix, tip);
# the ids are canvas_<key>
CANVAS_KNOBS = [
    ("crop_l", "left", (0.0, 45.0, 0.5, 0.0), " %",
     "Cut off the left edge of the picture, in percent of its width"),
    ("crop_r", "right", (0.0, 45.0, 0.5, 0.0), " %",
     "Cut off the right edge of the picture, in percent of its width"),
    ("crop_t", "top", (0.0, 45.0, 0.5, 0.0), " %",
     "Cut off the top edge of the picture, in percent of its height"),
    ("crop_b", "bottom", (0.0, 45.0, 0.5, 0.0), " %",
     "Cut off the bottom edge of the picture, in percent of its height (a "
     "tape's head-switching noise lives there)"),
    ("x", "x", (-100.0, 100.0, 1.0, 0.0), " %",
     "Slide the picture sideways, in percent of the screen's width; 0 centred, "
     "100 its centre on the right edge"),
    ("y", "y", (-100.0, 100.0, 1.0, 0.0), " %",
     "Slide the picture up (positive) or down, in percent of the screen's height"),
    ("zoom", "zoom", (5.0, 200.0, 1.0, 100.0), " %",
     "The picture's size: 100 is fill or fit as chosen next to it, 50 half that, "
     "200 twice; the background shows around a small picture"),
    ("tilt_x", "tilt x", (-60.0, 60.0, 1.0, 0.0), "\u00b0",
     "Keystone: the picture tilted about its horizontal axis, in degrees; positive "
     "brings the top edge toward you (wider), negative the bottom edge"),
    ("tilt_y", "tilt y", (-60.0, 60.0, 1.0, 0.0), "\u00b0",
     "Keystone: the picture tilted about its vertical axis, in degrees; positive "
     "sends the right edge away (narrower), negative the left edge"),
    ("mix", "mix", (0.0, 100.0, 1.0, 100.0), " %",
     "The video's opacity over the background, in its blend mode: 100 the video, 0 "
     "the background alone"),
    ("feather", "feather", (0.0, 100.0, 1.0, 0.0), " %",
     "A soft edge: 0 a hard edge, 50 the video fades into the background over a "
     "quarter of its height on every side, 100 the fade reaches the centre, a glow"),
]
# every action the performer has, in one table: the Controls tab shows it,
# the keyboard shortcuts and the MIDI bindings hang on the same ids.
# (group, id, key, what); "" for key = MIDI only (a continuous control)
KEYMAP = [
    ("show", "fullscreen", "F11", "fullscreen on/off (the picture's own window when it has "
                                  "one); Esc leaves it too"),
    ("show", "video_only", "C", "video only: no effects, no shader layer"),
    ("show", "next_fx", "Space", "next video FX look, and the next shader"),
    ("show", "shader", "S", "shader layer off/on"),
    ("show", "shader_1", "1", "shader 1 in list order"),
    ("show", "shader_2", "2", "shader 2 in list order"),
    ("show", "shader_3", "3", "shader 3 in list order"),
    ("show", "shader_4", "4", "shader 4 in list order"),
    ("show", "shader_5", "5", "shader 5 in list order"),
    ("show", "shader_6", "6", "shader 6 in list order"),
    ("show", "shader_7", "7", "shader 7 in list order"),
    ("show", "shader_8", "8", "shader 8 in list order"),
    ("show", "shader_9", "9", "shader 9 in list order"),
    ("show", "shader_off", "0", "shader layer off"),
    ("tape", "through", "A", "live input through its rack to the output, off/on"),
    ("tape", "record", "R", "take: start / stop recording the live feed into RAM"),
    ("tape", "discard", "Shift+R", "forget the last take, or the one recording (RAM only)"),
    ("tape", "clear_takes", "Ctrl+Shift+R", "forget every take (RAM only, the files stay)"),
    ("tape", "show_record", "Ctrl+R", "record the performance: the master, the six buses and "
                                      "the MIDI out into a new folder of recordings/, start / stop"),
    ("clock", "tap", "T", "tap tempo, first tap on the downbeat"),
    ("clock", "downbeat", "D", "restart the bar now, tempo kept"),
    ("clock", "live", "L", "live mode (audio drives the visuals) off/on"),
    ("clock", "drop", "X", "mark a drop by hand"),
    ("section", "next", "N", "next section on the bar (pre-rendered)"),
    ("section", "stop", "Shift+N", "stop the clock and the section on the bar; stopped, start "
                                   "the clock (and the last section again)"),
    ("section", "event", "E", "fire a one-shot from the material on the beat"),
    ("section", "ab_down", "[", "A/B 10 % toward the tape"),
    ("section", "ab_up", "]", "A/B 10 % toward the section"),
    ("section", "ab", "", "A/B position, an expression pedal (CC 0..127)"),
    ("section", "stem_drums", "F1", "drums stem in/out"),
    ("section", "stem_layers", "F2", "layers stem in/out"),
    ("section", "stem_chops", "F3", "chops stem in/out"),
    ("section", "stem_events", "F4", "events stem in/out"),
    ("section", "stemsolo_drums", "Ctrl+Shift+F1", "drums stem solo off/on: the other stems "
                                                   "out while any is soloed"),
    ("section", "stemsolo_layers", "Ctrl+Shift+F2", "layers stem solo off/on"),
    ("section", "stemsolo_chops", "Ctrl+Shift+F3", "chops stem solo off/on"),
    ("section", "stemsolo_events", "Ctrl+Shift+F4", "events stem solo off/on"),
    ("section", "randomize_drums", "F5", "randomize: the drums rendered again, the rest kept"),
    ("section", "randomize_layers", "F6", "randomize: the layers rendered again, the rest kept"),
    ("section", "randomize_chops", "F7", "randomize: the chops rendered again, the rest kept"),
    ("section", "randomize_events", "F8", "randomize: the events rendered again, the rest kept"),
    # MIDI only from here on (no key): more buttons, then the knobs
    ("show", "randomize_fx", "", "new random effect strengths (the Randomize button)"),
    ("show", "grade_neutral", "", "source grade back to neutral"),
    ("show", "blend_next", "", "next shader blend mode (mix, add, screen)"),
    ("section", "kind_next", "", "next section kind (random, groove, break, ...)"),
    ("section", "drum_kind_next", "", "next drums kind (same as style, random, groove, ...)"),
    ("clock", "link", "", "Ableton Link: tempo and start/stop shared with the network, off/on"),
    ("clock", "link_play", "", "Ableton Link: play / stop sent to the session (the section follows)"),
    ("section", "picture_next", "", "picture while a section plays: follow, take, live"),
    ("section", "dissolve_next", "", "how the A/B pedal blends the two pictures: mix, add, screen"),
    ("mix", "volume", "", "main volume: the audio stream (songs, sections, live input)"),
    ("mix", "sync", "", "audio sync delay, 0 to 2000 ms"),
    ("mix", "shader_mix", "", "shader layer opacity"),
    ("mix", "shader_pick", "", "shader by knob: off at the bottom, then each shader in list order"),
]
# the source grade knobs and every effect strength, one row each, from the
# tables that build their widgets
KEYMAP += [("grade", f"grade_{k}", "", f"{lbl}: {lo:g} to {hi:g}, neutral {val:g}")
           for k, lbl, (lo, hi, _s, val), _t in VIDEO_GRADE]
KEYMAP += [("fx", f"fx_{k}", "", f"{lbl} strength, 0 (off) to 1")
           for k, lbl, _d, _t in VIDEO_EFFECTS]
# the audio racks: eleven effects, a pan and a volume per channel (the live input and
# the four stems), every one a knob; then a focused set (the same knobs for
# whichever channel was focused last) and the five focus buttons (the decay's
# rows, gacha_fx.AT_SOURCE, came later: at the table's end, below)
for _ch in CHANNELS:
    KEYMAP += [(f"audio_{_ch}", f"afx_{_ch}_{k}", "", f"{_ch}: {lbl}")
               for k, lbl, _d, _t in AUDIO_FX if k not in AT_SOURCE]
    KEYMAP += [(f"audio_{_ch}", f"avol_{_ch}", "", f"{_ch}: volume")]
KEYMAP += [("audio_focus", f"focus_{_ch}", "", f"focus the {_ch} channel for the knobs below")
           for _ch in CHANNELS]
KEYMAP += [("audio_focus", f"afx_{k}", "", f"{lbl} of the focused channel")
           for k, lbl, _d, _t in AUDIO_FX if k not in AT_SOURCE]
KEYMAP += [("audio_focus", "avol", "", "volume of the focused channel")]
# the master inserts (VST3 plugins after the racks): a bypass switch and
# eight knobs, each pointed at a plugin parameter in the AudioFX tab
KEYMAP += [("vst", "inserts", "", "master inserts (VST3 plugins) off/on")]
KEYMAP += [("vst", f"vst_{n}", "", f"insert knob {n}: the plugin parameter it is "
                                  "pointed at in the AudioFX tab")
           for n in range(1, VST_KNOBS + 1)]
# the VideoFX tab's pool: every video effect and every shader file can be
# taken out of the show; a button per row toggles that tick
KEYMAP += [("vfx", f"vfx_{k}", "", f"{lbl}: video effect in the show, off/on")
           for k, lbl, _d, _t in VIDEO_EFFECTS]
KEYMAP += [("vfx", f"shd_{p.stem}", "", f"{p.stem}: shader in the pool, off/on")
           for p in shader_files()]
# the Canvas tab: the picture's place on the screen and what is around
# it, then one tick per effect and per shader: on the canvas alone, or
# over the whole screen
KEYMAP += [("canvas", "canvas_neutral", "", "canvas back to the whole screen: no crop, "
                                            "centred, zoom 100, no tilt"),
           ("canvas", "canvas_fit_next", "", "fill / fit: the picture covers the screen or "
                                             "shows whole at zoom 100"),
           ("canvas", "canvas_bg_next", "", "background: the colour / the file"),
           ("canvas", "canvas_blend_next", "", "next blend of the video over the background "
                                               "(over, add, multiply, screen, overlay, "
                                               "difference, lighten, darken)")]
KEYMAP += [("canvas", f"canvas_{k}", "", f"canvas {'crop ' if k.startswith('crop_') else ''}"
                                         f"{lbl}: {lo:g} to {hi:g}{sfx.strip()}, neutral {val:g}")
           for k, lbl, (lo, hi, _s, val), sfx, _t in CANVAS_KNOBS]
KEYMAP += [("keep", f"keep_{k}", "", f"{lbl}: on the canvas alone / over the whole screen")
           for k, lbl, _d, _t in VIDEO_EFFECTS if k in KEEP_FX]
KEYMAP += [("keep", f"keepshd_{p.stem}", "", f"{p.stem}: on the canvas alone / over the "
                                              "whole screen")
           for p in shader_files()]
# the clip on screen by hand: the ticked videos of the Videos tab
KEYMAP += [("show", "video_prev", "", "previous ticked video, in list order"),
           ("show", "video_next", "", "next ticked video, in list order"),
           ("show", "video_random", "", "a random ticked video: a shuffled order, each "
                                        "one once before any comes again")]
# the burst: a few ms of the material, now, its picture over the screen
KEYMAP += [("section", "burst", "B", "burst: a slice of the material from a random "
                                    "spot, now, its frame over the picture"),
           ("section", "burst_len", "", "burst length, 10 ms to 1 s (a knob, log scale)"),
           ("section", "glitch", "G", "glitch break: on the 4-bar phrase's last bar, sixteenths "
                                      "of it thrown about, then the next section on the one"),
           ("section", "break", "Shift+G", "repeat break (the one called break before): on the "
                                           "phrase's last bar, the first slice beat-repeated, gap "
                                           "and cymbal swell into the drop, then the next section"),
           ("section", "roll", "", "roll break: the snare's slice rolled 1/8 1/16 1/32 over the "
                                   "loop running on, then the next section"),
           ("section", "rewind", "", "rewind break: the loop spun backwards and faster, then the "
                                     "same section again from bar 1 (the queued one if any)"),
           ("section", "echo", "", "echo out break: the last beat cut and thrown into a synced "
                                   "delay that rings over the drop, then the next section"),
           ("section", "riser", "", "riser break: the mix held in the freeze and climbing over "
                                    "the bar, let go on the one, then the next section"),
           ("section", "break_any", "", "the Break row's button: the kind in its box, random "
                                        "draws one of the six"),
           ("section", "break_kind_next", "", "next kind in the Break row's box (random, glitch, "
                                              "repeat, roll, rewind, echo out, riser)"),
           ("section", "auto_song", "", "auto song off/on: the set played by itself, a next or a "
                                        "break every 8 to 32 bars, stems out and a stem's decay "
                                        "or its decay random ridden now and then, rarely the "
                                        "repeat run, a freeze, a burst"),
           ("section", "auto_material", "", "auto material off/on: under auto song, the ticked "
                                            "samples (or videos) drawn again at random now and "
                                            "then, one to four of them")]
KIND_ORDER = ("sparse", "break", "build", "groove", "dense", "heavy", "insane", "overload")
assert set(KIND_ORDER) == set(KINDS)      # the Energy boxes, low to high (intro first, outro last)
BREAK_IDENTS = {"glitch": "glitch", "break": "repeat", "roll": "roll", "rewind": "rewind",
                "echo": "echo out", "riser": "riser"}   # a key row -> SectionPlayer.fill's kind
# auto song (Main._auto_song_plan, _auto_song_tick): the odds the conductor plays with
AUTO_SONG = {
    "lengths": ((8, 0.2), (16, 0.4), (24, 0.2), (32, 0.2)),   # bars to the next change, with the odds
    "break": 0.2,                 # the change a break of a random kind, else a plain next
    "kind_next": 0.35,            # a plain next changes next kind this often (a break always)
    "drum_kind": 0.3,             # ...and drum kind, either way (same as style favoured)
    "skip_kinds": ("overload",),  # kinds it never draws, for either box
    "mute_pass": 0.45,            # a stem out once in an 8-bar pass this often
    "mute_stems": (("drums", 0.5), ("layers", 0.2), ("chops", 0.15), ("events", 0.15)),
    "mute_bars": ((0.25, 0.3), (0.5, 0.3), (1.0, 0.3), (2.0, 0.1)),
    "decay_pass": 0.4,            # a stem's decay ridden once in an 8-bar pass this often
    "decay_stems": (("drums", 0.45), ("chops", 0.25), ("layers", 0.15), ("events", 0.15)),
    "decay_bars": ((1.0, 0.35), (2.0, 0.4), (4.0, 0.25)),   # the ride's length
    "decay_depth": (0.55, 0.85),  # how far it closes: the knob times (1 - this) at its deepest
    # closing up to the bar line it ends on, cut short and opening from the
    # one it starts on, or held short from one line to the other
    "decay_shapes": (("close", 0.45), ("open", 0.25), ("hold", 0.3)),
    # a stem's decay random raised in a pass that has no decay ride (one ride
    # a pass at the most): the share of its samples cut short at the height
    "rand_pass": 0.25,
    "rand_stems": (("drums", 0.5), ("chops", 0.3), ("events", 0.1), ("layers", 0.1)),
    "rand_bars": ((1.0, 0.3), (2.0, 0.45), (4.0, 0.25)),
    "rand_amount": (0.4, 0.9),
    # held, rising up to the bar line it ends on, or falling from the one it starts on
    "rand_shapes": (("hold", 0.5), ("rise", 0.3), ("fall", 0.2)),
    "ladder": 0.1,                # the repeat run, per section
    "freeze": 0.15,               # a freeze for an eighth, per section
    "burst": 0.2,                 # a burst, per section
    "material": 0.5,              # with auto material ticked: the material drawn again, per plan
    "material_n": ((1, 3), (2, 3), (3, 2), (4, 1)),   # how many files it ticks, with the odds
}
AUTO_SONG_RUN = (("bar", 1.0), ("1/2", 0.5), ("1/4", 0.25), ("1/8", 0.125), ("1/16", 0.0625),
                 ("1/32", 0.03125), ("1/64", 0.03125), ("1/64", 0.03125), ("1/32", 0.03125),
                 ("1/16", 0.0625), ("1/8", 0.125), ("1/4", 0.25), ("1/2", 0.5))   # three bars


def auto_song_run():
    """The repeat auto song holds, one of three shapes drawn at random, as
    (division, bars held) stages: the bar played again (the bar held two
    bars); a cell of 1/2, 1/4, 1/8 or 1/16 twice; or the run (AUTO_SONG_RUN):
    the bar, then down to 1/64 and back up to 1/2, a bar each way, so the
    bar comes back whole after it. Let go on the bar line."""
    r = random.random()
    if r < 1 / 3:
        return [("bar", 2.0)]
    if r < 2 / 3:
        d = random.choice(["1/2", "1/4", "1/8", "1/16"])
        return [(d, 2 * dict(REPEAT_DIVS)[d])]
    return list(AUTO_SONG_RUN)
# the second video input: a webcam next to the VHS grabber, both kept open,
# a cut between them (last in the table so the stock MIDI notes above stay put)
KEYMAP += [("show", "video_second", "W", "second video input (the webcam) on the B side "
                                         "of the pedal, in place of the take frames, off/on")]
# the drum hits as MIDI notes to another program (the Controls tab's MIDI out panel)
KEYMAP += [("section", "metronome", "", "metronome off/on: a click on every beat into the "
                                        "mix, and a note per beat on the MIDI out port"),
           ("section", "midi_out", "", "MIDI out: the drum hits of the section and the "
                                       "song as notes to the chosen port, off/on")]
# the whole picture off: no decoding, no effects, no GPU, for a sound-only night
KEYMAP += [("show", "video_off", "V", "video off: no picture, no decoding, no GPU work "
                                      "(the sound runs as usual), off/on")]
# the drum voices of a section (gacha_fx.VOICES): each in or out and soloed,
# all back in, the grid the switches, events and bursts land on, and a rack
# per voice (eleven effects, a pan and a volume, like the five channels above) with
# its focus button
KEYMAP += [("voices", f"voice_{_v}", f"Shift+F{_i}",
            f"{VOICE_LABELS[_v]} in/out, on the quantize grid; its MIDI notes follow")
           for _i, _v in enumerate(VOICES, 1)]
KEYMAP += [("voices", f"solo_{_v}", f"Ctrl+F{_i}",
            f"{VOICE_LABELS[_v]} solo off/on: the other voices out while any is soloed")
           for _i, _v in enumerate(VOICES, 1)]
KEYMAP += [("voices", f"random_{_v}", "",
            f"{VOICE_LABELS[_v]}: another sample for its sound, the groove kept (the R button)")
           for _v in KIT_PARTS]
KEYMAP += [("voices", "voices_reset", "Shift+F8", "every stem and every voice back in, no solo "
                                                  "anywhere, the voice racks' effects off "
                                                  "and their decays and volumes at 1"),
           ("voices", "quant_next", "", "next quantize grid: off, 1/16, 1/8, 1/4, 1/2, bar")]
for _v in VOICES:
    KEYMAP += [(f"rack_{_v}", f"afx_{_v}_{k}", "", f"{VOICE_LABELS[_v]}: {lbl}")
               for k, lbl, _d, _t in AUDIO_FX if k not in AT_SOURCE]
    KEYMAP += [(f"rack_{_v}", f"avol_{_v}", "", f"{VOICE_LABELS[_v]}: volume")]
KEYMAP += [("audio_focus", f"focus_{_v}", "",
            f"focus the {VOICE_LABELS[_v]} voice for the knobs above")
           for _v in VOICES]
# the drum pads: a voice's hit from the material, now, with a velocity (a
# pad's note velocity, the Erae's pressure); the Model:Cycles plays it too
KEYMAP += [("pads", f"hit_{_v}", "", f"{VOICE_LABELS[_v]} hit: the voice's sample from the "
                                      "material, on the quantize grid, through its rack, "
                                      "and its note to the MIDI out, at the pad's velocity")
           for _v in DRUM_ROLES]
# the repeat: a cell of the bar held over the running section (Perform tab)
KEYMAP += [("section", "repeat", "H", "repeat (hold): the cell of the bar playing at the "
                                     "press loops while the key or the note is down, at "
                                     "the division next to it; the loop runs on underneath"),
           ("section", "rep_finer", "-", "repeat division one finer: 4 bars, 2 bars, bar, 1/2, "
                                        "1/4, 1/8, 1/16, 1/32, 1/64"),
           ("section", "rep_coarser", "=", "repeat division one coarser"),
           ("section", "rep_div", "", "repeat division as a knob: 4 bars at the bottom, 1/64 "
                                     "at the top"),
           ("section", "rep_earlier", ",", "repeat position one cell earlier, round the loop"),
           ("section", "rep_later", ".", "repeat position one cell later"),
           ("section", "rep_pos", "", "repeat position as a knob: the captured cell in the "
                                     "middle, 16 cells earlier to 16 later"),
           ("section", "rep_rev", "/", "repeat backwards off/on"),
           ("section", "half", "Shift+H", "half time off/on: the bar at half speed from its "
                                          "start, on the grid; the clock and the bar stay"),
           ("section", "double", "Ctrl+H", "double time off/on: the bar at double speed from "
                                           "its start, on the grid"),
           ("section", "speed_sync", "", "half and double time resync every: 1/2 bar, 1, 2, "
                                         "4 bars or the loop, as a knob"),
           ("section", "pitch_lock", "", "pitch locked off/on: half and double time, a nudge "
                                         "and a tempo change keep the pitch (the stretch) "
                                         "instead of following the speed"),
           ("section", "brake", "Shift+B", "tape stop, held: the section decelerates to a stop "
                                           "over the length next to it; let go, it spins back "
                                           "up to the transport, which ran on"),
           ("section", "brake_len", "", "tape stop length as a knob: 1/4 bar at the bottom, "
                                        "4 bars at the top"),
           ("section", "freeze", "Z", "freeze, held: the whole mix (tape, section, song) held "
                                      "on the instant of the press as a drone of grains, the "
                                      "picture on its frame; let go, the mix comes back where "
                                      "it is"),
           ("section", "freeze_size", "", "freeze grain size, 20 to 250 ms"),
           ("section", "freeze_smear", "", "freeze smear, 0 to 100 %: a jitter round the frozen "
                                           "spot, detune and stereo spray; past half, octave "
                                           "and fifth scatter and reversed grains"),
           ("section", "freeze_pitch", "", "freeze pitch as a knob: -24 semitones at the "
                                           "bottom, +24 at the top"),
           ("section", "freeze_a", "", "freeze attack, 1 ms to 2 s: the mix out, the drone in"),
           ("section", "freeze_r", "", "freeze release, 1 ms to 4 s: the drone out, the mix back"),
           ("section", "nudge_down", "J", "nudge down, held: the section a few percent slower "
                                          "and the clock with it, to line up with something "
                                          "on its own clock (not under Link)"),
           ("section", "nudge_up", "K", "nudge up, held: a few percent faster")]
# the fragments (Perform tab): the bar sliced, a slice held sounds as grains
KEYMAP += [("frag", "frag", "F", "fragments (hold): the slice of the bar under the playhead "
                                 "(or the one picked in the Perform tab) sounds as grains in "
                                 "place of the section, which runs on underneath; let go, "
                                 "the release, then the section")]
KEYMAP += [("frag", f"frag_{_n}", "", f"fragments (hold): slice {_n} of the bar, of the "
                                      "slices set in the Perform tab")
           for _n in range(1, 17)]
KEYMAP += [("frag", "frag_div", "", "fragments slices per bar as a knob: 4, 8, 16, 32"),
           ("frag", "frag_slice", "", "fragments slice for the F key as a knob: follow at the "
                                      "bottom, then slice 1 up to the last"),
           ("frag", "frag_size", "", "fragments grain size as a knob: 1/64 of the bar at the "
                                     "bottom up to a bar"),
           ("frag", "frag_rate", "", "fragments grain rate as a knob: dense at the bottom, "
                                     "then a grain every 1/64 of the bar up to every bar"),
           ("frag", "frag_motion", "", "fragments motion, 0 to 800 %: how far from the "
                                       "playhead the grains land, in grain sizes"),
           ("frag", "frag_pitch", "", "fragments pitch as a knob: -24 semitones at the "
                                      "bottom, +24 at the top, none in the middle"),
           ("frag", "frag_speed", "", "fragments playhead speed as a knob: -200 % at the "
                                      "bottom, frozen in the middle, +200 % at the top"),
           ("frag", "frag_repeats", "", "fragments repeats, 1 to 16: each grain that many "
                                        "times over"),
           ("frag", "frag_shape", "", "fragments grain envelope, 0 to 100 %: a pluck, a "
                                      "Hann in the middle, open"),
           ("frag", "frag_dir", "", "fragments grain direction, next: forward, reverse, "
                                    "random, alternate"),
           ("frag", "frag_play", "", "fragments playback at the slice's ends, next: loop, "
                                     "ping-pong, once"),
           ("frag", "frag_a", "", "fragments attack, 0 to 2 s"),
           ("frag", "frag_d", "", "fragments decay, 0 to 2 s"),
           ("frag", "frag_s", "", "fragments sustain, 0 to 100 %"),
           ("frag", "frag_r", "", "fragments release, 0 to 4 s")]
# the effect settings (AudioFX tab, under the racks), every channel's: the
# reverse delay's pair here, where it was, so the default map after it stands;
# the rest after the whole table
FX_LABEL = {k: lbl for k, lbl, _d, _t in AUDIO_FX}
KEYMAP += [("fxset", "rev_time", "", "reverse delay time as a knob: 1/64 of the bar at the "
                                     "bottom up to a bar, every channel's"),
           ("fxset", "rev_fb", "", "reverse delay feedback, 0 to 95 %, every channel's")]
# the LFOs (LFO tab): each slot in or out and its depth as a knob, every
# trig and one-shot slot restarted, and the panic key
KEYMAP += [row for _n in range(1, LFO_SLOTS + 1)
           for row in (("lfo", f"lfo_{_n}", "", f"LFO {_n} off/on"),
                       ("lfo", f"lfo_{_n}_depth", "", f"LFO {_n} depth, 0 to 100 % (the "
                                                      "sign stays as set in the LFO tab)"))]
KEYMAP += [("lfo", "lfo_trig", "", "retrigger: every trig and one-shot LFO restarts its "
                                   "cycle now (a section start and a drop do this too)"),
           ("lfo", "lfo_off", "Shift+L", "every LFO off, the knobs back where you set them")]
# the scenes (Scenes tab): every slot loaded and saved from a button, and
# the morph switch
KEYMAP += [("scene", f"scene_load_{_n}", "", f"scene {_n}: load it (the groups it ticks), at "
                                             "once or morphed over the time set in the tab")
           for _n in range(1, SCENE_SLOTS + 1)]
KEYMAP += [("scene", f"scene_save_{_n}", "", f"scene {_n}: save the state as it is now into "
                                             "the slot")
           for _n in range(1, SCENE_SLOTS + 1)]
KEYMAP += [("scene", "scene_morph", "", "scene morph off/on: a load glides the knobs over the "
                                        "time set in the Scenes tab instead of jumping")]
# the macros (Macros tab): each one a knob, 0 to 100 %, that moves every
# destination of its row through its range
KEYMAP += [("macro", f"macro_{_n}", "", f"macro {_n}, 0 to 100 %: every knob it points at "
                                        "(Macros tab) follows through its own range")
           for _n in range(1, MACRO_SLOTS + 1)]
# the Model:Cycles tab (gacha_midi.CYCLES_PARAMS): a knob per parameter per
# track of the box and a retrig hold, the same set again for the focused
# track with six focus buttons, the box's delay and reverb, the retrig's
# settings. The tracks are the box's six, on MIDI channels 1 to 6, each the
# drum the MIDI out's tracks tick (hits on the tracks) sends there
MC_TRACKS = tuple(range(1, 7))
MC_ROLE = {ch: role for role, ch in CYCLES_CHANNELS.items()}
MC_PARAM = {key: (cc, label, kind, default, what)
            for key, cc, label, kind, default, what in CYCLES_PARAMS + CYCLES_FX_PARAMS}
MC_RETRIG_KNOBS = ("mc_retrig_rate", "mc_retrig_len", "mc_retrig_fade", "mc_retrig_vel")
for _t in MC_TRACKS:
    KEYMAP += [(f"mc_{_t}", f"mc_{_t}_{key}", "", f"track {_t} {label}: {what}")
               for key, _cc, label, _kind, _d, what in CYCLES_PARAMS]
    KEYMAP += [(f"mc_{_t}", f"mc_retrig_{_t}", "",
                f"track {_t} retrig (hold): the track's note again at the retrig rate "
                "while held, the velocity fading as set (the box's own retrig has no CC)")]
KEYMAP += [("mc_focus", f"mc_focus_{_t}", "", f"focus track {_t} for the knobs below")
           for _t in MC_TRACKS]
KEYMAP += [("mc_focus", f"mc_{key}", "", f"{label} of the focused track: {what}")
           for key, _cc, label, _kind, _d, what in CYCLES_PARAMS]
KEYMAP += [("mc_fx", f"mc_fx_{key}", "", f"{label}: {what}")
           for key, _cc, label, _kind, _d, what in CYCLES_FX_PARAMS]
KEYMAP += [("mc_retrig", "mc_retrig_rate", "", "retrig rate, as a knob: a note every bar at "
                                                "the bottom up to every 1/80 of it"),
           ("mc_retrig", "mc_retrig_len", "", "retrig length, as a knob: the velocity curve "
                                               "over 1/8 of a step at the bottom up to 16 "
                                               "steps, flat (infinite) at the top"),
           ("mc_retrig", "mc_retrig_fade", "", "retrig fade, -128 to 127: negative fades the "
                                                "velocity out over the length, positive in"),
           ("mc_retrig", "mc_retrig_vel", "", "retrig velocity, 1 to 127: what the curve "
                                               "starts from")]
# the rest of the effect settings, every channel's: the menus as knobs (the
# decay echo's came later: at the table's end, below)
ECHO_SETTINGS = tuple(ident for ident, fx, *_ in FX_SETTINGS if fx == "decayecho")
KEYMAP += [("fxset", ident, "", f"{FX_LABEL[fx]} {label}: {what}"
            + (", as a knob over the menu" if kind == "list" else ""))
           for ident, fx, label, kind, _lo, _hi, _d, _s, what in FX_SETTINGS
           if ident not in ("rev_time", "rev_fb") + ECHO_SETTINGS]
# the racks' decay (gacha_fx.AT_SOURCE: how long each sample plays, whole at
# the top, 10 ms at the bottom), the four stems', the focused channel's and
# every voice's: after the whole table, so the stock map above stays put
# (the live input has no samples to cut: no row)
def _source_rows(key):
    """The rows of one of the players' knobs (gacha_fx.AT_SOURCE): the four
    stems', the focused channel's, every voice's."""
    lbl = FX_LABEL[key]
    if key in PICKS:                                      # a pick from a list, not an amount
        lbl += ", as a knob over its list (off at the bottom)"
    return [(f"audio_{ch}", f"afx_{ch}_{key}", "", f"{ch}: {lbl}") for ch in CHANNELS[1:]] \
        + [("audio_focus", f"afx_{key}", "", f"{lbl} of the focused channel")] \
        + [(f"rack_{v}", f"afx_{v}_{key}", "", f"{VOICE_LABELS[v]}: {lbl}") for v in VOICES]


KEYMAP += _source_rows("decay")
DECAY_ROWS = {f"afx_{_x}{k}" for k in AT_SOURCE
              for _x in [""] + [f"{c}_" for c in CHANNELS[1:] + VOICES]}
# the loop (gacha_loop: a file from the disk looped on the clock's bar): its
# switch, the steps through its folder and its two menus, then its rack's
# knobs and its focus button; rows that came after everything above, at the
# table's end for the same reason
KEYMAP += [("loop", "loop", "Ctrl+L", "loop the file selected in the Samples or the Videos list "
                                      "on the clock's bar; the loop playing: stop it on the bar"),
           ("loop", "loop_next", "Ctrl+.", "the next file of the loop's folder instead, on the bar"),
           ("loop", "loop_prev", "Ctrl+,", "the file before it instead, on the bar"),
           ("loop", "loop_stretch_next", "", "next way to fit the loop to the tempo: beats, "
                                             "smooth, tape"),
           ("loop", "loop_speed_next", "", "next reading of the loop's tempo: auto, x1, x1/2, x2")]
KEYMAP += [("audio_loop", f"afx_{LOOP}_{k}", "", f"{LOOP}: {lbl}") for k, lbl, _d, _t in AUDIO_FX
           if k not in ("decayrnd", "decayecho")]   # (the loop has no decay random, no decay echo)
KEYMAP += [("audio_loop", f"avol_{LOOP}", "", f"{LOOP}: volume"),
           ("audio_focus", f"focus_{LOOP}", "", "focus the loop's channel for the focused knobs")]
# the decay random (the decay left to chance, sample by sample): the stems',
# the focused channel's and the voices', after everything above once more
KEYMAP += _source_rows("decayrnd")
# the radio (gacha_radio: a station of radio-browser.info into the live
# input's place): its switch, the steps through the Radio tab's list and its
# level; at the table's end like the loop's rows, and for the same reason
KEYMAP += [("radio", "radio", "O", "the radio off/on: the row selected in the Radio tab when it "
                                   "is in view, else the station last tuned in, into the live "
                                   "input's place (the live rack, the A side of the pedal, the "
                                   "takes)"),
           ("radio", "radio_next", "Alt+.", "the next station of the Radio tab's list instead"),
           ("radio", "radio_prev", "Alt+,", "the station before it instead"),
           ("radio", "radio_vol", "", "level, 0 to 100 %: the radio's own, before the live rack")]
# the audio inputs (gacha_audio.IN_MIX: the interface's first three stereo
# pairs, a deck, a drum machine, a turntable): each one's switch and its
# level; at the table's end like the radio's rows, and for the same reason
IN_NAMES = ("1-2", "3-4", "5-6")
KEYMAP += [("inputs", f"in{_k}", "", f"input {_n} off/on: heard or not (a take of it is "
                                     "recorded either way while its takes tick is on)")
           for _k, _n in enumerate(IN_NAMES, 1)]
KEYMAP += [("inputs", f"in{_k}_vol", "", f"{_n} level, 0 to 100 %: the input's own, as heard "
                                         "and as the takes record it")
           for _k, _n in enumerate(IN_NAMES, 1)]
IN_ROWS = {f"in{_k}{_s}" for _k in range(1, len(IN_NAMES) + 1) for _s in ("", "_vol")}
# outputs 3 and 4 (gacha_audio's aux_gain): each one's own volume, under the
# main one; at the table's end like the inputs' rows, and for the same reason
OUT_NAMES = ("3", "4")
KEYMAP += [("outputs", f"out{_n}_vol", "", f"output {_n} volume, 0 to 100 %: the output's own, "
                                           "under the main volume")
           for _n in OUT_NAMES]
OUT_ROWS = {f"out{_n}_vol" for _n in OUT_NAMES}
# the racks' EQ (gacha_fx.EQ_BANDS: a low shelf, a bell, a high shelf, each a
# gain in dB, flat in the middle of its knob): the focused channel's three,
# then every channel's; at the table's end once more
KEYMAP += [("audio_focus", f"eq_{k}", "", f"EQ {lbl} of the focused channel")
           for k, lbl, *_ in EQ_BANDS]
KEYMAP += [("audio_eq", f"eq_{_ch}_{k}", "", f"{VOICE_LABELS.get(_ch, _ch)}: EQ {lbl}")
           for _ch in ALL_CHANNELS for k, lbl, *_ in EQ_BANDS]
# ...and the outputs' (gacha_audio.OUT_EQ): the main pair's, outputs 3 and 4's
OUT_EQ_LABELS = {"main": "main", "out3": "output 3", "out4": "output 4"}
KEYMAP += [("outputs", f"eq_{_o}_{k}", "", f"{OUT_EQ_LABELS[_o]} EQ {lbl}, -{EQ_DB:g} to +{EQ_DB:g} "
                                           "dB, flat in the middle")
           for _o in OUT_EQ for k, lbl, *_ in EQ_BANDS]
# ...and the inputs' (gacha_audio.IN_EQ): each pair's, the radio's; the table's last again
IN_EQ_LABELS = {**{f"in{_k}": f"inputs {_n}" for _k, _n in enumerate(IN_NAMES, 1)}, "radio": "radio"}
KEYMAP += [("radio" if _i == "radio" else "inputs", f"eq_{_i}_{k}", "",
            f"{'' if _i == 'radio' else IN_EQ_LABELS[_i][7:] + ' '}EQ {lbl}, -{EQ_DB:g} to +{EQ_DB:g} dB, "
            "flat in the middle")
           for _i in IN_EQ for k, lbl, *_ in EQ_BANDS]
# every EQ there is, in the Mixer tab's order: the inputs, the racks, 3, 4, main
EQ_CHANNELS = IN_EQ + ALL_CHANNELS + OUT_EQ[1:] + OUT_EQ[:1]
IO_EQ = IN_EQ + OUT_EQ                                    # those of the device's ins and outs
EQ_ROWS = {f"eq_{k}" for k, *_ in EQ_BANDS} \
    | {f"eq_{_ch}_{k}" for _ch in EQ_CHANNELS for k, *_ in EQ_BANDS}
# what outputs 3 and 4 can carry (gacha_audio.AUX_SOURCES), as their menus
# and their buttons name it
AUX_LABELS = {AUX_MAIN: "main: the same as outputs 1-2",
              "live": "live: the inputs and the radio", "drums": "drums: the whole kit",
              **{_v: f"drums: the {VOICE_LABELS[_v]} alone" for _v in VOICES},
              "layers": "layers", "chops": "chops", "events": "events",
              LOOP: "loop", "click": "click: the metronome"}
# the decay echo (the row under the decay random: the dub throw on what the
# decay cuts very short), a pick from a list as a knob over it: the stems',
# the focused channel's and the voices'; then its settings; the table's last
# once more
KEYMAP += _source_rows("decayecho")
KEYMAP += [("fxset", ident, "", f"{FX_LABEL[fx]} {label}: {what}"
            + (", as a knob over the menu" if kind == "list" else ""))
           for ident, fx, label, kind, _lo, _hi, _d, _s, what in FX_SETTINGS
           if ident in ECHO_SETTINGS]
# the interface by hand (Main.toggle_ui): hidden or shown at once, over the
# two rules that hide it by themselves; the table's last, as every late row
KEYMAP += [("show", "interface", "I", "the interface hidden / shown, now: in a window and in "
                                      "fullscreen alike, until this again (hidden by it, the "
                                      "mouse does not bring it back)")]
# the bursts' volume (gacha_audio's burst_gain): their own, before the events
# rack they go through; the table's last once more, so no stock binding moves
KEYMAP += [("section", "burst_vol", "", "burst volume, 0 to 100 %: the bursts' own, before the "
                                        "events rack they go through")]
# rows a saved MIDI map may not know yet: one whose stock binding is a control
# the saved map already uses comes up unbound (see _midi_setup)
LATE_ROWS = DECAY_ROWS | {f"afx_{LOOP}_{k}" for k, *_ in AUDIO_FX} \
    | {f"avol_{LOOP}", f"focus_{LOOP}", "loop", "loop_next", "loop_prev", "loop_stretch_next",
       "loop_speed_next", "radio", "radio_next", "radio_prev", "radio_vol"} | IN_ROWS | OUT_ROWS \
    | EQ_ROWS | set(ECHO_SETTINGS) | {"interface", "burst_vol"}
# a rack knob at rest: the effects at 0, the decay and the volume at 1
AFX_REST = {**{k: d for k, _l, d, _t in AUDIO_FX}, "vol": 1.0}
# the rack knobs an auto fx group never sets or clears: the volumes are the
# mix, yours; the stems' decays are yours too, auto song rides them without
# touching the knob (its decay ride); the drum voices' decays are auto fx
# drums' (gacha_autofx's decay section), like the voices' effects; the decay
# random is the player's own hand on every rack (auto fx drums and auto
# song raise it by moves in the engine, never by the knob), and so is the
# decay echo's pick
AFX_OWN = {"stems": {"vol"} | AT_SOURCE, "drums": {"vol", "decayrnd", "decayecho"}}
_MC_KNOBS = [key for key, _cc, _l, kind, *_ in CYCLES_PARAMS if kind != "on"]
MC_CONTINUOUS = {f"mc_{_t}_{k}" for _t in MC_TRACKS for k in _MC_KNOBS} \
    | {f"mc_{k}" for k in _MC_KNOBS} \
    | {f"mc_fx_{key}" for key, _cc, _l, kind, *_ in CYCLES_FX_PARAMS if kind != "on"} \
    | set(MC_RETRIG_KNOBS)
# ids that take a velocity (0..1) from a note's velocity or a pad's pressure
VELOCITY = {f"hit_{_v}" for _v in DRUM_ROLES}
# ids held rather than pressed: the key's or the note's release matters too
# (no QShortcut, the event filter sees both; a CC's falling edge releases)
HOLD = {"repeat", "brake", "nudge_down", "nudge_up", "frag", "freeze"} \
    | {f"frag_{_n}" for _n in range(1, 17)} | {f"mc_retrig_{_t}" for _t in MC_TRACKS}
# ids that take a value (0..1) instead of firing; only a CC can drive them
CONTINUOUS = {"ab", "volume", "sync", "shader_mix", "shader_pick", "avol", "burst_len",
              "rep_div", "rep_pos", "speed_sync", "brake_len", "frag_div", "frag_slice",
              "frag_size", "frag_rate", "frag_motion", "frag_pitch", "frag_speed",
              "frag_repeats", "frag_shape", "frag_a", "frag_d", "frag_s", "frag_r",
              "rev_time", "rev_fb", "freeze_size", "freeze_smear", "freeze_pitch",
              "freeze_a", "freeze_r", "radio_vol", "burst_vol"} \
    | {_i for _i in IN_ROWS if _i.endswith("_vol")} | OUT_ROWS | EQ_ROWS \
    | {f"lfo_{_n}_depth" for _n in range(1, LFO_SLOTS + 1)} \
    | {f"macro_{_n}" for _n in range(1, MACRO_SLOTS + 1)} \
    | {f"grade_{k}" for k, *_ in VIDEO_GRADE} | {f"fx_{k}" for k, *_ in VIDEO_EFFECTS} \
    | {f"canvas_{k}" for k, *_ in CANVAS_KNOBS} \
    | {f"afx_{k}" for k, *_ in AUDIO_FX} \
    | {f"afx_{_ch}_{k}" for _ch in ALL_CHANNELS for k, *_ in AUDIO_FX} \
    | {f"avol_{_ch}" for _ch in ALL_CHANNELS} | {f"vst_{n}" for n in range(1, VST_KNOBS + 1)} \
    | {ident for ident, *_ in FX_SETTINGS} | MC_CONTINUOUS
# the faint mark after a Sections page row's name: what only the generated
# songs use; everything else on the page the live render reads at each N too
MODE_SONG = "\u266a"                                      # a note
MODE_TIP = "the generated songs only; a live section does not read it"

KEYMAP_GROUPS = {"show": "picture", "tape": "tape", "clock": "clock",
                 "section": "section engine", "mix": "mix and shader",
                 "grade": "source grade", "fx": "video effects",
                 "audio_focus": "audio racks: focused channel",
                 "fxset": "audio racks: effect settings",
                 "vst": "master inserts (VST3)", "vfx": "video fx: the pool",
                 "canvas": "canvas: the picture on the screen",
                 "keep": "canvas: on it alone, or the whole screen",
                 "voices": "drum voices", "pads": "drum pads", "lfo": "LFOs", "scene": "scenes",
                 "macro": "macros", "frag": "fragments: the sliced bar",
                 "loop": "loop: a file on the clock's bar", "audio_loop": "audio rack: loop",
                 "radio": "radio: a station as the tape",
                 "inputs": "audio inputs: the interface's pairs",
                 "outputs": "audio outputs: 3 and 4, the main pair's EQ",
                 "audio_eq": "audio racks: EQ",
                 **{f"audio_{_ch}": f"audio rack: {_ch}" for _ch in CHANNELS},
                 **{f"rack_{_v}": f"audio rack: {VOICE_LABELS[_v]} voice" for _v in VOICES},
                 **{f"mc_{_t}": f"Model:Cycles: track {_t} ({DRUM_LABELS[MC_ROLE[_t]]})"
                    for _t in MC_TRACKS},
                 "mc_focus": "Model:Cycles: focused track",
                 "mc_fx": "Model:Cycles: delay and reverb", "mc_retrig": "Model:Cycles: retrig"}
VOICE_SHORT = {"kick": "kick", "snare": "snare", "hihat": "c.hat", "ohat": "o.hat",
               "ride": "ride", "glitch": "stutter", "sub": "sub"}
AUX_SHORT = {**{_s: _s for _s in AUX_SOURCES}, **VOICE_SHORT}   # on the outputs' buttons
LFO_LABEL_FIX = {"ab": "A/B", "volume": "main volume", "sync": "audio sync delay",
                 "frag_div": "fragments: slices", "frag_slice": "fragments: slice",
                 "frag_size": "fragments: grain size", "frag_rate": "fragments: grain rate",
                 "frag_motion": "fragments: motion", "frag_pitch": "fragments: pitch",
                 "frag_speed": "fragments: speed", "frag_repeats": "fragments: repeats",
                 "frag_shape": "fragments: shape", "frag_a": "fragments: attack",
                 "frag_d": "fragments: decay", "frag_s": "fragments: sustain",
                 "frag_r": "fragments: release",
                 **{ident: f"{FX_LABEL[fx]}: {label}" for ident, fx, label, *_ in FX_SETTINGS},
                 "freeze_size": "freeze: grain size", "freeze_smear": "freeze: smear",
                 "freeze_pitch": "freeze: pitch", "freeze_a": "freeze: attack",
                 "freeze_r": "freeze: release",
                 "shader_mix": "shader opacity", "shader_pick": "shader pick",
                 "burst_len": "burst length", "burst_vol": "burst volume",
                 "rep_div": "repeat division",
                 "rep_pos": "repeat position", "speed_sync": "speed resync",
                 "brake_len": "tape stop length",
                 **{f"macro_{_n}": f"macro {_n}" for _n in range(1, MACRO_SLOTS + 1)}}


def _knob_label(group, ident, what):
    """A short name for a knob in the LFO destination list."""
    if ident in LFO_LABEL_FIX:
        return LFO_LABEL_FIX[ident]
    if group.startswith("audio_") or group.startswith("rack_"):
        return f"rack {what}"                       # "drums: lowpass"
    short = what
    if group.startswith("mc_"):                     # "M:C track 1 pitch", "M:C delay time"
        return "M:C " + short[:min(i for i in (short.find(","), short.find(":")) if i > 0)]
    for cut in (",", " (", ":"):
        i = short.find(cut)
        if i > 0:
            short = short[:i]
    short = short.replace(" strength", "").strip()
    if group == "canvas":                           # "canvas zoom" -> "canvas: zoom"
        return short.replace("canvas ", "canvas: ", 1)
    return f"{ {'grade': 'grade', 'fx': 'fx', 'vst': 'vst'}.get(group, group)}: {short}"


# the LFO destinations: (ident, label) for every knob, in table order
LFO_DESTS = [(ident, _knob_label(group, ident, what)) for group, ident, _k, what in KEYMAP
             if ident in CONTINUOUS and group not in ("audio_focus", "lfo", "scene", "mc_focus")]
# the macro destinations: the same knobs, the macros themselves left out
# (a macro on a macro would loop), plus the LFOs' depths: a macro opening
# an LFO is the classic pairing (the LFOs do not get them: an LFO on its
# own depth would chase itself)
MACRO_DESTS = [(ident, label) for ident, label in LFO_DESTS if not ident.startswith("macro_")]     + [(f"lfo_{_n}_depth", f"LFO {_n} depth") for _n in range(1, LFO_SLOTS + 1)]
# the quantize grid: what a switch, an event or a burst waits for while a
# section plays, as a fraction of a bar (0 = at once)
QUANT_GRIDS = [("off", 0.0), ("1/16", 1 / 16), ("1/8", 1 / 8), ("1/4", 1 / 4),
               ("1/2", 1 / 2), ("bar", 1.0)]
QUANT_DEFAULT = "1/8"
# the repeat's cell: a division of the bar
REPEAT_DIVS = [("4 bars", 4.0), ("2 bars", 2.0), ("bar", 1.0), ("1/2", 1 / 2), ("1/4", 1 / 4),
               ("1/8", 1 / 8), ("1/16", 1 / 16), ("1/32", 1 / 32), ("1/64", 1 / 64)]
REPEAT_DEFAULT = "bar"
REPEAT_RANGE = 16                 # cells earlier or later the position knob reaches
# the speed: what half and double time resync on, and a tape stop's length
SPEED_SYNCS = [("1/2", 0.5), ("1 bar", 1.0), ("2 bars", 2.0), ("4 bars", 4.0), ("loop", 0.0)]
SPEED_SYNC_DEFAULT = "1 bar"
BRAKE_LENS = [("1/4", 0.25), ("1/2", 0.5), ("1 bar", 1.0), ("2 bars", 2.0), ("4 bars", 4.0)]
BRAKE_DEFAULT = "1 bar"
PITCH_MODES = ["follows", "locked"]
NUDGE_DEFAULT = 4                 # percent
FRAG_DEFAULTS = {"div": 16, "size": "1/16", "rate": "dense", "motion": 100, "pitch": 0,
                 "speed": 100, "repeats": 1, "shape": 50, "dir": "forward", "play": "loop",
                 "a": 5, "d": 200, "s": 100, "r": 250}


class _ComboSearch(QObject):
    """The typing side of searchable(): Enter takes the first name that
    matches what was typed, Escape or leaving with a name that matches
    nothing puts the chosen one back (an editable combo would otherwise
    keep the typed text, and a highlight walked with the arrows then
    Escape would stick). A combo with the "clearable" property has no
    empty entry in its list: an empty field is "nothing", and deleting
    the name then Enter, or leaving, clears it (index -1)."""

    def __init__(self, combo, comp):
        super().__init__(combo)
        self.combo, self.comp, self.le = combo, comp, combo.lineEdit()
        self.le.returnPressed.connect(self.pick)
        self.le.editingFinished.connect(self.settle)
        comp.popup().installEventFilter(self)
        self.le.installEventFilter(self)

    def chosen(self):
        return self.combo.itemText(self.combo.currentIndex())

    def clear_if_empty(self):
        if self.combo.property("clearable") and not self.le.text().strip():
            self.combo.setCurrentIndex(-1)
            self.le.setText("")
            return True
        return False

    def pick(self):
        c = self.combo
        if self.clear_if_empty():
            return
        if c.findText(self.le.text()) < 0 and self.comp.completionCount():
            i = c.findText(self.comp.currentCompletion())
            if i >= 0:
                c.setCurrentIndex(i)
                self.le.setText(c.itemText(i))

    def settle(self):
        try:
            if self.clear_if_empty():
                return
            if self.combo.findText(self.le.text()) < 0:
                self.le.setText(self.chosen())
        except RuntimeError:                   # the widgets going away
            pass

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and event.key() == Qt.Key_Escape:
            QTimer.singleShot(0, self.settle_all)
        return False

    def settle_all(self):
        try:
            self.le.setText(self.chosen())
        except RuntimeError:
            pass


def searchable(combo):
    """A combo you can type into: click it, type, and its list narrows to
    the names holding what you typed (any part, case blind); Enter takes
    the first, a click any; Escape, or leaving with a name that matches
    nothing, keeps what was chosen. The arrows and the wheel work as
    before. For the long lists (the LFO and macro destinations, the M:C
    menus)."""
    combo.setEditable(True)
    combo.setInsertPolicy(QComboBox.NoInsert)
    comp = QCompleter(combo.model(), combo)
    comp.setCompletionMode(QCompleter.PopupCompletion)
    comp.setFilterMode(Qt.MatchContains)
    comp.setCaseSensitivity(Qt.CaseInsensitive)
    combo.setCompleter(comp)
    pop = comp.popup()                 # a window of its own, above a fullscreen picture
    pop.setWindowFlags(pop.windowFlags() | Qt.WindowStaysOnTopHint)
    _ComboSearch(combo, comp)
    combo.setToolTip((combo.toolTip() + " Type to search the list.").strip())
    return combo


def default_midi_map():
    """The bindings before anyone learns their own: one note per button
    action, from C1 (36) up in table order, on channel 1, which is what a
    pad or a keyboard sends; the knobs on CC 11 (expression) for A/B, then
    12, 13, ... in table order, channel 1. The audio racks live on MIDI
    channel 2: CC 1 upward for their knobs, notes from 36 for the focus
    buttons; the drum voices on channel 3 the same way, their switches as
    notes from 36 and their racks' knobs on CC 1 upward. Channel 1's notes
    ran out at 127 with the repeat's buttons: the buttons after that go on
    channel 4 from note 36, and a channel's CCs past 127 the same way. The
    Model:Cycles tab's rows come last and take a channel of their own, the
    one after the last in use by then, notes from 36 and CCs from 1. Any
    controller overwrites these by MIDI learn."""
    out = {}
    # (kind, channel) -> next number; a channel that runs past 127 spills
    # into the one after the last in use, 4 at first
    nxt = {("note", 1): 36, ("cc", 1): 11, ("note", 2): 36, ("cc", 2): 1,
           ("note", 3): 36, ("cc", 3): 1}
    spill = {}

    def take(kind, ch):
        if ch == "mc":                      # the tab's own channel, made on first use
            if "mc" not in spill:
                spill["mc"] = max(c for _k, c in nxt) + 1
                nxt[("note", spill["mc"])], nxt[("cc", spill["mc"])] = 36, 1
            ch = spill["mc"]
        while nxt[(kind, ch)] > 127:
            if (kind, ch) not in spill:
                new = max(c for _k, c in nxt) + 1
                spill[(kind, ch)] = new
                nxt[(kind, new)] = 36 if kind == "note" else 1
            ch = spill[(kind, ch)]
        n = nxt[(kind, ch)]
        nxt[(kind, ch)] = n + 1
        return format_binding(kind, ch, n)
    for group, ident, _k, _w in KEYMAP:
        audio = group.startswith("audio")
        voice = group == "voices" or group.startswith("rack_")
        kind = "cc" if ident in CONTINUOUS else "note"
        out[ident] = take(kind, "mc" if group.startswith("mc_") else 3 if voice
                          else 2 if audio else 1)
    return out


NOTE_HUES = {n: i / 12 for i, n in enumerate(
    ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}
# these follow the music directly and are not part of the random per-section look
# glitch band height ranges as fractions of the frame, one per section mode:
# thin sharp lines, medium bands, anything up to big slabs
GLITCH_MODES = [(0.004, 0.01), (0.04, 0.14), (0.04, 0.38)]

# what the picture follows in a song built from a video's own audio: the
# groups of timeline events, in priority order (a hit wins over a texture).
# "varies" re-rolls that order per section and per 4-bar phrase, so the
# picture is led by the textures for a while, then the chops, then the drums
# drums: kick and snare, the backbone; hits: hats, ride, glitches, too dense
# to cut on by themselves (sixteenth hats are a strobe)
FOLLOW_GROUPS = {"off": (), "textures": ("textures",),
                 "textures and chops": ("chops", "textures"),
                 "drums": ("drums", "chops", "textures"),
                 "everything": ("drums", "hits", "chops", "textures"),
                 "varies": ("drums", "hits", "chops", "textures")}
# varies: how often each group gets to lead (the drums are sounding almost
# all the time, so they would win every phrase on an even roll; the hats
# rarely, they flicker)
FOLLOW_LEAD_WEIGHTS = {"drums": 1.0, "hits": 0.4, "chops": 1.4, "textures": 1.6}
# drums leading: a kick's or snare's frame holds until the next one, this
# long at most (ms), so the cut is on the beat and the picture then runs on
FOLLOW_DRUM_HOLD_MS = 2000.0
EVENT_GROUP = {"kick": "drums", "snare": "drums", "hihat": "hits", "ohat": "hits",
               "ride": "hits", "glitch": "hits", "chop": "chops",
               "texture": "textures", "swell": "textures",
               "collage": "textures", "oneshot": "textures"}


class FollowPlan:
    """The render's sample timeline (meta["events"]) reduced to the events
    that came from a video: for any playhead position, the event whose
    frames should be on screen. Rows are (start ms, video, source offset s,
    duration ms, rate), per group, sorted by start."""

    def __init__(self, events, sources):
        self.lists = {g: ([], []) for g in ("drums", "hits", "chops", "textures")}
        ok = {}
        for t, src, off, dur, rate, role, *_vel in events:
            video = sources.get(src)
            group = EVENT_GROUP.get(role)
            if video is None or group is None:
                continue
            if video not in ok:
                ok[video] = Path(video).is_file()
            if not ok[video]:
                continue
            ts, rows = self.lists[group]
            ts.append(t * 1000.0)
            rows.append((t * 1000.0, Path(video), float(off), dur * 1000.0,
                         float(rate)))
        self.n = sum(len(rows) for _, rows in self.lists.values())

    def pick(self, pos_ms, groups, hold_ms=0.0):
        """The latest event of the first group that is sounding at pos_ms.
        With `hold_ms`, an event of the first group stays on screen past its
        own length, until the next event of that group or `hold_ms` at most:
        the drums cut on the hit, then the picture runs on from there."""
        for g in groups:
            ts, rows = self.lists[g]
            i = bisect.bisect_right(ts, pos_ms) - 1
            if i < 0:
                continue
            end = rows[i][0] + rows[i][3]
            if hold_ms and g == groups[0]:
                nxt = ts[i + 1] if i + 1 < len(ts) else float("inf")
                end = max(end, min(nxt, rows[i][0] + hold_ms))
            if pos_ms < end:
                return rows[i]
        return None


# rewind lengths in bars; None = a random one per bar
REVERSE_LENGTHS = {"1/8 bar": 1 / 8, "1/4 bar": 1 / 4, "1/2 bar": 1 / 2,
                   "1 bar": 1.0, "2 bars": 2.0, "random": None}

LOOK_EXEMPT = {"color", "pump", "flash", "pixel", "kaleido", "reverse",
               "clean"}


class VideoFX:
    """Pixel effects on a shrunken RGB copy of each frame. Keeps the previous
    frame for trails and a cached vignette mask."""

    def __init__(self):
        self.prev = None
        self.rng = np.random.default_rng()
        self._vig = None
        self._kmaps = {}            # (h, w, n, angle) -> (rows, cols) lookup
        self._ring = None           # slit-scan: the last SLIT_N frames, (n, h, w, 3) uint8
        self._ring_head = self._ring_n = 0
        self._ring_last = None      # the image last pushed (a frame is pushed once)
        self._grid = None           # (rows, cols) index grids for the gather

    def kaleido_map(self, h, w, n, angle):
        """Nearest-neighbour lookup that folds the frame into n mirrored
        wedges around the centre, rotated by `angle`. Cached, a few kept."""
        key = (h, w, n, round(angle, 3))
        if key not in self._kmaps:
            if len(self._kmaps) > 6:
                self._kmaps.pop(next(iter(self._kmaps)))
            cy, cx = (h - 1) / 2, (w - 1) / 2
            yy, xx = np.mgrid[0:h, 0:w]
            dy, dx = yy - cy, xx - cx
            r = np.hypot(dx, dy)
            th = np.arctan2(dy, dx) + angle
            wedge = 2 * np.pi / n
            k = np.floor(th / wedge)
            t = th - k * wedge
            t = np.where(k.astype(int) % 2 == 1, wedge - t, t)
            # source wedge points along the frame's long axis for coverage
            sx = np.clip(np.rint(cx + r * np.cos(t)), 0, w - 1).astype(np.intp)
            sy = np.clip(np.rint(cy + r * np.sin(t)), 0, h - 1).astype(np.intp)
            self._kmaps[key] = (sy, sx)
        return self._kmaps[key]

    def vignette(self, h, w):
        if self._vig is None or self._vig.shape != (h, w):
            y = np.linspace(-1, 1, h)[:, None]
            x = np.linspace(-1, 1, w)[None, :]
            self._vig = np.clip((x * x + y * y * 1.3) * 0.7, 0, 1) \
                .astype("float32")
        return self._vig

    def process(self, img, st):
        """st: dict of effect parameters; returns (QImage, backing array)."""
        small = img.scaledToWidth(FX_WIDTH, Qt.FastTransformation) \
            .convertToFormat(QImage.Format_RGB888)
        w, h, bpl = small.width(), small.height(), small.bytesPerLine()
        px = np.frombuffer(small.constBits(), np.uint8, count=h * bpl) \
            .reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).astype("float32")
        g = st.get
        rng = self.rng

        # slit-scan: the frame into the ring (once), then every pixel from
        # the frame its ramp says, nearest frame, no mix (the GL path mixes)
        if self._ring is None or self._ring.shape[1:3] != (h, w):
            self._ring = np.empty((SLIT_N, h, w, 3), np.uint8)
            self._ring_head = self._ring_n = 0
            self._ring_last = None
            self._grid = np.indices((h, w))
        if img is not self._ring_last:
            self._ring[self._ring_head] = px
            self._ring_head = (self._ring_head + 1) % SLIT_N
            self._ring_n = min(SLIT_N, self._ring_n + 1)
            self._ring_last = img
        sl = g("slit")                        # (depth, ramp, reversed)
        if sl and self._ring_n > 1:
            depth, mode, flip = sl
            yy, xx = self._grid
            if mode == 0:
                r = yy / max(1, h - 1)                       # the top now
            elif mode == 1:
                r = xx / max(1, w - 1)                       # the left now
            elif mode == 2:                                  # the centre now
                r = np.hypot((xx - (w - 1) / 2) / (w / 2), (yy - (h - 1) / 2) / (h / 2)) / np.sqrt(2)
            else:                                            # the bright parts now
                r = 1.0 - (px @ np.array([0.299, 0.587, 0.114], dtype="float32")) / 255.0
            if flip:
                r = 1.0 - r
            d = np.clip(np.rint(np.clip(r, 0, 1) * depth * (SLIT_N - 1)), 0,
                        self._ring_n - 1).astype(np.intp)
            px = self._ring[(self._ring_head - 1 - d) % SLIT_N, yy, xx].astype("float32")

        rpt = g("repeat")                     # (k, frac): k-th retrigger,
        if rpt:                               # frac = progress inside it
            k, frac = rpt
            z = 0.18 * frac                   # zoom in, snap back each hit
            y0, x0 = int(h * z / 2), int(w * z / 2)
            crop = px[y0:h - y0, x0:w - x0]
            rows = np.linspace(0, crop.shape[0] - 1, h).astype(int)
            cols = np.linspace(0, crop.shape[1] - 1, w).astype(int)
            px = crop[rows][:, cols]
            if k % 2:
                px = 255.0 - px
        kal = g("kaleido")                    # (segments, angle)
        if kal:
            sy, sx = self.kaleido_map(h, w, kal[0], kal[1])
            px = px[sy, sx]
        p = int(g("pixelate", 0))
        if p > 1:
            blocks = px[::p, ::p]
            px = np.repeat(np.repeat(blocks, p, axis=0), p, axis=1)[:h, :w]
        gl = g("glitch", 0.0)
        if gl > 0 and rng.random() < gl:
            hmin, hmax = GLITCH_MODES[int(g("glitch_mode", 2))]
            for _ in range(1 + int(3 * gl)):
                # band height log-uniform between hmin and hmax of the frame
                bh = max(1, int(h * np.exp(rng.uniform(np.log(hmin), np.log(hmax)))))
                y0 = int(rng.integers(0, max(1, h - bh)))
                shift = int(rng.integers(-w // 4, w // 4 + 1) * gl)
                px[y0:y0 + bh] = np.roll(px[y0:y0 + bh], shift, axis=1)
        sh = int(g("rgbshift", 0))
        if sh:
            px[..., 0] = np.roll(px[..., 0], -sh, axis=1)
            px[..., 2] = np.roll(px[..., 2], sh, axis=1)
        luma = px @ np.array([0.299, 0.587, 0.114], dtype="float32")
        e = g("edges", 0.0)
        if e > 0:
            gx = np.abs(np.diff(luma, axis=1, append=luma[:, -1:]))
            gy = np.abs(np.diff(luma, axis=0, append=luma[-1:, :]))
            edges = np.clip((gx + gy) * 3.0, 0, 255)
            px = px * (1 - e) + edges[..., None] * e
        hue = g("hue", 0.0)
        if hue:
            px = px @ hue_matrix(hue).T
        sat = g("saturation", 1.0)
        if sat != 1.0:
            luma = px @ np.array([0.299, 0.587, 0.114], dtype="float32")
            px = luma[..., None] + sat * (px - luma[..., None])
        tint = g("tint")                      # (hue 0..1, amount)
        if tint and tint[1] > 0:
            col = 255 * np.clip(np.abs(((tint[0] + np.array([0, 2 / 3, 1 / 3]))
                                        % 1.0) * 6 - 3) - 1, 0, 1)
            luma = px @ np.array([0.299, 0.587, 0.114], dtype="float32")
            px = px * (1 - tint[1]) + (luma[..., None] / 255 * col) * tint[1]
        px = px * g("brightness", 1.0)
        so = g("solarize", 0.0)
        if so > 0:
            thr = 255 * (1 - 0.6 * so)
            mask = px > thr
            px[mask] = 255 - px[mask]
        mono = g("mono")                      # (tones, threshold 0..1)
        if mono:
            tones, thr = mono
            gray = px @ np.array([0.299, 0.587, 0.114], dtype="float32")
            if tones == 2:
                gray = (gray > thr * 255) * 255.0
            elif tones > 2:
                gray = np.floor(np.clip(gray, 0, 255) / 256 * tones) \
                    * (255 / (tones - 1))
            px = np.repeat(gray[..., None], 3, axis=2)
        bits = g("bits", 0)
        if bits:
            levels = 2 ** int(bits)
            px = np.floor(px / 256 * levels) * (255 / (levels - 1))
        d = g("dither", 0.0)
        if d > 0:
            luma = px @ np.array([0.299, 0.587, 0.114], dtype="float32")
            thr = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w] * 255
            bw = (luma > thr).astype("float32") * 255
            px = px * (1 - d) + bw[..., None] * d
        sl = g("scanlines", 0.0)
        if sl > 0:
            px[1::2] *= 1 - 0.7 * sl
        gr = g("grain", 0.0)
        if gr > 0:
            px = px + rng.normal(0, 45 * gr, size=(h, w, 1)).astype("float32")
        v = g("vignette", 0.0)
        if v > 0:
            px = px * (1 - v * self.vignette(h, w))[..., None]
        sw = g("swell", 0.0)                  # cymbal swell: build to white
        if sw > 0:
            px = px + (255.0 - px) * 0.75 * sw * sw
        if g("invert"):
            px = 255.0 - px
        tr = g("trails", 0.0)
        if tr > 0 and self.prev is not None and self.prev.shape == px.shape:
            px = np.maximum(px, self.prev * (0.55 + 0.42 * tr))
        self.prev = px if tr > 0 else None
        arr = np.ascontiguousarray(np.clip(px, 0, 255).astype("uint8"))
        return QImage(arr.data, w, h, w * 3, QImage.Format_RGB888), arr


class VideoBackdrop(QWidget):
    """Paints a muted, looping video behind its child widget, under a scrim.
    `state_fn`, when set, returns the effect state for the current frame."""

    def __init__(self, child, videos_fn=video_files):
        super().__init__()
        self.videos_fn = videos_fn
        self._image = None
        self._arr = None            # keeps the processed frame's memory alive
        self._live = None           # Frame the image was made from
        self.state_fn = None
        self.fx = VideoFX()
        self.override = None       # RAM frame from the section engine (GL only shows it)
        self.override_ab = 0.0     # how far the picture dissolves into it (GL only)
        self.override_blend = 0    # mix, add or screen (GL only)
        self.grade = {}            # source grade (GL only applies it)
        self._last_fx = 0.0
        self._zoom = 0.0
        self._frozen = None         # captured frame while a beat-repeat runs
        self.child = child
        self.frames = 0             # paints so far (the stats HUD reads the rate)
        self.current = None         # path of the video now looping
        self.pinned = None          # a looped video's path while its picture is held on its
                                    # sound (Main._loop_picture): no random clip, no jump
        self.input = None           # live capture device while video in is on
        self._input_opts = None     # its capture mode
        self.source2 = None         # a second capture device (the webcam), kept open
        self.input2 = None          # its device string while it is on
        self._input2_opts = None
        self.enabled = True         # False: no decoding, no repaint, a black widget
        self.detached = False       # in a window of its own: no scrim
        self.second_on_b = False    # the second input as the B layer (GL only shows it)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(child)
        self.source = None
        if video_files():
            self.source = VideoSource(parent=self)   # decodes on its own thread
            self.source.frameChanged.connect(self._on_frame)
            if DEFAULT_VIDEO.exists():
                self.set_video(DEFAULT_VIDEO)   # always the stock clip at start
            else:
                self.pick_random()

    def set_second(self, device, options=None):
        """A second capture device (a webcam next to the VHS grabber) opened
        alongside the first; the GL backdrop puts it on the B side of the
        pedal, this one only keeps it open. None closes it."""
        self.input2, self._input2_opts = device, options
        if device:
            if self.source2 is None:
                self.source2 = VideoSource(parent=self)
            if self.enabled:
                self.source2.open(device, options=options)
        elif self.source2 is not None:
            self.source2.close()

    def set_second_on_b(self, on):
        self.second_on_b = bool(on)     # the B layer is GL only, like the take frames

    def set_enabled(self, on):
        """Video off: decoders closed, no frames processed, a black widget;
        on again reopens what was chosen (see GLBackdrop.set_enabled)."""
        on = bool(on)
        if on == self.enabled:
            return
        self.enabled = on
        if on:
            if self.source is not None:
                self._open_main(random_start=True)
            if self.input2 and self.source2 is not None:
                self.source2.open(self.input2, options=self._input2_opts)
        else:
            for s in (self.source, self.source2):
                if s is not None:
                    s.close()
            self._image = self._live = self._arr = None
            self.update()

    def _open_main(self, random_start=False):
        if self.input:
            self.source.open(self.input, options=self._input_opts)
        elif self.current is not None:
            self.source.open(self.current, random_start)

    def second_frame(self):
        if self.second_on_b and self.input2 and self.source2 is not None:
            return self.source2.latest()
        return None

    def live_source(self):
        """The capture device behind the picture, or None when a clip is
        (or the video is off: the device is closed then)."""
        src = self.source
        return src if (self.enabled and self.input and src is not None and src.is_live) else None

    def set_input(self, device, options=None):
        """Live video in: show a capture device (see video_inputs()) instead
        of the clips, at the capture mode `options` (a video_input_modes()
        entry, None = the device's default), and ignore clip changes until
        `None` switches back."""
        if self.source is None:
            return
        self.input, self._input_opts = device, options
        if self.enabled:
            self._open_main(random_start=True)

    def set_video(self, path, random_start=False):
        if self.source is None or self.input:
            return None
        self.current = Path(path)
        if self.enabled:
            self.source.open(self.current, random_start)
        return self.current

    def pick_random(self):
        """Loop a random video from videos/ for a song: never the stock clip
        (unless it is the only one), and a different one than now if
        possible. Rescans the folder, so new files are picked up without a
        restart."""
        files = list(self.videos_fn())
        if self.source is None or not files or self.pinned is not None:
            return None
        files = [f for f in files if f != DEFAULT_VIDEO] or files
        pool = [f for f in files if f != self.current] or files
        return self.set_video(random.choice(pool), random_start=True)

    def _on_frame(self):
        if not self.enabled:
            return
        src = self.source
        fr = src.latest() if src is not None else None
        if fr is None or fr is self._live:
            return                              # nothing new
        st = self.state_fn() if self.state_fn else None
        rev = st.get("reverse") if st else None
        if st and "speed" in st:                # the song's sample timeline
            src.set_speed(float(st["speed"]))
        else:
            src.set_speed(-float(rev) if rev else 1.0)   # a real rewind
        live = fr.img
        if st and any(k not in ("music", "clean") for k in st):
            now = time.monotonic()
            if now - self._last_fx < FX_INTERVAL:
                return              # throttle: keep showing the last frame
            self._last_fx = now
            self._zoom = st.get("zoom", 0.0)
            if st.get("repeat") or st.get("freeze"):
                # beat-repeat: hold the frame the roll started on, like the
                # audio holds its slice; a pre-drop gap holds it still
                if self._frozen is None:
                    self._frozen = fr
                src = self._frozen.img
            else:
                self._frozen = None
                src = live
            try:
                img, self._arr = self.fx.process(src, st)
            except Exception:
                img = src               # never let an effect kill the backdrop
        else:
            self._zoom = 0.0
            self._frozen = None
            self.fx.prev = None
            img = live
        self._image = img
        self._live = fr                 # the QImage borrows fr's buffer
        self.update()

    def set_shader(self, path):          # generative layer: GL backdrop only
        self.shader_path = Path(path) if path else None    # remembered for the log

    def jump(self):
        """Seek the backdrop video to a random position (no-op without video,
        or while a looped video holds the picture)."""
        if self.source is not None and not self.input and self.pinned is None:
            self.source.jump()

    def paintEvent(self, _event):
        self.frames += 1
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(16, 9, 7))
        img = self._image
        if img is not None and not img.isNull() and self.height() > 0:
            # crop the source so the video covers the window (center-crop)
            wr = self.width() / self.height()
            ir = img.width() / img.height()
            if ir > wr:
                sw = img.height() * wr
                src = QRectF((img.width() - sw) / 2, 0, sw, img.height())
            else:
                sh = img.width() / wr
                src = QRectF(0, (img.height() - sh) / 2, img.width(), sh)
            if self._zoom > 0:      # punch in: shrink the source rect
                z = 1 - min(0.45, self._zoom)
                cx, cy = src.center().x(), src.center().y()
                src = QRectF(cx - src.width() * z / 2, cy - src.height() * z / 2,
                             src.width() * z, src.height() * z)
            p.drawImage(QRectF(self.rect()), img, src)
        if self.child.isVisible() and not self.detached:
            p.fillRect(self.rect(), QColor(12, 7, 5, 55))   # legibility scrim


class PictureWindow(QWidget):
    """The picture in a window of its own (Video tab: 'picture in a window
    of its own'): dragged onto the projector's screen, maximized, or
    fullscreen (F11, or a double-click on it). Closing it puts the picture
    back into the main window."""

    def __init__(self, main):
        super().__init__(None, Qt.Window)
        self.main = main
        self.setWindowTitle("Gacha: the picture")
        self.setStyleSheet("background: #100907;")
        self.setMinimumSize(320, 180)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)

    def mouseDoubleClickEvent(self, event):
        self.main.toggle_fullscreen()

    def closeEvent(self, event):
        if getattr(self.main, "_closing", False):
            event.accept()
            return
        event.ignore()
        self.main.video_window.setChecked(False)    # the picture back into the main window


class SeekSlider(QSlider):
    """A slider that jumps to wherever you click, instead of stepping toward
    it. Dragging still works; both paths emit sliderMoved."""

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            opt_w = self.width()
            val = QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(),
                int(event.position().x()), opt_w)
            self.setValue(val)
            self.sliderMoved.emit(val)
        super().mousePressEvent(event)


def loop_icon(color):
    """The loop column's sign: two arrows chasing each other round, in
    `color` (a QColor or its name)."""
    pm = QPixmap(32, 32)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    col = QColor(color)
    pen = QPen(col, 3.4)
    pen.setCapStyle(Qt.RoundCap)
    c, r = 16.0, 10.0
    for a0 in (40.0, 220.0):
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawArc(QRectF(c - r, c - r, 2 * r, 2 * r), int(a0 * 16), int(110 * 16))
        a = math.radians(a0 + 110.0)                      # the arc's end: its arrow head
        tip = QPointF(c + r * math.cos(a), c - r * math.sin(a))
        along = QPointF(-math.sin(a), -math.cos(a))
        out = QPointF(math.cos(a), -math.sin(a))
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawPolygon(QPolygonF([tip + along * 7.0, tip + out * 5.0 - along * 1.5,
                                 tip - out * 5.0 - along * 1.5]))
    p.end()
    return QIcon(pm)


class RadioList(QTreeWidget):
    """The Radio tab's stations: star, name, country, bitrate and, when the
    pane is wide enough to spare the room, the genres (a row's tip has them
    either way)."""
    GENRES_COL, GENRES_FROM = 4, 430            # the column, and the width it shows from

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setColumnHidden(self.GENRES_COL, self.viewport().width() < self.GENRES_FROM)


class SetTree(QTreeWidget):
    """A folder of sets as a tree with tri-state checkboxes: every subfolder
    of `root` is a node, its files are leaves, loose files in the root form
    a node of their own. Ticking a folder ticks every file in it
    (Qt.ItemIsAutoTristate), a mixed folder shows the partial state.

    Ticks survive rescans and launches (QSettings under `key`). A file seen
    for the first time follows its folder when that folder was fully
    ticked; a brand-new folder starts unticked. On the very first launch
    the folder named `first_run_folder` is ticked, or everything when that
    is None or no such folder exists.

    Folders from anywhere on the disk can be listed too (add_folder(), kept
    in the settings; a right-click takes one off the list again): a node
    each, marked with an arrow, their files as they are where they are,
    unticked until ticked.

    With `loops` a column before the names holds a loop sign per file, and
    the tempo its name states (set_tempo() for one found later): a click
    there asks for that file's loop (`loop_clicked`), set_loop() shows what
    became of it.

    Signals: `changed` after any tick, `activated(path)` on a double-click
    on a file, `loop_clicked(path)`."""
    changed = Signal()
    activated = Signal(str)
    loop_clicked = Signal(str)

    LOOP_COL = 1
    LINK_ROLE = Qt.UserRole + 1                 # a listed folder's node: its path
    NODE_ROLE = Qt.UserRole + 2                 # a node's own name, for what stays open
    LOOP_COLORS = {None: QColor(242, 233, 229, 70), "on": QColor(255, 130, 60),
                   "armed": QColor(190, 110, 70), "wait": QColor(255, 205, 120)}
    LOOP_TIPS = {None: "Loop this file on the clock's bar",
                 "on": "Looping: a click stops it on the bar",
                 "armed": "The loop, waiting: it starts with the clock (Shift+N); a click "
                          "lets it go",
                 "wait": "Reading the file and fitting it to the tempo..."}

    def __init__(self, root, exts, settings, key, first_run_folder=None, loops=False):
        super().__init__()
        self.root, self.exts = Path(root), tuple(exts)
        self.settings, self.key = settings, key
        self.first_run_folder = first_run_folder
        self.loops = bool(loops)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(True)
        self.setUniformRowHeights(True)
        self._loading = False
        self._seen = None
        self.total = 0
        self._items = {}                            # path -> its leaf
        self._tempo = {}                            # path -> (bpm, where from), found since
        self._loop = (None, None)                   # (path, state) of the loop's file
        if self.loops:
            self.setColumnCount(2)
            hdr = self.header()
            hdr.setStretchLastSection(False)
            hdr.setMinimumSectionSize(20)
            hdr.setSectionResizeMode(0, QHeaderView.Stretch)
            hdr.setSectionResizeMode(self.LOOP_COL, QHeaderView.Fixed)
            hdr.resizeSection(self.LOOP_COL, 64)
            hdr.moveSection(self.LOOP_COL, 0)       # before the names and their ticks
            self._icons = {k: loop_icon(c) for k, c in self.LOOP_COLORS.items()}
            self.itemClicked.connect(self._on_click)
            # the loop column's tip (a row's own once it has been looped or
            # its tempo found); a name's tip is its path
            self.setToolTip("The sign before a name loops that file on the clock's bar, at "
                            "the clock's tempo; the number is the tempo its name states "
                            "(found from the sound when there is none, once it is looped)")
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemChanged.connect(self._on_changed)
        self.itemDoubleClicked.connect(self._on_double_click)

    # -- names are paths relative to the root, so two sets may share a filename;
    # a file of a listed folder goes by its whole path
    def name(self, path):
        try:
            return Path(path).relative_to(self.root).as_posix()
        except ValueError:
            return Path(path).as_posix()

    # -- folders from elsewhere on the disk
    def folders(self):
        """The listed folders that are still there."""
        return [Path(f) for f in self._setting("folders", []) or [] if f and Path(f).is_dir()]

    def add_folder(self, folder):
        cur = [str(f) for f in self._setting("folders", []) or [] if f]
        if str(Path(folder)) not in cur and Path(folder).resolve() != self.root.resolve():
            self.settings.setValue(f"{self.key}/folders", cur + [str(Path(folder))])
        self.refresh()

    def remove_folder(self, folder):
        cur = [str(f) for f in self._setting("folders", []) or [] if f]
        self.settings.setValue(f"{self.key}/folders", [f for f in cur if f != str(folder)])
        self.refresh()

    def _menu(self, pos):
        item = self.itemAt(pos)
        link = item.data(0, self.LINK_ROLE) if item is not None else None
        if not link:
            return
        menu = QMenu(self)
        act = menu.addAction("Take this folder off the list (its files stay on the disk)")
        if menu.exec(self.viewport().mapToGlobal(pos)) is act:
            self.remove_folder(link)

    # -- the loop column
    def _loop_cell(self, item, state=None):
        path = item.data(0, Qt.UserRole)
        bpm, src = self._tempo.get(path) or (gacha_loop.name_bpm(Path(path).name), "name")
        col = self.LOOP_COL
        item.setIcon(col, self._icons[state])
        item.setText(col, f"{bpm:.0f}" if bpm else "")
        item.setForeground(col, QBrush(self.LOOP_COLORS[state] if state
                                       else QColor(242, 233, 229, 167)))
        f = item.font(col)
        f.setBold(state == "on")
        item.setFont(col, f)
        where = {"name": "its name says", "tag": "the file's tag says",
                 "length": "read off its length and its rhythm"}.get(src, "")
        item.setToolTip(col, self.LOOP_TIPS[state]
                        + (f" \u00b7 {bpm:.1f} bpm, {where}" if bpm
                           else " \u00b7 its tempo is found when it is looped"))

    def set_tempo(self, path, bpm, source):
        """The tempo found for a file (gacha_loop.detect), into its row."""
        self._tempo[str(path)] = (float(bpm), source)
        item = self._items.get(str(path))
        if item is not None and self.loops:
            self._loop_cell(item, self._loop[1] if self._loop[0] == str(path) else None)

    def set_loop(self, path, state):
        """The loop's file and what it is doing ("on", "armed", "wait"),
        or (None, None): one row lit at the most."""
        new = (str(path), state) if path and state else (None, None)
        if new == self._loop or not self.loops:
            return
        old, self._loop = self._loop, new
        if old[0] and old[0] != new[0] and old[0] in self._items:
            self._loop_cell(self._items[old[0]], None)
        if new[0] and new[0] in self._items:
            self._loop_cell(self._items[new[0]], new[1])

    def files_near(self, path):
        """The files of `path`'s folder, in the list's order."""
        item = self._items.get(str(path))
        node = item.parent() if item is not None else None
        if node is None:
            return []
        return [node.child(i).data(0, Qt.UserRole) for i in range(node.childCount())]

    def select(self, path):
        item = self._items.get(str(path))
        if item is not None:
            self.setCurrentItem(item)
            self.scrollToItem(item)

    def _on_click(self, item, col):
        if col == self.LOOP_COL and item.data(0, Qt.UserRole):
            self.loop_clicked.emit(item.data(0, Qt.UserRole))

    def _files(self, folder):
        with os.scandir(folder) as it:                # no stat per file: a folder may hold thousands
            names = [e.name for e in it
                     if e.name.lower().endswith(self.exts) and e.is_file()]
        return [folder / n for n in sorted(names, key=str.lower)]

    def _leaves(self):
        out = []

        def walk(item):
            for i in range(item.childCount()):
                c = item.child(i)
                if c.childCount():
                    walk(c)
                else:
                    out.append(c)
        walk(self.invisibleRootItem())
        return out

    def checked(self):
        """Absolute paths of the ticked files, in tree order."""
        return [c.data(0, Qt.UserRole) for c in self._leaves()
                if c.checkState(0) == Qt.Checked]

    def checked_names(self):
        return [self.name(p) for p in self.checked()]

    def _setting(self, name, default):
        v = self.settings.value(f"{self.key}/{name}", default)
        if isinstance(v, str):
            v = [v]
        return v

    def restore(self):
        """The ticks from the settings again, as at the first refresh (a
        set loaded)."""
        self._seen = None
        self.refresh()

    def refresh(self):
        if self._loading:
            return
        if self._seen is not None:                    # a rescan: keep our own state
            checked, seen, first_run = set(self.checked_names()), self._seen, False
        else:                                         # first refresh: from settings
            saved = self._setting("checked", None)
            seen = set(self._setting("seen", []) or [])
            first_run = saved is None
            checked = set() if first_run else set(saved)

        open_nodes = {self.topLevelItem(i).data(0, self.NODE_ROLE)
                      for i in range(self.topLevelItemCount())
                      if self.topLevelItem(i).isExpanded()}
        self._loading = True
        self.clear()
        self._items = {}
        self.root.mkdir(exist_ok=True)
        folders = sorted((p for p in self.root.iterdir()
                          if p.is_dir() and not p.name.startswith(".")),
                         key=lambda p: p.name.lower())
        groups = [(f.name, self._files(f), None) for f in folders]
        loose = self._files(self.root)
        if loose:
            groups.append(("(loose files)", loose, None))
        for f in self.folders():                      # listed from elsewhere on the disk
            try:
                groups.append((f"{f.name} \u2197", self._files(f), str(f)))
            except OSError:
                pass
        groups = [(l, f, link) for l, f, link in groups if f]
        has_first = any(l == self.first_run_folder for l, _f, _k in groups)

        # the rows are made off the tree and handed over a folder at a time:
        # put in one by one, ten thousand files took seconds
        nodes = []
        leaf = Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable
        idle = self._icons[None] if self.loops else None
        for label, files, link in groups:
            node = QTreeWidgetItem([f"{label}  ({len(files)})"])
            node.setFlags(leaf | Qt.ItemIsAutoTristate)
            node.setData(0, Qt.UserRole, "")
            node.setData(0, self.NODE_ROLE, link or label)
            if link:
                node.setData(0, self.LINK_ROLE, link)
                node.setToolTip(0, f"{link}\nA folder listed from elsewhere on the disk; "
                                   "right-click to take it off the list")
                names = [f.as_posix() for f in files]
            else:
                names = [self.name(f) for f in files]
            old = [n for n in names if n in seen]
            if link:                                  # its files are ticked one by one
                new_on = False
            elif first_run:
                new_on = (label == self.first_run_folder) or not has_first
            else:
                new_on = bool(old) and all(n in checked for n in old)
            kids = []
            for f, n in zip(files, names):
                path = str(f)
                it = QTreeWidgetItem([f.name])
                it.setFlags(leaf)
                it.setData(0, Qt.UserRole, path)
                it.setToolTip(0, path)
                on = (n in checked) if (link or n in seen) else new_on
                it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
                self._items[path] = it
                if self.loops:                        # the plain cell: the sign, the name's tempo
                    it.setIcon(self.LOOP_COL, idle)
                    bpm = self._tempo.get(path) or gacha_loop.name_bpm(f.name)
                    if bpm:
                        it.setText(self.LOOP_COL, f"{bpm[0] if isinstance(bpm, tuple) else bpm:.0f}")
                kids.append(it)
            node.addChildren(kids)
            nodes.append(node)
        self.setUpdatesEnabled(False)
        self.addTopLevelItems(nodes)
        for node in nodes:
            node.setExpanded(node.data(0, self.NODE_ROLE) in open_nodes)
        self.setUpdatesEnabled(True)
        if self.loops and self._loop[0] in self._items:   # the loop's own row, as it was
            self._loop_cell(self._items[self._loop[0]], self._loop[1])
        # the root's own files are remembered as seen; a listed folder's are
        # not (thousands of names, and they never follow their folder's tick)
        self._seen = {self.name(f) for _, fs, link in groups for f in fs if not link}
        self.total = sum(len(fs) for _, fs, _k in groups)
        self.settings.setValue(f"{self.key}/seen", sorted(self._seen))
        self._loading = False
        self._on_changed()

    def _on_changed(self, *_):
        if self._loading:
            return
        self.settings.setValue(f"{self.key}/checked", self.checked_names())
        self.changed.emit()

    def _on_double_click(self, item, _col=0):
        if item.data(0, Qt.UserRole):              # files only, not folders
            self.activated.emit(item.data(0, Qt.UserRole))


class StreamPlayer(QObject):
    """A song through the app's own audio stream (LiveAudio.song), with the
    QMediaPlayer face the window uses: the same methods and signals. `la_fn`
    returns the running LiveAudio or None."""

    positionChanged = Signal(int)
    durationChanged = Signal(int)
    playbackStateChanged = Signal(object)
    mediaStatusChanged = Signal(object)

    def __init__(self, la_fn, parent=None):
        super().__init__(parent)
        self._la_fn = la_fn
        self._src = QUrl()
        self._state = QMediaPlayer.StoppedState
        self._loaded = False
        self._pending_play = False
        self._error = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)

    def _song(self):
        la = self._la_fn()
        return la.song if la is not None else None

    def _set_state(self, st):
        if st != self._state:
            self._state = st
            self.playbackStateChanged.emit(st)

    def setSource(self, url):
        self._src = url
        self._loaded, self._error = False, None
        song = self._song()
        if song is not None:
            song.load(url.toLocalFile(), play=False)
            self.mediaStatusChanged.emit(QMediaPlayer.LoadingMedia)

    def source(self):
        return self._src

    def play(self):
        """Playing is reported when the sound actually starts: a song still
        loading plays as soon as it is ready, and the state (which starts
        the visuals) follows in _tick, so picture and sound begin together."""
        song = self._song()
        if song is None:
            return
        song.play()
        if song.loaded:
            self._set_state(QMediaPlayer.PlayingState)
        else:
            self._pending_play = True

    def pause(self):
        song = self._song()
        if song is not None:
            song.pause()
        self._pending_play = False
        self._set_state(QMediaPlayer.PausedState)

    def stop(self):
        song = self._song()
        if song is not None:
            song.stop()
        self._pending_play = False
        self._set_state(QMediaPlayer.StoppedState)

    def setPosition(self, ms):
        song = self._song()
        if song is not None:
            song.seek_ms(ms)
            self.positionChanged.emit(int(ms))

    def position(self):
        """Where the listener is: frames handed to the device, minus the
        output buffer not yet heard, so the picture follows the sound."""
        la = self._la_fn()
        if la is None:
            return 0
        return max(0, int(la.song.position_ms() - la.out_latency_ms))

    def duration(self):
        song = self._song()
        return int(song.duration_ms()) if song is not None else 0

    def playbackState(self):
        return self._state

    def _tick(self):
        song = self._song()
        if song is None:                          # the stream went away
            if self._state != QMediaPlayer.StoppedState:
                self._set_state(QMediaPlayer.StoppedState)
            return
        if song.error and song.error != self._error:
            self._error = song.error
            self.mediaStatusChanged.emit(QMediaPlayer.InvalidMedia)
            self._set_state(QMediaPlayer.StoppedState)
            return
        if song.loaded and not self._loaded:
            self._loaded = True
            self.durationChanged.emit(self.duration())
            self.mediaStatusChanged.emit(QMediaPlayer.LoadedMedia)
        if self._pending_play and song.state == "playing":
            self._pending_play = False
            self._set_state(QMediaPlayer.PlayingState)   # the sound has started
        if self._state == QMediaPlayer.PlayingState:
            self.positionChanged.emit(self.position())
            if song.ended:
                self._set_state(QMediaPlayer.StoppedState)
                self.mediaStatusChanged.emit(QMediaPlayer.EndOfMedia)


class ReplayPlayer(QObject):
    """A recording of the performance listened to again, with the face the
    window's player bar uses. It goes through the app's audio stream but
    round the mix (LiveAudio.replay, gacha_showrec.Replay): added past the
    racks, the inserts and the limiter, under the main volume alone, so
    the master is heard as it was recorded. `parts`: the master, or the
    buses to sum (gacha_showrec.PARTS).

    Every order to the engine carries a count of its own (`_tag`), which
    the engine's state gives back: a state with another count is older
    than what was last asked and is not read (the engine answers from a
    snapshot some milliseconds old)."""

    positionChanged = Signal(int)
    durationChanged = Signal(int)
    playbackStateChanged = Signal(object)
    mediaStatusChanged = Signal(object)

    def __init__(self, la_fn, parent=None):
        super().__init__(parent)
        self._la_fn = la_fn
        self._la = None                           # the stream it was asked of
        self.folder, self.parts = None, ()
        self.error = None
        self.starved = 0                          # blocks the engine's reader was late for
        self._tag = 0
        self._state = QMediaPlayer.StoppedState
        self._loaded = False
        self._dur = self._pos = 0
        self._pending_play = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def _next(self):
        self._tag += 1
        return self._tag

    def _set_state(self, st):
        if st != self._state:
            self._state = st
            self.playbackStateChanged.emit(st)

    def _fresh(self, la):
        """The engine's state when it is the answer to the last order."""
        if la is None or la is not self._la or self.folder is None:
            return None
        st = la.replay.state()
        if isinstance(st, dict) and st.get("tag") == self._tag and st.get("folder") == self.folder:
            return st
        return None

    def setRecording(self, folder, parts, ms=0):
        self.folder, self.parts = str(folder), tuple(parts)
        self.error, self._loaded, self._pending_play = None, False, False
        self._dur, self._pos, self.starved = 0, int(ms), 0
        la = self._la = self._la_fn()
        if la is not None:
            la.replay.open(self.folder, self.parts, float(ms), False, self._next())
            self.mediaStatusChanged.emit(QMediaPlayer.LoadingMedia)
            self._timer.start(50)

    def setParts(self, parts):
        """Other parts of the same recording, from where it is."""
        self.parts = tuple(parts)
        la = self._la_fn()
        if la is not None and la is self._la and self.folder is not None:
            self.error = None
            la.replay.set_parts(self.parts, self._next())

    def close(self):
        """Nothing loaded, and the engine's hold on the files let go when
        this returns (a folder about to be deleted)."""
        self._timer.stop()
        had, self.folder, self.parts = self.folder, None, ()
        self._loaded = self._pending_play = False
        self._set_state(QMediaPlayer.StoppedState)
        la = self._la_fn()
        if had is not None and la is not None and la is self._la:
            la.replay.close()

    def source(self):
        return QUrl.fromLocalFile(self.folder) if self.folder else QUrl()

    def play(self):
        la = self._la_fn()
        if la is None or self.folder is None:
            return
        if la is not self._la:                    # another stream since: asked of it, where it was
            self._la, self._loaded = la, False
            la.replay.open(self.folder, self.parts, float(self._pos), True, self._next())
            self._pending_play = True
            self._timer.start(50)
            return
        la.replay.play(self._next())
        if self._loaded:
            self._set_state(QMediaPlayer.PlayingState)
        else:
            self._pending_play = True             # said when the sound starts (_tick)

    def pause(self):
        la = self._la_fn()
        if la is not None and la is self._la and self.folder is not None:
            self.position()                       # where it was, kept
            la.replay.pause(self._next())
        self._pending_play = False
        self._set_state(QMediaPlayer.PausedState)

    def stop(self):
        la = self._la_fn()
        if la is not None and la is self._la and self.folder is not None:
            la.replay.stop(self._next())
        self._pending_play = False
        self._pos = 0
        self._set_state(QMediaPlayer.StoppedState)
        if self.folder is not None:
            self.positionChanged.emit(0)

    def setPosition(self, ms):
        la = self._la_fn()
        if la is not None and la is self._la and self.folder is not None:
            la.replay.seek_ms(float(ms), self._next())
        self._pos = int(ms)
        self.positionChanged.emit(int(ms))

    def position(self):
        """Where the listener is; what was last asked for until the engine
        answers it."""
        la = self._la_fn()
        st = self._fresh(la)
        if st is not None:
            ms = st["pos_ms"]
            if st["status"] == "playing":         # written, minus what is not yet heard
                ms = max(0.0, ms - la.out_latency_ms)
            self._pos = int(ms)
        return self._pos

    def duration(self):
        return self._dur

    def playbackState(self):
        return self._state

    def _tick(self):
        if self.folder is None:
            return
        la = self._la_fn()
        if la is None or la is not self._la:      # the stream closed, or another one: the
            self._loaded = self._pending_play = False   # engine's player went with it
            self._set_state(QMediaPlayer.StoppedState)
            return
        st = self._fresh(la)
        if st is None:
            return
        if st["error"]:
            if st["error"] != self.error:
                self.error, self._pending_play = st["error"], False
                self.mediaStatusChanged.emit(QMediaPlayer.InvalidMedia)
                self._set_state(QMediaPlayer.StoppedState)
            return
        self.starved = int(st["starved"] or 0)
        if st["loaded"]:
            dur, first = int(st["dur_ms"]), not self._loaded
            if first or dur != self._dur:
                self._loaded, self._dur = True, dur
                self.durationChanged.emit(dur)
                if first:
                    self.mediaStatusChanged.emit(QMediaPlayer.LoadedMedia)
        if self._pending_play and st["status"] == "playing":
            self._pending_play = False
            self._set_state(QMediaPlayer.PlayingState)       # the sound has started
        if self._state == QMediaPlayer.PlayingState:
            self.positionChanged.emit(self.position())
            if st["ended"]:
                self._set_state(QMediaPlayer.StoppedState)
                self.mediaStatusChanged.emit(QMediaPlayer.EndOfMedia)


class AppPlayer(QObject):
    """The window's one player: Qt's media player when the app has no audio
    stream open, the stream (racks, stems, F1-F4) when it has. The backend
    is chosen when a source is set; the signals of whichever is active are
    relayed under one name.

    A recording of the performance (setRecording) is another matter than a
    song: with the stream open it plays round the mix (ReplayPlayer), its
    master or a sum of its buses; without one, Qt plays one file of it.
    `recording` is its (folder, parts) while it is what the player holds,
    None for a song."""

    positionChanged = Signal(int)
    durationChanged = Signal(int)
    playbackStateChanged = Signal(object)
    mediaStatusChanged = Signal(object)

    def __init__(self, la_fn, parent=None):
        super().__init__(parent)
        self._la_fn = la_fn
        self.qt = QMediaPlayer()
        self.stream = StreamPlayer(la_fn, self)
        self.replay = ReplayPlayer(la_fn, self)
        self.active = self.qt
        self.recording = None
        self._qt_seek = None                      # Qt: where to start once the file is loaded
        for backend in (self.qt, self.stream, self.replay):
            backend.positionChanged.connect(lambda v, b=backend: self._relay(b, self.positionChanged, v))
            backend.durationChanged.connect(lambda v, b=backend: self._relay(b, self.durationChanged, v))
            backend.playbackStateChanged.connect(lambda v, b=backend: self._relay(b, self.playbackStateChanged, v))
            backend.mediaStatusChanged.connect(lambda v, b=backend: self._relay(b, self.mediaStatusChanged, v))
        self.qt.mediaStatusChanged.connect(self._qt_status)

    def _relay(self, backend, sig, value):
        if backend is self.active:
            sig.emit(value)

    @property
    def streaming(self):
        return self.active is self.stream

    @property
    def replaying(self):
        """A recording of the performance is what the player holds."""
        return self.recording is not None

    @property
    def on_stream(self):
        """What it holds plays through the app's audio stream."""
        return self.active is not self.qt

    def setAudioOutput(self, out):
        self.qt.setAudioOutput(out)

    def _switch(self, want):
        if want is not self.active:
            self.active.stop()
            self.active = want
            self.playbackStateChanged.emit(QMediaPlayer.StoppedState)

    def setSource(self, url):
        if self.recording is not None:            # a song takes the player: the recording let go
            self.recording = None
            self.replay.close()
        self._qt_seek = None
        self._switch(self.stream if self._la_fn() is not None else self.qt)
        self.active.setSource(url)

    @staticmethod
    def _qt_file(folder, parts):
        """Qt plays one file: the master, or the first of the buses."""
        return str(Path(folder) / gacha_showrec.part_file(parts[0] if parts else gacha_showrec.MASTER))

    def setRecording(self, folder, parts, ms=0):
        """A recording's folder and the parts of it to hear, from `ms`."""
        self.recording = (str(folder), tuple(parts))
        self._qt_seek = None
        if self._la_fn() is not None:
            self._switch(self.replay)
            self.replay.setRecording(folder, parts, ms)
        else:
            self.replay.close()
            self._switch(self.qt)
            self._qt_seek = int(ms) or None
            self.qt.setSource(QUrl.fromLocalFile(self._qt_file(folder, parts)))

    def setParts(self, parts):
        """Other parts of the recording it holds, from where it is."""
        if self.recording is None:
            return
        folder = self.recording[0]
        self.recording = (folder, tuple(parts))
        if self.active is self.replay:
            self.replay.setParts(parts)
        elif self._qt_file(folder, parts) != self.qt.source().toLocalFile():
            playing = self.qt.playbackState() == QMediaPlayer.PlayingState
            self.setRecording(folder, parts, self.qt.position())
            if playing:
                self.qt.play()

    def closeRecording(self):
        """The recording it holds let go, its files free when this returns."""
        if self.recording is None:
            return
        self.recording = None
        self._qt_seek = None
        self.active.stop()
        self.replay.close()
        if self.active is self.qt:
            self.qt.setSource(QUrl())

    def _qt_status(self, status):
        if self._qt_seek is not None and status in (QMediaPlayer.LoadedMedia,
                                                    QMediaPlayer.BufferedMedia):
            ms, self._qt_seek = self._qt_seek, None
            self.qt.setPosition(ms)

    def source(self):
        return self.active.source()

    def play(self):
        self.active.play()

    def pause(self):
        self.active.pause()

    def stop(self):
        self.active.stop()

    def setPosition(self, ms):
        self.active.setPosition(ms)

    def position(self):
        return self.active.position()

    def duration(self):
        return self.active.duration()

    def playbackState(self):
        return self.active.playbackState()


class AfxSpin(QDoubleSpinBox):
    """A rack knob of the AudioFX grid. While an auto fx move is on it
    (the audio engine runs the moves, LiveAudio.move_values) it shows the
    move's amount, lit, instead of its own value; the value itself never
    changes, so the rack, the MIDI map, the scenes, the macros and the
    LFOs keep reading the setting. Clicked into, it shows its own value
    again for editing."""

    _shown = None                     # a class default: Qt asks for the text while building

    def textFromValue(self, v):
        if self._shown is not None:
            return self.locale().toString(float(self._shown), "f", self.decimals())
        return super().textFromValue(v)

    def show_move(self, v):
        """The move's amount (None: none) on display; the edit's text set
        with its signals blocked, so the box never reads it back."""
        if self.hasFocus():
            v = None
        if v is not None:
            v = round(float(v), self.decimals())
        if v == self._shown:
            return
        self._shown = v
        ed = self.lineEdit()
        ed.blockSignals(True)
        ed.setText(self.textFromValue(self.value()))
        ed.blockSignals(False)
        if v is None:
            self.setStyleSheet("")
        else:
            a = 90 + int(140 * min(1.0, abs(v)))
            self.setStyleSheet(f"background: rgba(255, 150, 110, {a});")

    def focusInEvent(self, e):
        if self._shown is not None:
            self.show_move(None)
        self._shown = None
        super().focusInEvent(e)


class AfxPick(QComboBox):
    """A rack cell of the AudioFX grid that is a pick from a list, not an
    amount (gacha_fx.PICKS: the decay echo's time). A menu that answers
    like the grid's knobs (value, setValue, minimum, maximum, valueChanged),
    its value the row picked, so the rack, the MIDI map, the scenes, the
    macros and the LFOs reach it as they do a knob: 0..1 over the list."""

    valueChanged = Signal(float)

    def __init__(self, names):
        super().__init__()
        self.addItems(list(names))
        self.currentIndexChanged.connect(lambda i: self.valueChanged.emit(float(i)))

    def value(self):
        return float(self.currentIndex())

    def setValue(self, v):
        self.setCurrentIndex(max(0, min(self.count() - 1, int(round(float(v))))))

    def minimum(self):
        return 0.0

    def maximum(self):
        return float(self.count() - 1)


class McSpin(QSpinBox):
    """A number cell of the M:C tab. While auto fx m:c holds its knob at
    another value (the audio engine sends it, LiveAudio.mc_values) it shows
    that value, lit, instead of its own; the value itself never changes, so
    what is saved, the MIDI map, the scenes, the macros and the LFOs keep
    reading the setting. Clicked into, it shows its own value again."""

    _shown = None                     # a class default: Qt asks for the text while building

    def textFromValue(self, v):
        if self._shown is not None:
            return str(int(self._shown))
        return super().textFromValue(v)

    def show_move(self, v):
        """The held value (None: none) on display, the edit's text set with
        its signals blocked, so the box never reads it back."""
        if self.hasFocus():
            v = None
        if v is not None:
            v = int(v)
        if v == self._shown:
            return
        self._shown = v
        ed = self.lineEdit()
        ed.blockSignals(True)
        ed.setText(self.prefix() + self.textFromValue(self.value()) + self.suffix())
        ed.blockSignals(False)
        self.setStyleSheet("" if v is None else "background: rgba(255, 150, 110, 200);")

    def focusInEvent(self, e):
        if self._shown is not None:
            self.show_move(None)
        self._shown = None
        super().focusInEvent(e)


class LfoBar(QWidget):
    """An LFO's wave right now: a bar from the middle, right for positive,
    left for negative, lit while the slot is on."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.value, self.on = 0.0, False
        self.setFixedSize(64, 14)

    def set_value(self, value, on):
        value = max(-1.0, min(1.0, float(value)))
        if (value, on) != (self.value, self.on):
            self.value, self.on = value, on
            self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(28, 11, 9, 117))
        p.drawRoundedRect(QRectF(0, 0, w, h), 4, 4)
        mid = w / 2
        if self.on:
            p.setBrush(QColor(255, 214, 80, 230))
            x = mid * self.value
            p.drawRect(QRectF(min(mid, mid + x), 2, abs(x), h - 4))
        p.setBrush(QColor(242, 233, 229, 120))
        p.drawRect(QRectF(mid - 0.5, 0, 1, h))


class EraeMirror(QWidget):
    """The page the Erae shows, as the app draws it: the surface's last
    frame scaled up, the fingers on it, and the control under the mouse
    named through `hovered`. `surface` is the EraeSurface, or None."""

    hovered = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.surface = None
        self.fingers = {}                # (zone, fid) -> (x, y, z)
        self.setMinimumSize(ERAE_W * 7, ERAE_H * 7)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.update)
        self._timer.start(100)
        self._bound = None

    def _geometry(self):
        cell = min(self.width() / ERAE_W, (self.height() - 18) / ERAE_H)
        x0 = (self.width() - cell * ERAE_W) / 2
        y0 = 18 + (self.height() - 18 - cell * ERAE_H) / 2
        return cell, x0, y0

    def _on_finger(self, zone, code, fid, x, y, z):
        if code == 2:
            self.fingers.pop((zone, fid), None)
        else:
            self.fingers[(zone, fid)] = (x, y, z)

    def _bind(self):
        surf = self.surface
        if surf is self._bound:
            return
        if self._bound is not None:
            try:
                self._bound.finger.disconnect(self._on_finger)
            except (RuntimeError, TypeError):
                pass
        if surf is not None:
            surf.finger.connect(self._on_finger)
        self._bound = surf
        self.fingers.clear()

    def paintEvent(self, _event):
        self._bind()
        surf = self.surface
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(12, 10, 10))
        cell, x0, y0 = self._geometry()
        frame = surf.last_frame() if surf is not None else None
        zone = surf.active_zone() if surf is not None else None
        if frame is None:
            p.setPen(QColor(242, 233, 229, 110))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "no page" if surf is not None else "surface off")
            return
        for row, cells in enumerate(frame):
            yy = y0 + (ERAE_H - 1 - row) * cell
            for col, (r, g, b) in enumerate(cells):
                if (r, g, b) == (0, 0, 0):
                    c = QColor(22, 20, 20)
                else:                    # the LEDs read brighter than their numbers
                    c = QColor(*(int(255 * (v / 127.0) ** 0.6) for v in (r, g, b)))
                p.fillRect(QRectF(x0 + col * cell + 0.5, yy + 0.5, cell - 1, cell - 1), c)
        p.setPen(QPen(QColor(255, 255, 255, 220), 2))
        p.setBrush(Qt.NoBrush)
        for (z, _fid), (fx, fy, fz) in self.fingers.items():
            if z != zone:
                continue
            r = cell * (0.6 + 2.0 * min(1.0, fz / 0.25))
            p.drawEllipse(QPointF(x0 + fx * cell, y0 + (ERAE_H - fy) * cell), r, r)
        pg = surf.active_page()
        if pg is not None:
            p.setPen(QColor(242, 233, 229, 160))
            p.drawText(QRectF(x0, 0, cell * ERAE_W, 16), Qt.AlignLeft | Qt.AlignVCenter,
                       f"N{surf.active + 1}  {pg.title}")

    def mouseMoveEvent(self, event):
        surf = self.surface
        pg = surf.active_page() if surf is not None else None
        if pg is None:
            self.hovered.emit("")
            return
        cell, x0, y0 = self._geometry()
        pos = event.position()
        fx = (pos.x() - x0) / cell
        fy = ERAE_H - (pos.y() - y0) / cell
        wd = pg.widget_at(fx, fy)
        self.hovered.emit("" if wd is None else f"{wd.label}: " + ", ".join(wd.idents()))


class PerfMeter(QWidget):
    """The section at a glance, big enough to read from the pedals: what
    plays (kind, root, tempo) in large type, and the loop's bars as a row of
    cells, the current one lit with a sweep running through it over the
    bar, four beat dots under each, a mark after every phrase, and the
    sub bass's note in the bars that have one (the MIDI out's root notes
    play the same). A held repeat draws its window over the cells in
    yellow, the cell's own playhead inside it and a chevron for the
    direction, while the sweep underneath goes on showing the transport
    the loop will come back to."""

    ACCENT = QColor(212, 48, 30, 230)
    REPEAT = QColor(255, 214, 80, 70)
    REPEAT_EDGE = QColor(255, 214, 80, 240)
    SWEEP = QColor(255, 130, 90, 170)
    PASSED = QColor(134, 28, 20, 110)
    IDLE = QColor(28, 11, 9, 117)
    TEXT = QColor(242, 233, 229)
    DIM = QColor(242, 233, 229, 110)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.title = "no section"
        self.bars = 8
        self.pos = None                  # bars into the loop (float), None = nothing plays
        self.repeat = None               # (start, length, backwards, heard), in bars
        self.notes = {}                  # bar -> the sub's note name ("G"), the bars with one
        self.setMinimumHeight(132)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_state(self, title, bars=None, pos=None, repeat=None, notes=None):
        """`title` the big line; `bars` the loop's length; `pos` the
        position in bars (0 <= pos < bars), or None while nothing plays;
        `repeat` a held repeat's window as (start, length, backwards,
        heard), start and heard in bars into the loop, length in bars;
        `notes` the sub bass's note name per bar ({bar: "G"}), the bars
        without one left out."""
        bars = self.bars if bars is None else max(1, int(bars))
        notes = {int(b): str(nm) for b, nm in (notes or {}).items()}
        if (title, bars, pos, repeat, notes) == (self.title, self.bars, self.pos, self.repeat,
                                                self.notes):
            return
        self.title, self.bars, self.pos, self.repeat, self.notes = title, bars, pos, repeat, notes
        self.update()

    def _x(self, b, cw, gap, end=False):
        """The x of bar position `b` (bars into the loop); `end` for the
        end of a span, so a whole bar ends at its own cell's right edge."""
        i = int(b)
        f = b - i
        if end and f == 0.0 and i > 0:
            i, f = i - 1, 1.0
        return i * (cw + gap) + cw * f

    def _paint_repeat(self, p, cw, gap, top, ch):
        """The repeat's window over the cells (two pieces round the loop's
        end), the playhead in it, a chevron for the direction."""
        start, length, rev, heard = self.repeat
        n = self.bars
        end = start + length
        spans = [(start, min(end, n))]
        if end > n:
            spans.append((0.0, end - n))
        p.setPen(QPen(self.REPEAT_EDGE, 2))
        p.setBrush(self.REPEAT)
        for a, b in spans:
            x0, x1 = self._x(a, cw, gap), self._x(b, cw, gap, end=True)
            p.drawRoundedRect(QRectF(x0, top - 4, max(4.0, x1 - x0), ch + 8), 5, 5)
        # the chevron at the leading edge: where the cell runs towards
        a, b = spans[0] if not rev else spans[-1]
        x0, x1 = self._x(a, cw, gap), self._x(b, cw, gap, end=True)
        s = min(10.0, max(4.0, (x1 - x0) / 3))
        cy = top - 4 + s
        xe = x1 - 3 if not rev else x0 + 3
        d = -s if not rev else s
        p.setPen(Qt.NoPen)
        p.setBrush(self.REPEAT_EDGE)
        p.drawPolygon(QPolygonF([QPointF(xe, cy), QPointF(xe + d, cy - s),
                                 QPointF(xe + d, cy + s)]))
        if heard is not None:                      # the cell's own playhead, white
            xh = self._x(heard % n, cw, gap)
            p.setBrush(self.TEXT)
            p.drawRect(QRectF(xh - 1.5, top - 4, 3, ch + 8))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        f = p.font()
        f.setPixelSize(20)
        f.setBold(True)
        p.setFont(f)
        p.setPen(self.TEXT if self.pos is not None else self.DIM)
        p.drawText(QRectF(2, 0, w - 4, 40), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        n = self.bars
        gap, top = 6.0, 48.0
        ch = h - top - 6
        cw = (w - gap * (n - 1)) / n
        cur = None if self.pos is None else int(self.pos) % n
        frac = 0.0 if self.pos is None else self.pos - int(self.pos)
        num = QFont(f)
        num.setPixelSize(max(12, int(ch * 0.5)))
        note_f = QFont(f)                             # the sub's note, under the number
        note_f.setPixelSize(max(10, int(ch * 0.2)))
        band = max(14.0, ch * 0.22) if self.notes else 0.0
        for i in range(n):
            x = i * (cw + gap)
            r = QRectF(x, top, cw, ch)
            p.setPen(Qt.NoPen)
            if i == cur:
                p.setBrush(self.ACCENT)
            elif cur is not None and i < cur:
                p.setBrush(self.PASSED)
            else:
                p.setBrush(self.IDLE)
            p.drawRoundedRect(r, 8, 8)
            if i == cur and frac > 0:                 # the sweep through the bar
                p.setBrush(self.SWEEP)
                p.drawRoundedRect(QRectF(x, top, max(8.0, cw * frac), ch), 8, 8)
            p.setFont(num)
            p.setPen(self.TEXT if i == cur else self.DIM)
            p.drawText(QRectF(x, top, cw, ch - 10 - band), Qt.AlignCenter, str(i + 1))
            if i in self.notes:                       # the sub's note that bar
                p.setFont(note_f)
                p.drawText(QRectF(x, top + ch - 12 - band, cw, band), Qt.AlignCenter,
                           self.notes[i])
            p.setPen(Qt.NoPen)
            for b in range(4):                        # the beats of the bar
                lit = i == cur and frac * 4 >= b
                p.setBrush(self.TEXT if lit else QColor(242, 233, 229, 50))
                cx = x + cw * (b + 0.5) / 4
                p.drawEllipse(QRectF(cx - 3, top + ch - 10, 6, 6))
            if (i + 1) % PHRASE_BARS == 0 and i + 1 < n:   # the phrase's end
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(255, 120, 90, 220))
                p.drawRect(QRectF(x + cw + gap / 2 - 1, top - 6, 2, ch + 12))
        if self.repeat is not None and self.pos is not None:
            self._paint_repeat(p, cw, gap, top, ch)
        p.end()


MIX_MARKS_DB = (0, -6, -12, -24, -48)     # the lines of a mixer fader's scale


def mix_pos(gain):
    """Where a gain, or a meter's level, sits on a mixer fader's travel
    (0..1): its square root, so unity is the top, -12 dB half way up and
    -24 dB a quarter; the racks', the inputs' and the radio's own taper."""
    return math.sqrt(gain) if 0.0 < gain < 1.0 else 0.0 if gain <= 0.0 else 1.0


def mix_db(pos):
    """A fader's place as text, in dB under unity."""
    return "-∞" if pos <= 0.0005 else f"{40.0 * math.log10(pos):.1f}"


class MixFader(QWidget):
    """A mixer strip's fader, made for a finger, with the strip's level
    meter behind its cap. The whole well is the handle: press anywhere in
    it and drag, the cap moves with the finger from where it was, never
    jumping to the touch (a fader touched by mistake keeps its level). It
    takes touch points of its own, so two faders move under two fingers;
    the mouse drags the same way, Shift for a quarter of the travel, and
    the wheel steps it by a hundredth. `moved` says where the hand put it
    (0..1); set_pos() places it from outside without a word. The meter and
    the cap share one scale (mix_pos): the lines are MIX_MARKS_DB, a cap
    on a line lets that much through, a meter at a line reads that level.
    The meter's bar is the peak the engine holds and lets fall; the line
    above it the highest of the last second and a half, red once it has
    reached full scale."""

    moved = Signal(float)
    released = Signal()                    # the hand let go

    CAP_H = 26.0                           # the cap's height
    PAD = 4.0
    HOLD_S = 1.5
    WELL = QColor(28, 11, 9, 150)
    BED = QColor(0, 0, 0, 70)
    MARK = QColor(242, 233, 229, 70)
    ZONES = ((0.0, 0.5, QColor(242, 233, 229, 190)),                    # up to -12 dB
             (0.5, 10.0 ** (-3.0 / 40.0), QColor(255, 214, 80, 235)),   # up to -3 dB
             (10.0 ** (-3.0 / 40.0), 1.0, QColor(255, 84, 56, 245)))    # the top
    HOLD = QColor(242, 233, 229, 230)
    OVER = QColor(255, 60, 40)
    CAP = QColor(242, 233, 229, 46)
    CAP_EDGE = QColor(242, 233, 229, 200)
    CAP_HELD = QColor(255, 120, 60, 150)
    CAP_HELD_EDGE = QColor(255, 210, 170, 250)
    CAP_LINE = QColor(242, 233, 229, 235)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pos = 1.0
        self.level = 0.0                   # the meter's bar and its hold line, as places (mix_pos)
        self.hold = 0.0
        self.held = False                  # under a finger or the mouse button
        self._grab = None                  # (y at the press or the last stop, pos there)
        self._touch = None                 # the touch point that has it
        self._fine = False                 # Shift held under the mouse: a quarter of the travel
        self._hold_t = 0.0
        self._shown = None                 # the meter as last painted, in pixels
        self.setAttribute(Qt.WA_AcceptTouchEvents)
        self.setFocusPolicy(Qt.NoFocus)    # the keys stay the show's
        self.setMinimumSize(40, 96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # ---- geometry: the cap's centre travels between these two
    def _span(self):
        half = self.CAP_H / 2.0 + self.PAD
        return half, max(half + 1.0, self.height() - half)

    def _meter_x(self):
        mw = max(8.0, self.width() * 0.26)
        return (self.width() - mw) / 2.0, mw

    # ---- from outside
    def set_pos(self, pos):
        pos = max(0.0, min(1.0, float(pos)))
        if pos != self.pos:
            self.pos = pos
            self.update()

    def set_level(self, amp, now):
        """The meter: `amp` the peak as the engine has it (1 = full scale)."""
        lv = mix_pos(amp)
        if lv >= self.hold:
            self.hold, self._hold_t = lv, now
        elif now - self._hold_t > self.HOLD_S:
            self.hold = lv
        self.level = lv
        top, bot = self._span()
        shown = (round(lv * (bot - top)), round(self.hold * (bot - top)))
        if shown != self._shown:
            self._shown = shown
            x, w = self._meter_x()
            self.update(int(x) - 1, 0, int(w) + 3, self.height())

    # ---- the hand
    def _press(self, y):
        self._grab = (y, self.pos)
        self.held = True
        self.update()

    def _drag(self, y, fine=False):
        if self._grab is None:
            return
        y0, p0 = self._grab
        top, bot = self._span()
        want = p0 + (y0 - y) / (bot - top) * (0.25 if fine else 1.0)
        pos = max(0.0, min(1.0, want))
        if pos != want:                    # at an end: it leaves the end as the hand turns back
            self._grab = (y, pos)
        pos = self._settle(pos, bot - top)
        if pos != self.pos:
            self.pos = pos
            self.update()
            self.moved.emit(pos)

    def _settle(self, pos, travel):
        """Where a drag to `pos` lands (`travel` the cap's way in pixels):
        there. A fader with a place to rest at overrides it (EqFader)."""
        return pos

    def _release(self):
        self._grab, self._touch = None, None
        if self.held:
            self.held = False
            self.update()
            self.released.emit()

    def rest(self):
        """The meter at nothing, its hold line gone: nobody is measuring."""
        if self.level or self.hold:
            self.level, self.hold, self._shown = 0.0, 0.0, None
            self.update()

    def event(self, e):
        t = e.type()
        if t == QEvent.TouchBegin:
            pts = e.points()
            if pts and self.isEnabled() and self._grab is None:
                self._touch = pts[0].id()
                self._press(pts[0].position().y())
            e.accept()
            return True
        if t == QEvent.TouchUpdate:
            for pt in e.points():
                if pt.id() == self._touch:
                    if pt.state() == QEventPoint.State.Released:
                        self._release()
                    else:
                        self._drag(pt.position().y())
            e.accept()
            return True
        if t in (QEvent.TouchEnd, QEvent.TouchCancel):
            self._release()
            e.accept()
            return True
        return super().event(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._touch is None:
            self._press(e.position().y())
            e.accept()

    def mouseMoveEvent(self, e):
        if self._grab is not None and self._touch is None:
            fine = bool(e.modifiers() & Qt.ShiftModifier)
            if fine != self._fine:                         # Shift pressed or let go under way:
                self._fine = fine                          # on from where the cap is
                self._grab = (e.position().y(), self.pos)
            self._drag(e.position().y(), fine)
            e.accept()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._touch is None:
            self._fine = False
            self._release()
            e.accept()

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        if steps and self.isEnabled():
            pos = max(0.0, min(1.0, self.pos + 0.01 * steps))
            if pos != self.pos:
                self.pos = pos
                self.update()
                self.moved.emit(pos)
        e.accept()

    def changeEvent(self, e):
        if e.type() == QEvent.EnabledChange:
            self._release()
            self.update()
        super().changeEvent(e)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        live = self.isEnabled()
        top, bot = self._span()
        travel = bot - top
        p.setPen(Qt.NoPen)
        p.setBrush(self.WELL)
        p.drawRoundedRect(QRectF(0, 0, w, h), 8, 8)
        p.setBrush(self.MARK)                              # the scale, on both edges
        for db in MIX_MARKS_DB:
            y = bot - 10.0 ** (db / 40.0) * travel
            p.drawRect(QRectF(3, y - 0.5, 7, 1))
            p.drawRect(QRectF(w - 10, y - 0.5, 7, 1))
        mx, mw = self._meter_x()                           # the meter's bed and its bar
        p.setBrush(self.BED)
        p.drawRoundedRect(QRectF(mx, top, mw, travel), 3, 3)
        if live and self.level > 0.0:
            for lo, hi, colour in self.ZONES:
                if self.level <= lo:
                    break
                y1, y0 = bot - min(self.level, hi) * travel, bot - lo * travel
                p.setBrush(colour)
                p.drawRect(QRectF(mx, y1, mw, y0 - y1))
        if live and self.hold > 0.02:                      # the highest lately
            y = bot - self.hold * travel
            p.setBrush(self.OVER if self.hold >= 1.0 else self.HOLD)
            p.drawRect(QRectF(mx, y - 1, mw, 2))
        y = bot - self.pos * travel                        # the cap, the meter seen through it
        edge = QColor(self.CAP_HELD_EDGE if self.held else self.CAP_EDGE)
        fill = QColor(self.CAP_HELD if self.held else self.CAP)
        line = QColor(self.CAP_LINE)
        if not live:
            for c in (edge, fill, line):
                c.setAlpha(c.alpha() // 4)
        p.setPen(QPen(edge, 1.5))
        p.setBrush(fill)
        p.drawRoundedRect(QRectF(2, y - self.CAP_H / 2.0, w - 4, self.CAP_H), 6, 6)
        p.setPen(Qt.NoPen)
        p.setBrush(line)
        p.drawRect(QRectF(7, y - 1, w - 14, 2))
        p.end()


class EqFader(MixFader):
    """A band of the EQ as a fader: MixFader's hand (a relative drag, its
    own touch points, Shift and the wheel), on a scale with nothing in the
    middle: the cap half way up is flat, the top +EQ_DB dB, the bottom as
    much down. A bar runs from the middle line to the cap, warm above it,
    pale below, so a glance tells boost from cut. A drag that comes
    within DETENT_PX of the middle rests there: flat is a place a finger
    can find. No meter."""

    BOOST = QColor(255, 140, 80, 220)
    CUT = QColor(242, 233, 229, 150)
    MARKS = (-12, -6, 0, 6, 12)
    DETENT_PX = 4.0

    def _settle(self, pos, travel):
        return 0.5 if abs(pos - 0.5) * travel < self.DETENT_PX else pos

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        live = self.isEnabled()
        top, bot = self._span()
        travel = bot - top
        mid = (top + bot) / 2.0
        p.setPen(Qt.NoPen)
        p.setBrush(self.WELL)
        p.drawRoundedRect(QRectF(0, 0, w, h), 8, 8)
        for db in self.MARKS:                              # the scale; the middle line right across
            y = mid - db / (2.0 * EQ_DB) * travel
            p.setBrush(QColor(242, 233, 229, 130) if db == 0 else self.MARK)
            if db == 0:
                p.drawRect(QRectF(3, y - 0.5, w - 6, 1))
            else:
                p.drawRect(QRectF(3, y - 0.5, 7, 1))
                p.drawRect(QRectF(w - 10, y - 0.5, 7, 1))
        mx, mw = self._meter_x()
        p.setBrush(self.BED)
        p.drawRoundedRect(QRectF(mx, top, mw, travel), 3, 3)
        y = bot - self.pos * travel
        if live and abs(y - mid) >= 1.0:                   # the bar: from flat to the cap
            p.setBrush(self.BOOST if y < mid else self.CUT)
            p.drawRect(QRectF(mx, min(y, mid), mw, abs(y - mid)))
        edge = QColor(self.CAP_HELD_EDGE if self.held else self.CAP_EDGE)
        fill = QColor(self.CAP_HELD if self.held else self.CAP)
        line = QColor(self.CAP_LINE)
        if not live:
            for c in (edge, fill, line):
                c.setAlpha(c.alpha() // 4)
        p.setPen(QPen(edge, 1.5))
        p.setBrush(fill)
        p.drawRoundedRect(QRectF(2, y - self.CAP_H / 2.0, w - 4, self.CAP_H), 6, 6)
        p.setPen(Qt.NoPen)
        p.setBrush(line)
        p.drawRect(QRectF(7, y - 1, w - 14, 2))
        p.end()


class MixEqBadge(QWidget):
    """A strip's EQ at a glance, and the way to it: three small bars over
    the fader, low, mid, high, each from the middle line up for a boost
    and down for a cut, nothing while the band is flat. A press on it
    opens the channel's EQ in the Mixer tab's panel (`pressed`); its frame
    is lit while it is the one open."""

    pressed = Signal()
    H = 24

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gains = (0.0,) * len(EQ_BANDS)
        self.selected = False
        self.setFixedHeight(self.H)
        self.setFocusPolicy(Qt.NoFocus)

    def set_gains(self, gains):
        gains = tuple(float(g) for g in gains)
        if gains != self.gains:
            self.gains = gains
            self.update()

    def set_selected(self, on):
        if on != self.selected:
            self.selected = on
            self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.pressed.emit()
            e.accept()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        live = self.isEnabled()
        p.setPen(QPen(QColor(255, 170, 120, 240), 1.5) if self.selected
                 else QPen(QColor(255, 255, 255, 34), 1))
        p.setBrush(QColor(255, 120, 60, 60) if self.selected else MixFader.WELL)
        p.drawRoundedRect(QRectF(0.75, 0.75, w - 1.5, h - 1.5), 6, 6)
        p.setPen(Qt.NoPen)
        mid, reach = h / 2.0, h / 2.0 - 4.0
        p.setBrush(QColor(242, 233, 229, 60 if live else 25))
        p.drawRect(QRectF(6, mid - 0.5, w - 12, 1))
        n = len(self.gains)
        bw = max(4.0, (w - 12) / n * 0.5)
        for i, g in enumerate(self.gains):
            if not live or abs(g) < 0.25:
                continue
            cx = 6 + (w - 12) * (i + 0.5) / n
            bar = max(2.0, math.sqrt(min(1.0, abs(g) / EQ_DB)) * reach)   # a few dB still show
            p.setBrush(EqFader.BOOST if g > 0 else EqFader.CUT)
            p.drawRect(QRectF(cx - bw / 2, mid - bar if g > 0 else mid, bw, bar))
        p.end()


class EqCurve(QWidget):
    """What the EQ does, drawn: the gain over the frequencies, 20 Hz to
    20 kHz on a scale of octaves, +-18 dB, from gacha_fx.eq_response (the
    filters' own curve), with a mark at each band's frequency."""

    F_LO, F_HI, DB = 20.0, 20000.0, 18.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gains = {}
        self._freqs = np.geomspace(self.F_LO, self.F_HI, 120)
        self._curve = np.zeros(len(self._freqs))
        self._stale = False                # the curve is worked out when it is painted,
        self.setMinimumSize(120, 80)       # not each time an LFO moves a band out of sight
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def set_gains(self, gains):
        gains = {k: float(v) for k, v in gains.items()}
        if gains != self.gains:
            self.gains, self._stale = gains, True
            self.update()

    def _x(self, f, w):
        return 6 + (w - 12) * math.log(f / self.F_LO) / math.log(self.F_HI / self.F_LO)

    def paintEvent(self, _event):
        if self._stale:
            self._curve, self._stale = eq_response(self.gains, self._freqs), False
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(Qt.NoPen)
        p.setBrush(MixFader.WELL)
        p.drawRoundedRect(QRectF(0, 0, w, h), 8, 8)
        mid, reach = h / 2.0, h / 2.0 - 14.0
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        for db in (-12, 0, 12):                            # the levels
            y = mid - db / self.DB * reach
            p.setPen(QPen(QColor(242, 233, 229, 110 if db == 0 else 40), 1))
            p.drawLine(QPointF(6, y), QPointF(w - 6, y))
        for _key, _l, _kind, hz, _q in EQ_BANDS:           # the bands' frequencies
            x = self._x(hz, w)
            p.setPen(QPen(QColor(242, 233, 229, 40), 1))
            p.drawLine(QPointF(x, 12), QPointF(x, h - 14))
            p.setPen(QColor(242, 233, 229, 120))
            text = f"{hz / 1000:g}k" if hz >= 1000 else f"{hz:g}"
            p.drawText(QRectF(x - 30, h - 14, 60, 13), Qt.AlignCenter, text)
        pts = [QPointF(self._x(f, w), mid - max(-self.DB, min(self.DB, d)) / self.DB * reach)
               for f, d in zip(self._freqs, self._curve)]
        flat = not np.any(self._curve)
        p.setPen(QPen(QColor(242, 233, 229, 120) if flat else QColor(255, 150, 90, 250), 2.0))
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF(pts))
        p.end()


class MixScale(QWidget):
    """The faders' scale, written once beside a row of strips: the dB of
    MIX_MARKS_DB at the heights of a MixFader's lines. `like` is a fader
    of the row: the scale keeps its place and its height."""

    def __init__(self, like, parent=None):
        super().__init__(parent)
        self.like = like
        self.setFixedWidth(26)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def paintEvent(self, _event):
        f = self.like
        if f.height() <= 0:
            return
        p = QPainter(self)
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(QColor(242, 233, 229, 110))
        y0 = f.mapTo(self.parentWidget(), QPoint(0, 0)).y() - self.y()
        top, bot = f._span()
        for db in MIX_MARKS_DB:
            y = y0 + bot - 10.0 ** (db / 40.0) * (bot - top)
            p.drawText(QRectF(0, y - 8, self.width() - 3, 16), Qt.AlignRight | Qt.AlignVCenter,
                       str(-db))
        p.end()


class MixStrip(QWidget):
    """One strip of the Mixer tab, top to bottom: its name, a slot over
    the fader (a rack's strip has its EQ's bars there, put_top(); the
    others leave it empty, so every fader starts at the same height), the
    fader with the meter in it (MixFader), a row for its switches (M and
    S, or on) and the level in dB. `box` is the strip's column."""

    SWITCH_H = 34                          # a finger's worth

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.name = QLabel(title)
        self.name.setAlignment(Qt.AlignCenter)
        self.name.setStyleSheet("font-size: 13px; font-weight: bold;")
        self.top = QWidget()
        self.top.setFixedHeight(MixEqBadge.H)
        self.fader = MixFader()
        self.switches = QHBoxLayout()
        self.switches.setContentsMargins(0, 0, 0, 0)
        self.switches.setSpacing(3)
        self._blank = QWidget()                            # the row's height while it has no switch
        self._blank.setFixedHeight(self.SWITCH_H)
        self.switches.addWidget(self._blank)
        self.readout = QLabel("")
        self.readout.setAlignment(Qt.AlignCenter)
        self.readout.setProperty("role", "sub")
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(4)
        self.box.addWidget(self.name)
        self.box.addWidget(self.top)
        self.box.addWidget(self.fader, stretch=1)
        self.box.addLayout(self.switches)
        self.box.addWidget(self.readout)

    def put_top(self, widget):
        """A widget into the slot over the fader, in the empty one's place."""
        self.box.replaceWidget(self.top, widget)
        self.top.deleteLater()
        self.top = widget
        return widget

    def add_switch(self, text, tip):
        b = QPushButton(text)
        b.setObjectName("mix")
        b.setCheckable(True)
        b.setFocusPolicy(Qt.NoFocus)
        b.setFixedHeight(self.SWITCH_H)
        b.setMinimumWidth(1)
        b.setToolTip(tip)
        return self.put(b)

    def put(self, widget):
        """A widget into the switches' row, a share of its width."""
        if self._blank is not None:
            self.switches.removeWidget(self._blank)
            self._blank.deleteLater()
            self._blank = None
        self.switches.addWidget(widget, stretch=1)
        return widget


class MixPage(QWidget):
    """The Mixer tab's page: its strips all one width, the widest its
    fullest row has room for, between a finger's width and a roomy one;
    narrower than that the page scrolls sideways."""

    MARGIN, GAP, GROUP_GAP = 8, 4, 14
    SCALE_W = 26
    STRIP_MIN, STRIP_MAX = 46, 92

    def __init__(self, parent=None):
        super().__init__(parent)
        self._strips, self._n, self._fixed, self._w = [], 1, 0, None

    def set_strips(self, strips, widest_row):
        """`widest_row`: the sizes of the groups in the row with the most
        strips (a scale before them, a group gap between and after)."""
        self._strips, self._n = list(strips), max(1, sum(widest_row))
        self._fixed = (2 * self.MARGIN + self.SCALE_W + self.GROUP_GAP * (len(widest_row) + 1)
                       + self.GAP * sum(g - 1 for g in widest_row))
        self._fit()

    def _fit(self):
        if not self._strips:
            return
        w = max(self.STRIP_MIN, min(self.STRIP_MAX, (self.width() - self._fixed) // self._n))
        if w != self._w:
            self._w = w
            for s in self._strips:
                s.setFixedWidth(w)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class DragSpin(QObject):
    """Every number box a fader for a finger: press on one and drag up or
    down, the value follows, the box's whole range over DRAG_PX (300 px)
    so a short swipe is a nudge and a long one the whole travel. A tap or
    a sideways drag is left to the box (the caret, the text selection),
    the drag takes over past a few pixels up or down. One filter on the
    application, so every spinbox has it, touch or mouse (a finger is a
    mouse to a widget that takes no touch events)."""
    DRAG_PX = 300.0                       # the full range over this much travel
    ARM_PX = 8                            # vertical travel before the drag takes over

    def __init__(self, parent=None):
        super().__init__(parent)
        self._box = None                  # the spinbox under the finger
        self._y0 = 0.0
        self._v0 = 0.0
        self._armed = False

    @staticmethod
    def _spin_of(obj):
        if isinstance(obj, QAbstractSpinBox):
            return obj
        if isinstance(obj, QLineEdit) and isinstance(obj.parent(), QAbstractSpinBox):
            return obj.parent()
        return None

    def eventFilter(self, obj, event):
        t = event.type()
        if t == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            box = self._spin_of(obj)
            if event.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
                box = None                 # a Ctrl- or Alt-click: the MIDI learn's, not a drag
            if box is not None and box.isEnabled() and not box.isReadOnly():
                self._box, self._armed = box, False
                self._y0 = event.globalPosition().y()
                self._v0 = float(box.value())
            return False
        if self._box is None:
            return False
        if t == QEvent.MouseMove:
            try:
                dy = self._y0 - event.globalPosition().y()
            except RuntimeError:
                self._box = None
                return False
            if not self._armed:
                if abs(dy) < self.ARM_PX:
                    return False
                self._armed = True
                le = self._box.lineEdit() if hasattr(self._box, "lineEdit") else None
                if le is not None:
                    le.deselect()
            box = self._box
            lo, hi = box.minimum(), box.maximum()
            v = self._v0 + dy / self.DRAG_PX * (hi - lo)
            v = max(lo, min(hi, v))
            if isinstance(box, QDoubleSpinBox):
                box.setValue(round(v, box.decimals()))
            else:
                box.setValue(int(round(v)))
            return True                    # not a text selection
        if t == QEvent.MouseButtonRelease:
            armed, self._box, self._armed = self._armed, None, False
            return armed
        return False


class HoverTabs(QObject):
    """Switch a QTabWidget's page by hovering its tabs: after `delay` ms on
    one tab it becomes current, no click needed. Install with
    HoverTabs(tabwidget). The dwell keeps a sweep across the bar from
    flipping through every page."""

    def __init__(self, tabs, delay=120):
        super().__init__(tabs)
        self.tabs, self.bar = tabs, tabs.tabBar()
        self._idx = -1
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(delay)
        self._timer.timeout.connect(self._fire)
        self.bar.setMouseTracking(True)
        self.bar.installEventFilter(self)

    def eventFilter(self, obj, event):
        t = event.type()
        if t in (QEvent.HoverMove, QEvent.MouseMove):
            idx = self.bar.tabAt(event.position().toPoint())
            if idx != self._idx:
                self._idx = idx
                if idx >= 0 and idx != self.tabs.currentIndex():
                    self._timer.start()
                else:
                    self._timer.stop()
        elif t in (QEvent.HoverLeave, QEvent.Leave):
            self._idx = -1
            self._timer.stop()
        return False

    def _fire(self):
        if 0 <= self._idx < self.tabs.count():
            self.tabs.setCurrentIndex(self._idx)


class RenderWorker(QThread):
    """Writes the job as JSON, runs gacha_engine.py on it in a subprocess and
    streams its log lines."""
    line = Signal(str)
    finished_ok = Signal(bool)

    def __init__(self, job):
        super().__init__()
        self.job = job

    def run(self):
        job_file = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".json",
                                             prefix="gacha_job_",
                                             delete=False) as fh:
                json.dump(self.job, fh)
                job_file = fh.name
            proc = subprocess.Popen(
                [sys.executable, "-u", "-X", "utf8", str(GACHA), job_file],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", **E.NO_WINDOW)
            for ln in proc.stdout:
                self.line.emit(ln.rstrip())
            self.finished_ok.emit(proc.wait() == 0)
        except Exception as e:
            self.line.emit(f"error: {e}")
            self.finished_ok.emit(False)
        finally:
            if job_file:
                Path(job_file).unlink(missing_ok=True)


class Main(QMainWindow):
    vst_params_changed = Signal()               # from the inserts' watch thread
    vst_editor_closed = Signal(str)             # from the engine: a plugin's window closed
    engine_log = Signal(str)                    # the engine process's log lines
    apps_said = Signal(str)                     # from the apps' thread: what was started
    recs_listed = Signal(object)                # from the recordings' thread: the folder, read

    def __init__(self):
        super().__init__()
        measure_menu_arrow()                    # before the first button with a menu is made
        self.setWindowTitle("Gacha")
        self.resize(1050, 640)
        self.worker = None

        # ---------- audio player ----------
        self.audio_out = QAudioOutput()
        self.audio_out.setVolume(1.0)
        # songs play through the app's audio stream when one is open (racks,
        # stems, F1-F4), through Qt otherwise
        self.player = AppPlayer(lambda: self.through if (getattr(self, "through", None)
                                                        is not None and self.through.running)
                                else None, self)
        self.player.setAudioOutput(self.audio_out)
        self.player.positionChanged.connect(self._on_position)
        self.player.durationChanged.connect(self._on_duration)
        self.player.playbackStateChanged.connect(self._on_state)
        self.player.mediaStatusChanged.connect(self._on_media_status)
        self._segment = None        # (start_ms, end_ms) while auditioning a slice
        self._sec_bounds = []       # section start times (ms) of the playing file
        self._sec_idx = -1          # which section the playhead is in
        self._last_switch_ms = 0.0  # song position of the last clip switch
        self._video_deck = []       # video_random: the shuffled order left to deal
        self._video_deck_pool = []  # ...and the ticked videos it was dealt from
        self._live_switch_t = time.monotonic()   # last automatic clip switch (live, sections)
        self._sections = []         # full section dicts of the playing file
        self._beat_ms = 500.0
        self._env = None            # loudness envelope, one value per 50 ms
        self._outro = None          # (start_ms, end_ms) of the ending effect
        self._travel = 0            # mouse distance since the interface hid
        self._last_mouse = None
        self._cursor_hidden = False
        self._ui_key = None                         # the interface key's word (toggle_ui): None,
                                                    # the rules decide; True, shown in fullscreen;
                                                    # False, hidden in a window whatever the mouse does
        self._fullscreen = False                    # see toggle_fullscreen
        self._was_maximized = False                 # ...and what to go back to
        self.picture_win = None                     # the picture's own window while it has one
        self._look = {}             # per-section random multipliers per effect
        self._look_idx = None       # (section, 4-bar phrase) of the current look
        self._reverse_bar = None    # (section, bar) last rolled for a rewind
        self._reverse_on = False    # this bar opens with a rewind
        self._reverse_ms = 0.0      # and for how long
        self._reverse_speed = 1.0   # and how fast
        self._follow = None         # FollowPlan of the playing song, if any
        self._pos_last, self._pos_t = -1, 0.0   # playhead interpolation
        self._follow_cur = None     # the timeline event now on screen
        self._follow_key = None     # (section, phrase) the lead was rolled for
        self._follow_order = FOLLOW_GROUPS["everything"]   # varies: this phrase
        self._follow_seek_t = 0.0   # when the picture was last seeked to it
        self._clean_bar = None      # (section, bar) last rolled for clean video
        self._song_visuals_pending = False   # a song is loading: its clip and shader wait
        self._clean_on = False      # this bar shows the video with no effects
        self._kaleido = 0
        self._slit = (0, False)     # the slit-scan's ramp this section, reversed
        self._mono = (0, 0.5)
        self._pix_seed = 0.0
        self.hide_timer = QTimer(self)              # the mouse's stillness, counted (_arm_hide)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.timeout.connect(self._idle_hide)
        # live mode: an audio input and a tap-tempo clock stand in for the
        # song's loudness envelope and section map
        self.live = LiveInput(self)
        self.tempo = TapTempo()
        # Ableton Link: with the Settings tab's Link button on, the live clock
        # shares the network session's tempo (gacha_link.py), polled
        self.link = None
        if LINK_AVAILABLE:
            try:
                self.link = LinkClock(self.tempo.bpm)
            except Exception as e:                  # a broken wheel must not take the app down
                print(f"ableton link unavailable: {e}", file=sys.stderr)
        self._link_timer = QTimer(self)
        self._link_timer.timeout.connect(self._poll_link)
        self._link_ticks = 0
        self._link_peers = -1                       # last peer count shown in the log
        self._link_playing = False                  # the session's transport as last seen / sent
        self._live_timer = QTimer(self)             # level meter refresh
        self._live_timer.timeout.connect(self._update_live_meter)
        self.through = None                         # AudioProxy: the audio stream, when open
        self.glitch_log = SessionLog(LOGS_DIR)      # the glitches heard, for the file and the close
        host = audio_host()                         # the engine process (gacha_audioproc), from now
        host.log = self.engine_log.emit
        host.on_event("editor_closed", self.vst_editor_closed.emit)
        self.engine_log.connect(lambda t: self.log.appendPlainText(f"engine: {t}"))
        self.apps_said.connect(lambda t: self.log.appendPlainText(t))
        self.vst_editor_closed.connect(self._vst_after_editor)
        # moments of the show, in RAM; each one also lands in videos/ as a set
        # folder named after tonight, so tomorrow the takes are backdrops
        self.takes = TakeStore(parent=self, archive_dir=VIDEOS_DIR /
                               f"takes_{time.strftime('%Y%m%d')}",
                               audio_dir=SAMPLES_DIR / f"takes_{time.strftime('%Y%m%d')}")
        self.takes.saved.connect(self._take_saved)
        # the live section engine: material carved from the takes, sections
        # rendered on a thread, played by the audio thread's SectionPlayer
        self._perf_material = None                  # (key, Material)
        self._pad_rr = {}                            # the drum pads: round-robin per role
        self._pad_cache = {}                         # (material, role, variant, layer, sr) -> clip
        self._burst = None                          # (t0, until, take, off): a burst's picture
        self._perf_hold = None                      # the last take frame shown: held over gaps
        self._head_tape = False
        self._perf_drop_t = None                    # monotonic time a break dropped into a section
        self._perf_ready = None                     # (key, Section, stems48) pre-rendered
        self._perf_key_last, self._perf_key_t = None, 0.0   # the knobs' last change, see _perf_refresh_ready
        self._perf_poll_n = 0
        self._perf_busy = None                      # ("section"|"shot", key) rendering now
        self._perf_result = None                    # set by the render thread
        # the loop (gacha_loop): a file of the lists looped on the clock's bar
        self._loop_key = None                       # its path, from the click on
        self._loop_video = False                    # ...and whether it is a video
        self._loop_job = None                       # (path, tempo, fit, speed, rate, replace, octave) asked
        self._loop_fit = None                       # ...and the one the engine has
        self._loop_info = None                      # (gacha_loop.Source, octave, the clock's beats)
        self._loop_results = deque()                # from the loader threads
        self._loop_sources = {}                     # (path, rate) -> Source: the last few read
        self._loop_state = None                     # the engine's word on it, last poll
        self._loop_tempo_t = 0.0                    # when the clock's tempo left the fit's
        self._loop_tempo_bpm = 0.0
        self._loop_pic = None                       # the video whose picture the loop holds
        self._loop_pic_t = 0.0                      # ...last sought to its place
        self.loop_ui = {}                           # "samples" / "videos" -> (fit, speed, status)
        # the radio (gacha_radio): a station of the internet as the tape
        self.radio_api = gacha_radio.RadioBrowser()
        self._radio_station = None                  # the station on (gacha_radio.slim's dict)
        self._radio_sent = None                     # (stream, url, when) last handed to the engine
        self._radio_results = deque()               # from the directory's threads
        self._radio_pending = 0                     # ...still out
        self._radio_query = 0                       # the search last asked, by number
        self._radio_asked = (None, 0.0)             # ...its filters and when (Enter and a menu
                                                    # both ask: once)
        self._radio_found = []                      # its stations, kept under the starred view
        self._radio_lists = False                   # the genres and the countries are asked for
        self._radio_titled = None                   # the title logged for the station on
        self._radio_moved_ab = False                # tuning in put the pedal on A
        self._radio_timer = QTimer(self)            # the answers, the engine's word on the station
        self._radio_timer.timeout.connect(self._poll_radio)
        self._perf_want = False                     # play the next result as soon as it lands
        self._shuffle_queue = []                    # parts asked for a shuffle, in turn
        self._shuffle_landing = []                  # parts handed to the player, not yet on the bar
        self._did_by = ""                           # " (auto song)" while the conductor presses (_did)
        self._auto_fx_pending = None                # (style, seed) for the racks as a section lands
        self._auto_song = None                      # auto song's plan for the section playing, see _auto_song_plan
        self._auto_song_moves = []                  # its decay rides in the engine, with auto fx's moves
        self._auto_fx_lfos = {}                     # LFO slot -> the group ("stems", "drums") that filled it
        self._auto_fx_gest = None                   # gacha_fx.Gestures: the moves, run by the engine
        self._auto_fx_shown = set()                 # grid cells showing a move
        self._auto_mc_running = set()               # (track, key) auto fx m:c moves in the engine
        self._auto_mc_shown = {}                    # M:C tab widget -> the held value it shows
        self._auto_mc_rt_until = {}                 # track -> lit until (an auto retrig's button)
        self._auto_mc_armed = None                  # the same for the section queued, till it lands
        self._perf_playing = None                   # Section on the player
        self._perf_current = None                   # (Section, stems, sr): the last one played,
                                                    # what stop / Link start bring back
        self._clock_run = False                     # the transport: the clock started by
                                                    # Shift+N (a MIDI Start, Link play) with or
                                                    # without a section; N lands on its bar
        self._perf_sounding = False                 # a section was on the player at the last poll
        self._perf_timer = QTimer(self)
        self._perf_timer.timeout.connect(self._poll_perform)
        self._perf_timer.start(20)
        self.takes.changed.connect(self._takes_changed)
        self._take_timer = QTimer(self)             # limit check + status while recording
        self._take_timer.timeout.connect(self._poll_take)
        self._show_rec = None                       # the performance recording: its GUI half
        self._show_rec_timer = QTimer(self)         # its status line, while it runs
        self._show_rec_timer.timeout.connect(self._poll_show_record)
        self._through_timer = QTimer(self)          # feeds the analyzer, status line
        self._through_timer.timeout.connect(self._poll_through)
        self._through_ticks = 0
        self._media_devices = QMediaDevices(self)
        self._media_devices.audioInputsChanged.connect(self._refresh_live_devices)

        # ---------- parameters panel ----------
        self.settings = QSettings("gacha", "gacha")
        self.log = QPlainTextEdit(readOnly=True)     # its own tab, see _tab_log
        self.log.setMaximumBlockCount(2000)
        params_box = self._build_params()

        self.generate_btn = QPushButton("Generate song")
        self.generate_btn.setToolTip("Render a song from the ticked samples with the "
                                     "Generate and Sections tabs' settings, in a "
                                     "subprocess (the log follows it); it lands in "
                                     "output/ and in the list, ready to play")
        self.generate_btn.setObjectName("generate")     # the orange one, see STYLE
        self.generate_btn.setMinimumHeight(36)
        self.generate_btn.clicked.connect(self.generate)
        fs_btn = QPushButton("Fullscreen (F11)")
        fs_btn.setObjectName("small")
        fs_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        fs_btn.clicked.connect(self.toggle_fullscreen)
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.addWidget(self.generate_btn, stretch=1)
        top_row.addWidget(fs_btn, alignment=Qt.AlignTop)

        left = QVBoxLayout()
        left.addWidget(params_box, stretch=1)
        left_w = QWidget()
        left_w.setLayout(left)

        # ---------- browser tabs ----------
        self.outputs_list = QListWidget()
        self.outputs_list.itemDoubleClicked.connect(self._play_item)
        # libraries: one node per set folder, tri-state checkboxes
        self.samples_tree = SetTree(SAMPLES_DIR, AUDIO_EXTS, self.settings,
                                    "samples", first_run_folder="default", loops=True)
        self.samples_tree.activated.connect(self._play_path)
        self.samples_tree.changed.connect(self._on_samples_changed)
        self.samples_tree.loop_clicked.connect(lambda p: self.loop_toggle(p, video=False))
        self.videos_tree = SetTree(VIDEOS_DIR, VIDEO_EXTS, self.settings,
                                   "videos", first_run_folder="(loose files)", loops=True)
        self.videos_tree.activated.connect(self._show_video)
        self.videos_tree.changed.connect(self._on_videos_changed)
        self.videos_tree.loop_clicked.connect(lambda p: self.loop_toggle(p, video=True))

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setObjectName("small")
        refresh_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        refresh_btn.setToolTip("Read the samples, videos and outputs folders again")
        refresh_btn.clicked.connect(self.refresh_lists)

        tabs = QTabWidget()
        self.samples_status = QLabel("")
        self.videos_status = QLabel("")
        for tree, status, title in ((self.samples_tree, self.samples_status, "Samples"),
                                    (self.videos_tree, self.videos_status, "Videos")):
            status.setStyleSheet("color: rgb(170, 120, 110); padding: 2px 4px;")
            box = QVBoxLayout()
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(0)
            box.addWidget(tree, stretch=1)
            box.addWidget(status)
            if tree is self.videos_tree:
                box.addLayout(self._build_loop_row("videos"))
                box.addLayout(self._build_fetch_row())
                box.addLayout(self._build_split_row())
            else:
                box.addLayout(self._build_loop_row("samples"))
                box.addLayout(self._build_prep_row())
            w = QWidget()
            w.setLayout(box)
            tabs.addTab(w, title)
        tabs.addTab(self._build_radio(), "Radio")
        tabs.addTab(self.outputs_list, "Outputs")
        tabs.addTab(self._build_recordings(), "Recordings")
        tabs.addTab(self._scrolling(self._build_mixer()), "Arrange")
        # the lists pane is 40 % of the interface: pages scroll rather
        # than force the pane wide
        for i in range(tabs.count()):
            if tabs.tabText(i) in ("Samples", "Videos", "Radio", "Recordings"):
                tabs.widget(i).setMinimumWidth(1)
        self.lists_tabs = tabs
        tabs.currentChanged.connect(self._lists_tab_changed)   # the Radio tab asks the
                                                               # directory when first seen
        right_min = 300

        # ---------- player bar ----------
        self.now_playing = QLabel("—")
        self.now_playing.setStyleSheet("font-weight: bold;")
        self.play_btn = QPushButton("Play")
        self.play_btn.setToolTip("Play the selected render through the audio stream "
                                 "and the racks; pressed while playing, pause")
        self.play_btn.clicked.connect(self.toggle_play)
        stop_btn = QPushButton("Stop")
        stop_btn.setToolTip("Stop the render and go back to its start")
        stop_btn.clicked.connect(self.player.stop)
        self.pos_slider = SeekSlider(Qt.Horizontal)
        self.pos_slider.setToolTip("Where the render is; click anywhere on it to jump there")
        self.pos_slider.sliderMoved.connect(self.player.setPosition)
        self.time_lbl = QLabel("0:00 / 0:00")
        self.vol = QSlider(Qt.Horizontal, maximumWidth=100)
        self.vol.setRange(0, 100)
        self.vol.setValue(100)
        self.vol.setToolTip("Volume of the audio stream: songs, sections, the live input. "
                            "Unity at the top; the level of the room is the sound system's business")
        self.vol.valueChanged.connect(self._set_volume)
        vol = self.vol

        bar = QHBoxLayout()
        bar.addWidget(self.play_btn)
        bar.addWidget(stop_btn)
        bar.addWidget(self.pos_slider, stretch=1)
        bar.addWidget(self.time_lbl)
        bar.addWidget(QLabel("Vol"))
        bar.addWidget(vol)

        right = QVBoxLayout()
        right.addLayout(top_row)
        right.addWidget(tabs, stretch=1)
        right.addWidget(refresh_btn, alignment=Qt.AlignRight)
        right.addWidget(self.now_playing)
        right.addLayout(bar)
        right_w = QWidget()
        right_w.setLayout(right)
        right_w.setMinimumWidth(right_min)

        split = QSplitter()
        split.addWidget(left_w)
        split.addWidget(right_w)
        left_w.setMinimumWidth(560)      # four-spinbox rows need the room
        # the file lists as narrow as they go at launch, the parameters
        # take the rest; a dragged handle sets a ratio that then survives
        # resizes
        self.split = split
        self._split_right_min = right_min
        self._split_ratio = None            # None: the lists at their minimum width
        split.splitterMoved.connect(self._split_dragged)
        self.setStyleSheet(STYLE)
        self.gl_mode = gl_available()
        if self.gl_mode:
            self.backdrop = GLBackdrop(split, self._song_videos, DEFAULT_VIDEO)
        else:
            self.backdrop = VideoBackdrop(split, self._song_videos)
        self.backdrop.state_fn = self._video_state
        self.backdrop.shader_mix = self.shader_mix.value()
        self.backdrop.shader_blend = self.shader_blend.currentIndex()
        self._apply_canvas()
        self._apply_keep()
        self._apply_background()
        if self.settings.value("video/off", False, type=bool):
            self.video_off.setChecked(True)      # the backdrop exists now: it applies
        self.setCentralWidget(self.backdrop)
        # the stats HUD: a label over the picture, top right, above the interface
        self.hud = QLabel(self.backdrop)
        self.hud.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hud.setStyleSheet(
            "QLabel { background: rgba(16, 9, 7, 170); color: rgba(242, 233, 229, 230); "
            "font-family: monospace; font-size: 12px; padding: 4px 8px; "
            "border-radius: 6px; }")
        self.hud.hide()
        self._stats_timer = QTimer(self)
        self._stats_timer.timeout.connect(self._update_stats)
        self._stats_prev = None                  # (time, paints, video frames)
        self._proc = psutil.Process() if psutil else None
        self._mem_free = None                       # (monotonic, GB) the last free-memory reading
        if self._proc is not None:
            self._proc.cpu_percent(None)          # prime the counters
            psutil.cpu_percent(None)
        self._apply_shader_choice()
        if hasattr(self.backdrop, "prewarm"):
            self.backdrop.prewarm(shader_files())   # compile all shaders early
        # shader compile errors from the GL backdrop land in the render log
        self._gl_log_timer = QTimer(self)
        self._gl_log_timer.timeout.connect(self._drain_gl_log)
        self._gl_log_timer.start(500)
        self.ui = split
        self._mixer_fill()                # every volume exists now: the Mixer tab's strips
        QApplication.instance().installEventFilter(self)
        # a finger (or the mouse) dragging up or down on any number box
        self._drag_spin = DragSpin(self)
        QApplication.instance().installEventFilter(self._drag_spin)
        # the performer's actions, by id: the keys in KEYMAP and the MIDI
        # bindings both land here. Application shortcuts fire exactly once
        # per press, whatever has focus, even with the interface hidden.
        self._prev_shader_choice = "random"
        self._shader_user_off = False     # off by your own hand: songs leave it off
        self.shader.activated.connect(
            lambda _i: setattr(self, "_shader_user_off",
                               self.shader.currentText() == "off"))
        self.actions = {
            "fullscreen": self.toggle_fullscreen,
            "interface": self.toggle_ui,
            "video_only": self.video_plain.toggle,
            "next_fx": self.next_video_fx,
            "shader": self.toggle_shader,
            "shader_off": lambda: self.select_shader_key(0),
            "through": self.through_on.toggle,
            "record": self.toggle_take,
            "discard": self.discard_take,
            "clear_takes": self.clear_takes,
            "show_record": self.toggle_show_record,
            "tap": self.tap_tempo,
            "downbeat": self.live_downbeat,
            "live": self.live_on.toggle,
            "drop": self.live_drop_key,
            "next": self.perform_next,
            "stop": self.perform_stop,
            "event": self.perform_event,
            "burst": self.perform_burst,
            "glitch": lambda: self.perform_break("glitch"),
            "break": lambda: self.perform_break("repeat"),
            "roll": lambda: self.perform_break("roll"),
            "rewind": lambda: self.perform_break("rewind"),
            "echo": lambda: self.perform_break("echo out"),
            "riser": lambda: self.perform_break("riser"),
            "break_any": lambda: self.perform_break(None),
            "break_kind_next": lambda: self._combo_next(self.perf_break_kind),
            "auto_song": lambda: self.perf_auto_song.toggle(),
            "auto_material": lambda: self.perf_auto_material.toggle(),
            "burst_len": self._burst_len_frac,
            "repeat": lambda: self._rep_hold("midi", True),
            "rep_finer": lambda: self._rep_div_step(1),
            "rep_coarser": lambda: self._rep_div_step(-1),
            "rep_div": self._rep_div_frac,
            "half": self.half_btn.toggle,
            "double": self.double_btn.toggle,
            "speed_sync": lambda x: self._combo_frac(self.speed_sync, x),
            "pitch_lock": lambda: self.pitch_mode.setCurrentIndex(
                1 - self.pitch_mode.currentIndex()),
            "brake": lambda: self._brake_hold("midi", True),
            "brake_len": lambda x: self._combo_frac(self.brake_len, x),
            "freeze": lambda: self._freeze_hold("midi", True),
            "nudge_down": lambda: self._nudge_hold(-1, "midi", True),
            "nudge_up": lambda: self._nudge_hold(1, "midi", True),
            "rep_earlier": lambda: self.rep_pos.setValue(self.rep_pos.value() - 1),
            "rep_later": lambda: self.rep_pos.setValue(self.rep_pos.value() + 1),
            "rep_pos": lambda x: self.rep_pos.setValue(
                round((max(0.0, min(1.0, x)) - 0.5) * 2 * REPEAT_RANGE)),
            "rep_rev": self.rep_rev.toggle,
            "ab_down": lambda: self.perf_ab.setValue(self.perf_ab.value() - 10),
            "ab_up": lambda: self.perf_ab.setValue(self.perf_ab.value() + 10),
            "ab": lambda x: self.perf_ab.setValue(round(x * 100)),
        }
        for n in range(1, 10):
            self.actions[f"shader_{n}"] = lambda n=n: self.select_shader_key(n)
        for stem in STEMS:
            self.actions[f"stem_{stem}"] = self.perf_stems[stem].toggle
            self.actions[f"stemsolo_{stem}"] = self.perf_stem_solos[stem].toggle
            self.actions[f"randomize_{stem}"] = lambda stem=stem: self.perform_shuffle(stem)
        for v in VOICES:
            self.actions[f"voice_{v}"] = self.perf_voices[v].toggle
            self.actions[f"solo_{v}"] = self.perf_solos[v].toggle
        for v in KIT_PARTS:
            self.actions[f"random_{v}"] = lambda v=v: self.perform_shuffle(v)
        self.actions["voices_reset"] = self._voices_reset
        for v in DRUM_ROLES:
            self.actions[f"hit_{v}"] = lambda vel=1.0, v=v: self.perform_hit(v, vel)
        self.actions["quant_next"] = lambda: self._combo_next(self.perf_quant)
        # MIDI-only buttons
        self.actions.update({
            "randomize_fx": self._randomize_video,
            "grade_neutral": self._reset_grade,
            "blend_next": lambda: self._combo_next(self.shader_blend),
            "kind_next": lambda: self._combo_next(self.perf_kind),
            "drum_kind_next": lambda: self._combo_next(self.perf_drum_kind),
            "link": self.link_on.toggle,
            "link_play": self._link_press,
            "picture_next": lambda: self._combo_next(self.perf_picture),
            "dissolve_next": lambda: self._combo_next(self.perf_dissolve),
        })
        # knobs: a CC's 0..1 spread over the widget's range
        self.actions.update({
            "volume": self._frac_setter(self.vol),
            "sync": self._frac_setter(self.through_sync),
            "shader_mix": self._frac_setter(self.shader_mix),
            "shader_pick": self._pick_shader_frac,
        })
        for k, sp in self.grade.items():
            self.actions[f"grade_{k}"] = self._frac_setter(sp)
        for k, sp in self.vfx.items():
            self.actions[f"fx_{k}"] = self._frac_setter(sp)
        # the audio racks: every cell, the focused set, the focus buttons
        for (ch, key), sp in self.afx.items():
            ident = f"avol_{ch}" if key == "vol" else f"afx_{ch}_{key}"
            self.actions[ident] = self._frac_setter(sp)
        for k, *_ in AUDIO_FX:
            self.actions[f"afx_{k}"] = self._afx_focused(k)
        self.actions["avol"] = self._afx_focused("vol")
        for (ch, band), sp in self.eq.items():             # the EQ: every band, the focused three
            self.actions[f"eq_{ch}_{band}"] = self._frac_setter(sp)
        for band, *_ in EQ_BANDS:
            self.actions[f"eq_{band}"] = self._eq_focused(band)
        for ch in ALL_CHANNELS:
            self.actions[f"focus_{ch}"] = lambda ch=ch: self.afx_focus.setCurrentText(ch)
        self.actions["inserts"] = self.vst_bypass.toggle
        self.actions.update({"loop": self.loop_key,
                             "loop_next": lambda: self.loop_step(1),
                             "loop_prev": lambda: self.loop_step(-1),
                             "loop_stretch_next": lambda: self._loop_combo_next(0),
                             "loop_speed_next": lambda: self._loop_combo_next(1)})
        self.actions.update({"radio": self.radio_toggle,
                             "radio_next": lambda: self.radio_step(1),
                             "radio_prev": lambda: self.radio_step(-1),
                             "radio_vol": self._frac_setter(self.radio_vol)})
        for k, row in enumerate(self.in_rows, 1):          # the input pairs: switch and level
            self.actions[f"in{k}"] = row["on"].toggle
            self.actions[f"in{k}_vol"] = self._frac_setter(row["vol"])
        for name, row in zip(OUT_NAMES, self.aux_rows):    # outputs 3 and 4: their volumes
            self.actions[f"out{name}_vol"] = self._frac_setter(row["vol"])
        self.actions["burst_vol"] = self._frac_setter(self.burst_vol)   # the bursts' own
        for k, cb in self.vfx_on.items():
            self.actions[f"vfx_{k}"] = cb.toggle
        for name, cb in self.shader_on.items():
            self.actions[f"shd_{name}"] = cb.toggle
        # the canvas: its knobs, the fit and the background menus, the ticks
        for k, sp in self.canvas_knobs.items():
            self.actions[f"canvas_{k}"] = self._frac_setter(sp)
        self.actions["canvas_neutral"] = self._canvas_neutral
        self.actions["canvas_fit_next"] = lambda: self._combo_next(self.canvas_fit)
        self.actions["canvas_bg_next"] = lambda: self._combo_next(self.bg_mode)
        self.actions["canvas_blend_next"] = lambda: self._combo_next(self.canvas_blend)
        for k, cb in self.keep_fx.items():
            self.actions[f"keep_{k}"] = cb.toggle
        for name, cb in self.keep_shd.items():
            self.actions[f"keepshd_{name}"] = cb.toggle
        self.actions["video_prev"] = lambda: self._video_step(-1)
        self.actions["video_next"] = lambda: self._video_step(1)
        self.actions["video_random"] = self._video_random
        self.actions["video_second"] = self.video_second.toggle
        self.actions["midi_out"] = self.midi_out_on.toggle
        self.actions["metronome"] = self.midi_metro.toggle
        self.actions["video_off"] = self.video_off.toggle
        for n in range(1, VST_KNOBS + 1):
            self.actions[f"vst_{n}"] = lambda x, n=n: self.inserts.knob(n - 1, x)
        # the LFOs: each slot's switch and depth, the trigger, the panic
        for n in range(1, LFO_SLOTS + 1):
            self.actions[f"lfo_{n}"] = self.lfo_rows[n - 1]["on"].toggle
            self.actions[f"lfo_{n}_depth"] = lambda x, n=n: self._lfo_depth_frac(n - 1, x)
        self.actions["lfo_trig"] = lambda: self.lfo.trigger(time.monotonic())
        self.actions["lfo_off"] = self._lfo_all_off
        # the scenes: a load and a save button per slot, the morph switch
        for n in range(1, SCENE_SLOTS + 1):
            self.actions[f"scene_load_{n}"] = lambda n=n: self._scene_load(n - 1)
            self.actions[f"scene_save_{n}"] = lambda n=n: self._scene_save(n - 1)
        self.actions["scene_morph"] = self.scene_morph_on.toggle
        # the macros: each one's knob (its slider fans out on every change)
        for n in range(1, MACRO_SLOTS + 1):
            self.actions[f"macro_{n}"] = self._frac_setter(self.macro_rows[n - 1]["knob"])
        # the knobs the LFOs read: every widget-backed one by its id (the
        # rest, shader pick, burst length, the repeat division and the VST
        # knobs, are read by _lfo_get on their own terms)
        self.knob_widgets = {"volume": self.vol, "sync": self.through_sync,
                             "shader_mix": self.shader_mix, "ab": self.perf_ab,
                             "rep_pos": self.rep_pos, "radio_vol": self.radio_vol,
                             "burst_vol": self.burst_vol}
        self.knob_widgets.update({f"in{k}_vol": row["vol"] for k, row in enumerate(self.in_rows, 1)})
        self.knob_widgets.update({f"out{name}_vol": row["vol"]
                                  for name, row in zip(OUT_NAMES, self.aux_rows)})
        self.knob_widgets.update({f"grade_{k}": sp for k, sp in self.grade.items()})
        self.knob_widgets.update({f"fx_{k}": sp for k, sp in self.vfx.items()})
        self.knob_widgets.update({f"canvas_{k}": sp for k, sp in self.canvas_knobs.items()})
        self.knob_widgets.update({(f"avol_{ch}" if key == "vol" else f"afx_{ch}_{key}"): sp
                                  for (ch, key), sp in self.afx.items()})
        self.knob_widgets.update({f"eq_{ch}_{band}": sp for (ch, band), sp in self.eq.items()})
        self.knob_widgets.update({f"macro_{n}": self.macro_rows[n - 1]["knob"]
                                  for n in range(1, MACRO_SLOTS + 1)})
        # the holds: a release handler next to the press, and the keys the
        # event filter watches (a shortcut would fire on the press alone)
        # the fragments: the F key's slice, a note per slice, the rows' knobs
        self.actions["frag"] = lambda: self._frag_hold_pick("midi", True)
        for n in range(1, 17):
            self.actions[f"frag_{n}"] = lambda n=n: self._frag_hold(n, "midi", True)
        self.frag_combos = {"frag_div": self.frag_div, "frag_slice": self.frag_slice,
                            "frag_size": self.frag_size, "frag_rate": self.frag_rate}
        # the effect settings (AudioFX tab): the menus join the combos read
        # as knobs (their actions below), the rest are knobs outright
        for ident, w in self.fxset.items():
            if isinstance(w, QComboBox):
                self.frag_combos[ident] = w
            else:
                self.actions[ident] = self._frac_setter(w)
                self.knob_widgets[ident] = w
        for ident, w in (("freeze_size", self.freeze_size), ("freeze_smear", self.freeze_smear),
                         ("freeze_pitch", self.freeze_pitch), ("freeze_a", self.freeze_a),
                         ("freeze_r", self.freeze_r)):
            self.actions[ident] = self._frac_setter(w)
            self.knob_widgets[ident] = w
        for ident, combo in self.frag_combos.items():
            self.actions[ident] = lambda x, c=combo: self._combo_frac(c, x)
        for ident, w in (("frag_motion", self.frag_motion), ("frag_pitch", self.frag_pitch),
                         ("frag_speed", self.frag_speed), ("frag_repeats", self.frag_repeats),
                         ("frag_shape", self.frag_shape), ("frag_a", self.frag_a),
                         ("frag_d", self.frag_d), ("frag_s", self.frag_s), ("frag_r", self.frag_r)):
            self.actions[ident] = self._frac_setter(w)
            self.knob_widgets[ident] = w
        self.actions["frag_dir"] = lambda: self._combo_next(self.frag_dir)
        self.actions["frag_play"] = lambda: self._combo_next(self.frag_play)
        # the Model:Cycles tab: every cell, the focused set and its focus
        # buttons, the retrig holds and the retrig's settings
        for (t, key), w in self.mc.items():
            ident = self._mc_ident(t, key)
            if isinstance(w, QCheckBox):
                self.actions[ident] = w.toggle
            elif isinstance(w, QComboBox):
                self.actions[ident] = lambda x, c=w: self._combo_frac(c, x)
                self.frag_combos[ident] = w
            else:
                self.actions[ident] = self._frac_setter(w)
                self.knob_widgets[ident] = w
        for key, *_ in CYCLES_PARAMS:
            self.actions[f"mc_{key}"] = self._mc_focused(key)
        for t in MC_TRACKS:
            self.actions[f"mc_focus_{t}"] = lambda t=t: self.mc_focus.setCurrentIndex(t - 1)
            self.actions[f"mc_retrig_{t}"] = lambda t=t: self._mc_retrig_hold(t, "midi", True)
        for ident, c in (("mc_retrig_rate", self.mc_retrig_rate),
                         ("mc_retrig_len", self.mc_retrig_len)):
            self.actions[ident] = lambda x, c=c: self._combo_frac(c, x)
            self.frag_combos[ident] = c
        for ident, w in (("mc_retrig_fade", self.mc_retrig_fade),
                         ("mc_retrig_vel", self.mc_retrig_vel)):
            self.actions[ident] = self._frac_setter(w)
            self.knob_widgets[ident] = w
        self.releases = {"repeat": lambda: self._rep_hold("midi", False),
                         "brake": lambda: self._brake_hold("midi", False),
                         "freeze": lambda: self._freeze_hold("midi", False),
                         "frag": lambda: self._frag_hold_pick("midi", False),
                         **{f"frag_{n}": (lambda n=n: self._frag_hold(n, "midi", False))
                            for n in range(1, 17)},
                         "nudge_down": lambda: self._nudge_hold(-1, "midi", False),
                         "nudge_up": lambda: self._nudge_hold(1, "midi", False)}
        self.holds = {"repeat": self._rep_hold, "brake": self._brake_hold,
                      "freeze": self._freeze_hold,
                      "frag": self._frag_hold_pick,
                      **{f"frag_{n}": (lambda src, on, n=n: self._frag_hold(n, src, on))
                         for n in range(1, 17)},
                      "nudge_down": lambda src, on: self._nudge_hold(-1, src, on),
                      "nudge_up": lambda src, on: self._nudge_hold(1, src, on)}
        for t in MC_TRACKS:
            self.releases[f"mc_retrig_{t}"] = lambda t=t: self._mc_retrig_hold(t, "midi", False)
            self.holds[f"mc_retrig_{t}"] = lambda src, on, t=t: self._mc_retrig_hold(t, src, on)
        self._hold_keys = {QKeySequence(key).toString(): ident
                           for _g, ident, key, _w in KEYMAP if key and ident in HOLD}
        missing = [ident for _g, ident, _k, _w in KEYMAP if ident not in self.actions]
        assert not missing, f"actions without a handler: {missing}"
        self.shortcuts = []
        for _g, ident, key, _w in KEYMAP:
            if not key or ident in CONTINUOUS or ident in HOLD:
                continue
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ApplicationShortcut)
            sc.activated.connect(self.actions[ident])
            self.shortcuts.append(sc)
        self._midi_setup()
        self._update_afx_status()
        self._lfo_timer = QTimer(self)
        self._lfo_timer.setTimerType(Qt.PreciseTimer)
        self._lfo_timer.timeout.connect(self._lfo_tick)
        self._lfo_timer.start(10)
        # every combo's list is a window of its own, and Windows does not
        # keep it above a fullscreen window: in F11 the list opened out of
        # sight, behind the picture. Stay-on-top puts it in the band above.
        for cb in self.findChildren(QComboBox):
            popup = cb.view().window()
            popup.setWindowFlags(popup.windowFlags() | Qt.WindowStaysOnTopHint)

        self.refresh_lists()
        # the audio stream: open at launch on the remembered output, with the
        # live input if it was on; songs use Qt only while it is not running
        self.through_on.blockSignals(True)
        self.through_on.setChecked(self.settings.value("audio/live_in", False, type=bool))
        self.through_on.blockSignals(False)
        self.through_excl.blockSignals(True)
        self.through_excl.setChecked(self.settings.value("audio/exclusive", True, type=bool))
        self.through_excl.blockSignals(False)
        blk = self.settings.value("audio/block", "480" if sys.platform == "win32" else "256")
        if self.through_block.findText(str(blk)) >= 0:
            self.through_block.blockSignals(True)
            self.through_block.setCurrentText(str(blk))
            self.through_block.blockSignals(False)
        sr = self.settings.value("audio/sr", "48000")
        if self.through_sr.findText(str(sr)) >= 0:
            self.through_sr.blockSignals(True)
            self.through_sr.setCurrentText(str(sr))
            self.through_sr.blockSignals(False)
        self._io_ready = True
        self._keys_into_tips()                  # "(N)" off the buttons, into the tips
        self._live_defaults = self._live_state()  # as built: the values-only reset's target
        self._live_restore()                    # the knobs as they were left
        self._show_take_status()                # with the free memory, from the start
        self._take_timer.start(3000)
        if self.settings.value("video/window", False, type=bool):
            QTimer.singleShot(0, lambda: self.video_window.setChecked(True))
        self._live_timer = QTimer(self)         # and kept from then on, every few seconds
        self._live_timer.setInterval(3000)
        self._live_timer.timeout.connect(self._live_save)
        self._live_timer.start()
        QTimer.singleShot(600, self._vst_restore)      # slow plugin loads, after the window shows
        self._unpark_start()                           # no core parking, before the stream opens
        self._cap_start()                              # ...and the clock cap, when it is ticked
        self._own_core_start()                         # ...and the window off the audio thread's core
        self._arm_hide()                               # the mouse's stillness, counted from now
        QTimer.singleShot(0, self._reopen_stream)
        QTimer.singleShot(0, self._apps_start)         # the programs ticked in the Settings tab

    # ---------- stats HUD ----------
    def _toggle_stats(self, on):
        if on:
            self._stats_prev = None
            self._update_stats()
            self._stats_timer.start(500)
            self.hud.show()
            self.hud.raise_()
        else:
            self._stats_timer.stop()
            self.hud.hide()

    def _update_stats(self):
        """Half a second of the machine: paint and video rates from the frame
        counters, GPU paint time, CPU, memory, and the audio thread's load."""
        now = time.monotonic()
        paints = getattr(self.backdrop, "frames", 0)
        src = getattr(self.backdrop, "source", None)
        vframes = src.frames if src is not None else 0
        parts = []
        if self._stats_prev is not None:
            t0, p0, v0 = self._stats_prev
            dt = max(1e-3, now - t0)
            parts.append(f"paint {(paints - p0) / dt:5.1f} fps")
            gpu = getattr(self.backdrop, "frame_ms", None)
            if gpu:
                parts[-1] += f"  {gpu:4.1f} ms"
            parts.append(f"video {(vframes - v0) / dt:5.1f} fps")
        else:
            parts.append("paint  ... fps")
        self._stats_prev = (now, paints, vframes)
        if src is not None and getattr(src, "_size", None):
            w, h = src._size
            parts[-1] += f"  {w}x{h}"
        if self._proc is not None:
            cpu_all = psutil.cpu_percent(None)
            cpu_app = self._proc.cpu_percent(None) / max(1, psutil.cpu_count() or 1)
            parts.append(f"cpu   {cpu_all:5.1f} %  app {cpu_app:5.1f} %")
            rss = self._proc.memory_info().rss
            parts.append(f"mem   {rss / 1e9:5.2f} GB app  {self._free_memory_gb():5.1f} GB free")
            takes = self.takes.nbytes
            if takes:
                parts[-1] += f"  takes {takes / 1e9:.2f} GB"
        else:
            parts.append("cpu/mem: pip install psutil")
        la = self.through
        if la is not None and la.running:
            st = la.stats()
            db = lambda p: f"{20 * math.log10(max(p, 1e-5)):4.0f} dB"
            tag = "in" if la.in_name else "radio" if self._radio_station is not None else ""
            src = f"{tag} {db(st['in_peak'])}" if tag else "no input"
            mode = st.get("mode") or "audio"
            parts.append(f"audio {mode}  {src}  out {db(st['out_peak'])}")
            parts.append(f"      dsp {100 * st['load']:4.1f} %  peak {100 * st['peak']:4.0f} %  "
                         f"buf {st['buffer_ms']:.1f} ms  "
                         f"sync {st['delay_ms']:.0f} ms  late {st['late']}  "
                         + (f"over {st['over']}  busiest {100 * st['use']:.0f} %  " if st.get("host") else "")
                         + f"gap {st['gap_ms']:.1f} ms  xruns {st['dropped']}/{st['underruns']}"
                         + ("  glitches not reported"
                            if not (st.get("loop") or {}).get("on", True) else
                            f"  glitches heard {st['loop']['glitches']}"
                            if (st.get("loop") or {}).get("pair") else ""))
            song = la.song
            if song.loaded and song.state in ("playing", "paused"):
                stems = "+".join(n[0] for n in song.stems if la.on.get(n, True)) or "none"
                parts.append(f"song  {song.position_ms() / 1000:6.1f} s / {song.duration_ms() / 1000:.0f} s  "
                             f"stems {stems}  ab {la.ab:.2f}")
            elif la.player.playing:
                sp = la.player
                parts.append(f"section {sp.bpm:.0f} bpm  {sp.pos_s():5.1f} s / {sp.n / la.sr:.0f} s  ab {la.ab:.2f}")
        elif la is not None and la.error:
            parts.append(f"audio not open: {la.error[:50]}")
        # the clock and what the next N would render, then the song-only
        # structure settings (a live section is always 8 bars; the intro
        # and outro styles shape the live kinds of those names too)
        bpm = self.tempo.bpm
        bar_s = 4 * 60.0 / bpm
        parts.append(f"clock {bpm:6.1f} bpm  bar {bar_s:.2f} s  beat {bar_s / 4:.3f} s")
        style = self.style.currentText()
        sec = self._perf_playing
        if sec is not None and getattr(sec, "feel", None) and style == "random":
            style = f"random ({sec.feel} now)"
        drums = self.drum_style.currentText()
        if drums != self.DRUMS_SAME:
            now = getattr(sec, "drum_style", None) if sec is not None else None
            style += f"  drums {drums}" + (f" ({now} now)" if drums == "random" and now else "")
        dk = self.perf_drum_kind.currentText()
        if dk != DRUM_SAME:
            now = getattr(sec, "drum_kind", None) if sec is not None else None
            style += f"  kind {dk}" + (f" ({now} now)" if dk == "random" and now else "")
        parts.append(f"next N  {self.perf_kind.currentText()} 8 bars {8 * bar_s:.1f} s  "
                     f"drums {style}")
        intro = self.intro_style.currentText()
        if self.intro_cap.isChecked():
            intro += f" <={self.intro_bars.value()} bars"
        tail = "auto" if self.outro_tail_auto.isChecked() else f"{self.outro_tail.value():.1f} s"
        parts.append(f"song  intro {intro}  outro {self.outro_style.currentText()} "
                     f"{self.outro_bars.value():g} bars tail {tail}  "
                     f"lengths {self.section_bars.text().replace(' ', '')} bars")
        self.hud.setText("\n".join(parts))
        self.hud.adjustSize()
        self.hud.move(self.backdrop.width() - self.hud.width() - 12, 12)

    def _free_memory_gb(self):
        """The machine's free memory. Not psutil's virtual_memory() on
        Windows: that call takes 5 ms (measured) twice a second, a stutter
        in the interface for a number; GlobalMemoryStatusEx through ctypes
        takes 20 us. Elsewhere psutil, every few seconds."""
        now = time.monotonic()
        if self._mem_free is not None and now - self._mem_free[0] < 2.0:
            return self._mem_free[1]
        gb = 0.0
        try:
            if sys.platform == "win32":
                import ctypes

                class MemoryStatusEx(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong),
                                ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong),
                                ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong),
                                ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
                m = MemoryStatusEx()
                m.dwLength = ctypes.sizeof(m)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                    gb = m.ullAvailPhys / 1e9
            elif psutil is not None:
                gb = psutil.virtual_memory().available / 1e9
        except Exception:
            pass
        self._mem_free = (now, gb)
        return gb

    def _drain_gl_log(self):
        """GL backdrop messages (shader compile errors) -> render log."""
        pending = getattr(self.backdrop, "log", None)
        if pending:
            for line in pending:
                self.log.appendPlainText(f"video: {line}")
            pending.clear()

    # ---------- parameter tabs ----------
    def _build_params(self):
        tabs = QTabWidget()
        # built in this order: the Perform tab makes the voice switches the
        # AudioFX tab's column heads link to, and the Video tab the widgets
        # the Perform tab reads
        self._mode_forms = []                   # the forms with song-only rows to mark
        self.eq = {}                            # (channel, band) -> its dB box: the outputs' in the
                                                # Settings tab, the racks' in the AudioFX grid
        general = self._tab_general()
        sections = self._tab_sections_layers()   # the drums form inside
        video = self._tab_video()
        perform = self._tab_perform()
        self._mark_modes(self._mode_forms)
        tabs.addTab(perform, "Perform")
        tabs.addTab(sections, "Sections")
        tabs.addTab(self._tab_canvas(), "Canvas")
        tabs.addTab(video, "Video")
        audio_fx = self._tab_audio_fx()  # built here, shown after VideoFX
        cycles = self._tab_cycles()  # built here, shown after Macros
        tabs.addTab(self._tab_video_fx(), "VideoFX")
        tabs.addTab(audio_fx, "AudioFX")
        tabs.addTab(self._tab_mixer(), "Mixer")   # its strips come later (_mixer_fill)
        tabs.addTab(self._tab_lfo(), "LFO")
        scenes = self._tab_scenes()  # built here, shown after Macros
        tabs.addTab(self._tab_macros(), "Macros")
        tabs.addTab(scenes, "Scenes")
        tabs.addTab(cycles, "M:C")
        tabs.addTab(self._tab_erae(), "Erae")
        tabs.addTab(self._tab_controls(), "Controls")
        tabs.addTab(general, "Settings")
        tabs.addTab(self._tab_log(), "Help")
        HoverTabs(tabs)                  # hover a tab to open it, no click
        self.params_tabs = tabs
        return tabs

    @staticmethod
    def _frac_setter(widget):
        """x in 0..1 -> widget.setValue over its min..max (spinbox or slider)."""
        def set_frac(x):
            lo, hi = widget.minimum(), widget.maximum()
            v = lo + max(0.0, min(1.0, x)) * (hi - lo)
            # an integer widget rounds (setValue would truncate 9.99 to 9)
            widget.setValue(v if isinstance(widget, QDoubleSpinBox) else int(round(v)))
        return set_frac

    @staticmethod
    def _combo_next(combo):
        if combo.count():
            combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())

    @staticmethod
    def _combo_frac(combo, x):
        """A knob over a combo's items: the first at the bottom, the last
        at the top."""
        n = combo.count()
        if n:
            combo.setCurrentIndex(min(n - 1, int(max(0.0, min(1.0, x)) * n)))

    def _pick_shader_frac(self, x):
        """A knob over the shaders: the bottom of its travel is off, the rest
        is split evenly between the shader files in list order."""
        files = self._shader_pool()
        n = len(files) + 1
        idx = min(n - 1, int(max(0.0, min(1.0, x)) * n))
        if idx == 0:
            if self.shader.currentText() != "off":
                self.select_shader_key(0)
        else:
            name = files[idx - 1].stem
            if self.shader.currentText() != name:
                self.shader.setCurrentText(name)
                self._shader_user_off = False

    def _show_log(self):
        """Bring the Help tab, the log at its bottom, to the front."""
        self.params_tabs.setCurrentWidget(self.log_page)

    def _tab_log(self):
        """The Help tab: a short help above (the logo, the credits, what the
        app does, a quick start, the tools next to it) and the render log
        below, the engine's lines, the video and shader messages, the live
        and MIDI notes, the last 2000 lines; a splitter between the two."""
        help_view = QTextBrowser()
        help_view.setOpenLinks(False)               # every link through _help_link
        help_view.anchorClicked.connect(self._help_link)
        pal = help_view.palette()                   # the manual's links in the accent, not blue
        pal.setColor(QPalette.Link, QColor(255, 150, 110))
        pal.setColor(QPalette.LinkVisited, QColor(255, 150, 110))
        help_view.setPalette(pal)
        help_view.setHtml(self._help_html())
        help_view.setToolTip("What Gacha is and how to start; the manual (README.md next to "
                             "the program) opens here too, from its link")
        self.help_view = help_view
        log_box = QVBoxLayout()
        log_box.setContentsMargins(0, 0, 0, 0)
        log_box.setSpacing(6)
        log_box.addWidget(self.log, stretch=1)
        clear_btn = QPushButton("clear")
        clear_btn.setToolTip("Empty the log")
        clear_btn.clicked.connect(self.log.clear)
        hint = QLabel("log: render engine, video, shaders, live, MIDI: everything "
                      "the app has to say lands here")
        hint.setProperty("role", "sub")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(hint, stretch=1)
        row.addWidget(clear_btn)
        log_box.addLayout(row)
        log_w = QWidget()
        log_w.setLayout(log_box)
        split = QSplitter(Qt.Vertical)
        split.addWidget(help_view)
        split.addWidget(log_w)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setChildrenCollapsible(False)
        outer = QVBoxLayout()
        outer.setContentsMargins(8, 8, 8, 8)
        outer.addWidget(split)
        w = QWidget()
        w.setLayout(outer)
        self.log_page = w
        return w

    def _help_link(self, url):
        """A link in the Help tab: gacha:help and gacha:readme switch the
        pane between the help and the manual, a relative .md next to the
        program (MODEL_CYCLES_MIDI.md) opens there the same way, anything
        else goes to the system browser."""
        if url.scheme() == "gacha":
            self._help_show(url.path())
        elif not url.scheme() and url.path().endswith(".md") and (BASE / url.path()).is_file():
            self._help_show(url.path())
        else:
            QDesktopServices.openUrl(url)

    def _help_show(self, what):
        """The Help tab's pane: the help ("help") or a Markdown file next
        to the program ("readme" for README.md, else its name), rendered by
        Qt, a link back to the help at both ends."""
        if what == "help":
            self.help_view.setHtml(self._help_html())
            return
        name = "README.md" if what == "readme" else what
        try:
            text = (BASE / name).read_text(encoding="utf-8")
        except OSError as e:
            self.log.appendPlainText(f"help: {name}: {e}")
            return
        back = "[← back to the help](gacha:help)\n\n"
        self.help_view.setMarkdown(back + text + "\n\n" + back)
        self.help_view.verticalScrollBar().setValue(0)

    @staticmethod
    def _help_html():
        """The Help tab's text: the logo, the credits, what the app does in
        a few lines, a quick start and the tools that come with it."""
        import html as _html
        link = 'style="color: rgb(255, 150, 110);"'
        tools = (
            ("Prepare samples\u2026 (Samples tab) / gacha_prep.py",
             "the one-shot cutter: a recording of single notes (a guitar, a bell, a voice) "
             "or a video's sound becomes a set of one-shots, each cropped to its own attack "
             "and decay, pitched and named by its note; drag the cuts, hear them, export"),
            ("gacha_bank.py",
             "a sample set out of a folder of long recordings: random excerpts of a few "
             "seconds each, levelled, into samples/&lt;set&gt;/ (hours of sessions do not "
             "fit in RAM as they are)"),
            ("Fetch (Videos tab) / gacha_fetch.py",
             "a clip from the web into videos/ with yt-dlp, then transcoded"),
            ("Split (Videos tab) / gacha_split.py",
             "a long video (a film, a tape) cut into parts of so many seconds, as the set "
             "folder videos/&lt;name&gt;/, so the ticks choose which stretches a show may use"),
            ("gacha_transcode.py",
             "every backdrop video to 1080p MJPEG, where a seek lands in 15 ms instead of "
             "stalling the picture on the downbeat"),
            ("gacha_syncdemo.py",
             "a test clip whose picture shows the note you hear, for the picture-follows-"
             "sound mode"),
            ("gacha_bench.py",
             "what one audio block costs offline, state by state, for a block size"),
        )
        tool_rows = "".join(f"<tr><td style='padding: 2px 14px 2px 0;'><b>{name}</b></td>"
                            f"<td style='padding: 2px 0;'>{what}</td></tr>" for name, what in tools)
        logo = _html.escape(BANNER.strip("\n"))
        return f"""
<pre style="color: rgb(255, 150, 110); font-size: 12px; line-height: 1.0;">{logo}</pre>
<p style="font-size: 26px;"><b>Gacha</b> &mdash; a slot machine for songs</p>
<p style="font-size: 21px;">Patrick S&eacute;bastien Coulombe<br>
<a {link} href="https://workinprogress.ca">workinprogress.ca</a> &middot;
<a {link} href="https://github.com/patricksebastien/Gacha">github.com/patricksebastien/Gacha</a> &middot;
<a {link} href="gacha:readme">the manual</a></p>

<p><b>What it does.</b> Point it at folders of samples (or record takes of whatever is
plugged in) and every pull is a new track: a drum kit carved out of random samples,
textures looped, reversed and run through random effect chains, chops, a sub bass in the
key the textures land in, breaks and drops, arranged into sections. On stage it renders
one section at a time from the same material: the next one lands on the bar, the live input
and the sections blend under the A/B pedal, each stem has its own effect rack, and the
picture (videos, a camera, shaders) follows the music. Every knob, switch and pad is a key
and a MIDI binding, and the drum hits can leave as MIDI notes for a drum machine.</p>

<p><b>Quick start.</b></p>
<ol>
<li>Put samples in <b>samples/&lt;set&gt;/</b>, one folder per set, and tick them in the
<b>Samples</b> tab (Refresh after adding files). Videos go in <b>videos/</b>.</li>
<li><b>Generate</b> renders a whole song into <b>output/</b>, a wav with its section map
(.json) and stems; the Sections tab's knobs shape it.</li>
<li>For a show: open the audio output in <b>Settings</b>, then in <b>Perform</b> press
<b>N</b> for a section (rendered ahead, the next lands on the bar), <b>Shift+N</b> to stop,
<b>[</b> / <b>]</b> or an expression pedal for A/B, <b>F1</b> to <b>F4</b> for the stems,
<b>E</b> for a one-shot, <b>A</b> for the live input through, <b>R</b> to record a take as
new material.</li>
<li>MIDI binding, the quick way: <b>Ctrl-click</b> any knob, switch, menu or slider anywhere
in the interface, then move or press the controller, and that control is bound (the control
keeps its value; a second Ctrl-click cancels). <b>Alt-click</b> a control to remove its
binding. The <b>Controls</b> tab has every row with its key and its binding: click a row's
MIDI cell to learn there, Delete clears it. <b>Erae</b> lays the pads out on an Erae 2,
<b>M:C</b> drives a Model:Cycles over MIDI.</li>
<li>The manual: <a {link} href="gacha:readme">README.md</a>, opens here; the box's MIDI
surface: <a {link} href="MODEL_CYCLES_MIDI.md">MODEL_CYCLES_MIDI.md</a>; the styles, their
feels, the kinds and auto fx in tables: <a {link} href="README_STYLES_FX.md">README_STYLES_FX.md</a>.
All three sit next to the program.</li>
</ol>

<p><b>Tools.</b></p>
<table>{tool_rows}</table>
"""

    def _split_dragged(self, *_):
        a, b = self.split.sizes()
        if a + b > 0:
            self._split_ratio = a / (a + b)

    def _apply_split(self):
        w = self.split.width()
        if w > 0:
            right = self._split_right_min if self._split_ratio is None                 else int(w * (1 - self._split_ratio))
            self.split.blockSignals(True)
            self.split.setSizes([max(0, w - right), right])
            self.split.blockSignals(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "split"):
            # the splitter gets its new width after this event: apply then
            QTimer.singleShot(0, self._apply_split)

    def _tab_controls(self):
        """Every action, grouped, with its key and its MIDI binding. Click
        the MIDI cell of a row and the next message from a ticked controller
        becomes that row's binding (MIDI learn); Delete clears the row."""
        outer = QVBoxLayout()
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)
        self.midi_ports = QListWidget()
        self.midi_ports.setToolTip(
            "MIDI inputs. Tick every controller you play from: a foot "
            "controller and a pad at once is fine, they all feed the same "
            "map. A port that is not plugged in shows greyed and opens by "
            "itself when it appears.")
        self.midi_ports.setMaximumHeight(72)
        self.midi_ports.itemChanged.connect(self._midi_ports_changed)
        rescan = QPushButton("rescan")
        rescan.setToolTip("Look for controllers plugged in since launch "
                          "(done every 2 s anyway)")
        rescan.clicked.connect(self._midi_refresh_ports)
        self.midi_last = QLabel("no MIDI yet" if MIDI_AVAILABLE else
                                "MIDI off: pip install mido python-rtmidi")
        self.midi_last.setProperty("role", "sub")
        outer.addWidget(QLabel("MIDI inputs"))
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.midi_ports, stretch=1)
        side = QVBoxLayout()
        side.addWidget(rescan)
        side.addStretch(1)
        top.addLayout(side)
        outer.addLayout(top)
        outer.addWidget(self.midi_last)
        outer.addWidget(self._midi_out_panel())

        tree = QTreeWidget()
        tree.setColumnCount(4)
        tree.setHeaderLabels(["key", "action", "what it does", "MIDI"])
        tree.setRootIsDecorated(True)
        tree.setUniformRowHeights(True)
        tree.setToolTip("The performer's actions. Click a row's MIDI cell, "
                        "then press the switch, hit the pad or move the "
                        "pedal that should do it. Delete clears the row.")
        groups = {}
        self.midi_items = {}
        for group, ident, key, what in KEYMAP:
            if group not in groups:
                g = QTreeWidgetItem([KEYMAP_GROUPS.get(group, group), "", "", ""])
                g.setFlags(g.flags() & ~Qt.ItemIsSelectable)
                tree.addTopLevelItem(g)
                groups[group] = g
            item = QTreeWidgetItem([key, ident, what, ""])
            item.setData(0, Qt.UserRole, ident)
            groups[group].addChild(item)
            self.midi_items[ident] = item
        tree.expandAll()
        # the panel is short of room: rows 20 % lower than the style gives
        # them, with the font down by as much (15 -> 12 px) so it still fits
        row_h = tree.sizeHintForRow(0)           # what the style would give a row
        if row_h > 0:                            # (the app's stylesheet ignores item hints)
            tree.setStyleSheet(f"QTreeWidget {{ font-size: 12px; }} "
                               f"QTreeWidget::item {{ height: {max(13, round(row_h * 0.8))}px; }}")
        for group in groups:                     # long knob lists: folded at first
            if group in ("grade", "fx", "vfx", "canvas", "keep", "lfo", "scene", "macro") \
                    or group.startswith("rack_") \
                    or group.startswith("mc_") and group != "mc_focus" \
                    or group.startswith("audio_") and group != "audio_focus":
                groups[group].setExpanded(False)
        for c in range(3):
            tree.resizeColumnToContents(c)
        tree.itemClicked.connect(self._midi_tree_clicked)
        for key in (Qt.Key_Delete, Qt.Key_Backspace):
            sc = QShortcut(QKeySequence(key), tree)
            sc.setContext(Qt.WidgetShortcut)
            sc.activated.connect(self._midi_clear_selected)
        self.controls_tree = tree
        tree.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        tree.setMinimumHeight(160)          # the page gives it the rest, and scrolls
        outer.addWidget(tree, stretch=1)
        clear_btn = QPushButton("clear binding")
        clear_btn.setToolTip("Forget the MIDI binding of the selected row")
        clear_btn.clicked.connect(self._midi_clear_selected)
        defaults_btn = QPushButton("defaults")
        defaults_btn.setToolTip("Back to the stock map: notes from C1 up, "
                                "one per button, CC 11 for A/B, channel 1; the "
                                "audio racks on channel 2, the drum voices on 3")
        defaults_btn.clicked.connect(self._midi_defaults)
        hint = self._info("none of these bring the hidden interface back; a button "
                      "fires on note on, program change or a CC going above 63; "
                      "a knob row takes a CC over the widget's whole range. "
                      "Learn from the interface: Ctrl-click any knob, switch, menu or "
                      "slider, then move or press the controller; this adds to what the "
                      "controller drives already, so one knob can turn several cells "
                      "(a shared row shows (+1), its tooltip names the others). "
                      "Alt-click a control to unbind its row. The MIDI cell here still "
                      "replaces: it takes the controller away from its other rows.")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(hint, stretch=1)
        row.addWidget(clear_btn)
        row.addWidget(defaults_btn)
        outer.addLayout(row)
        w = QWidget()
        w.setLayout(outer)
        # the page scrolls, vertically only, when the pane is shorter than
        # the ports, the MIDI out panel and the table together, instead of
        # pushing the bottom out of sight
        area = self._scrolling(w)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return area

    def _midi_out_panel(self):
        """The drum hits of the section and the song as notes on one output
        port, for a drum machine elsewhere (Bitwig over a loopMIDI cable) to
        play them; see the module note of gacha_audio.py."""
        # a plain widget with its title as a label, like the VST section of
        # the AudioFX tab (a QGroupBox draws its title over the first row
        # under the app's stylesheet)
        box = QVBoxLayout()
        box.setContentsMargins(0, 4, 0, 0)
        box.setSpacing(2)
        box.addWidget(QLabel("MIDI out: the drum hits as notes"))
        form = QFormLayout()
        form.setContentsMargins(8, 2, 8, 4)
        form.setVerticalSpacing(2)
        self.midi_out_on = QPushButton("off")
        self.midi_out_on.setCheckable(True)
        self.midi_out_on.setFixedWidth(52)              # "on" / "off", no more
        self.midi_out_on.setToolTip(
            "Send every drum hit of the playing section and song as a MIDI "
            "note on the port to the right, as it sounds (or ahead of it, see "
            "lead). Also a MIDI button, midi_out in the section engine group. "
            "Remembered.")
        self.midi_out_port = QComboBox()
        self.midi_out_port.setSizeAdjustPolicy(QComboBox.AdjustToContents)   # as wide as its names
        self.midi_out_port.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.midi_out_port.setToolTip(
            "The MIDI output the notes go to. Windows has no virtual MIDI port "
            "of its own: install loopMIDI (free), make a port, pick it here and "
            "as an input in Bitwig. Rescanned every 2 s with the inputs.")
        self.midi_out_status = QLabel("off")
        self.midi_out_status.setProperty("role", "sub")
        # takes what is left of the row; a long status never widens the tab
        self.midi_out_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        form.addRow("send", self._row([("", self.midi_out_on), ("port", self.midi_out_port),
                                       ("", self.midi_out_status)]))
        self.midi_out_channel = QSpinBox(minimum=1, maximum=16, value=10)
        self.midi_out_channel.setToolTip("MIDI channel of the notes; 10 is the GM drum channel. "
                                         "Greyed with the M:C tab's tracks tick on: the hits "
                                         "go out on the box's six track channels.")
        self.midi_out_lead = QSpinBox(minimum=-100, maximum=500, value=0, suffix=" ms")
        self.midi_out_lead.setToolTip(
            "How early each note leaves, in ms, counted from the moment our "
            "own hit is heard. The hits are known ahead, so any lead works: "
            "set it to the receiver's output latency (Bitwig shows it in its "
            "audio settings) and its drums land on ours; negative sends late.")
        self.midi_out_gate = QSpinBox(minimum=5, maximum=1000, value=50, suffix=" ms")
        self.midi_out_gate.setToolTip("Note on to note off; drum samplers usually ignore it")
        self.midi_out_only = QCheckBox("silence own drums")
        self.midi_out_only.setToolTip(
            "While sending, our six drum voices are silent so the receiver's "
            "drums replace them instead of doubling them; the sub bass stays. "
            "F1 still switches everything out.")
        self.midi_out_follow = QCheckBox("follow mutes")
        self.midi_out_follow.setToolTip(
            "Ticked, F1 and the Perform tab's voice switches and solos take the "
            "notes out with the sound. Off (the default) every hit goes out "
            "whatever is muted or soloed here: the receiver mutes its own tracks. "
            "Remembered.")
        form.addRow("notes", self._row([("channel", self.midi_out_channel),
                                        ("lead", self.midi_out_lead),
                                        ("gate", self.midi_out_gate),
                                        ("", self.midi_out_only),
                                        ("", self.midi_out_follow)]))
        self.midi_out_notes = {}
        pairs = []
        for role in DRUM_ROLES:
            sp = QSpinBox(minimum=-1, maximum=127, value=DRUM_NOTES[role])
            sp.setSpecialValueText("off")
            sp.setToolTip(f"The note the {DRUM_LABELS[role]} goes out as (General MIDI: "
                          f"{DRUM_NOTES[role]}); off sends none")
            self.midi_out_notes[role] = sp
            pairs.append((DRUM_LABELS[role], sp))
        gm = QPushButton("GM")
        gm.setToolTip("The General MIDI drum notes back: kick 36, snare 38, closed hat 42, "
                      "open hat 46, ride 51, hat stutter 44 (pedal hat). For a Model:Cycles "
                      f"every drum at {CYCLES_ROOT} instead, the box's root (the M:C tab's "
                      "tracks tick does that on a GM map).")
        gm.clicked.connect(self._midi_out_gm)
        pairs.append(("", gm))
        form.addRow("map", self._row(pairs))
        self.midi_out_clock = QCheckBox("MIDI clock")
        self.midi_out_clock.setToolTip(
            "Send MIDI clock (24 ticks a beat) on the port at all times: at the "
            "live tempo while nothing plays, and on the playing section's own beat "
            "grid, under the same lead as the notes, so a receiver's beat sits on "
            "our hits. The Model:Cycles needs CLK IN on and follows the tempo from "
            "the ticks alone. Remembered.")
        self.midi_out_transport = QCheckBox("start / stop")
        self.midi_out_transport.setToolTip(
            "Send Start when a section starts from silence (just before the tick "
            "on its downbeat, so the receiver's step 1 is our bar 1; entered late "
            "on a Link bar, on the next bar) and Stop when the sections stop or "
            "the port closes. Only with the clock: a receiver that gets Start "
            "without ticks stands still. Remembered.")
        self.midi_out_sync_status = QLabel("")
        self.midi_out_sync_status.setProperty("role", "sub")
        self.midi_out_sync_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        form.addRow("sync", self._row([("", self.midi_out_clock), ("", self.midi_out_transport),
                                       ("", self.midi_out_sync_status)]))
        # the metronome (gacha_metro): a click on every beat into the mix
        # (the audio output open), and a note per beat on the port
        self.midi_metro = QCheckBox("metronome")
        self.midi_metro.setToolTip(
            "A click on every beat, higher and louder on the one, into the mix (the audio "
            "output open, Settings tab): on the playing section's own beat grid, through the "
            "gears and a tape stop, or on the live clock (tap, downbeat, BPM box, Link) with "
            "nothing playing. With the port open every beat also goes out as a note on the "
            "notes' channel, under the same lead as the hits: the one as the first note "
            "next to it at velocity 127, beats 2, 3 and 4 as the second at 90. Remembered; "
            "a MIDI button, metronome in the section engine group.")
        self.midi_metro_one = QSpinBox(minimum=-1, maximum=127, value=76)
        self.midi_metro_one.setSpecialValueText("off")
        self.midi_metro_one.setToolTip("The downbeat's note on the MIDI out (General MIDI: "
                                       "76, hi wood block); off sends none for the one")
        self.midi_metro_note = QSpinBox(minimum=-1, maximum=127, value=77)
        self.midi_metro_note.setSpecialValueText("off")
        self.midi_metro_note.setToolTip("The note of beats 2, 3 and 4 on the MIDI out (General "
                                        "MIDI: 77, low wood block); off sends none for them")
        form.addRow("click", self._row([("", self.midi_metro), ("one", self.midi_metro_one),
                                        ("beats", self.midi_metro_note)]))
        box.addLayout(form)
        w = QWidget()
        w.setLayout(box)
        if not MIDI_AVAILABLE:
            w.setEnabled(False)
        return w

    # ---------- Model:Cycles ----------
    def _tab_cycles(self):
        """The Model:Cycles' sound over CC (gacha_midi.CYCLES_PARAMS): a
        knob per parameter per track, out on the MIDI out's port on the
        track's channel, the box's delay and reverb on the FX channel, and a
        retrig done from here (the box's own has no CC). Every cell is a
        knob the MIDI map, the LFOs, the macros and the scenes reach."""
        sv = self.settings.value
        self.mc = {}                        # (track 1..6 or "fx", key) -> widget
        self.mc_toggles = {}                # ident -> the switches among them
        self._mc_retrig_src = {t: set() for t in MC_TRACKS}
        self._mc_save_timer = QTimer(self)
        self._mc_save_timer.setSingleShot(True)
        self._mc_save_timer.setInterval(400)
        self._mc_save_timer.timeout.connect(self._mc_save)
        try:
            saved = json.loads(sv("mc/values", "") or "{}")
            if not isinstance(saved, dict):
                saved = {}
        except (ValueError, TypeError):
            saved = {}
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        title = QLabel("Elektron Model:Cycles")
        title.setStyleSheet("font-size: 20px; font-weight: bold; padding: 2px 8px;")
        outer.addWidget(title)
        hint = self._info(
            "The box's sound from here, over CC on the MIDI out's port (Controls tab, on "
            "and pointed at the box; its notes' side of the box is the row below, the hits "
            "on the track channels, the voicing and the octaves): a column per track on "
            "its channel, 1 to 6, the drum "
            "the tracks tick above sends there under its number. Every cell is a knob for "
            "the MIDI map, the LFOs, the macros and the scenes; the box needs RCV CC on. "
            "Pitch glides on the box (it slews CC), machine and the LFO menus go out as the "
            "menu's index, to verify by ear. Retrig: hold a track's button, the track's note "
            "again at the rate below until let go. With the Model-TG firmware a track's "
            "machine can be the sampler: its four knobs are then the color to contour cells, "
            "named after the mode row (set it to what the box shows, it is not sent), its "
            "pitch cell is left alone, and in slice mode the note picks the slice "
            f"({CYCLES_SLICE_NOTE} is slice 1, the root {CYCLES_ROOT} slice "
            f"{CYCLES_ROOT - CYCLES_SLICE_NOTE + 1}).")
        # the MIDI out's side of the box (the port itself is the Controls tab's):
        # the hits on the track channels, the voicing, the octaves per track
        self.midi_out_cycles = QCheckBox("hits on the tracks")
        self.midi_out_cycles.setToolTip(
            "The MIDI out's receiver is this box: each drum goes out on its own "
            "track channel instead of the Controls tab's one channel, kick 1, snare 2, "
            "closed hat 3, open hat 4, ride 5, hat stutter 6 (the box's default T1-6 IN "
            "channels; RCV NOTE must be on). A note on a track channel plays that "
            f"track chromatically, so the Controls tab's map is the pitch of each: {CYCLES_ROOT} "
            "(C4, the box's root) leaves the track's own tuning alone, and ticking this on "
            "a map still at the GM notes puts it there on every drum. Move a drum up or "
            "down in the map to pitch that track. Remembered.")
        self.midi_out_voicing = QCheckBox("style voicing")
        self.midi_out_voicing.setToolTip(
            "Ticked, the drum style the section (or the song) was patterned in "
            "pitches its hits: each note leaves the map's note by some semitones, "
            "by the hit's role, its 16th step in the bar and its velocity. Meant "
            "for a receiver whose drum plays chromatically, the box's track "
            "channels or a sampler's pad: on a GM kit the shifted notes land on "
            "other drums. " + " ".join(f"{s}: {w}." for s, w in STYLE_VOICING.items())
            + " The other styles send the map as is. And the whole kit is moved "
            "into the section's key, the root the sub bass plays (a song's per "
            "section): every hit's note takes the root's shift, B one down, G a "
            "fourth down, so with each track tuned so the map's note sounds a C "
            "the box is tuned to the samples; a style that reaches a third takes "
            "the key's own, major or minor. With the tracks tick the sub bass's "
            "note goes out on the one of every bar (the root, its fifth on the "
            "rolled bars, the bar's own pitch with the per-bar tick of the Sections "
            "tab; the root on a bar without a sub), held for most of the bar, on "
            "the ride's and the hat stutter's tracks, T5 and T6, a Tone and a Chord "
            "machine by default: the key under the kit, besides those tracks' own "
            "hits in key. The drum pads are never shifted. Off by default, "
            "remembered.")
        self.midi_out_oct = {}
        mc_row = [("", self.midi_out_cycles), ("", self.midi_out_voicing)]
        for i, role in enumerate(DRUM_ROLES):
            sp = QSpinBox(minimum=-5, maximum=5, value=0, prefix=f"T{i + 1} ")
            sp.setToolTip(
                f"Octaves for the {DRUM_LABELS[role]}'s notes (the box's T{i + 1}) with "
                "the voicing on, up to five either way from the map's note, live: the "
                "drum's hits and, on the ride's and the hat stutter's tracks, the root "
                "notes too. On the box that is the track's pitch: a tone or a chord "
                "machine down there is the bass, up there the pad; how far a track "
                "really plays is the box's own range. Nothing with the voicing off. "
                "Remembered.")
            self.midi_out_oct[role] = sp
            mc_row.append(("oct" if i == 0 else "", sp))
        outer.addWidget(self._row([("MIDI out", mc_row[0][1])] + mc_row[1:]))
        self.mc_status = QLabel("")
        self.mc_status.setProperty("role", "sub")
        self.mc_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.mc_focus = QComboBox()
        self.mc_focus.addItems([f"T{t} {VOICE_SHORT[MC_ROLE[t]]}" for t in MC_TRACKS])
        self.mc_focus.setToolTip("The track the focused knob rows of the Controls tab act "
                                 "on; the focus buttons switch it from a controller")
        self.mc_fx_channel = QSpinBox(minimum=1, maximum=16)
        self.mc_fx_channel.setValue(sv("mc/fx_channel", 9, type=int))
        self.mc_fx_channel.setToolTip("The channel the delay and reverb CCs go out on: the "
                                      "box's CONFIG > MIDI > IN CHAN > FX IN. Remembered.")
        self.mc_fx_channel.valueChanged.connect(self._mc_fx_channel_changed)
        send_btn = QPushButton("send all")
        send_btn.setToolTip("Every value of the tab to the box again: after it powers up, "
                            "a pattern change or a knob turned on the box itself")
        send_btn.clicked.connect(self._mc_send_all)
        defaults_btn = QPushButton("defaults")
        defaults_btn.setToolTip("Every cell back to a plain setting (the box's own defaults "
                                "as far as known) and sent")
        defaults_btn.clicked.connect(self._mc_defaults)
        outer.addWidget(self._row([("", self.mc_status), ("focus", self.mc_focus),
                                   ("FX channel", self.mc_fx_channel), ("", send_btn),
                                   ("", defaults_btn)]))
        grid = QGridLayout()
        grid.setContentsMargins(8, 4, 8, 4)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        for c, t in enumerate(MC_TRACKS):
            hdr = QLabel(f"T{t}  {VOICE_SHORT[MC_ROLE[t]]}")
            hdr.setAlignment(Qt.AlignCenter)
            hdr.setToolTip(f"Track {t} of the box, MIDI channel {t}: where the "
                           f"{DRUM_LABELS[MC_ROLE[t]]} goes with the tracks tick on")
            grid.addWidget(hdr, 0, c + 1)
        for r, (key, cc, label, kind, default, what) in enumerate(CYCLES_PARAMS, start=1):
            lbl = QLabel(label)
            lbl.setProperty("role", "sub")
            lbl.setToolTip(f"CC {cc}: {what}")
            grid.addWidget(lbl, r, 0)
            for c, t in enumerate(MC_TRACKS):
                w = self._mc_cell(t, key, saved.get(f"{t}_{key}"))
                w.setToolTip(f"Track {t} {label} (CC {cc} on channel {t}): {what}")
                grid.addWidget(w, r, c + 1)
        r = len(CYCLES_PARAMS) + 1
        lbl = QLabel("retrig")
        lbl.setProperty("role", "sub")
        lbl.setToolTip("Hold: the track's note (the map in the Controls tab, the root when "
                       "off) again and again at the retrig rate below, the velocity fading "
                       "as set, until let go. The box's RETRIG key done from here, since the "
                       "box takes no CC for it. A MIDI button per track, held.")
        grid.addWidget(lbl, r, 0)
        self.mc_retrig_btns = {}
        for c, t in enumerate(MC_TRACKS):
            b = QPushButton("hold")
            b.setCheckable(True)
            b.setToolTip(f"Track {t} retrig: latched for the mouse; a MIDI note or CC holds "
                         "it while down")
            b.toggled.connect(lambda on, t=t: self._mc_retrig_hold(t, "ui", on))
            self.mc_retrig_btns[t] = b
            grid.addWidget(b, r, c + 1)
        r += 1
        lbl = QLabel("mode")
        lbl.setProperty("role", "sub")
        lbl.setToolTip("The sampler track's playback mode as set on the box (Model-TG, "
                       "SETTINGS + PRESET): one shot, loop, slice, granular, stretch, pluck or "
                       "wave. Nothing goes out; it names the four knob cells above after what "
                       "they do in that mode. Only a sampler track has it.")
        grid.addWidget(lbl, r, 0)
        self.mc_mode = {}
        for c, t in enumerate(MC_TRACKS):
            m = QComboBox()
            m.addItems([name for name, *_ in CYCLES_SAMPLER_MODES])
            try:
                idx = int(saved.get(f"{t}_mode", 0))
            except (TypeError, ValueError):
                idx = 0
            m.setCurrentIndex(max(0, min(m.count() - 1, idx)))
            m.setToolTip(f"Track {t} sampler mode, as the box has it (not sent); names the "
                         "cells above")
            m.currentIndexChanged.connect(lambda *_a, t=t: self._mc_mode_changed(t))
            self.mc_mode[t] = m
            grid.addWidget(m, r, c + 1)
        for t in MC_TRACKS:
            self._mc_relabel(t)
        grid.setColumnStretch(0, 0)
        for c in range(len(MC_TRACKS)):
            grid.setColumnStretch(c + 1, 1)
        outer.addLayout(grid)
        form = QFormLayout()
        form.setContentsMargins(8, 2, 8, 4)
        form.setVerticalSpacing(2)
        self.mc_retrig_rate = QComboBox()
        self.mc_retrig_rate.addItems([name for name, _f in CYCLES_RETRIG_RATES])
        rate = str(sv("mc/retrig_rate", "1/16"))
        self.mc_retrig_rate.setCurrentText(
            rate if self.mc_retrig_rate.findText(rate) >= 0 else "1/16")
        self.mc_retrig_rate.setToolTip("A note every this much of a bar, at the live tempo: "
                                       "1/16 one a step, 1/32 two, 1/12 triplets, the box's "
                                       "own list. Remembered; a MIDI knob.")
        self.mc_retrig_len = QComboBox()
        self.mc_retrig_len.addItems([name for name, _f in CYCLES_RETRIG_LENS])
        ln = str(sv("mc/retrig_len", "1 step"))
        self.mc_retrig_len.setCurrentText(
            ln if self.mc_retrig_len.findText(ln) >= 0 else "1 step")
        self.mc_retrig_len.setToolTip("How long the velocity fade takes, in sixteenth "
                                      "steps; inf is a flat curve. Remembered; a MIDI knob.")
        self.mc_retrig_fade = QSpinBox(minimum=-128, maximum=127)
        self.mc_retrig_fade.setValue(sv("mc/retrig_fade", 0, type=int))
        self.mc_retrig_fade.setToolTip("The box's FDE: -128 fades the velocity out to "
                                       "nothing over the length, -64 to half, 0 flat, 64 "
                                       "fades in from half, 127 from nothing. Remembered; a "
                                       "MIDI knob.")
        self.mc_retrig_vel = QSpinBox(minimum=1, maximum=127)
        self.mc_retrig_vel.setValue(sv("mc/retrig_vel", 100, type=int))
        self.mc_retrig_vel.setToolTip("The velocity the curve starts from (the box's PAD "
                                      "menu says what it shapes). Remembered; a MIDI knob.")
        for w in (self.mc_retrig_rate, self.mc_retrig_len):
            w.currentIndexChanged.connect(self._mc_retrig_settings_changed)
        for w in (self.mc_retrig_fade, self.mc_retrig_vel):
            w.valueChanged.connect(self._mc_retrig_settings_changed)
        form.addRow("retrig", self._row([("rate", self.mc_retrig_rate),
                                         ("length", self.mc_retrig_len),
                                         ("fade", self.mc_retrig_fade),
                                         ("velocity", self.mc_retrig_vel)]))
        pairs = []
        for key, cc, label, kind, default, what in CYCLES_FX_PARAMS:
            w = self._mc_cell("fx", key, saved.get(f"fx_{key}"))
            w.setToolTip(f"{label} (CC {cc} on the FX channel): {what}")
            pairs.append((label, w))
        form.addRow("delay / reverb", self._row(pairs))
        outer.addLayout(form)
        outer.addWidget(hint)                  # the notes at the end of the page
        w = QWidget()
        w.setLayout(outer)
        if not MIDI_AVAILABLE:
            w.setEnabled(False)
        area = self._scrolling(w)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return area

    @staticmethod
    def _mc_ident(t, key):
        return f"mc_fx_{key}" if t == "fx" else f"mc_{t}_{key}"

    def _mc_cell(self, t, key, saved):
        """One cell of the tab: a switch, a menu or a spinbox after the
        parameter's kind, at its saved value (the default without one)."""
        _cc, _label, kind, default, _what = MC_PARAM[key]
        if kind == "on":
            w = QCheckBox("")
            w.setChecked(bool(saved) if saved is not None else bool(default))
            w.toggled.connect(lambda *_a, t=t, key=key: self._mc_changed(t, key))
            self.mc_toggles[self._mc_ident(t, key)] = w
        elif kind == "list":
            w = QComboBox()
            w.addItems(CYCLES_LISTS[key])
            if w.count() > 8:
                searchable(w)
            try:
                idx = int(saved) if saved is not None else int(default)
            except (TypeError, ValueError):
                idx = int(default)
            w.setCurrentIndex(max(0, min(w.count() - 1, idx)))
            w.currentIndexChanged.connect(lambda *_a, t=t, key=key: self._mc_changed(t, key))
        else:
            lo, hi = CYCLES_RANGES[kind]
            w = McSpin(minimum=lo, maximum=hi)
            if kind in ("pct", "swing"):
                w.setSuffix(" %")
            elif kind == "semi":
                w.setSuffix(" st")
            w.setButtonSymbols(QAbstractSpinBox.NoButtons)
            try:
                v = int(saved) if saved is not None else int(default)
            except (TypeError, ValueError):
                v = int(default)
            w.setValue(max(lo, min(hi, v)))
            w.valueChanged.connect(lambda *_a, t=t, key=key: self._mc_changed(t, key))
        self.mc[(t, key)] = w
        return w

    def _mc_value(self, t, key):
        """A cell's value as the tab shows it (a switch as a bool, a menu
        as its index)."""
        w = self.mc[(t, key)]
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QComboBox):
            return w.currentIndex()
        return w.value()

    def _mc_changed(self, t, key):
        self._mc_save_timer.start()
        self._mc_send(t, key)
        if key == "machine":
            self._mc_relabel(t)

    def _mc_mode_changed(self, t):
        self._mc_save_timer.start()
        self._mc_relabel(t)

    def _mc_is_sampler(self, t):
        """Track t's machine cell says the Model-TG sampler."""
        return t != "fx" and CYCLES_MACHINES[self._mc_value(t, "machine")] == "sampler"

    def _mc_relabel(self, t):
        """Track t's cells after its machine: on the sampler the four machine
        knobs carry the mode's names (a prefix in the cell, the job in the
        tooltip), the pitch cell is greyed and the mode menu live; on an FM
        machine the plain cells and no mode."""
        sampler = self._mc_is_sampler(t)
        mode = self.mc_mode[t]
        mode.setEnabled(sampler)
        name, shorts, longs = CYCLES_SAMPLER_MODES[mode.currentIndex()]
        for key, short, long_ in zip(CYCLES_SAMPLER_KNOBS, shorts, longs):
            cc, label, _kind, _d, what = MC_PARAM[key]
            w = self.mc[(t, key)]
            if sampler:
                w.setPrefix(short + " ")
                w.setToolTip(f"Track {t} sampler, {name} mode: {long_} (the {label} slot, "
                             f"CC {cc} on channel {t}, to verify on the box)")
            else:
                w.setPrefix("")
                w.setToolTip(f"Track {t} {label} (CC {cc} on channel {t}): {what}")
        cc, label, _kind, _d, what = MC_PARAM["pitch"]
        w = self.mc[(t, "pitch")]
        w.setEnabled(not sampler)
        w.setToolTip(f"Track {t} sampler: not sent, the pitch CC would pin the pitch and end "
                     "note tracking; tune it from the note map in the Controls tab" if sampler
                     else f"Track {t} {label} (CC {cc} on channel {t}): {what}")

    def _mc_send(self, t, key, force=False):
        """A cell to the box: its CC on the track's channel (the FX channel
        for the delay and reverb); the LFO depth's fine LSB as 0."""
        mo = getattr(self, "midi_out", None)
        if mo is None or not mo.is_open:
            return
        if key == "pitch" and self._mc_is_sampler(t):
            return                      # it would pin the sampler's pitch
        cc, _label, kind, _default, _what = MC_PARAM[key]
        ch = self.mc_fx_channel.value() if t == "fx" else t
        mo.cc(ch, cc, cycles_cc_value(kind, self._mc_value(t, key)), force)
        if key == "lfo_depth":
            mo.cc(ch, 110, 0, force)

    def _mc_send_all(self):
        if not self.midi_out.is_open:
            self.log.appendPlainText("m:c: the MIDI out is closed, nothing sent")
            return
        for t, key in self.mc:
            self._mc_send(t, key, force=True)
        self.log.appendPlainText(f"m:c: every value sent to {self.midi_out.label}")

    def _mc_defaults(self):
        for (t, key), w in self.mc.items():
            default = MC_PARAM[key][3]
            if isinstance(w, QCheckBox):
                w.setChecked(bool(default))
            elif isinstance(w, QComboBox):
                w.setCurrentIndex(int(default))
            else:
                w.setValue(int(default))

    def _mc_save(self):
        values = {("fx_" if t == "fx" else f"{t}_") + key: self._mc_value(t, key)
                  for t, key in self.mc}
        values.update({f"{t}_mode": m.currentIndex() for t, m in self.mc_mode.items()})
        self.settings.setValue("mc/values", json.dumps(values))

    def _mc_fx_channel_changed(self, ch):
        self.settings.setValue("mc/fx_channel", int(ch))
        for key, *_ in CYCLES_FX_PARAMS:
            self._mc_send("fx", key, force=True)
        self._mc_status()

    def _mc_focused(self, key):
        """An action on the focused track's cell `key`: a knob's 0..1 for
        a spinbox or a menu, a toggle for a switch."""
        kind = MC_PARAM[key][2]

        def act(x=None):
            w = self.mc[(self.mc_focus.currentIndex() + 1, key)]
            if kind == "on":
                w.toggle()
            elif kind == "list":
                self._combo_frac(w, x)
            else:
                self._frac_setter(w)(x)
        return act

    def _mc_retrig_hold(self, t, source, on):
        """Track t's retrig held (`on`) or let go by `source`: "midi" or
        "ui" (the latching button). It runs while any of them holds it; a
        new hold restarts the velocity curve."""
        srcs = self._mc_retrig_src[t]
        if on:
            srcs.add(source)
        else:
            srcs.discard(source)
        held = bool(srcs)
        b = self.mc_retrig_btns[t]
        if b.isChecked() != held:
            b.blockSignals(True)
            b.setChecked(held)
            b.blockSignals(False)
        if held:
            self._mc_retrig_start(t)
        else:
            self.midi_out.retrig_stop(t)
        self._mc_status()

    def _mc_retrig_start(self, t):
        note = self.midi_out_notes[MC_ROLE[t]].value()
        if note < 0:
            note = CYCLES_ROOT
        bar_s = 240.0 / max(1e-6, self.tempo.bpm)
        rate = dict(CYCLES_RETRIG_RATES).get(self.mc_retrig_rate.currentText(), 1 / 16)
        steps = dict(CYCLES_RETRIG_LENS).get(self.mc_retrig_len.currentText(), 1.0)
        self.midi_out.retrig_start(t, note, self.mc_retrig_vel.value(), rate * bar_s,
                                   steps * bar_s / 16.0, self.mc_retrig_fade.value())

    def _mc_retrig_release_all(self):
        """Every retrig let go (the port closing)."""
        for t in MC_TRACKS:
            if self._mc_retrig_src[t]:
                self._mc_retrig_src[t].clear()
                self._mc_retrig_hold(t, "ui", False)

    def _mc_retrig_settings_changed(self, *_a):
        self.settings.setValue("mc/retrig_rate", self.mc_retrig_rate.currentText())
        self.settings.setValue("mc/retrig_len", self.mc_retrig_len.currentText())
        self.settings.setValue("mc/retrig_fade", self.mc_retrig_fade.value())
        self.settings.setValue("mc/retrig_vel", self.mc_retrig_vel.value())
        for t in MC_TRACKS:                 # a held one takes the new settings
            if self._mc_retrig_src[t] and self.midi_out.is_open:
                self._mc_retrig_start(t)

    def _mc_status(self):
        mo = getattr(self, "midi_out", None)
        if not MIDI_AVAILABLE:
            text = "mido / python-rtmidi missing"
        elif mo is None or not mo.is_open:
            text = "MIDI out closed (Controls tab): nothing leaves"
        else:
            held = [str(t) for t in MC_TRACKS if self._mc_retrig_src[t]]
            text = (f"{mo.label}: tracks on channels 1-6, FX on {self.mc_fx_channel.value()}, "
                    f"{mo.ccs} CCs sent" + (", retrig T" + " T".join(held) if held else ""))
        self.mc_status.setText(text)

    # ---------- MIDI ----------
    def _midi_out_setup(self):
        """The output port and its settings back from the last launch; the
        widgets drive the stream's MidiOut from here on."""
        self.midi_out = MidiOut()
        self._midi_out_want = self.settings.value("midi/out_port", "") or ""
        self._midi_out_present = []
        self.midi_out_channel.setValue(self.settings.value("midi/out_channel", 10, type=int))
        self.midi_out_lead.setValue(self.settings.value("midi/out_lead", 0, type=int))
        self.midi_out_gate.setValue(self.settings.value("midi/out_gate", 50, type=int))
        self.midi_out_only.setChecked(self.settings.value("midi/out_only", False, type=bool))
        self.midi_out_follow.setChecked(self.settings.value("midi/out_follow", False, type=bool))
        self.midi_out_voicing.setChecked(self.settings.value("midi/out_voicing", False, type=bool))
        for role, sp in self.midi_out_oct.items():
            sp.setValue(self.settings.value(f"midi/out_oct_{role}", 0, type=int))
        self.midi_out_cycles.setChecked(self.settings.value("midi/out_cycles", False, type=bool))
        self.midi_out_channel.setEnabled(not self.midi_out_cycles.isChecked())
        self.midi_out_clock.setChecked(self.settings.value("midi/out_clock", False, type=bool))
        self.midi_out_transport.setChecked(
            self.settings.value("midi/out_transport", False, type=bool))
        self.midi_metro.setChecked(self.settings.value("midi/metro", False, type=bool))
        self.midi_metro_one.setValue(self.settings.value("midi/metro_one", 76, type=int))
        # the beats' note; before the one had its own, one note (76) did both
        beats = self.settings.value("midi/metro_note", 77, type=int)
        if beats == 76 and not self.settings.contains("midi/metro_one"):
            beats = 77
        self.midi_metro_note.setValue(beats)
        saved = self.settings.value("midi/out_notes", "")
        if saved:
            try:
                for role, note in json.loads(saved).items():
                    if role in self.midi_out_notes and -1 <= int(note) <= 127:
                        self.midi_out_notes[role].setValue(int(note))
            except (ValueError, AttributeError, TypeError):
                pass
        # a map left at the first Model:Cycles root (36, every drum) moves to the real one
        if self.midi_out_cycles.isChecked()                 and all(sp.value() == 36 for sp in self.midi_out_notes.values()):
            for sp in self.midi_out_notes.values():
                sp.setValue(CYCLES_ROOT)
        for sp in (self.midi_out_channel, self.midi_out_lead, self.midi_out_gate):
            sp.valueChanged.connect(self._midi_out_apply)
        self.midi_out_only.toggled.connect(self._midi_out_apply)
        self.midi_out_follow.toggled.connect(self._midi_out_apply)
        self.midi_out_voicing.toggled.connect(self._midi_out_apply)
        for sp in self.midi_out_oct.values():
            sp.valueChanged.connect(self._midi_out_apply)
        self.midi_out_cycles.toggled.connect(self._midi_out_cycles_toggled)
        self.midi_out_clock.toggled.connect(self._midi_out_apply)
        self.midi_metro.toggled.connect(self._midi_out_apply)
        self.midi_metro_note.valueChanged.connect(self._midi_out_apply)
        self.midi_metro_one.valueChanged.connect(self._midi_out_apply)
        self.midi_out_transport.toggled.connect(self._midi_out_apply)
        for sp in self.midi_out_notes.values():
            sp.valueChanged.connect(self._midi_out_apply)
        self.midi_out_port.currentIndexChanged.connect(self._midi_out_port_changed)
        self.midi_out_on.toggled.connect(self._midi_out_toggled)
        self._midi_out_refresh_ports()
        if MIDI_AVAILABLE and self.settings.value("midi/out_on", False, type=bool):
            self.midi_out_on.setChecked(True)

    def _midi_out_refresh_ports(self):
        """The outputs list, the remembered one kept (greyed when absent)."""
        if not MIDI_AVAILABLE:
            return
        ports = midi_outputs()
        present = [lab for lab, _ in ports]
        self._midi_out_present = ports
        labels = list(present)
        if self._midi_out_want and self._midi_out_want not in labels:
            labels.append(self._midi_out_want)
        shown = [self.midi_out_port.itemData(i) for i in range(self.midi_out_port.count())]
        if shown != labels:
            self.midi_out_port.blockSignals(True)
            self.midi_out_port.clear()
            for lab in labels:
                text = lab if lab in present else f"{lab} (not plugged in)"
                self.midi_out_port.addItem(text, lab)
            idx = labels.index(self._midi_out_want) if self._midi_out_want in labels else -1
            self.midi_out_port.setCurrentIndex(idx)
            self.midi_out_port.blockSignals(False)
        if self.midi_out_on.isChecked():
            want = self._midi_out_want
            if want and not self.midi_out.is_open and want in present:
                self._midi_out_open()               # plugged in since: opens by itself
            elif self.midi_out.is_open and want not in present:
                self.midi_out.close_port()
                self.midi_out_status.setText(f"{want} vanished; waiting for it")
                self.log.appendPlainText(f"midi out: {want} vanished")
            elif self.midi_out.is_open:
                self.midi_out_status.setText(
                    f"{want}: {self.midi_out.sent} notes sent, {self._midi_out_channels_text()}, "
                    f"late {self.midi_out.late_ms:.1f} ms")
        self._midi_out_sync_text()

    def _midi_out_port_changed(self, idx):
        lab = self.midi_out_port.itemData(idx) if idx >= 0 else ""
        self._midi_out_want = lab or ""
        self.settings.setValue("midi/out_port", self._midi_out_want)
        if self.midi_out_on.isChecked():
            self._midi_out_open()

    def _midi_out_open(self):
        want = self._midi_out_want
        if not want:
            self.midi_out.close_port()
            self.midi_out_status.setText("no port chosen")
            return
        err = self.midi_out.open(want, self._midi_out_present)
        if err:
            self.midi_out_status.setText(err)
            self.log.appendPlainText(f"midi out: cannot open {want}: {err}")
        else:
            self.midi_out_status.setText(f"{want}: open, {self._midi_out_channels_text()}")
            self.log.appendPlainText(f"midi out: {want}, {self._midi_out_channels_text()}, "
                                     f"lead {self.midi_out_lead.value()} ms")
        self._midi_out_apply()

    def _midi_out_toggled(self, on):
        self.settings.setValue("midi/out_on", on)
        self.midi_out_on.setText("on" if on else "off")
        if on:
            self._midi_out_refresh_ports()      # opens the port when it is there
            if not self.midi_out.is_open:
                self._midi_out_open()           # else say why not
        else:
            self._mc_retrig_release_all()
            self.midi_out.close_port()              # note offs for what sounds
            self.midi_out_status.setText("off")
            self.log.appendPlainText("midi out: off")
        self._midi_out_apply()

    def _midi_out_gm(self):
        for role, sp in self.midi_out_notes.items():
            sp.setValue(DRUM_NOTES[role])

    def _midi_out_cycles_root(self):
        for sp in self.midi_out_notes.values():
            sp.setValue(CYCLES_ROOT)

    def _midi_out_sync_text(self):
        """What the clock and the transport are doing, on the sync row."""
        mo = self.midi_out
        if not mo.is_open or not (self.midi_out_clock.isChecked()
                                  or self.midi_out_transport.isChecked()):
            text = ""
        else:
            parts = []
            if self.midi_out_clock.isChecked():
                parts.append(f"clock {mo.bpm:.1f} bpm, {mo.ticks} ticks")
            if self.midi_out_transport.isChecked():
                parts.append("running" if mo.running else "stopped")
            text = ", ".join(parts)
        self.midi_out_sync_status.setText(text)
        self._mc_status()

    def _midi_out_channels_text(self):
        if self.midi_out_cycles.isChecked():
            return "Model:Cycles channels 1-6"
        return f"channel {self.midi_out_channel.value()}"

    def _midi_out_cycles_toggled(self, on):
        """A Model:Cycles at the other end: the channel box gives way to the
        box's track channels; the notes of a fresh tick go to the root, the
        GM ones would pitch every track up."""
        self.midi_out_channel.setEnabled(not on)
        if on and all(sp.value() == DRUM_NOTES[r] for r, sp in self.midi_out_notes.items()):
            self._midi_out_cycles_root()        # applies through the spinboxes
        self._midi_out_apply()
        if self.midi_out.is_open:
            self.midi_out_status.setText(f"{self._midi_out_want}: open, "
                                         f"{self._midi_out_channels_text()}")

    def _midi_out_apply(self, *_a):
        """The panel's values to the settings and the stream."""
        notes = {role: sp.value() for role, sp in self.midi_out_notes.items()}
        self.settings.setValue("midi/out_channel", self.midi_out_channel.value())
        self.settings.setValue("midi/out_lead", self.midi_out_lead.value())
        self.settings.setValue("midi/out_gate", self.midi_out_gate.value())
        self.settings.setValue("midi/out_only", self.midi_out_only.isChecked())
        self.settings.setValue("midi/out_cycles", self.midi_out_cycles.isChecked())
        self.settings.setValue("midi/out_follow", self.midi_out_follow.isChecked())
        self.settings.setValue("midi/out_voicing", self.midi_out_voicing.isChecked())
        for role, sp in self.midi_out_oct.items():
            self.settings.setValue(f"midi/out_oct_{role}", sp.value())
        self.settings.setValue("midi/out_clock", self.midi_out_clock.isChecked())
        self.settings.setValue("midi/out_transport", self.midi_out_transport.isChecked())
        self.settings.setValue("midi/out_notes", json.dumps(notes))
        self.settings.setValue("midi/metro", self.midi_metro.isChecked())
        self.settings.setValue("midi/metro_note", self.midi_metro_note.value())
        self.settings.setValue("midi/metro_one", self.midi_metro_one.value())
        if self.midi_out.clock_on != self.midi_out_clock.isChecked():
            self.midi_out.clock_on = self.midi_out_clock.isChecked()
        self.midi_out.transport_on = self.midi_out_transport.isChecked()
        if not self.midi_out.transport_on:
            self.midi_out.stop()                    # a Start out there is taken back
        self._midi_out_sync_text()
        la = self.through
        if la is None:
            return
        la.midi_out = self.midi_out
        la.midi_channel = self.midi_out_channel.value()
        la.midi_channels = dict(CYCLES_CHANNELS) if self.midi_out_cycles.isChecked() else None
        la.midi_lead_ms = float(self.midi_out_lead.value())
        la.midi_gate_ms = float(self.midi_out_gate.value())
        la.midi_notes = notes
        la.midi_drums_only = self.midi_out_only.isChecked()
        la.midi_follow_mutes = self.midi_out_follow.isChecked()
        la.midi_voicing = self.midi_out_voicing.isChecked()
        la.midi_root_oct = {role: sp.value() for role, sp in self.midi_out_oct.items()}
        la.metro.on = self.midi_metro.isChecked()
        la.metro.note = self.midi_metro_note.value()
        la.metro.note_one = self.midi_metro_one.value()

    def _midi_setup(self):
        """Load the map and the ticked ports, open them, start watching for
        controllers plugged in later. Called once the actions exist."""
        self.midi = MidiIn(self)
        self.midi.message.connect(self._on_midi)
        self._midi_learn = None                 # ident being learnt, or None
        self._midi_learn_add = False            # that learn leaves the control's other rows
        self._pad_learn = None                  # the pad rows still to learn in a row, or None
        self._midi_cc_last = {}                 # (ch, cc) -> last value, for edges
        self.midi_map = default_midi_map()
        saved = self.settings.value("midi/map", "")
        if saved:
            try:
                data = json.loads(saved)
                for ident, text in data.items():
                    if ident in self.midi_map and (text == "" or parse_binding(text)):
                        self.midi_map[ident] = text
                # a decay row the saved map does not know has its stock binding:
                # where a saved row already uses that control it comes up
                # unbound (a knob resting at 0 would cut the samples to a click);
                # the loop's rows the same (LATE_ROWS)
                used = {self.midi_map[i] for i in data if self.midi_map.get(i)}
                for ident in LATE_ROWS:
                    if ident not in data and self.midi_map.get(ident) in used:
                        self.midi_map[ident] = ""
            except (ValueError, AttributeError):
                pass
        ticked = self.settings.value("midi/ports", None)
        self._midi_ticked = set(ticked) if ticked is not None else None   # None: first run
        self._midi_refresh_tree()
        self._midi_out_setup()                  # first: the Erae mirrors its clock
        self.erae = None                        # EraeSurface while the Erae row is on
        self.erae_on.toggled.connect(self._erae_toggled)
        if ERAE_AVAILABLE and self.settings.value("erae/on", False, type=bool):
            self.erae_on.setChecked(True)       # before the MIDI ports open: the port is the surface's
        self._midi_refresh_ports()
        self._midi_timer = QTimer(self)
        self._midi_timer.timeout.connect(self._midi_refresh_ports)
        self._midi_timer.timeout.connect(self._midi_out_refresh_ports)
        self._midi_timer.start(2000)

    @staticmethod
    def _midi_hw(label):
        return "Midi Through" not in label

    def _midi_refresh_ports(self):
        """Rescan the inputs, keep the ticks, open what is ticked and there."""
        if not MIDI_AVAILABLE:
            return
        ports = midi_inputs()
        present = [lab for lab, _ in ports]
        if self._midi_ticked is None:           # first run: every real controller
            self._midi_ticked = {lab for lab in present if self._midi_hw(lab)}
        labels = list(present) + sorted(self._midi_ticked - set(present))
        shown = [self.midi_ports.item(i).text() for i in range(self.midi_ports.count())]
        if shown != labels:
            self.midi_ports.blockSignals(True)
            self.midi_ports.clear()
            for lab in labels:
                it = QListWidgetItem(lab)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if lab in self._midi_ticked else Qt.Unchecked)
                if lab not in present:
                    it.setForeground(QColor(242, 233, 229, 90))
                    it.setToolTip("not plugged in")
                self.midi_ports.addItem(it)
            self.midi_ports.blockSignals(False)
        self._midi_open(ports)

    def _midi_ports_changed(self, item):
        lab = item.text()
        if item.checkState() == Qt.Checked:
            self._midi_ticked.add(lab)
        else:
            self._midi_ticked.discard(lab)
        self.settings.setValue("midi/ports", sorted(self._midi_ticked))
        self._midi_open()

    def _midi_open(self, ports=None):
        before = set(self.midi.open_labels)
        want = set(self._midi_ticked or ())
        if self.erae is not None:               # the surface has the Erae's port
            want = {lab for lab in want if not lab.startswith(ERAE_PORT)}
        errors = self.midi.open(want, ports)
        for lab, err in errors.items():
            if lab not in getattr(self, "_midi_errored", set()):
                self.log.appendPlainText(f"midi: cannot open {lab}: {err}")
        self._midi_errored = set(errors)
        after = set(self.midi.open_labels)
        for lab in sorted(after - before):
            self.log.appendPlainText(f"midi: listening to {lab}")
        for lab in sorted(before - after):
            self.log.appendPlainText(f"midi: {lab} closed")

    def _midi_refresh_tree(self):
        rev = {}
        for ident, item in self.midi_items.items():
            text = self.midi_map.get(ident, "")
            if self._midi_learn == ident:
                item.setText(3, "learning: press or move a control...")
                item.setForeground(3, QColor(255, 120, 90))
            else:
                item.setText(3, text)
                item.setForeground(3, QColor(242, 233, 229, 230 if text else 90))
            b = parse_binding(text)
            if b:
                rev.setdefault(b, []).append(ident)
        for b, idents in rev.items():
            if len(idents) > 1:                 # one control, several rows: each says so
                for ident in idents:
                    item = self.midi_items[ident]
                    item.setText(3, f"{self.midi_map[ident]}  (+{len(idents) - 1})")
                    item.setToolTip(3, "also drives: " + ", ".join(i for i in idents if i != ident))
            else:
                self.midi_items[idents[0]].setToolTip(3, "")
        self._midi_rev = rev
        self.controls_tree.resizeColumnToContents(3)

    def _midi_save(self):
        self.settings.setValue("midi/map", json.dumps(self.midi_map))

    def _learn_widgets(self):
        """Widget -> action id for every control with a row in the Controls
        tab, read off the actions themselves (the widget a setter closes
        over, a toggle's own widget, a combo passed as a default)."""
        m = getattr(self, "_learn_map", None)
        if m is not None:
            return m
        m = {}
        for ident, fn in self.actions.items():
            if ident not in self.midi_items:
                continue
            found = [getattr(fn, "__self__", None)]
            for cell in getattr(fn, "__closure__", None) or ():
                try:
                    found.append(cell.cell_contents)
                except ValueError:
                    pass
            found.extend(getattr(fn, "__defaults__", None) or ())
            for w in found:
                if isinstance(w, QWidget) and w is not self and not w.isWindow() \
                        and w not in m:
                    m[w] = ident
                    break
        for fader, ident in self._mix_ids.items():        # the Mixer tab's faders: their
            if ident in self.midi_items:                  # volumes' rows
                m.setdefault(fader, ident)
        self._learn_map = m
        return m

    def _learn_click(self, obj):
        """A Ctrl-click on a control: its row in the Controls tab learns
        the next MIDI message (a second Ctrl-click, or a click in the tree,
        cancels). True when the click landed on a control."""
        m = self._learn_widgets()
        w, ident = obj, None
        for _ in range(5):
            if w is None:
                break
            ident = m.get(w)
            if ident is not None:
                break
            w = w.parentWidget()
        if ident is None:
            return False
        self._midi_learn = None if self._midi_learn == ident else ident
        self._midi_learn_add = True             # on top of what the control drives already
        if self._midi_learn:
            what = "move a knob or a pedal" if ident in CONTINUOUS \
                else "press the switch or hit the pad"
            self.midi_last.setText(f"learning {ident}: {what}; Ctrl-click again to cancel")
            self.log.appendPlainText(f"midi: learning {ident} ({what}), added to the control's rows")
            self.controls_tree.scrollToItem(self.midi_items[ident])
        else:
            self.midi_last.setText(f"learning {ident}: cancelled")
        self._midi_refresh_tree()
        return True

    def _learn_clear_click(self, obj):
        """An Alt-click on a control: its row's binding goes. True when the
        click landed on a control."""
        m = self._learn_widgets()
        w, ident = obj, None
        for _ in range(5):
            if w is None:
                break
            ident = m.get(w)
            if ident is not None:
                break
            w = w.parentWidget()
        if ident is None:
            return False
        text = self.midi_map.get(ident, "")
        if self._midi_learn == ident:
            self._midi_learn = None
        if text:
            self.midi_map[ident] = ""
            self._midi_save()
            self.midi_last.setText(f"{ident}: {text} unbound")
            self.log.appendPlainText(f"midi: {ident}: {text} unbound")
        else:
            self.midi_last.setText(f"{ident}: nothing bound")
        self._midi_refresh_tree()
        return True

    def _midi_tree_clicked(self, item, column):
        ident = item.data(0, Qt.UserRole)
        if ident is None:
            return
        if column != 3:
            if self._midi_learn is not None:    # any other click ends the learn
                self._midi_learn = None
                self._midi_refresh_tree()
            return
        self._midi_learn = None if self._midi_learn == ident else ident
        self._midi_learn_add = False
        if self._midi_learn:
            what = "move a knob or a pedal" if ident in CONTINUOUS \
                else "press the switch or hit the pad"
            self.midi_last.setText(f"learning {ident}: {what}; click again to cancel")
        self._midi_refresh_tree()

    def _midi_clear_selected(self):
        item = self.controls_tree.currentItem()
        ident = item.data(0, Qt.UserRole) if item is not None else None
        if ident is None:
            return
        self.midi_map[ident] = ""
        self._midi_learn = None
        self._midi_save()
        self._midi_refresh_tree()
        self.log.appendPlainText(f"midi: {ident} unbound")

    def _midi_defaults(self):
        self.midi_map = default_midi_map()
        self._midi_learn = None
        self._midi_save()
        self._midi_refresh_tree()
        self.log.appendPlainText("midi: default map")

    # ------------------------------------------------------------ Erae 2 surface
    def _tab_erae(self):
        """The Erae 2: the surface's switch and status, the clock and the
        transport to the device, which page sits on each N button, a
        mirror of the page on screen naming the control under the mouse,
        and the documentation of every page."""
        outer = QVBoxLayout()
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)
        self.erae_on = QCheckBox("Erae 2 surface")
        self.erae_on.setToolTip(
            "Needs an Erae 2 whose eight layouts each hold one API zone over the "
            "whole surface (Erae Lab: zone index 0 on N1 up to 7 on N8), and Erae "
            "Lab closed. Each layout becomes the page chosen below, drawn and read "
            "from here; the layout's own pads and faders still reach the Controls "
            "tab's map as plain MIDI. Remembered.")
        self.erae_status = QLabel("off")
        self.erae_status.setProperty("role", "sub")
        self.erae_status.setWordWrap(True)
        if not ERAE_AVAILABLE:
            self.erae_on.setEnabled(False)
            self.erae_status.setText("python-rtmidi missing")
        sv = self.settings.value
        self.erae_clock = QCheckBox("MIDI clock to the Erae")
        self.erae_clock.setToolTip(
            "The app's MIDI clock (24 ticks a beat: the section's grid while one "
            "plays, the live clock otherwise) on the Erae's port, so its looper "
            "locks to the show. On the device: Settings > MIDI clock > clock source "
            "= USB device. Runs whether or not the MIDI out panel's own clock is on.")
        self.erae_clock.setChecked(sv("erae/clock", True, type=bool))
        self.erae_transport = QCheckBox("transport")
        self.erae_transport.setToolTip(
            "Start to the Erae on the live clock's next downbeat when this goes on, "
            "again at D (downbeat) and with every section's first bar, so the "
            "device's loop starts on our one. Nothing stops it when a section ends "
            "unless the next tick says so.")
        self.erae_transport.setChecked(sv("erae/transport", True, type=bool))
        self.erae_stop = QCheckBox("stop with the section")
        self.erae_stop.setToolTip("Stop to the Erae when a section clears: its looper "
                                  "stops and starts from the top at the next Start")
        self.erae_stop.setChecked(sv("erae/stop", False, type=bool))
        for cb in (self.erae_clock, self.erae_transport, self.erae_stop):
            cb.toggled.connect(self._erae_sync_apply)
        self.erae_learn = QPushButton("learn the pads")
        self.erae_learn.setCheckable(True)
        self.erae_learn.setToolTip(
            "The device's own pads (a layout built in Erae Lab) to the drum rows in one go: "
            "click, then tap the pads in this order: kick, snare, closed hat, open hat, ride, "
            "hat stutter, burst, event. Click again to stop early and keep what was learned.")
        self.erae_learn.toggled.connect(self._pad_learn_toggled)
        outer.addWidget(self._row([("", self.erae_on), ("", self.erae_clock),
                                   ("", self.erae_transport), ("", self.erae_stop),
                                   ("", self.erae_learn)]))
        outer.addWidget(self.erae_status)
        # the pages on the N buttons on the left, the mirror on the right
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        self.erae_page_combos = []
        names = self._erae_pages()
        for i in range(8):
            lbl = QLabel(f"N{i + 1}")
            lbl.setProperty("role", "sub")
            combo = QComboBox()
            for key in ERAE_PAGES:
                combo.addItem(erae_make_page(key).title, key)
            combo.setCurrentIndex(max(0, combo.findData(names[i])))
            combo.currentIndexChanged.connect(self._erae_pages_changed)
            combo.setToolTip("The page this layout button shows; the documentation "
                             "below says what is on it")
            grid.addWidget(lbl, i, 0)
            grid.addWidget(combo, i, 1)
            self.erae_page_combos.append(combo)
        grid.setColumnStretch(1, 1)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(QLabel("pages"))
        left.addLayout(grid)
        left.addStretch(1)
        self.erae_mirror = EraeMirror()
        self.erae_hover = QLabel("hover the page: the control under the mouse")
        self.erae_hover.setWordWrap(True)
        self.erae_hover.setMinimumHeight(44)
        self.erae_hover.setStyleSheet(
            "QLabel { background: rgb(28, 22, 20); color: rgb(242, 233, 229); "
            "font-size: 17px; padding: 6px 10px; border-radius: 4px; }")
        self.erae_mirror.hovered.connect(
            lambda t: self.erae_hover.setText(t or "hover the page: the control under the mouse"))
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(QLabel("on screen"))
        right.addWidget(self.erae_mirror, stretch=1)
        right.addWidget(self.erae_hover)
        cols = QHBoxLayout()
        cols.setContentsMargins(0, 0, 0, 0)
        cols.setSpacing(12)
        cols.addLayout(left, stretch=2)
        cols.addLayout(right, stretch=3)
        outer.addLayout(cols, stretch=2)
        self.erae_doc = QPlainTextEdit()
        self.erae_doc.setReadOnly(True)
        self.erae_doc.setPlainText(self._erae_doc_text())
        outer.addWidget(QLabel("documentation"))
        outer.addWidget(self.erae_doc, stretch=1)
        w = QWidget()
        w.setLayout(outer)
        return w

    def _erae_pages(self):
        """The page names on N1..N8, from the settings (the catalogue's
        defaults where nothing is saved)."""
        try:
            names = json.loads(self.settings.value("erae/pages", "") or "[]")
        except (TypeError, ValueError):
            names = []
        names = [n if n in ERAE_PAGES else "empty" for n in names][:8]
        return names + ERAE_DEFAULT_PAGES[len(names):]

    def _erae_pages_changed(self, *_a):
        names = [c.currentData() for c in self.erae_page_combos]
        self.settings.setValue("erae/pages", json.dumps(names))
        if self.erae is not None:
            self.erae.set_pages(names)
        self.erae_doc.setPlainText(self._erae_doc_text())

    def _erae_doc_text(self):
        names = [c.currentData() for c in self.erae_page_combos]
        parts = [ERAE_SETUP_DOC, ""]
        for i, name in enumerate(names):
            parts.append(f"N{i + 1}  " + erae_make_page(name).describe())
            parts.append("")
        return "\n".join(parts)

    def _erae_page_changed(self, k):
        pg = self.erae.active_page() if self.erae is not None else None
        if pg is not None:
            self.midi_last.setText(f"erae: N{k + 1} {pg.title}")

    def _erae_toggled(self, on):
        """The Erae tab's switch: the surface takes the Erae's port (the
        MIDI list lets go of it first), draws the pages and gets the clock;
        off, it blanks them, leaves API mode, and the port is a plain input
        again."""
        self.settings.setValue("erae/on", on)
        if on and self.erae is None:
            self.erae = EraeSurface(self._erae_read, pages=self._erae_pages(), parent=self)
            self.erae.action.connect(self._erae_action)
            self.erae.hold.connect(self._erae_hold)
            self.erae.midi.connect(self._on_midi)
            self.erae.page.connect(self._erae_page_changed)
            self.erae.log.connect(self.log.appendPlainText)
            self.erae.log.connect(self.erae_status.setText)
            if self._midi_ticked is not None:
                self._midi_open()               # drop the Erae from the plain inputs
            err = self.erae.open()
            if err:
                self.erae_status.setText(err)
                self.log.appendPlainText(f"erae: {err}")
                self.erae.close()
                self.erae = None
                if self._midi_ticked is not None:
                    self._midi_open()
            else:
                self.erae_status.setText("joining: asking the zones their size...")
                self.log.appendPlainText(f"erae: on, {self.erae.label}")
                self.erae_mirror.surface = self.erae
                self._erae_sync_apply()
                self._erae_start()
        elif not on and self.erae is not None:
            self.midi_out.mirror(self.erae, False, False)
            self.erae_mirror.surface = None
            self.erae.close()
            self.erae = None
            self.erae_status.setText("off")
            self.log.appendPlainText("erae: off")
            if self._midi_ticked is not None:
                self._midi_open()               # the port is a plain input again, if ticked

    def _erae_sync_apply(self, *_a):
        """The clock and transport ticks to the settings and the mirror."""
        clock = self.erae_clock.isChecked()
        transport = self.erae_transport.isChecked()
        stop = self.erae_stop.isChecked()
        self.settings.setValue("erae/clock", clock)
        self.settings.setValue("erae/transport", transport)
        self.settings.setValue("erae/stop", stop)
        if self.erae is None:
            return
        was = self.midi_out.mirrored
        self.midi_out.mirror(self.erae, clock=clock, transport=transport, stop=stop)
        if transport and not was:
            self._erae_start()

    def _erae_start(self, at_next_bar=True):
        """Start to the Erae on the live clock's next downbeat (or now),
        so the device's loop begins on our one."""
        if self.erae is None or not self.erae_transport.isChecked():
            return
        bar_s = 4 * 60.0 / max(1e-6, self.tempo.bpm)
        now_m = time.monotonic()
        due_m = now_m
        if at_next_bar:
            n = math.ceil((now_m - self.tempo.anchor) / bar_s - 1e-6)
            due_m = self.tempo.anchor + n * bar_s
        self.midi_out.start(time.perf_counter() + max(0.0, due_m - now_m))

    PAD_LEARN = ["hit_kick", "hit_snare", "hit_hihat", "hit_ohat", "hit_ride", "hit_glitch",
                 "burst", "event"]

    def _pad_learn_toggled(self, on):
        """The pads in a row: each note that comes in maps the next row of
        PAD_LEARN; off (or the end) keeps what was learned so far."""
        if on:
            self._midi_learn = None
            self._midi_refresh_tree()
            self._pad_learn = list(self.PAD_LEARN)
            self._pad_learn_prompt()
        else:
            if self._pad_learn is not None:
                done = len(self.PAD_LEARN) - len(self._pad_learn)
                self._pad_learn = None
                self.erae_status.setText(f"pads: {done} learned")
                self.log.appendPlainText(f"pads: {done} of {len(self.PAD_LEARN)} learned")

    def _pad_learn_prompt(self):
        ident = self._pad_learn[0]
        n = len(self.PAD_LEARN) - len(self._pad_learn) + 1
        name = VOICE_LABELS.get(ident[4:], ident) if ident.startswith("hit_") else ident
        self.erae_status.setText(f"pads: tap the pad for {name} ({n} of {len(self.PAD_LEARN)}), "
                                 "click the button again to stop here")

    def _pad_learn_note(self, port, kind, ch, num, val):
        """A message while the pads are being learned: True when it was taken."""
        if kind != "note" or val == 0:
            return kind == "note"               # releases: eaten, the rest passes
        text = format_binding(kind, ch, num)
        ident = self._pad_learn[0]
        done = self.PAD_LEARN[:len(self.PAD_LEARN) - len(self._pad_learn)]
        if any(i in done for i in self._midi_rev.get((kind, ch, num), ())):
            return True                         # the same pad again: a double hit
        for other in self._midi_rev.get((kind, ch, num), ()):
            if other != ident:
                self.midi_map[other] = ""
                self.log.appendPlainText(f"midi: {text} taken from {other}")
        self.midi_map[ident] = text
        self._midi_save()
        self._midi_refresh_tree()
        self.log.appendPlainText(f"midi: {ident} <- {text} ({port})")
        self._pad_learn.pop(0)
        if self._pad_learn:
            self._pad_learn_prompt()
        else:
            self._pad_learn = None
            self.erae_learn.setChecked(False)
            self.erae_status.setText(f"pads: all {len(self.PAD_LEARN)} learned")
            self.log.appendPlainText("pads: all learned")
        return True

    def _erae_action(self, ident, value):
        """A page asked for an action: a knob gets 0..1, a button a call."""
        fn = self.actions.get(ident)
        if fn is None:
            return
        if value is not None:
            fn(float(value))
            self.midi_last.setText(f"last: erae {ident} = {float(value):.2f}")
        else:
            fn()
            self.midi_last.setText(f"last: erae {ident}")

    def _erae_hold(self, ident, down):
        """A page's held action going down or up; an action without a
        hold handler is pressed on the down."""
        h = self.holds.get(ident)
        if h is not None:
            h("erae", down)
        elif down:
            fn = self.actions.get(ident)
            if fn is not None:
                fn()
        self.midi_last.setText(f"last: erae {ident} {'down' if down else 'up'}")

    @staticmethod
    def _frac_of(widget):
        """A widget's value as 0..1 of its range (spinbox or slider)."""
        lo, hi = widget.minimum(), widget.maximum()
        return 0.0 if hi <= lo else (widget.value() - lo) / (hi - lo)

    @staticmethod
    def _combo_at(combo):
        return (combo.currentIndex() + 0.5) / max(1, combo.count())

    def _erae_read(self, ident):
        """The app's state for the LEDs: 0..1 for a knob, True/False for a
        switch, the clock's phases, the section, the scenes and the
        fragments for the strips, None when there is nothing to show."""
        if ident == "ab":
            return self._frac_of(self.perf_ab)
        if ident == "beat":
            la = self.through
            if la is not None and la.running and la.player.playing:
                return ((time.monotonic() - self.tempo.anchor) / (60.0 / self.tempo.bpm)) % 1.0
            return None
        if ident == "bar":
            pos = self.perf_meter.pos
            if pos is not None:
                return pos % 1.0
            return ((time.monotonic() - self.tempo.anchor) / (240.0 / self.tempo.bpm)) % 1.0
        if ident == "pos":
            return self.perf_meter.pos
        if ident == "bars":
            return self.perf_meter.bars
        if ident == "kind":
            sec = self._perf_playing
            return sec.kind if sec is not None and self.perf_meter.pos is not None else None
        if ident == "level":
            la = self.through
            return min(1.0, float(getattr(la, "out_peak", 0.0))) if la is not None else None
        if ident == "scene_cur":
            return self.scenes.current
        if ident.startswith("scene_empty_"):
            return self.scenes.slots[int(ident[12:]) - 1].empty
        if ident == "morph":
            return None if self.scene_morph is None else self.scene_morph.frac
        if ident == "frag_divs":
            return int(self.frag_div.currentText() or 16)
        if ident == "frag_held":
            return {k for k, srcs in self._frag_sources.items() if srcs}
        if ident == "frag_slice":
            pl = self._player()
            st = pl.frag_state() if pl is not None else None
            return st["slice"] if st else None
        if ident in BREAK_IDENTS or ident == "break_any":   # lit while armed or running
            pl = self._player()
            if pl is None or not pl.playing:
                return False
            armed, st = pl.fill_armed, (pl.fill_state() if pl.filling else None)
            now = (armed[0] if armed else None) or (st["kind"] if st else None)
            return bool(now) if ident == "break_any" else now == BREAK_IDENTS[ident]
        if ident == "repeat":
            return bool(self._rep_sources)
        if ident == "brake":
            return bool(self._brake_sources)
        if ident == "freeze":
            return bool(self._freeze_sources)
        if ident == "nudge_down":
            return bool(self._nudge_sources[-1])
        if ident == "nudge_up":
            return bool(self._nudge_sources[1])
        if ident.startswith("frag_") and ident[5:].isdigit():
            return bool(self._frag_sources.get(int(ident[5:])))
        if ident.startswith("mc_retrig_") and ident[10:].isdigit():
            return bool(self._mc_retrig_src.get(int(ident[10:])))
        switches = {"through": self.through_on, "video_only": self.video_plain,
                    "video_off": self.video_off, "video_second": self.video_second,
                    "link": self.link_on, "midi_out": self.midi_out_on,
                    "metronome": self.midi_metro, "scene_morph": self.scene_morph_on,
                    "rep_rev": self.rep_rev, "half": self.half_btn, "double": self.double_btn,
                    "live": self.live_on, "inserts": self.vst_bypass,
                    "auto_song": self.perf_auto_song,
                    "auto_material": self.perf_auto_material}
        w = switches.get(ident)
        if w is not None:
            return w.isChecked()
        if ident == "record":
            return self.takes.recording
        if ident == "show_record":
            return self._show_rec is not None
        if ident == "shader":
            return self.shader.currentText() != "off"
        if ident == "pitch_lock":
            return self.pitch_mode.currentIndex() == 1
        if ident.startswith("stem_"):
            cb = self.perf_stems.get(ident[5:])       # the M button: lit while out
            return None if cb is None else not cb.isChecked()
        if ident.startswith("voice_"):
            cb = self.perf_voices.get(ident[6:])      # the M button: lit while out
            return None if cb is None else not cb.isChecked()
        if ident.startswith("solo_"):
            b = self.perf_solos.get(ident[5:])
            return None if b is None else b.isChecked()
        if ident.startswith("stemsolo_"):
            b = self.perf_stem_solos.get(ident[9:])
            return None if b is None else b.isChecked()
        if ident.startswith("focus_"):
            return self.afx_focus.currentText() == ident[6:]
        if ident.startswith("mc_focus_") and ident[9:].isdigit():
            return self.mc_focus.currentIndex() == int(ident[9:]) - 1
        if ident.startswith("lfo_") and ident[4:].isdigit():
            return self.lfo_rows[int(ident[4:]) - 1]["on"].isChecked()
        if ident.startswith("afx_") and ident.count("_") == 1:      # the focused rack
            sp = self.afx.get((self.afx_focus.currentText(), ident[4:]))
            # (a greyed cell, the live input's decay: nothing there, the fader without a head)
            return None if sp is None or not sp.isEnabled() else self._frac_of(sp)
        if ident == "avol":
            sp = self.afx.get((self.afx_focus.currentText(), "vol"))
            return None if sp is None else self._frac_of(sp)
        if ident == "brake_len":
            return self._combo_at(self.brake_len)
        if ident == "speed_sync":
            return self._combo_at(self.speed_sync)
        return self._lfo_get(ident)

    def _on_midi(self, port, kind, ch, num, val):
        """Every message from every ticked controller, on the GUI thread."""
        text = format_binding(kind, ch, num)
        self.midi_last.setText(f"last: {text} = {val} from {port}")
        if self._pad_learn is not None and self._pad_learn_note(port, kind, ch, num, val):
            return
        if self._midi_learn is not None:
            ident = self._midi_learn
            if ident in CONTINUOUS and kind != "cc":
                return                          # a pedal, not a switch
            if kind == "note" and val == 0:
                return                          # a release, not a press
            others = [i for i in self._midi_rev.get((kind, ch, num), ()) if i != ident]
            if others and not self._midi_learn_add:
                for other in others:
                    self.midi_map[other] = ""   # one control, one action
                self.log.appendPlainText(f"midi: {text} taken from {', '.join(others)}")
            elif others:
                self.log.appendPlainText(f"midi: {text} also drives {', '.join(others)}")
            self.midi_map[ident] = text
            self._midi_learn = None
            self._midi_save()
            self._midi_refresh_tree()
            self.midi_last.setText(f"{ident} <- {text} from {port}")
            self.log.appendPlainText(f"midi: {ident} <- {text} ({port})")
            if kind == "cc":
                self._midi_cc_last[(ch, num)] = val   # no trigger from the learn press
            return
        idents = self._midi_rev.get((kind, ch, num))
        if not idents:
            return
        prev = None
        if kind == "cc":                        # the edge is read once for every row
            prev = self._midi_cc_last.get((ch, num), 0)
            self._midi_cc_last[(ch, num)] = val
        for ident in list(idents):
            self._midi_fire(ident, kind, val, prev)

    def _midi_fire(self, ident, kind, val, prev):
        """One row's action from a message bound to it (`prev`: the CC's
        value before this one)."""
        if ident in CONTINUOUS:
            self.actions[ident](val / 127.0)
            return
        if ident in VELOCITY and kind == "note":   # a pad: its velocity, no release
            if val > 0:
                self.actions[ident](val / 127.0)
            return
        if kind == "cc":                        # a switch on a CC: rising edge only
            if ident in HOLD:                   # and the falling edge lets go
                if val >= 64 and prev < 64:
                    self.actions[ident]()
                elif val < 64 and prev >= 64:
                    self.releases[ident]()
                return
            if not (val >= 64 and prev < 64):
                return
        elif kind == "note":
            if ident in HOLD:                   # the note off is the release
                (self.actions if val else self.releases)[ident]()
                return
            if val == 0:
                return                          # a note off: nothing for a press
        self.actions[ident]()

    def _afx_grid(self, channels, header):
        """A grid of knobs: a column per channel of `channels` headed by
        `header(ch)`, a row per effect plus the volume. Every cell is a knob
        the MIDI map reaches, kept in self.afx; all effects start off."""
        grid = QGridLayout()
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        for c, ch in enumerate(channels):
            grid.addWidget(header(ch), 0, c + 1)
        rows = list(AUDIO_FX) + [("vol", "volume", 1.0, "Level of this channel, unity at 1; "
                                                        "a gentle taper below")]
        for r, (key, label, default, tip) in enumerate(rows, start=1):
            lbl = QLabel(label)
            lbl.setProperty("role", "sub")
            lbl.setToolTip(tip)
            grid.addWidget(lbl, r, 0)
            for c, ch in enumerate(channels):
                lo = -1.0 if key in BIPOLAR else 0.0
                if key in PICKS:                           # a pick from a list: the decay echo's time
                    sp = AfxPick([name for name, _v in DECAY_ECHO_TIMES])
                else:
                    sp = AfxSpin(minimum=lo, maximum=1.0, singleStep=0.05, decimals=2)
                    sp.setValue(default)
                    sp.setButtonSymbols(QAbstractSpinBox.NoButtons)
                sp.setToolTip(f"{ch}: {tip}")
                sp.valueChanged.connect(lambda v, ch=ch, key=key: self._apply_afx(ch, key, v))
                if key in AT_SOURCE and ch == "live":      # the input through: no samples
                    sp.setEnabled(False)
                    sp.setToolTip("live: the input through has no samples to cut; the "
                                  "decay is the stems' and the voices'")
                elif key in ("decayrnd", "decayecho") and ch == LOOP:   # its hits keep its decay's length
                    sp.setEnabled(False)
                    sp.setToolTip("loop: the decay random and the decay echo are the stems' "
                                  "and the voices'; the loop's hits keep the length its "
                                  "decay gives them")
                self.afx[(ch, key)] = sp
                grid.addWidget(sp, r, c + 1)
        # the EQ (gacha_fx.EQ_BANDS), under the volume: a row per band, in dB.
        # The Mixer tab has the same three as faders for a finger, kept in self.eq
        for r, (key, label, kind, hz, _q) in enumerate(EQ_BANDS, start=len(rows) + 1):
            what = (f"a bell around {hz:g} Hz" if kind == "peak" else
                    f"a shelf, {'below' if kind == 'lowshelf' else 'above'} {hz:g} Hz")
            tip = (f"EQ, the {label} band ({what}): -{EQ_DB:g} to +{EQ_DB:g} dB, flat at 0, "
                   "where the band is not run at all. After the effects, before the pan and "
                   "the volume. The Mixer tab has it as a fader (the bars over a strip)")
            lbl = QLabel(f"eq {label}")
            lbl.setProperty("role", "sub")
            lbl.setToolTip(tip)
            grid.addWidget(lbl, r, 0)
            for c, ch in enumerate(channels):
                sp = QDoubleSpinBox(minimum=-EQ_DB, maximum=EQ_DB, singleStep=0.5, decimals=1)
                sp.setValue(0.0)
                sp.setToolTip(f"{ch}: {tip}")
                sp.setButtonSymbols(QAbstractSpinBox.NoButtons)
                sp.valueChanged.connect(lambda v, ch=ch, key=key: self._apply_eq(ch, key, v))
                self.eq[(ch, key)] = sp
                grid.addWidget(sp, r, c + 1)
        grid.setColumnStretch(0, 0)
        for c in range(len(channels)):
            grid.setColumnStretch(c + 1, 1)
        return grid

    def _voice_header(self, v):
        """A voice's column head in the AudioFX grid: the same switch as
        the Perform tab's, lit while the voice is in."""
        b = QPushButton(VOICE_SHORT[v])
        b.setCheckable(True)
        b.setChecked(True)
        m = self.perf_voices[v]                       # the Perform tab's M: lit while out
        b.toggled.connect(lambda on, m=m: m.setChecked(not on))
        m.toggled.connect(lambda muted, b=b: b.setChecked(not muted))
        b.setToolTip(f"{VOICE_LABELS[v]}: in or out, the Perform tab's switch; the knobs "
                     "below are this voice's own rack, before the drums rack (the bus)")
        return b

    def _tab_audio_fx(self):
        """The racks as grids: a column per channel (the live input, the
        four stems and the looped file), then one per drum voice, a row per
        effect plus the volume, then the three bands of the EQ."""
        self.afx = {}

        def plain(ch):
            hdr = QLabel(ch)
            hdr.setAlignment(Qt.AlignCenter)
            return hdr
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self._afx_grid(CHANNELS + (LOOP,), plain))
        voices_lbl = QLabel("drum voices: each through its own rack, gated by its switch "
                            "before it (a delay rings out after the mute), then summed into "
                            "the drums channel above, its rack and F1")
        voices_lbl.setProperty("role", "sub")
        voices_lbl.setWordWrap(True)
        voices_lbl.setContentsMargins(8, 4, 8, 0)
        outer.addWidget(voices_lbl)
        outer.addLayout(self._afx_grid(VOICES, self._voice_header))
        self.afx_focus = QComboBox()
        self.afx_focus.addItems(list(ALL_CHANNELS))
        self.afx_focus.setToolTip("The channel the focused knob rows of the Controls tab "
                                  "act on; the focus buttons switch it from a controller")
        off_btn = QPushButton("all effects off")
        off_btn.setToolTip("Every effect knob back to 0, every decay to 1 (the samples "
                           "whole) and every decay echo off; volumes stay")
        off_btn.clicked.connect(self._afx_all_off)
        hint = self._info("0 = bypassed, small = a little on top of the dry sound, 1 = fully "
                      "wet; pitch is off in the middle. The decay is the other way round: "
                      "1 is off (every sample whole), lower and each hit, chop, one-shot "
                      "and layer loop is cut shorter from its start, down to the shortest "
                      "setting (10 ms) at 0, before the effects, so a delay or a reverb "
                      "rings on; the drums knob shortens the whole kit, a voice's knob "
                      "that voice further. The decay random under it leaves that to "
                      "chance, in time: 0 nothing; higher, that share of the samples "
                      "(every one at 1) is cut short, each drawing at its start how "
                      "short and again every time the loop comes round. The decay echo "
                      "under that is a pick, not an amount: a sample the decay cuts very "
                      "short (60 ms and under: the settings) is thrown into an echo at the "
                      "picked time of the bar, each repeat quieter and darker, one echo "
                      "at a time; until it has rung out the channel's other samples wait "
                      "(or play on: the settings). The live rack "
                      "takes the live "
                      "input, the four stem racks take the section engine and any song "
                      "played (the stream opens at launch on the chosen output); the "
                      "voice racks take the section's drums, one voice each (a song's "
                      "drums go straight to the drums rack). The loop rack takes the "
                      "file looped from the Samples or the Videos list (the loop sign "
                      "before a name): its volume is the loop's level, its decay closes "
                      "each of the loop's hits; it is not under the A/B pedal and has no "
                      "F key.")
        row = QHBoxLayout()
        row.setContentsMargins(8, 0, 8, 8)
        row.addWidget(self._row([("focused channel", self.afx_focus)]))
        row.addStretch(1)
        row.addWidget(off_btn)
        outer.addLayout(row)
        self.afx_status = QLabel("")
        self.afx_status.setStyleSheet("color: rgb(255, 150, 120); padding: 0 8px;")
        self.afx_status.setWordWrap(True)
        outer.addWidget(self.afx_status)
        hint.setContentsMargins(8, 0, 8, 8)
        outer.addWidget(hint)
        outer.addWidget(self._afx_settings())
        outer.addWidget(self._vst_section())
        outer.addStretch(1)
        w = QWidget()
        w.setLayout(outer)
        return self._scrolling(w) if hasattr(self, "_scrolling") else w

    # ---------- the Mixer tab ----------
    def _tab_mixer(self):
        """The Mixer tab's page, empty: _mixer_fill() puts the strips in once
        every volume they stand for exists (the main one and the radio's are
        built after the tabs)."""
        self.mix_strips = {}
        self.mix_page = MixPage()
        self.mix_scroll = self._scrolling(self.mix_page)
        return self.mix_scroll

    def _mixer_fill(self):
        """Every volume there is as a strip (MixStrip): a fader for a finger,
        its level meter, its switches, its level in dB. Nothing here is a
        new volume: each fader is the hand of a control that lives where it
        always did (the Settings tab's input and output rows, the Radio
        tab, the AudioFX grid's volume row, the Perform tab's Burst row,
        the Vol slider), the two
        following each other, so the MIDI rows, the LFOs, the scenes and
        the macros move the faders and a fader is saved as its control is.
        The switches are the Perform tab's M and S and the inputs' on.

        Two rows: the inputs, the racks' channels and the outputs, then the
        drum voices, which sum into the drums channel. mix_strips keeps
        them by name (the engine's METERS), for what comes later."""
        strips = self.mix_strips
        self._mix_meters = []                      # (place in the engine's levels, fader)
        self._mix_ids = {}                         # fader -> its volume's row in the Controls tab

        def strip(key, title, widget, ident, tip, linear=False):
            s = MixStrip(title)
            s.name.setToolTip(tip)
            s.fader.setToolTip(
                f"{tip}\n\nDrag anywhere in the well, up or down: the cap moves from where "
                "it is, it never jumps to the finger. Shift with the mouse for fine steps, "
                "the wheel for a hundredth. The lines are 0, -6, -12, -24 and -48 dB, for "
                "the cap and for the meter behind it; the white line is the highest peak "
                "of the last second and a half, red at full scale. Ctrl-click: learn a "
                "MIDI control for it; Alt-click: forget it.")
            self._mix_bind(s, widget, linear)
            self._mix_meters.append((METERS.index(key), s.fader))
            self._mix_ids[s.fader] = ident
            strips[key] = s
            return s

        def group(title, members, tip=""):
            lbl = QLabel(title)
            lbl.setProperty("role", "sub")
            lbl.setToolTip(tip)
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(MixPage.GAP)
            for s in members:
                row.addWidget(s)
            col = QVBoxLayout()
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(2)
            col.addWidget(lbl)
            col.addLayout(row, stretch=1)
            return col

        # the inputs: the interface's pairs and the radio, before the live rack
        ins = []
        for k, (name, r) in enumerate(zip(IN_NAMES, self.in_rows), 1):
            s = strip(f"in{k}", name, r["vol"], f"in{k}_vol",
                      f"Inputs {name} of the interface: the level heard and the level the "
                      "takes record (the Settings tab's row). The meter is the pair as it "
                      "comes in, before this fader and its switch: the level to set the "
                      "interface's gain by.")
            self._mix_mirror(s.add_switch("on", f"Inputs {name} heard, or not: the Settings "
                                                "tab's tick; lit while on"), r["on"])
            ins.append(s)
        s = strip("radio", "radio", self.radio_vol, "radio_vol",
                  "The radio's own level, before the live rack (the Radio tab's slider); "
                  "the meter is the station at that level.")
        b = s.add_switch("on", "The radio on or off, the Radio tab's button (key O); lit "
                               "while a station is on")
        b.setChecked(self.radio_btn.isChecked())
        b.clicked.connect(lambda _=False, b=b: (self.radio_toggle(),
                                                b.setChecked(self.radio_btn.isChecked())))
        self.radio_btn.toggled.connect(b.setChecked)
        ins.append(s)
        # the racks' channels: each fader the volume row of the AudioFX grid
        chans = []
        for ch in CHANNELS + (LOOP,):
            what = ("the tape's bus: the inputs with the tape and the radio, through the "
                    "live rack; the meter after the A/B pedal, with the inputs that go "
                    "straight into the mix" if ch == "live"
                    else "the looped file, through its rack" if ch == LOOP
                    else f"the {ch} of the section and of a song played, through their rack"
                    + (" (the kit's bus: the voices below sum into it)" if ch == "drums" else ""))
            s = strip(ch, ch, self.afx[(ch, "vol")], f"avol_{ch}",
                      f"{ch}: {what}. The fader is the rack's volume (the AudioFX grid's "
                      "last row); the meter is the channel as it goes into the mix.")
            if ch in self.perf_stems:
                self._mix_mirror(s.add_switch("M", f"mute the {ch}: the Perform tab's M; lit "
                                                   "while out"), self.perf_stems[ch])
                self._mix_mirror(s.add_switch("S", f"solo the {ch}: the Perform tab's S; lit "
                                                   "while soloed"), self.perf_stem_solos[ch])
            chans.append(s)
        # the bursts: no rack of their own, a volume before the events rack
        # (the Perform tab's slider); the button under the fader fires one,
        # to set the level by ear from here
        s = strip("burst", "burst", self.burst_vol, "burst_vol",
                  "The bursts (B): their own volume, the slider of the Perform tab's Burst "
                  "row, before the events rack they go through (its effects, its EQ, its "
                  "fader and F4 still apply). The meter is a burst at this volume, as it "
                  "goes into that rack.")
        b = QPushButton("B")
        b.setObjectName("mix")
        b.setFocusPolicy(Qt.NoFocus)
        b.setFixedHeight(MixStrip.SWITCH_H)
        b.setMinimumWidth(1)
        b.setToolTip("Fire a burst (the B key, the Perform tab's button): a slice of the "
                     "material from a random spot, to set this level by ear")
        b.clicked.connect(lambda _=False: self.perform_burst())
        s.put(b)
        chans.append(s)
        # the outputs: 3 and 4 (the Settings tab's rows), then the main pair
        outs = []
        for name, r in zip(OUT_NAMES, self.aux_rows):
            s = strip(f"out{name}", f"out {name}", r["vol"], f"out{name}_vol",
                      f"Output {name} of the interface: its own volume, under the main "
                      "one. What it carries is the button under the fader (the Settings "
                      "tab's menu). The meter is the output as the interface gets it, "
                      "after its limiter.")
            r["mix_btn"] = self._mix_sources(s, int(name), r)
            outs.append(s)
        self._aux_texts()                          # the two buttons say what they carry
        outs.append(strip("main", "main", self.vol, "volume",
                          "The main volume, outputs 1-2 (the Vol slider of the player bar); "
                          "outputs 3 and 4 are under it too. The meter is outputs 1-2 as the "
                          "interface gets them, after the limiter.", linear=True))
        # the drum voices: each a rack of its own, summed into the drums channel
        voices = []
        for v in VOICES:
            s = strip(v, VOICE_SHORT[v], self.afx[(v, "vol")], f"avol_{v}",
                      f"{VOICE_LABELS[v]}: the volume of its own rack (the AudioFX grid's "
                      "second table), before the drums channel; the meter is the voice as "
                      "it goes into the kit's bus.")
            self._mix_mirror(s.add_switch("M", f"mute the {VOICE_LABELS[v]}: the Perform "
                                               "tab's M; lit while out"), self.perf_voices[v])
            self._mix_mirror(s.add_switch("S", f"solo the {VOICE_LABELS[v]}: the Perform "
                                               "tab's S; lit while soloed"), self.perf_solos[v])
            voices.append(s)
        hint = QLabel("drag anywhere in a strip, the cap moves from where it is  ·  the bars "
                      "over a channel open its EQ  ·  the button under out 3 and out 4 picks "
                      "what the output carries")
        hint.setProperty("role", "sub")            # one faint line: the room is the EQ's
        hint.setWordWrap(True)
        hint.setToolTip(
            "Every volume there is, as a fader. Each one is the control it always was (the "
            "AudioFX grid, the Settings and Radio tabs, the Perform tab's Burst row, Vol), "
            "so whatever moves that (MIDI, "
            "an LFO, a scene) moves it here too. Unity is the top; the number is dB under "
            "it. The meters are peaks: inputs as they come in, channels as they go into the "
            "mix, outputs as the interface gets them; they are measured only while this tab "
            "is in view.")
        page = self.mix_page
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(MixPage.GROUP_GAP)
        top.addWidget(MixScale(ins[0].fader))
        top.addLayout(group("inputs", ins, "The interface's input pairs and the radio"))
        top.addLayout(group("channels", chans, "The racks' channels: the tape's bus, the "
                                               "four stems and the loop; then the bursts, "
                                               "on their way into the events"))
        top.addLayout(group("outputs", outs, "Outputs 3 and 4, and the main pair"))
        top.addStretch(1)
        low = QHBoxLayout()
        low.setContentsMargins(0, 0, 0, 0)
        low.setSpacing(MixPage.GROUP_GAP)
        low.addWidget(MixScale(voices[0].fader))
        low.addLayout(group("drum voices, into the drums channel", voices,
                            "The section's drums, one voice each, before the drums channel"))
        side = QVBoxLayout()                       # beside the voices: the EQ in focus, the hint
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        side.addWidget(self._mix_eq_panel(), stretch=1)
        side.addWidget(hint)
        low.addLayout(side, stretch=1)
        self.mix_side = side
        outer = QVBoxLayout(page)
        outer.setContentsMargins(MixPage.MARGIN, MixPage.MARGIN, MixPage.MARGIN, MixPage.MARGIN)
        outer.setSpacing(10)
        outer.addLayout(top, stretch=1)
        outer.addLayout(low, stretch=1)
        page.set_strips(list(strips.values()), widest_row=(len(ins), len(chans), len(outs)))
        self._mix_timer = QTimer(self)             # the meters, while the tab is in view
        self._mix_timer.setInterval(33)
        self._mix_timer.timeout.connect(self._mix_tick)
        self.params_tabs.currentChanged.connect(self._mix_tab_changed)

    def _mix_eq_panel(self):
        """The EQ, in the Mixer tab: over the fader of everything that has
        one (EQ_CHANNELS: every strip but the burst's, which goes through the
        events rack and its EQ; the inputs, the racks, the outputs) three
        small bars (MixEqBadge) say what its EQ does, and a press on them
        opens it here, in one panel beside the drum voices: a fader for a
        finger per band (EqFader: low, mid, high, flat half way up), the
        curve they make (EqCurve) and a button that puts the three back to
        flat. A rack opened is the focused channel of the AudioFX tab and
        of the Controls tab's focus buttons, and the other way round: a
        controller's focus button opens a channel's EQ, and the three
        focused EQ knobs (eq_low, eq_mid, eq_high) play it. An input's or
        an output's is the panel's alone (_eq_sel); the focus stays where
        it was. The values live where they always do (self.eq: the AudioFX
        grid's EQ rows, the Settings tab's for the inputs and the
        outputs): the faders are their hands."""
        strips = self.mix_strips
        self.mix_eq_badges, self.eq_faders, self.eq_readouts = {}, {}, {}
        self._eq_sel = self.afx_focus.currentText()    # whose EQ the panel shows
        for ch in EQ_CHANNELS:
            b = strips[ch].put_top(MixEqBadge())
            b.setToolTip(f"The EQ of {self._eq_name(ch)}: low, mid, high, a bar up for a "
                         "boost and down for a cut. Press to open it in the panel beside "
                         "the drum voices" + ("." if ch in IO_EQ else
                                              " (and to make this the focused channel)."))
            b.pressed.connect(lambda ch=ch: self._eq_select(ch))
            self.mix_eq_badges[ch] = b
        panel = QFrame()
        panel.setObjectName("info")
        self.eq_title = QLabel("")
        self.eq_title.setStyleSheet("font-size: 16px; font-weight: bold;")
        flat = QPushButton("flat")
        flat.setObjectName("mix")
        flat.setFocusPolicy(Qt.NoFocus)
        flat.setFixedSize(84, MixStrip.SWITCH_H)
        flat.setToolTip("The three bands of this channel back to 0 dB: the EQ off, no "
                        "filter run")
        flat.clicked.connect(self._eq_flat)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.eq_title, stretch=1)
        head.addWidget(flat)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        for key, label, kind, hz, _q in EQ_BANDS:
            f = EqFader()
            f.setFixedWidth(84)
            f.set_pos(0.5)
            what = (f"a bell around {hz:g} Hz" if kind == "peak" else
                    f"a shelf, {'below' if kind == 'lowshelf' else 'above'} {hz:g} Hz")
            f.setToolTip(f"The {label} band, {what}: flat half way up, +{EQ_DB:g} dB at the "
                         f"top, -{EQ_DB:g} at the bottom; a drag rests at flat near the middle. "
                         "Drag anywhere in the well; Shift with the mouse for fine steps. "
                         "Ctrl-click: learn a MIDI control for this band, of the focused "
                         "channel while a rack is open, of the input or the output "
                         "while one of those is.")
            f.moved.connect(lambda pos, key=key: self._eq_moved(key, pos))
            f.released.connect(self._eq_show)
            name = QLabel(f"{label}  {hz / 1000:g}k" if hz >= 1000 else f"{label}  {hz:g}")
            name.setAlignment(Qt.AlignCenter)
            name.setProperty("role", "sub")
            val = QLabel("0.0")
            val.setAlignment(Qt.AlignCenter)
            col = QVBoxLayout()
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(2)
            col.addWidget(f, stretch=1)
            col.addWidget(name)
            col.addWidget(val)
            body.addLayout(col)
            self.eq_faders[key], self.eq_readouts[key] = f, val
            self._mix_ids[f] = f"eq_{key}"             # the row a Ctrl-click learns (_eq_show)
        self.eq_curve = EqCurve()
        body.addWidget(self.eq_curve, stretch=1)
        box = QVBoxLayout(panel)
        box.setContentsMargins(10, 8, 10, 8)
        box.setSpacing(6)
        box.addLayout(head)
        box.addLayout(body, stretch=1)
        for (ch, _band), sp in self.eq.items():
            sp.valueChanged.connect(lambda _v, ch=ch: self._eq_changed(ch))
        self.afx_focus.currentTextChanged.connect(self._eq_select)
        for ch in EQ_CHANNELS:
            self._eq_changed(ch)
        self._eq_show()
        return panel

    @staticmethod
    def _eq_name(ch):
        return VOICE_LABELS.get(ch) or OUT_EQ_LABELS.get(ch) or IN_EQ_LABELS.get(ch) or ch

    def _eq_select(self, ch):
        """The panel onto `ch`'s EQ. A rack: the AudioFX tab's focused
        channel goes with it (and a change of that focus, from its combo
        or a controller's focus button, lands here). An input or an
        output: the panel alone."""
        if ch not in EQ_CHANNELS:
            return
        self._eq_sel = ch
        if ch in ALL_CHANNELS and self.afx_focus.currentText() != ch:
            self.afx_focus.setCurrentText(ch)      # comes back here, the focus on it
        else:
            self._eq_show()

    def _eq_gains(self, ch):
        return {band: self.eq[(ch, band)].value() for band, *_ in EQ_BANDS}

    def _eq_show(self, *_):
        """The panel on the EQ it is open on (_eq_sel): its name, the three
        faders (one under a finger stays with the finger), the numbers, the
        curve, the lit frame on its strip, and the Controls row a Ctrl-click
        on a fader learns: the focused channel's for a rack (the knob then
        plays whichever rack is open), its own for an input or an output."""
        ch = self._eq_sel
        gains = self._eq_gains(ch)
        self.eq_title.setText(f"EQ  ·  {self._eq_name(ch)}")
        learn = getattr(self, "_learn_map", None)
        for band, f in self.eq_faders.items():
            g = gains[band]
            if not f.held:
                f.set_pos(0.5 + g / (2.0 * EQ_DB))
            self.eq_readouts[band].setText(f"{g:+.1f}" if g else "0.0")
            self._mix_ids[f] = f"eq_{ch}_{band}" if ch in IO_EQ else f"eq_{band}"
            if learn is not None:
                learn[f] = self._mix_ids[f]
        self.eq_curve.set_gains(gains)
        for c, b in self.mix_eq_badges.items():
            b.set_selected(c == ch)

    def _eq_changed(self, ch):
        """A band of `ch` moved, by whatever hand (a fader, the grid, MIDI,
        an LFO, a scene): its strip's bars, and the panel when it is open
        on it."""
        self.mix_eq_badges[ch].set_gains(self._eq_gains(ch).values())
        if ch == self._eq_sel:
            self._eq_show()

    def _eq_moved(self, band, pos):
        """A fader of the panel under the hand: that band of the EQ it is
        open on, in dB (the fader itself rests at flat near its middle)."""
        self.eq[(self._eq_sel, band)].setValue(round((pos - 0.5) * 2.0 * EQ_DB, 1))
        self._arm_hide()                           # a finger is no mouse: the interface stays up

    def _eq_flat(self):
        for band, *_ in EQ_BANDS:
            self.eq[(self._eq_sel, band)].setValue(0.0)

    def _mix_bind(self, s, widget, linear=False):
        """A strip's fader and the control it is the hand of (a slider or a
        number box), each following the other. The fader's place is the
        gain's square root (mix_pos): the control's own fraction where its
        value is squared into the gain (the racks, the inputs, the radio,
        outputs 3 and 4), that fraction's root for `linear` (the main
        volume). Under a finger the cap stays with the finger; let go, it
        sits where the control's steps put it."""
        lo, hi = widget.minimum(), widget.maximum()
        set_frac = self._frac_setter(widget)

        def follow(*_):
            f = (widget.value() - lo) / (hi - lo)
            pos = math.sqrt(f) if linear else f
            s.readout.setText(mix_db(pos))
            if not s.fader.held:
                s.fader.set_pos(pos)

        def moved(pos):
            set_frac(pos * pos if linear else pos)
            self._arm_hide()                       # a finger is no mouse: the interface stays up

        widget.valueChanged.connect(follow)
        s.fader.moved.connect(moved)
        s.fader.released.connect(follow)
        follow()

    def _mix_sources(self, s, o, r):
        """What output `o` (3 or 4) carries, on its strip: a button in the
        switches' row that opens the Settings tab's menu again, at a
        finger's size. A tick per source of gacha_audio.AUX_SOURCES, the
        main pair first, each one the Settings tab's own tick (the two
        follow each other, so there is one choice, remembered as ever),
        then the output's 'only there'. The menu stays open while its
        ticks are set; _aux_texts() writes what the button says."""
        btn = QPushButton("")
        btn.setObjectName("mixpick")
        btn.setFocusPolicy(Qt.NoFocus)
        btn.setFixedHeight(MixStrip.SWITCH_H)
        btn.setMinimumWidth(1)
        menu = QMenu(btn)
        menu.setProperty("role", "pick")

        def tick(text, source, tip=""):
            cb = QCheckBox(text)
            cb.setProperty("role", "mixpick")
            cb.setToolTip(tip)
            self._mix_mirror(cb, source)
            act = QWidgetAction(menu)              # a tick in the menu: it stays open
            act.setDefaultWidget(cb)
            menu.addAction(act)

        for src in AUX_SOURCES:
            tick(self._aux_label(src, o), r["ticks"][src])
        menu.addSeparator()
        tick("only there: out of outputs 1-2", r["only"], r["only"].toolTip())
        btn.setMenu(menu)
        return s.put(btn)

    @staticmethod
    def _mix_mirror(button, source):
        """A strip's switch and the control it stands for (a lit button or a
        tick), each following the other."""
        button.setChecked(source.isChecked())
        button.toggled.connect(source.setChecked)
        source.toggled.connect(button.setChecked)

    def _mix_shown(self):
        """The Mixer tab is the one in view."""
        tabs = getattr(self, "params_tabs", None)
        return tabs is not None and tabs.currentWidget() is getattr(self, "mix_scroll", None)

    def _mix_tab_changed(self, *_):
        """The meters run while the Mixer tab is in view, and only then:
        the engine measures them and the window reads them 30 times a
        second; elsewhere neither costs a thing."""
        on = self._mix_shown()
        la = getattr(self, "through", None)
        if la is not None:
            la.meters = on
        if on:
            self._mix_timer.start()
        else:
            self._mix_timer.stop()
            for _i, f in self._mix_meters:
                f.rest()                           # no hold line left standing

    def _mix_tick(self):
        if not self.mix_page.isVisible():          # the interface is hidden: nothing to draw
            return
        la = getattr(self, "through", None)
        lv = la.stats().get("levels") if la is not None and la.running else None
        now = time.monotonic()
        for i, f in self._mix_meters:
            f.set_level(lv[i] if lv and i < len(lv) else 0.0, now)

    # ---------- effect settings ----------
    def _afx_settings(self):
        """The effects' settings (gacha_fx.FX_SETTINGS), one for every
        channel's rack, between two rules under the racks: what the knob in
        the grid does not say (the delay's time and feedback, the reverb's
        room, the chorus rate...). A row per effect. Every one a MIDI knob,
        an LFO, macro and scene destination; remembered."""
        sv = self.settings.value
        self.fxset = {}
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        def rule():
            hr = QFrame()
            hr.setFrameShape(QFrame.HLine)
            hr.setStyleSheet("color: rgba(255, 255, 255, 50);")
            return hr
        box.addWidget(rule())
        title = QLabel("effect settings")
        title.setContentsMargins(8, 4, 8, 0)
        box.addWidget(title)
        hint = self._info("What the grid's knobs do not say: a knob is the amount, these shape "
                      "the effect under it, the same for every channel's rack. Each is a "
                      "MIDI knob (Controls tab, the effect settings group), an LFO, macro "
                      "and scene destination; remembered.")
        hint.setContentsMargins(8, 0, 8, 4)
        box.addWidget(hint)
        form = QFormLayout()
        form.setContentsMargins(8, 2, 8, 4)
        form.setVerticalSpacing(2)
        rows = {}
        for ident, fx, label, kind, lo, hi, default, suffix, what in FX_SETTINGS:
            saved = sv(f"afx/{ident}", None)
            if saved is None and ident in ("rev_time", "rev_fb"):      # the row's old home
                saved = sv(f"perform/{ident}", None)
            if kind == "list":
                w = QComboBox()
                w.addItems([name for name, _v in lo])
                name = str(saved) if saved is not None else default
                w.setCurrentText(name if w.findText(name) >= 0 else default)
                w.currentTextChanged.connect(self._fxset_changed)
            else:
                if kind == "int":
                    w = QSpinBox(minimum=int(lo), maximum=int(hi))
                else:
                    w = QDoubleSpinBox(minimum=float(lo), maximum=float(hi), decimals=1,
                                       singleStep=0.1)
                if suffix:
                    w.setSuffix(suffix)
                try:
                    v = float(saved) if saved is not None else float(default)
                except (TypeError, ValueError):
                    v = float(default)
                w.setValue(int(round(v)) if kind == "int" else v)
                w.valueChanged.connect(self._fxset_changed)
            w.setToolTip(f"{FX_LABEL[fx]} {label}: {what}. Every channel's; remembered; a "
                         "MIDI knob.")
            self.fxset[ident] = w
            rows.setdefault(fx, []).append((label, w))
        for fx, pairs in rows.items():
            form.addRow(FX_LABEL[fx], self._row(pairs))
        box.addLayout(form)
        box.addWidget(rule())
        self._fxset_changed()
        w = QWidget()
        w.setLayout(box)
        return w

    def _fxset_changed(self, *_a):
        """The settings block into every rack (gacha_fx.FX_SET, read per
        block), and remembered."""
        st = self.settings.setValue
        vals = {}
        for ident, _fx, _label, kind, lo, *_r in FX_SETTINGS:
            w = self.fxset[ident]
            if kind == "list":
                vals[ident] = dict(lo).get(w.currentText(), FX_SET[ident])
                st(f"afx/{ident}", w.currentText())
            else:
                vals[ident] = float(w.value())
                st(f"afx/{ident}", w.value())
        self._engine_set("fx_set", FX_SET, vals)

    # the settings dicts the audio engine reads per block, by LiveAudio's name
    # for its own copy (the engine is another process: gacha_audioproc)
    ENGINE_SETS = (("fx_set", FX_SET), ("frag_set", FRAGMENTS), ("freeze_set", FREEZE))

    def _engine_set(self, name, local, vals):
        """`vals` into `local`, this process's copy of one of ENGINE_SETS,
        and those that changed into the engine's (a knob under an LFO comes
        through here a hundred times a second)."""
        la = getattr(self, "through", None)
        remote = getattr(la, name) if la is not None else None
        for k, v in vals.items():
            if k not in local or local[k] != v:
                local[k] = v
                if remote is not None:
                    remote[k] = v

    def _push_engine_sets(self):
        """Every one of ENGINE_SETS whole into a freshly opened stream."""
        for name, local in self.ENGINE_SETS:
            remote = getattr(self.through, name)
            for k, v in local.items():
                remote[k] = v

    # ---------- master inserts (VST3) ----------
    def _vst_section(self):
        """VST3 effect plugins on the master, after the racks: pick one from
        ./vst or the system folders (or browse), open its editor, order them,
        point the eight MIDI knobs at their parameters. Everything is
        remembered, plugin state included."""
        self.inserts = audio_host().inserts         # the chain, in the engine process
        box = QVBoxLayout()
        box.setContentsMargins(8, 8, 8, 8)
        box.setSpacing(4)
        title = QLabel("master inserts (VST3)")
        box.addWidget(title)
        self.vst_pick = QComboBox()
        self.vst_pick.setToolTip("Plugins found in ./vst and the system's VST3 folders; "
                                 "browse... for one elsewhere")
        add_btn = QPushButton("add")
        add_btn.setToolTip("Load the chosen plugin at the end of the chain (a second "
                           "or two for a JUCE plugin, the interface waits)")
        add_btn.clicked.connect(self._vst_add)
        rescan = QPushButton("rescan")
        rescan.setToolTip("Look again in vst/ and the system's VST3 folders, after a "
                          "plugin was installed or copied in")
        rescan.clicked.connect(self._vst_rescan)
        self.vst_bypass = QCheckBox("bypass all")
        self.vst_bypass.setToolTip("The whole chain out of the path, faded over one block")
        self.vst_bypass.toggled.connect(self._vst_bypass_changed)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.vst_pick, stretch=1)
        top.addWidget(add_btn)
        top.addWidget(rescan)
        top.addSpacing(12)
        top.addWidget(self.vst_bypass)
        box.addLayout(top)
        self.vst_rows = QVBoxLayout()
        self.vst_rows.setContentsMargins(0, 0, 0, 0)
        self.vst_rows.setSpacing(2)
        box.addLayout(self.vst_rows)
        self.vst_knob_combos = []
        grid = QGridLayout()
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        for n in range(VST_KNOBS):
            lbl = QLabel(f"knob {n + 1}")
            lbl.setProperty("role", "sub")
            cb = QComboBox()
            cb.setToolTip(f"The plugin parameter MIDI knob {n + 1} drives (Controls tab, "
                          "master inserts)")
            cb.currentIndexChanged.connect(lambda _i, n=n: self._vst_knob_changed(n))
            self.vst_knob_combos.append(cb)
            grid.addWidget(lbl, n % 4, (n // 4) * 2)
            grid.addWidget(cb, n % 4, (n // 4) * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self._vst_choices = None                    # what the knob combos list now
        # plugins rename or add parameters at any time; a thread looks once a
        # second (7 ms for plugdata's 2595 slots, too much for the GUI thread)
        # and the combos are rebuilt here when it saw a change
        self.vst_params_changed.connect(self._vst_params_changed)
        self._vst_watch_stop = self.inserts.watch(self.vst_params_changed.emit)
        self._closing = False
        box.addLayout(grid)
        self.vst_status = QLabel("")
        self.vst_status.setProperty("role", "sub")
        self.vst_status.setWordWrap(True)
        box.addWidget(self.vst_status)
        hint = self._info("Effect plugins after the five racks, before the master gain and "
                      "the limiter, in the audio thread: no added buffer. A plugin's "
                      "editor blocks this interface while it is open (the sound keeps "
                      "running); a plugin that crashes takes the app with it. plugdata: "
                      "its [param] objects become the parameters the knobs can drive.")
        box.addWidget(hint)
        w = QWidget()
        w.setLayout(box)
        self._vst_rescan()
        return w

    def _vst_rescan(self):
        cur = self.vst_pick.currentData()
        self.vst_pick.blockSignals(True)
        self.vst_pick.clear()
        for label, path in scan_plugins():
            self.vst_pick.addItem(label, path)
        self.vst_pick.addItem("browse...", "")
        if cur:
            i = self.vst_pick.findData(cur)
            if i >= 0:
                self.vst_pick.setCurrentIndex(i)
        self.vst_pick.blockSignals(False)

    def _vst_add(self):
        path = self.vst_pick.currentData()
        if not path:
            if sys.platform == "win32":                # a .vst3 is a file on Windows...
                path, _f = QFileDialog.getOpenFileName(self, "VST3 plugin", str(Path.home()),
                                                       "VST3 (*.vst3)")
            else:                                      # ...and a folder on Linux and macOS
                path = QFileDialog.getExistingDirectory(self, "VST3 plugin bundle (.vst3 folder)",
                                                        str(Path.home()))
            if not path or not path.lower().endswith(".vst3"):
                if path:
                    self.vst_status.setText("that is not a .vst3 bundle")
                return
        self.vst_status.setText(f"loading {Path(path).stem}...")
        QApplication.processEvents()
        try:
            ins = self.inserts.add(path)
        except Exception as e:
            msg = str(e) or type(e).__name__
            self.vst_status.setText(f"could not load {Path(path).stem}: {msg[:200]}")
            self.log.appendPlainText(f"vst: {Path(path).stem}: {msg}")
            return
        self.log.appendPlainText(f"vst: {ins.name} loaded ({len(ins.params())} parameters, "
                                 f"{ins.latency_samples()} samples of latency, compensated)")
        self._vst_refresh()
        self._vst_save()

    def _vst_refresh(self):
        """Rebuild the rows and the knob combos from the chain."""
        while self.vst_rows.count():
            item = self.vst_rows.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        for i, ins in enumerate(self.inserts.items):
            on = QCheckBox(f"{i + 1}. {ins.name}")
            on.setChecked(bool(ins.on))
            on.setToolTip(ins.path)
            on.toggled.connect(lambda v, ins=ins: self._vst_on(ins, v))
            edit = QPushButton("edit")
            edit.setToolTip("Open the plugin's own window; this interface waits until "
                            "it is closed, the sound keeps running")
            edit.clicked.connect(lambda _c=False, ins=ins: self._vst_edit(ins))
            up = QPushButton("up")
            up.clicked.connect(lambda _c=False, ins=ins: self._vst_move(ins, -1))
            down = QPushButton("down")
            down.clicked.connect(lambda _c=False, ins=ins: self._vst_move(ins, 1))
            rm = QPushButton("remove")
            rm.clicked.connect(lambda _c=False, ins=ins: self._vst_remove(ins))
            for b in (edit, up, down, rm):
                b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                b.setStyleSheet("padding: 2px 8px; font-size: 11px;")
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            row.addWidget(on, stretch=1)
            if ins.error:
                err = QLabel(f"error, bypassed: {ins.error[:60]}")
                err.setStyleSheet("color: rgb(255, 150, 120);")
                row.addWidget(err)
            for b in (edit, up, down, rm):
                row.addWidget(b)
            w = QWidget()
            w.setLayout(row)
            self.vst_rows.addWidget(w)
        self._vst_fill_knobs(self._vst_choices_now())
        self.vst_bypass.blockSignals(True)
        self.vst_bypass.setChecked(self.inserts.bypass)
        self.vst_bypass.blockSignals(False)
        n = len(self.inserts.items)
        self.vst_status.setText("no insert" if not n else
                                f"{n} insert{'s' if n > 1 else ''} in the chain"
                                + (", bypassed" if self.inserts.bypass else ""))

    def _vst_choices_now(self):
        """[(label, data)] for the knob combos: off, then every parameter of
        every plugin in the chain, read from the plugins now. Names are
        live: a plugin may rename or add parameters at any time (plugdata
        when a [param] object is put in the patch, Surge XT Effects when
        its type changes), so this is asked again by _vst_poll."""
        choices = [("off", None)]
        for i, ins in enumerate(self.inserts.items):
            for name in ins.params():
                choices.append((f"{i + 1}. {ins.name}: {name}", (i, name)))
        return choices

    def _vst_fill_knobs(self, choices):
        """The knob combos from `choices`. A slot pointing at a name the
        plugin does not offer right now stays assigned (the name may come
        back, as when a plugin's type is switched and switched back) and is
        shown as such, rather than silently reading as off."""
        self._vst_choices = choices
        for n, cb in enumerate(self.vst_knob_combos):
            cb.blockSignals(True)
            cb.clear()
            for label, data in choices:
                cb.addItem(label, data)
            k = self.inserts.knobs[n]
            idx = next((j for j, (_l, d) in enumerate(choices) if d == k), None)
            if idx is None and k is not None:
                if k[0] < len(self.inserts.items):
                    cb.addItem(f"{k[0] + 1}. {self.inserts.items[k[0]].name}: {k[1]}"
                               "  (not a parameter now)", k)
                    idx = cb.count() - 1
                else:
                    idx = 0
            cb.setCurrentIndex(idx or 0)
            cb.blockSignals(False)

    def _vst_params_changed(self):
        """The watch thread saw a plugin's parameter names change: rebuild
        the knob combos if what they list differs. Not while a combo's list
        is open under the mouse (the next change, or an add/remove, catches
        up), nor in the middle of a restore."""
        if not self.inserts.items or getattr(self, "_vst_restoring", False):
            return
        if any(cb.view().isVisible() for cb in self.vst_knob_combos):
            return
        choices = self._vst_choices_now()
        if choices != self._vst_choices:
            self._vst_fill_knobs(choices)
            self.log.appendPlainText("vst: parameters changed, knob choices updated")

    def _vst_on(self, ins, on):
        ins.on = bool(on)
        if on and ins.error:
            ins.error = None                      # try again
        self._vst_save()

    def _vst_move(self, ins, delta):
        self.inserts.move(ins, delta)
        self._vst_refresh()
        self._vst_save()

    def _vst_remove(self, ins):
        self.inserts.remove(ins)
        self.log.appendPlainText(f"vst: {ins.name} removed")
        self._vst_refresh()
        self._vst_save()

    def _vst_edit(self, ins):
        """The plugin's own window, opened by the engine process (the plugin
        lives there) on its main thread; this interface stays free and the
        sound runs on. When it closes the engine says so (editor_closed)
        and _vst_after_editor takes the patch; closing the app closes it."""
        self.log.appendPlainText(f"vst: {ins.name} editor open")
        self.vst_status.setText(f"{ins.name}: editor open")
        self.inserts.edit(ins, int(self.winId()))  # Windows: it also moves the window on screen

    def _vst_after_editor(self, name):
        if self._closing:
            return
        self._vst_refresh()                       # parameters may have new names
        self._vst_save()                          # the patch lives in the state
        self.vst_status.setText(f"{name}: editor closed, the patch is kept")

    def _vst_knob_changed(self, n):
        self.inserts.knobs[n] = self.vst_knob_combos[n].currentData()
        self._vst_save()

    def _vst_bypass_changed(self, on):
        self.inserts.bypass = bool(on)
        self._vst_refresh()
        self._vst_save()

    def _vst_save(self):
        if getattr(self, "_vst_restoring", False):
            return
        self.settings.setValue("vst/inserts", self.inserts.to_json())

    def _vst_restore(self):
        """Load the remembered chain, plugin state included; slow, so it
        runs once the window is up."""
        text = self.settings.value("vst/inserts", "")
        if not text:
            return
        self._vst_restoring = True
        self.vst_status.setText("loading the remembered inserts...")
        QApplication.processEvents()
        try:
            errors = self.inserts.load_json(text)
        finally:
            self._vst_restoring = False
        for path, err in errors:
            self.log.appendPlainText(f"vst: {Path(path).stem} not loaded: {err}")
        for ins in self.inserts.items:
            self.log.appendPlainText(f"vst: {ins.name} back ({len(ins.params())} parameters)")
        self._vst_refresh()
        if errors:
            self.vst_status.setText(self.vst_status.text() + "; " +
                                    ", ".join(f"{Path(p).stem} failed" for p, _e in errors))

    def _update_afx_status(self):
        """Which path the sound is on: the racks only touch what goes through
        the app's audio stream."""
        la = getattr(self, "through", None)
        playing = self._song_playing()
        if la is not None and la.running:
            if playing and not self.player.streaming:
                text = ("racks ON for the live input and the section engine; the song now "
                        "playing started before the stream opened and runs through Qt, "
                        "untouched: start it again to bring it through the racks")
            else:
                text = ("racks ON: the stream is open; the live input, the section engine "
                        "and songs started from now on pass through them")
            self.afx_status.setStyleSheet("color: rgba(242,233,229,160); padding: 0 8px;")
        else:
            text = ("racks OFF: the audio stream is not open (no output device, or it "
                    "could not be opened: see Audio output in the Settings tab), so songs "
                    "play through Qt and none of these knobs, volumes or F1-F4 apply.")
            self.afx_status.setStyleSheet("color: rgb(255, 150, 120); padding: 0 8px;")
        self.afx_status.setText(text)

    def _apply_afx(self, ch, key, v):
        la = getattr(self, "through", None)
        if la is None:
            return
        rack = la.racks[ch]
        if key == "vol":
            rack.vol = float(v)
        else:
            rack.amounts[key] = float(v)

    def _apply_eq(self, ch, band, v):
        """A band of `ch`'s EQ, in dB, to the engine: a rack's, an output's
        (gacha_audio.OUT_EQ: main, out3, out4) or an input's (IN_EQ: in1,
        in2, in3, radio)."""
        la = getattr(self, "through", None)
        if la is None:
            return
        if ch in OUT_EQ:
            la.out_eq[ch][band] = float(v)
        elif ch in IN_EQ:
            la.in_eq[ch][band] = float(v)
        else:
            la.racks[ch].eq[band] = float(v)

    def _io_eq_changed(self, name, band, v):
        """An input's or an output's EQ band: remembered with the audio
        settings (it is the source's, the room's and the speakers', not a
        scene's), and to the engine."""
        self.settings.setValue(f"audio/eq_{name}_{band}", float(v))
        self._apply_eq(name, band, v)

    def _io_eq_boxes(self, name, label, where, whose):
        """The three EQ boxes of an input or an output (`name` of IO_EQ), in
        dB, as remembered: kept in self.eq with the racks', so the Mixer
        tab's panel, the MIDI rows and the LFOs reach them the same way."""
        boxes = []
        for key, band, kind, hz, _q in EQ_BANDS:
            sp = QDoubleSpinBox(minimum=-EQ_DB, maximum=EQ_DB, singleStep=0.5, decimals=1)
            sp.setValue(self.settings.value(f"audio/eq_{name}_{key}", 0.0, type=float))
            sp.setButtonSymbols(QAbstractSpinBox.NoButtons)
            sp.setMinimumWidth(40)
            what = (f"a bell around {hz:g} Hz" if kind == "peak" else
                    f"a shelf, {'below' if kind == 'lowshelf' else 'above'} {hz:g} Hz")
            sp.setToolTip(
                f"EQ of {label}, the {band} band ({what}): -{EQ_DB:g} to +{EQ_DB:g} dB, flat "
                f"at 0, where the band is not run at all; {where}. {whose}: remembered with "
                "the audio settings, not carried by a scene. A fader in the Mixer tab, a "
                "MIDI row and an LFO destination.")
            sp.valueChanged.connect(lambda v, key=key: self._io_eq_changed(name, key, v))
            self.eq[(name, key)] = sp
            boxes.append(sp)
        return boxes

    def _eq_focused(self, band):
        """x (0..1) -> the focused channel's EQ band, flat in the middle."""
        def set_frac(x):
            self._frac_setter(self.eq[(self.afx_focus.currentText(), band)])(x)
        return set_frac

    def _push_afx(self):
        """Every knob of the grid into a freshly opened stream."""
        for (ch, key), sp in self.afx.items():
            self._apply_afx(ch, key, sp.value())
        for (ch, band), sp in self.eq.items():
            self._apply_eq(ch, band, sp.value())

    def _afx_all_off(self):
        for (ch, key), sp in self.afx.items():
            if key != "vol":
                sp.setValue(AFX_REST[key])                # 0, the decay 1: the samples whole

    def _afx_focused(self, key):
        """x -> the focused channel's knob `key` (a greyed cell is no knob:
        the live input's decay, the loop's decay random)."""
        def set_frac(x):
            sp = self.afx[(self.afx_focus.currentText(), key)]
            if sp.isEnabled():
                self._frac_setter(sp)(x)
        return set_frac

    def _tab_perform(self):
        """The live section engine: what the feet will drive on stage."""
        form = QFormLayout()
        # the song shapes the live set borrows, at hand: the intro and the
        # outro style and the drum style, each the Generate / Sections tab's
        # own box again, the pairs one setting
        self.perf_intro = QComboBox()
        self.perf_outro = QComboBox()
        self.perf_style = QComboBox()
        self.perf_drum_style = QComboBox()
        for mine, theirs, tip in (
                (self.perf_intro, self.intro_style,
                 "How an intro section is shaped (next kind: intro): random picks one of "
                 "the rest; ambient (textures, "
                 "the drums now and then), sparse (one voice), build (the voices stack "
                 "up bar by bar), drums-first (no layers), filtered (a lowpass opens over "
                 "the 8 bars), reverse-swell (a reversed sample swells into the loop's "
                 "end, no drums: N on its last bar is the drop), collage (scattered "
                 "one-shots, no beat). The Generate tab's box, without its none: a live "
                 "intro always has a shape."),
                (self.perf_outro, self.outro_style,
                 "How an outro section ends (next kind: outro): the effect blends in over "
                 "the last bars of a shorter groove and rings out to silence by bar 8, "
                 "where the sections stop by themselves; random picks one. The Generate "
                 "tab's box without its none, with its tail, bars, wet and amount."),
                (self.perf_style, self.style,
                 "The style of the next section: the feel its layers, chops, events, "
                 "swing, fills, sub and racks play in, and its kit unless the drums box "
                 "says another. random picks one per section (the one playing shows in "
                 "the meter), default is the engine before the feels; the Sections tab's "
                 "box, and a randomize keeps it."),
                (self.perf_drum_style, self.drum_style,
                 "The kit's pattern alone: same as style plays the style's own kit (the "
                 "usual), random draws one per section, or any kit under any style, a "
                 "four-floor kit in the hypnotic feel. The Sections tab's box.")):
            # the same names but none (a live intro or outro always has a
            # shape), so the pair is kept by name: the Generate tab on none
            # leaves this box where it was, and the live render reads this one
            names = [t for t in (theirs.itemText(i) for i in range(theirs.count())) if t != "none"]
            first = [t for t in names if t in ("random", E.FEEL_DEFAULT, self.DRUMS_SAME)]
            mine.addItems(first + sorted(t for t in names if t not in first))   # A-Z after them
            if mine.findText(theirs.currentText()) >= 0:
                mine.setCurrentText(theirs.currentText())
            mine.setToolTip(tip)
            mine.currentTextChanged.connect(theirs.setCurrentText)
            theirs.currentTextChanged.connect(
                lambda t, m=mine: m.setCurrentText(t) if m.findText(t) >= 0 else None)
        form.addRow("Style", self._row([("", self.perf_style), ("drums", self.perf_drum_style),
                                        ("intro", self.perf_intro), ("outro", self.perf_outro)]))
        self.perf_material = QComboBox()
        self.perf_material.addItems(["takes, else ticked samples", "takes only",
                                     "ticked samples"])
        self.perf_material.setToolTip(
            "What the sections are built from. The takes recorded during the "
            "show are the point; the ticked samples stand in for rehearsal "
            "when there are none. The ticked videos' soundtracks join them "
            "with Video audio on (Video tab), and are the material on their "
            "own when no sample is ticked. Nothing ticked anywhere: nothing.")
        # as narrow as it goes: the row has three boxes, the list opens full width
        self.perf_material.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.perf_material.setMinimumContentsLength(9)
        self.perf_material.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.perf_kind = QComboBox()
        self.perf_kind.addItems(["random", "intro"] + list(KIND_ORDER) + ["outro"])
        self.perf_kind.setToolTip(
            "Shape of the next section. groove: full kit, one to three layers, "
            "maybe chops. break: one or two drum voices under more layers. "
            "build: the voices stack up bar by bar. sparse: one voice, one layer. "
            "Above groove the kinds climb, each the feel turned up: dense (the ride, "
            "some hats and ghosts added, a layer over the max, chops for sure and "
            "thicker, more one-shots, a few rolls), heavy (hats on every 16th, two "
            "layers over, a second chop sample, two stutter rolls a bar), insane "
            "(ghosts under half the snare's rests, three layers over and louder, chops "
            "from three samples, one-shots by the handful on the 16ths, the sub every "
            "bar), overload (past the limit: the kick doubled, the snare nearly "
            "everywhere, hats hard and more of them open, three stutter rolls a bar, "
            "five layers over, chops from five samples, one-shots by the dozen, most "
            "hits ratcheted; it takes a while to render). random: one of those eight. intro and outro: 8 bars shaped by the intro "
            "and outro styles above; an outro is entered at bar 5, ends in silence and "
            "stops the sections on its last bar.")
        self.perf_drum_kind = QComboBox()
        self.perf_drum_kind.addItems([DRUM_SAME, "random"] + list(KIND_ORDER))
        self.perf_drum_kind.setToolTip(
            "The drums' own kind: the drums and the sub play this rung while the "
            "layers, chops and events follow next kind (insane drums under sparse "
            "layers, a sparse beat under overload textures). same as style: the "
            "section's kind for everything, as before. random: one of the eight, "
            "drawn per section. An intro keeps its own drums. Remembered; "
            "drum_kind_next in the Controls tab steps through it.")
        self.perf_drum_kind.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.perf_drum_kind.setMinimumContentsLength(9)
        v = str(self.settings.value("perform/drum_kind", DRUM_SAME))
        self.perf_drum_kind.setCurrentText(v if self.perf_drum_kind.findText(v) >= 0 else DRUM_SAME)
        self.perf_drum_kind.currentTextChanged.connect(
            lambda t: self.settings.setValue("perform/drum_kind", t))
        # the live clock's bpm box again (the Sections tab's), the two one value
        self.perf_bpm = QDoubleSpinBox(minimum=40.0, maximum=240.0, singleStep=1.0,
                                       decimals=1, suffix=" bpm")
        self.perf_bpm.setValue(self.live_bpm.value())
        self.perf_bpm.setToolTip("The live clock's tempo, the bpm box of the Sections tab: "
                                 "the next section renders at it. Type it or tap it (T).")
        self.perf_bpm.valueChanged.connect(self.live_bpm.setValue)
        self.live_bpm.valueChanged.connect(self.perf_bpm.setValue)
        form.addRow("Energy", self._row([("", self.perf_kind),
                                         ("drums", self.perf_drum_kind),
                                         ("", self.perf_bpm)]))
        # the takes above the section buttons: what the section is built from,
        # then what plays it
        self.rec_btn = QPushButton("● record (R)")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setMinimumHeight(30)
        self.rec_btn.setToolTip(
            "A take: the live sound and picture from a few seconds before "
            "this press until the next one, kept in RAM. The takes together "
            "are the sample bank the engine builds sections from at the end "
            "of the piece; short ones are fine. Stops by itself at the limit; "
            "the next press then starts a new take. Needs the live input and/or "
            "the video input on. Key R.")
        self.rec_btn.clicked.connect(self.toggle_take)
        drop_btn = QPushButton("forget last (Shift+R)")
        drop_btn.setToolTip(
            "Forget the last take, or drop the one recording, from RAM: the "
            "material for the next section no longer has it. A take already "
            "written to videos/ keeps its file. Key Shift+R, and a MIDI button.")
        drop_btn.clicked.connect(self.discard_take)
        self.take_pre = QDoubleSpinBox(minimum=0.0, maximum=12.0, singleStep=1.0,
                                       decimals=0, suffix=" s")
        self.take_pre.setValue(self.settings.value("takes/pre_roll", 0.0, type=float))
        self.take_pre.valueChanged.connect(
            lambda v: self.settings.setValue("takes/pre_roll", float(v)))
        self.take_pre.setToolTip("Pre-roll: how many seconds before the press "
                                 "each take starts with")
        self.take_limit = QDoubleSpinBox(minimum=5.0, maximum=300.0, singleStep=5.0,
                                         decimals=0, suffix=" s")
        self.take_limit.setValue(60.0)
        self.take_limit.setToolTip("A take stops by itself after this long")
        save_btn = QPushButton("save takes")
        save_btn.setToolTip(
            "Write the takes not yet on disk to videos/takes_<date>/ now, in the "
            "background (the encode can glitch the live sound: between pieces). "
            "With 'keep the takes' ticked in Settings they are written when the "
            "app quits anyway.")
        save_btn.clicked.connect(self._save_takes)
        clear_btn = QPushButton("clear (Ctrl+Shift+R)")
        clear_btn.setToolTip("Forget every take, the one recording included, from RAM: "
                             "the files already written to videos/ stay. Key "
                             "Ctrl+Shift+R, and a MIDI button.")
        clear_btn.clicked.connect(self.clear_takes)
        # the performance to disk: what the room heard, the buses, the MIDI
        self.show_rec_btn = QPushButton("● record performance (Ctrl+R)")
        self.show_rec_btn.setCheckable(True)
        self.show_rec_btn.setToolTip(
            "Record the performance to disk until the next press, in a new folder "
            "of recordings/ (the date and time): master.wav, the output as heard "
            "(after the racks, the VST inserts, the volume and the limiter), 24-bit; "
            "live, drums, layers, chops and events as stereo 24-bit FLACs each, after "
            "their racks and their mutes, to mix again in a DAW, sample-aligned with "
            "the master; midi.mid, what left the MIDI out (notes, CCs), with a marker "
            "per section; meta.json. Needs the audio stream open. Key Ctrl+R, and a "
            "MIDI button. The Recordings tab of the lists lists them, to listen again.")
        self.show_rec_btn.clicked.connect(self.toggle_show_record)
        form.addRow("Takes", self._row([("", self.rec_btn), ("", drop_btn),
                                        ("pre-roll", self.take_pre),
                                        ("limit", self.take_limit), ("", save_btn),
                                        ("", clear_btn), ("", self.show_rec_btn)]))
        self.take_status = QLabel("no takes")
        self.take_status.setProperty("role", "sub")
        form.addRow("", self.take_status)
        next_btn = QPushButton("play (N)")     # "next section (N)" once one has played
        next_btn.setObjectName("next")          # the set's own colour, big type
        self.perf_next_btn = next_btn
        next_btn.setMinimumHeight(40)
        next_btn.setToolTip(
            "A new 8-bar section from the material at the live tempo, on the "
            "next bar. One is rendered ahead while the current one loops, so "
            "this is instant; the very first waits about a second.")
        next_btn.clicked.connect(self.perform_next)
        stop_btn = QPushButton("start clock")       # says what a press does: stop, or start
        self.perf_stop_btn = stop_btn
        stop_btn.setToolTip(
            "The transport (Shift+N). Stopped: starts the clock, with or without a "
            "section: the bar restarts, a MIDI Start and Link play go out, "
            "the metronome and the gear lock to it; the last section comes "
            "back with it as it was when there is one, and N lands on the "
            "clock's bar. Running: silences the section on the next bar and "
            "stops the clock with it; the tape stays. With Ableton Link on, "
            "this is the session's stop and play, both ways.")
        stop_btn.clicked.connect(self.perform_stop)
        event_btn = QPushButton("event (E)")
        event_btn.setToolTip("Fire a one-shot cut from the material on the next beat")
        event_btn.clicked.connect(self.perform_event)
        form.addRow("Section", self._row([("", next_btn), ("", stop_btn), ("", event_btn)]))
        self.perf_stems, self.perf_stem_solos = {}, {}
        keys = {"drums": "F1", "layers": "F2", "chops": "F3", "events": "F4"}
        shuffle_keys = {"drums": "F5", "layers": "F6", "chops": "F7", "events": "F8"}
        pairs = []
        self.perf_shuffles = {}
        # a mixer's way, as the voices below: M (lit while the stem is out),
        # the name, the shuffle. perf_stems holds the M buttons: checked =
        # out; the stem_* actions, the scenes and the pads speak of the
        # stem being in (see _erae_read)
        for stem in STEMS:
            cb = QPushButton("M")
            cb.setObjectName("solo")
            cb.setCheckable(True)
            cb.setFixedWidth(24)
            cb.setToolTip(f"mute the {stem} stem ({keys[stem]}): out with a ramp, on the "
                          "quantize grid, for the section and a song alike, after its "
                          "rack; lit while out.")
            cb.toggled.connect(lambda muted, st=stem: self._perf_stem(st, not muted))
            self.perf_stems[stem] = cb
            so = QPushButton("S")
            so.setObjectName("solo")
            so.setCheckable(True)
            so.setFixedWidth(24)
            so.setToolTip(f"solo the {stem} stem (Ctrl+Shift+{keys[stem]}): every stem not "
                          "soloed is out while any is, on the quantize grid, for the "
                          "section and a song alike; lit while soloed")
            so.toggled.connect(lambda on, st=stem: self._perf_stem_solo(st, on))
            self.perf_stem_solos[stem] = so
            lab = QLabel(stem.upper())
            lab.setStyleSheet("font-weight: bold;")
            box = QHBoxLayout()                        # [M] [S] [DRUMS]
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(4)
            for x in (cb, so, lab):
                box.addWidget(x)
            cell = QWidget()
            cell.setLayout(box)
            pairs.append(("", cell))
            sh = QPushButton(f"randomize ({shuffle_keys[stem]})")
            sh.setObjectName("small")
            sh.setToolTip(
                f"The {stem} of the section playing rendered again from the "
                "material: a new sound in that part, the other three as they "
                "are, bar for bar, and the loop where it is. Lands on the next "
                "bar (a second to render). The sub bass follows the drums, the "
                "layers and the chops. Stopped, it waits in the "
                "section for the next start.")
            sh.setCheckable(True)                     # lit while a shuffle is on its way
            sh.clicked.connect(lambda _=False, st=stem: self.perform_shuffle(st))
            self.perf_shuffles[stem] = sh
            pairs.append(("", sh))
        stems_row = self._row(pairs)                   # added under the Break row
        self.perf_break_kind = QComboBox()
        self.perf_break_kind.addItems(["random"] + list(BREAK_KINDS))
        self.perf_break_kind.setToolTip(
            "The break the button fires, on the phrase: it waits for the last bar of "
            "the 4-bar phrase (bar 4 or 8 of the loop), takes the section over for that "
            "bar, and the next section drops in on the one; pressed inside the last bar "
            "it runs from the next beat. random draws one of the six per press. "
            "glitch (G): sixteenths of the bar thrown about, some backwards, a stutter "
            "roll, a sixteenth of silence. repeat (Shift+G; the one called break before): "
            "the bar's first slice beat-repeated, accelerating, steady or halving, the "
            "reverse cymbal swell rising under it and the picture to white, silence before "
            "the drop. roll: the snare's slice (the kick's in a bar without one) rolled in "
            "8ths, then 16ths, then 32nds, rising, while the rest of the kit and the music "
            "run on underneath. rewind: the loop spun backwards, faster and faster, the "
            "picture with it, then the same section again from bar 1 (the queued one if a "
            "next was asked); it queues no next by itself. echo out: the loop runs to the "
            "last beat, which is cut, and the slice before the cut rings on in a synced "
            "delay, darker on every repeat, through the stems' racks, over the drop. "
            "riser: the whole mix held in the master freeze from the bar's start, the "
            "grains shortening, the smear widening, the pitch climbing a fifth or an "
            "octave, the picture building to white, let go on the one. Every kind is a "
            "MIDI row too (glitch, break, roll, rewind, echo, riser; break_any is this "
            "button, break_kind_next steps the box). Remembered.")
        self.perf_break_kind.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.perf_break_kind.setMinimumContentsLength(8)
        v = str(self.settings.value("perform/break_kind", "random"))
        self.perf_break_kind.setCurrentText(v if self.perf_break_kind.findText(v) >= 0 else "random")
        self.perf_break_kind.currentTextChanged.connect(
            lambda t: self.settings.setValue("perform/break_kind", t))
        self.break_btn = QPushButton("break")
        self.break_btn.setToolTip(
            "The break the box says, on the phrase's last bar (random: one of the six), "
            "then the next section on the one; a rewind brings the same section back "
            "instead. With no section playing: plain next. A MIDI button (break_any); "
            "G and Shift+G fire glitch and repeat directly.")
        self.break_btn.clicked.connect(lambda: self.perform_break(None))
        self.perf_gap = QCheckBox("gap")
        self.perf_gap.setToolTip(
            "The gap before the drop, the silence right before the one: a sixteenth after the glitch's "
            "roll, half a beat or a beat after the repeat, a sixteenth of rest "
            "after the roll, the rewind and the riser, as in the generated songs. "
            "Off, every break runs straight into the drop. Remembered; takes "
            "effect from the next break.")
        self.perf_gap.setChecked(self.settings.value("perform/gap", False, type=bool))
        self.perf_gap.toggled.connect(self._perf_gap_changed)
        self.perf_auto_song = QCheckBox("auto song")
        self.perf_auto_song.setToolTip(
            "The set played by itself over the current drum style and feel: at each "
            "section's start it draws the bars to the next change (8, 16, 24 or 32), a plain "
            "next section or, now and then, a break of a random kind, and the next "
            "section's kinds (next kind always changes before a break and sometimes before "
            "a plain next, drum kind sometimes, never an intro, an outro or overload), set in the "
            "boxes right away so the next is rendered ahead and lands on the bar. On the "
            "way it takes a stem out for a beat, half a bar, a bar or two (the drums "
            "mostly, the layers, the chops or the events), one at a time, on the quantize "
            "grid like F1 to F4; it rides a stem's decay (how long its samples play) for "
            "one, two or four bars, closing up to a bar line, cut short and opening from "
            "one, or held short between two, the stem whole again on the line (the drums "
            "mostly: the kit down to clicks and back); the knob itself is not moved, its "
            "cell in the AudioFX grid shows the decay in force, and what you set on it "
            "still counts; in a pass without that ride it may raise a stem's decay random "
            "instead (that share of its samples cut short at random lengths: held, "
            "rising to a bar line or falling from one), the drums or the chops mostly; "
            "rarely it holds the repeat (the bar again, a cell of 1/2 "
            "to 1/16 twice, or the run from the bar down to 1/64 and back up), freezes "
            "the mix for an eighth, or fires a burst. The drum style, "
            "the feel and the racks' knobs are left alone (auto fx is the racks), a stem you "
            "muted too, and nothing it holds crosses the change. A section you start or "
            "stop, a break you press or a rewind's re-drop start a new plan; unticked, "
            "what it holds is let go. The log says every move, the status the bars left. "
            "Remembered; a MIDI switch (auto_song).")
        self.perf_auto_song.setChecked(self.settings.value("perform/auto_song", False, type=bool))
        self.perf_auto_song.toggled.connect(lambda on: self._auto_song_changed(on))
        self.perf_auto_material = QCheckBox("auto material")
        self.perf_auto_material.setToolTip(
            "Under auto song only (greyed otherwise): with each plan auto song makes, "
            "half the time, the material is drawn again: one to four files of the "
            "Samples tab picked at random and ticked, the rest unticked (the Videos "
            "tab's when the videos are the material: video audio on, or no sample "
            "ticked); takes, when they are the material, are left alone. The next "
            "section is then rendered from the new material and lands on the bar. "
            "The log says what was drawn. Remembered; a MIDI switch (auto_material).")
        self.perf_auto_material.setChecked(
            self.settings.value("perform/auto_material", False, type=bool))
        self.perf_auto_material.setEnabled(self.perf_auto_song.isChecked())
        self.perf_auto_material.toggled.connect(
            lambda on: self.settings.setValue("perform/auto_material", bool(on)))
        self.perf_auto_fx = QCheckBox("auto fx style")
        self.perf_auto_fx.setToolTip(
            "Every section that starts (and a song started through the racks) has the "
            "four stems' racks (AudioFX tab: drums, layers, chops, events) reset and a "
            "few knobs set for its feel: a reverb on the layers and a reverse delay on "
            "the chops for drone, dub echoes on the chops and the events for dub, a "
            "crusher on the chops for glitch, drive on the drums for gabber... drawn "
            "with some chance, so two sections in one style differ, and set as the "
            "section lands on its bar. Some styles move a knob instead: an LFO on the "
            "ladder rising over 4 bars for house, on the chops' pitch stepping at random "
            "for glitch, on the events' delay drifting for dub, into LFO slots that are "
            "off (never one you turned on), taken back before the next section; a knob one "
            "of your own LFOs holds is left to it: not set, not cleared, no LFO of auto fx's "
            "on it, no move. And "
            "the racks move in time: a delay thrown on an 8th now and then, a crusher "
            "for a beat, a reverb tail on the loop's last bar, the ladder closing over "
            "the last two, several at once, each style its own moves, drawn afresh per "
            "section. The log says what was set. The live input's and the drum voices' "
            "racks are left alone. "
            "Ticked while a section plays, it sets them now; unticked, everything it set "
            "is cleared at once: the stems' effect knobs to 0, its LFOs off, its moves "
            "stopped. Remembered.")
        self.perf_auto_fx.setChecked(self.settings.value("perform/auto_fx", False, type=bool))
        self.perf_auto_fx.toggled.connect(lambda on: self._auto_fx_changed("stems", on))
        self.perf_auto_fx_drums = QCheckBox("auto fx drums")
        self.perf_auto_fx_drums.setToolTip(
            "The same for the drum voices' racks (kick, snare, hats, ride, the stutter, "
            "the sub; the AudioFX tab's second grid): set, moved and thrown for the drum "
            "style, the kit's own (the stems' tick follows the feel; the two are one unless "
            "the Feel box says otherwise), as each section lands, a reverb on the snare, the "
            "snare into the echo "
            "on the fourth beat of the even bars for dub, the codec on the snare for a "
            "16th here and there for glitch, drive on the kick for gabber, the hats' "
            "highpass rising over the last four bars for house. The voices' decay too "
            "(how long each hit plays): the hats held to a tick for minimal, the whole kit "
            "short for electro, an LFO closing the hats over the bar, the snare choked "
            "for a 16th for glitch, the kick shortening over the last bar and whole again "
            "on the one; a move closes a decay by its amount and its cell shows the decay "
            "in force. And the decay random for the styles that live on irregular hits "
            "(the hats and the stutter cut short at random for glitch, idm and footwork, "
            "lighter for the breaks and the machine styles, none for dub, jazz or "
            "motorik): as moves, the knob itself never written, the random in force the "
            "larger of your knob and the move. Their racks sit before "
            "the drums bus, so a stem move and a voice move stack. Unticked, the voices' "
            "effect knobs go to 0 and their decays to 1, its LFOs off, its moves stopped. "
            "Remembered.")
        self.perf_auto_fx_drums.setChecked(
            self.settings.value("perform/auto_fx_drums", False, type=bool))
        self.perf_auto_fx_drums.toggled.connect(lambda on: self._auto_fx_changed("drums", on))
        self.perf_auto_fx_mc = QCheckBox("auto fx m:c")
        self.perf_auto_fx_mc.setToolTip(
            "The Model:Cycles' own sound moved for the drum style (the kit's own, as the drum "
            "voices' racks), over CC on the MIDI out "
            "(the M:C tab's box, the MIDI out open): its tracks' decay, color, "
            "shape, sweep, contour, pan, delay and reverb sends, chance, punch and gate, "
            "its delay time and feedback, its reverb size and tone, held for the section "
            "or thrown in time, and the retrig, each with its own rate, length, fade and "
            "velocity: the hats rolled in 32nds for a beat for halftime, the snare's roll "
            "fading in over the last beats, the snare into the box's echo on the fourth "
            "beat of the even bars for dub, the glitch and idm tracks retriggered in 64ths. "
            "The drum kind playing sets how much: a sparse beat moves the box a little, "
            "an overload one a lot, a build adds the roll into the drop. The M:C tab's "
            "values are the centre the moves come back to (read as each section is "
            "queued; the cells are never changed, but one the moves hold elsewhere lights up "
            "showing what the box gets, as on the AudioFX grid, and a track's retrig "
            "button turns blue and reads auto while an auto retrig runs), a cell an LFO "
            "holds is left alone, and the pitch is never touched (the box glides a CC "
            "jump into a portamento, and it sounded wrong). The moves run in the audio engine on the "
            "section's loop, ahead like the hits, and switch with the section on its "
            "bar. A retrig plays only while its drum is heard (the mutes, the pedal), "
            "never over one held by hand, and not at all for a drum whose note is off in "
            "the MIDI out panel. The log says what was drawn. Unticked or the "
            "section stopped, the box gets the tab's values back. Remembered.")
        self.perf_auto_fx_mc.setChecked(
            self.settings.value("perform/auto_fx_mc", False, type=bool))
        self.perf_auto_fx_mc.toggled.connect(self._auto_mc_changed)
        form.addRow("Break", self._row([("", self.perf_break_kind), ("", self.break_btn),
                                        ("", self.perf_gap), ("", self.perf_auto_song),
                                        ("", self.perf_auto_material),
                                        ("", self.perf_auto_fx), ("", self.perf_auto_fx_drums),
                                        ("", self.perf_auto_fx_mc)]))
        form.addRow("Stems", stems_row)
        drums_at = form.rowCount()                     # the Drums row goes right under
        # the repeat: held from a key, a note or this latching button
        self._rep_sources = set()
        self.rep_btn = QPushButton("repeat (H)")
        self.rep_btn.setCheckable(True)
        self.rep_btn.setToolTip(
            "Hold H (or the MIDI note): the cell of the bar playing at the press, "
            "the division next to it long, loops for as long as it is held; the "
            "section runs on underneath, so letting go lands where the loop would "
            "have been, on the bar. The cells sit on the bar's grid, so a change "
            "of division or position is in time at once. This button latches it "
            "for the mouse. A glitch or a break wins over it; a stop ends it.")
        self.rep_btn.toggled.connect(lambda on: self._rep_hold("ui", on))
        self.rep_div = QComboBox()
        self.rep_div.addItems([name for name, _f in REPEAT_DIVS])
        self.rep_div.setToolTip(
            "The cell the repeat loops: 4 bars, 2 bars, the bar, down to a 1/64 "
            "note (a pitched buzz by then). Finer while held tightens the roll "
            "from the same one; coarser widens it (2 and 4 bars snap to the "
            "loop's bars). - and = step it, a MIDI knob sweeps it. Remembered.")
        d = self.settings.value("perform/rep_div", REPEAT_DEFAULT)
        if self.rep_div.findText(str(d)) >= 0:
            self.rep_div.setCurrentText(str(d))
        self.rep_div.currentTextChanged.connect(self._rep_div_changed)
        self.rep_pos = QSlider(Qt.Horizontal)
        self.rep_pos.setRange(-REPEAT_RANGE, REPEAT_RANGE)
        self.rep_pos.setValue(0)
        self.rep_pos.setTickPosition(QSlider.TicksBelow)
        self.rep_pos.setTickInterval(4)
        self.rep_pos.setToolTip(
            "Where the repeat reads: 0 is the cell captured at the press, each "
            "step one cell of the current division earlier (left) or later "
            "(right), round the loop's ends. , and . step it, a MIDI knob sweeps "
            "it with the captured cell in the middle.")
        self.rep_pos.valueChanged.connect(self._rep_pos_changed)
        self.rep_pos_lbl = QLabel("0")
        self.rep_pos_lbl.setProperty("role", "sub")
        self.rep_pos_lbl.setFixedWidth(28)
        self.rep_pos_lbl.setAlignment(Qt.AlignCenter)
        zero_btn = QPushButton("0")
        zero_btn.setFixedWidth(24)
        zero_btn.setToolTip("The position back to the captured cell")
        zero_btn.clicked.connect(lambda: self.rep_pos.setValue(0))
        self.rep_rev = QCheckBox("reverse (/)")
        self.rep_rev.setToolTip("The repeated cell played backwards; / switches it")
        self.rep_rev.toggled.connect(lambda _on: self._rep_apply())
        form.addRow("Repeat", self._row([("", self.rep_btn), ("", self.rep_div),
                                         ("position", self.rep_pos), ("", self.rep_pos_lbl),
                                         ("", zero_btn), ("", self.rep_rev)]))
        # the speed: half and double time, the tape stop, the nudge, the pitch
        self.half_btn = QPushButton("half time (Shift+H)")
        self.half_btn.setCheckable(True)
        self.half_btn.setToolTip(
            "The bar at half speed from its start, resynced every sync below, so the "
            "clock, the bar, Link and the MIDI clock never move: the Gross Beat way. "
            "An octave down with the pitch following; at pitch with it locked. Lands "
            "on the quantize grid. A MIDI button; never remembered.")
        self.half_btn.toggled.connect(lambda on: self._speed_toggled("half", on))
        self.double_btn = QPushButton("double (Ctrl+H)")
        self.double_btn.setCheckable(True)
        self.double_btn.setToolTip(
            "The bar at double speed from its start: this bar and the next inside one, "
            "resynced every sync below. An octave up, or at pitch when locked. Lands on "
            "the quantize grid. A MIDI button; never remembered.")
        self.double_btn.toggled.connect(lambda on: self._speed_toggled("double", on))
        self.speed_sync = QComboBox()
        self.speed_sync.addItems([name for name, _b in SPEED_SYNCS])
        s = self.settings.value("perform/speed_sync", SPEED_SYNC_DEFAULT)
        self.speed_sync.setCurrentText(
            str(s) if self.speed_sync.findText(str(s)) >= 0 else SPEED_SYNC_DEFAULT)
        self.speed_sync.setToolTip(
            "How often half and double time jump back to the transport: every half "
            "bar, bar, 2 or 4 bars, or only at the loop's end (half time then plays the "
            "whole loop over two loops). Remembered; a MIDI knob.")
        self.speed_sync.currentTextChanged.connect(self._speed_sync_changed)
        self.pitch_mode = QComboBox()
        self.pitch_mode.addItems(PITCH_MODES)
        p = self.settings.value("perform/pitch", PITCH_MODES[0])
        self.pitch_mode.setCurrentText(str(p) if str(p) in PITCH_MODES else PITCH_MODES[0])
        self.pitch_mode.setToolTip(
            "What the pitch does under half and double time, a nudge and a tempo change: "
            "follows the speed (varispeed, the Looper's way: half time is an octave "
            "down), or locked (a granular stretch keeps it, the warped clip's way; the "
            "drums smear a little at half speed). The tape stop always drops, that is "
            "the point. Remembered; the MIDI button pitch_lock flips it.")
        self.pitch_mode.currentTextChanged.connect(self._pitch_changed)
        self._brake_sources = set()
        self.brake_btn = QPushButton("tape stop (Shift+B)")
        self.brake_btn.setCheckable(True)
        self.brake_btn.setToolTip(
            "Hold Shift+B (or the MIDI note): the section decelerates to a stop over the "
            "length next to it, the pitch falling with it and the picture slowing to a "
            "freeze; let go, it spins back up over the same slope and the transport, "
            "which ran on underneath, is heard again on the grid: the bar, the clock, "
            "Link and a queued section are untouched. This button latches it for the "
            "mouse. A break wins over it; a stop ends it.")
        self.brake_btn.toggled.connect(lambda on: self._brake_hold("ui", on))
        self.brake_len = QComboBox()
        self.brake_len.addItems([name for name, _b in BRAKE_LENS])
        b = self.settings.value("perform/brake_len", BRAKE_DEFAULT)
        self.brake_len.setCurrentText(
            str(b) if self.brake_len.findText(str(b)) >= 0 else BRAKE_DEFAULT)
        self.brake_len.setToolTip("From full speed to the stop, in bars at the live tempo; "
                                  "the spin-up takes as long. Remembered; a MIDI knob.")
        self.brake_len.currentTextChanged.connect(self._brake_len_changed)
        self._nudge_sources = {-1: set(), 1: set()}
        self.nudge_down_btn = QPushButton("nudge − (J)")
        self.nudge_down_btn.setToolTip(
            "Held: the section a few percent slower (the amount next to it) and the "
            "live clock with it, so the shaders, the LFOs and the MIDI clock slide too: "
            "to line up with a tape or a drum machine running on its own clock. Not "
            "under Link, which owns the beat. The pitch follows unless locked.")
        self.nudge_down_btn.pressed.connect(lambda: self._nudge_hold(-1, "ui", True))
        self.nudge_down_btn.released.connect(lambda: self._nudge_hold(-1, "ui", False))
        self.nudge_up_btn = QPushButton("nudge + (K)")
        self.nudge_up_btn.setToolTip("Held: a few percent faster; see nudge −")
        self.nudge_up_btn.pressed.connect(lambda: self._nudge_hold(1, "ui", True))
        self.nudge_up_btn.released.connect(lambda: self._nudge_hold(1, "ui", False))
        self.nudge_pct = QSpinBox()
        self.nudge_pct.setRange(1, 10)
        self.nudge_pct.setSuffix(" %")
        self.nudge_pct.setValue(self.settings.value("perform/nudge_pct", NUDGE_DEFAULT, type=int))
        self.nudge_pct.setToolTip("How much a nudge speeds up or slows down. Remembered.")
        self.nudge_pct.valueChanged.connect(
            lambda v: self.settings.setValue("perform/nudge_pct", int(v)))
        form.addRow("Speed", self._row([("", self.half_btn), ("", self.double_btn),
                                        ("sync", self.speed_sync), ("pitch", self.pitch_mode)]))
        form.addRow("", self._row([("", self.brake_btn), ("", self.brake_len),
                                   ("", self.nudge_down_btn), ("", self.nudge_up_btn),
                                   ("", self.nudge_pct)]))
        # the fragments: the bar sliced, a slice held sounding as grains
        # (gacha_frag), Bitwig's Sampler in Sliced mode playing Fragments
        sv = self.settings.value
        self.frag_div = QComboBox()
        self.frag_div.addItems([str(d) for d in FRAG_DIVS])
        self.frag_div.setCurrentText(str(sv("perform/frag_div", FRAG_DEFAULTS["div"], type=int)))
        self.frag_div.setToolTip(
            "Slices per bar: the bar playing is cut into that many equal pieces, each a "
            "MIDI note (frag_1 to frag_16, the fragments group of the Controls tab; past "
            "16 only the slice pick reaches them). Remembered; a MIDI knob.")
        self.frag_slice = QComboBox()
        self._frag_fill_slices(str(sv("perform/frag_slice", "follow")))
        self.frag_slice.setToolTip(
            "The slice the F key and the button hold: follow is the slice under the "
            "playhead at the press, the sampler's way of playing what is there; or a "
            "fixed one. Remembered; a MIDI knob.")
        self.frag_size = QComboBox()
        self.frag_size.addItems([name for name, _f in FRAG_UNITS])
        self.frag_size.setCurrentText(str(sv("perform/frag_size", FRAG_DEFAULTS["size"])))
        self.frag_size.setToolTip(
            "A grain's length, as a fraction of the bar (Bitwig's beat units; a 16th by "
            "default), so a tempo change keeps the grains in time: a 64th buzzes, an 8th "
            "keeps whole hits. Remembered; a MIDI knob.")
        self.frag_rate = QComboBox()
        self.frag_rate.addItems([name for name, _f in FRAG_RATES])
        self.frag_rate.setCurrentText(str(sv("perform/frag_rate", FRAG_DEFAULTS["rate"])))
        self.frag_rate.setToolTip(
            "How often a grain starts: dense is eight of them overlapping whatever the "
            "size (a cloud); a beat unit starts one on every such line of the bar's grid, "
            "in time with the loop (a 16th with 16th grains is the slice stuttered on the "
            "grid, a 16th with 64th grains a rhythm of blips). Remembered; a MIDI knob.")
        self.frag_motion = QSpinBox(minimum=0, maximum=800, suffix=" %")
        self.frag_motion.setValue(sv("perform/frag_motion", FRAG_DEFAULTS["motion"], type=int))
        self.frag_motion.setToolTip(
            "How far from the playhead each grain lands, up to that many grain sizes "
            "either way at random, and its place in the stereo field with it: 0 is the "
            "slice replayed as it is, 100 % a smear, 800 % the whole slice as a cloud. "
            "Remembered.")
        self.frag_pitch = QSpinBox(minimum=-24, maximum=24, suffix=" st")
        self.frag_pitch.setValue(sv("perform/frag_pitch", FRAG_DEFAULTS["pitch"], type=int))
        self.frag_pitch.setToolTip("The grains' pitch, two octaves either way; the playhead's "
                                   "speed is untouched by it. Remembered.")
        self.frag_speed = QSpinBox(minimum=-200, maximum=200, suffix=" %")
        self.frag_speed.setValue(sv("perform/frag_speed", FRAG_DEFAULTS["speed"], type=int))
        self.frag_speed.setToolTip(
            "The playhead's speed through the slice: 100 % is the section's own, 50 % "
            "half time at pitch, 0 frozen on the spot (a drone of that instant), "
            "negative backwards. Remembered.")
        self.frag_repeats = QSpinBox(minimum=1, maximum=16)
        self.frag_repeats.setValue(sv("perform/frag_repeats", FRAG_DEFAULTS["repeats"], type=int))
        self.frag_repeats.setToolTip("Each grain triggered that many times over, the same spot "
                                     "and place: a roll, denser. Remembered.")
        self.frag_shape = QSpinBox(minimum=0, maximum=100, suffix=" %")
        self.frag_shape.setValue(sv("perform/frag_shape", FRAG_DEFAULTS["shape"], type=int))
        self.frag_shape.setToolTip("The grain's envelope: 0 a pluck (a short attack, the rest "
                                   "falling), 50 % a Hann, 100 % open (short ramps, flat "
                                   "between). Remembered.")
        self.frag_dir = QComboBox()
        self.frag_dir.addItems(FRAG_DIRS)
        self.frag_dir.setCurrentText(str(sv("perform/frag_dir", FRAG_DEFAULTS["dir"])))
        self.frag_dir.setToolTip("The grains' direction: forward, reverse, each at random, or "
                                 "in turn. Remembered; a MIDI button steps it.")
        self.frag_play = QComboBox()
        self.frag_play.addItems(FRAG_PLAYS)
        self.frag_play.setCurrentText(str(sv("perform/frag_play", FRAG_DEFAULTS["play"])))
        self.frag_play.setToolTip("What the playhead does at the slice's ends: loop round, "
                                  "ping-pong, or once (the voice releases there). Remembered; "
                                  "a MIDI button steps it.")
        self.frag_a = QSpinBox(minimum=0, maximum=2000, suffix=" ms")
        self.frag_a.setValue(sv("perform/frag_a", FRAG_DEFAULTS["a"], type=int))
        self.frag_a.setToolTip("Attack: the voice fades in over it on the press, the section "
                               "out. Remembered.")
        self.frag_d = QSpinBox(minimum=0, maximum=2000, suffix=" ms")
        self.frag_d.setValue(sv("perform/frag_d", FRAG_DEFAULTS["d"], type=int))
        self.frag_d.setToolTip("Decay, down to the sustain. Remembered.")
        self.frag_s = QSpinBox(minimum=0, maximum=100, suffix=" %")
        self.frag_s.setValue(sv("perform/frag_s", FRAG_DEFAULTS["s"], type=int))
        self.frag_s.setToolTip("Sustain, the level held while the key is down. Remembered.")
        self.frag_r = QSpinBox(minimum=0, maximum=4000, suffix=" ms")
        self.frag_r.setValue(sv("perform/frag_r", FRAG_DEFAULTS["r"], type=int))
        self.frag_r.setToolTip("Release: the voice fades out over it when let go, the section "
                               "back in. Remembered.")
        for w in (self.frag_slice, self.frag_size, self.frag_rate, self.frag_dir, self.frag_play):
            w.currentTextChanged.connect(self._frag_changed)
        for w in (self.frag_motion, self.frag_pitch, self.frag_speed, self.frag_repeats,
                  self.frag_shape, self.frag_a, self.frag_d, self.frag_s, self.frag_r):
            w.valueChanged.connect(self._frag_changed)
        self.frag_div.currentTextChanged.connect(self._frag_div_changed)
        self._frag_sources = {}                 # slice key -> who holds it
        self._frag_pick_key = 0                 # the key the F key is holding
        self.frag_btn = QPushButton("fragments (F)")
        self.frag_btn.setCheckable(True)
        self.frag_btn.setToolTip(
            "Hold F (or the MIDI note; a note per slice is in the Controls tab's fragments "
            "group): the slice picked next to it, of the bar playing, sounds as grains in "
            "place of the section, through the same stems, racks and switches; the "
            "section runs on underneath and comes back with the release. Up to four "
            "slices at once from the notes. This button latches it for the mouse.")
        self.frag_btn.toggled.connect(lambda on: self._frag_hold_pick("ui", on))
        form.addRow("Fragments", self._row([("", self.frag_btn), ("slices", self.frag_div),
                                            ("slice", self.frag_slice), ("size", self.frag_size),
                                            ("rate", self.frag_rate), ("motion", self.frag_motion),
                                            ("pitch", self.frag_pitch), ("speed", self.frag_speed)]))
        form.addRow("", self._row([("repeats", self.frag_repeats), ("shape", self.frag_shape),
                                   ("dir", self.frag_dir), ("play", self.frag_play),
                                   ("A", self.frag_a), ("D", self.frag_d), ("S", self.frag_s),
                                   ("R", self.frag_r)]))
        self._frag_changed()
        # the freeze (gacha_freeze): the whole mix held on the instant of
        # the press, on the master, the picture on its frame
        self._freeze_sources = set()
        self.freeze_btn = QPushButton("freeze (Z)")
        self.freeze_btn.setCheckable(True)
        self.freeze_btn.setToolTip(
            "Hold Z (or the MIDI note): the whole mix as heard (the tape through, the "
            "section, the song, the bursts, after the racks) is held on the instant of the "
            "press, a drone of grains read from that spot, the live mix fading out under "
            "it over the attack while the transport runs on; let go, the mix comes back "
            "over the release right where the loop is. The picture holds its frame. The "
            "MIDI out's hits pause under it. This button latches it for the mouse.")
        self.freeze_btn.toggled.connect(lambda on: self._freeze_hold("ui", on))
        self.freeze_size = QSpinBox(minimum=20, maximum=250, suffix=" ms")
        self.freeze_size.setValue(sv("perform/freeze_size", 80, type=int))
        self.freeze_size.setToolTip("A grain's length: short is a buzz at the grain's pitch, "
                                    "long keeps the moment's texture. Remembered; a MIDI knob.")
        self.freeze_smear = QSpinBox(minimum=0, maximum=100, suffix=" %")
        self.freeze_smear.setValue(sv("perform/freeze_smear", 0, type=int))
        self.freeze_smear.setToolTip(
            "0 is the instant itself, a clean drone (the grains lined up in phase); up to "
            "half it jitters the spot (up to half a second back), detunes a little and "
            "sprays the stereo; past half, octave and fifth scatter and reversed grains, a "
            "cloud. Remembered; a MIDI knob.")
        self.freeze_pitch = QSpinBox(minimum=-24, maximum=24, suffix=" st")
        self.freeze_pitch.setValue(sv("perform/freeze_pitch", 0, type=int))
        self.freeze_pitch.setToolTip("The drone's pitch, two octaves either way. "
                                     "Remembered; a MIDI knob.")
        self.freeze_a = QSpinBox(minimum=1, maximum=2000, suffix=" ms")
        self.freeze_a.setValue(sv("perform/freeze_a", 10, type=int))
        self.freeze_a.setToolTip("The live mix out and the drone in, on the press. "
                                 "Remembered; a MIDI knob.")
        self.freeze_r = QSpinBox(minimum=1, maximum=4000, suffix=" ms")
        self.freeze_r.setValue(sv("perform/freeze_r", 250, type=int))
        self.freeze_r.setToolTip("The drone out and the live mix back, on the let-go. "
                                 "Remembered; a MIDI knob.")
        for w in (self.freeze_size, self.freeze_smear, self.freeze_pitch, self.freeze_a,
                  self.freeze_r):
            w.valueChanged.connect(self._freeze_changed)
        form.addRow("Freeze", self._row([("", self.freeze_btn), ("size", self.freeze_size),
                                         ("smear", self.freeze_smear),
                                         ("pitch", self.freeze_pitch), ("A", self.freeze_a),
                                         ("R", self.freeze_r)]))
        self._freeze_changed()
        burst_btn = QPushButton("burst (B)")
        burst_btn.setToolTip(
            "A slice of the material from a random spot, right now, at the "
            "tape's own level under the volume beside it, and heard whatever the "
            "A/B pedal says; its frame takes the whole picture while it sounds "
            "(from a take with video).")
        burst_btn.clicked.connect(self.perform_burst)
        self.burst_len = QDoubleSpinBox(minimum=10.0, maximum=1000.0, singleStep=10.0,
                                        decimals=0, suffix=" ms")
        self.burst_len.setValue(self.settings.value("perform/burst_ms", 100.0, type=float))
        self.burst_len.setToolTip("How long a burst lasts, 10 ms to 1 s. Remembered; "
                                  "a MIDI knob sweeps it on a log scale (Controls tab).")
        self.burst_len.valueChanged.connect(
            lambda v: self.settings.setValue("perform/burst_ms", float(v)))
        # the bursts' own volume (gacha_audio's burst_gain): the Mixer tab's
        # burst strip is this slider's hand
        self.burst_vol = QSlider(Qt.Horizontal)
        self.burst_vol.setRange(0, 100)
        self.burst_vol.setValue(int(self.settings.value("perform/burst_vol", 100)))
        self.burst_vol.setMinimumWidth(60)
        self.burst_vol.setMaximumWidth(110)
        self.burst_vol.setToolTip(
            "Volume of the bursts, 0 to 100 %: their own, before the events rack they go "
            "through (its effects, its EQ, its volume and F4 still apply). Unity at the "
            "top, where a burst is as loud as the tape it was cut from, the racks' taper "
            "below it; a burst sounding follows it. Also a fader of the Mixer tab, a MIDI "
            "row (Controls tab), a fader of the Erae's Mix page, an LFO and macro "
            "destination, kept by the scenes. Remembered.")
        self.burst_vol.valueChanged.connect(self._burst_vol_changed)
        form.addRow("Burst", self._row([("", burst_btn), ("length", self.burst_len),
                                        ("volume", self.burst_vol)]))
        self.burst_len.setButtonSymbols(QAbstractSpinBox.UpDownArrows)   # (its arrows, as ever)
        # the drum voices, a mixer's way: the name, M (lit while muted), S
        # (lit while soloed), landing on the quantize grid. perf_voices holds
        # the M buttons: checked = muted; the voice_* actions, the scenes and
        # the pads still speak of the voice being in (see _erae_read)
        self.perf_voices, self.perf_solos, self.perf_randoms = {}, {}, {}
        pairs = []
        for i, v in enumerate(VOICES, 1):
            lab = QLabel(VOICE_SHORT[v].upper())
            cb = QPushButton("M")
            cb.setObjectName("solo")
            cb.setCheckable(True)
            cb.setFixedWidth(24)
            cb.setToolTip(f"mute the {VOICE_LABELS[v]} (Shift+F{i}): out on the quantize grid "
                          "while a section plays, lit while out; its MIDI notes stop with it "
                          "only with 'follow mutes' ticked in the MIDI out panel. A delay "
                          "or a reverb on its rack (AudioFX tab) rings out after the "
                          "mute. Every voice starts in at launch.")
            cb.toggled.connect(lambda muted, v=v: self._perf_voice(v, not muted))
            so = QPushButton("S")
            so.setObjectName("solo")
            so.setCheckable(True)
            so.setFixedWidth(24)
            so.setToolTip(f"solo the {VOICE_LABELS[v]} (Ctrl+F{i}): every voice not soloed "
                          "is out while any is, on the quantize grid")
            so.toggled.connect(lambda on, v=v: self._perf_solo(v, on))
            self.perf_voices[v], self.perf_solos[v] = cb, so
            cells = [cb, so]
            if v in KIT_PARTS:                        # the sub is synthesized: no sample to swap
                rb = QPushButton("R")
                rb.setObjectName("solo")
                rb.setCheckable(True)                 # lit while the new sound is on its way
                rb.setFixedWidth(24)
                rb.setToolTip(
                    f"Another sample for the {VOICE_LABELS[v]} of the section playing, "
                    "carved into that drum, on the same hits: the sound changes, the "
                    "groove does not. Lands on the next bar, a second to render; lit "
                    "until then. Pressed again, another one. The drum pad follows it.")
                rb.clicked.connect(lambda _=False, v=v: self.perform_shuffle(v))
                self.perf_randoms[v] = rb
                cells.append(rb)
            box = QHBoxLayout()                       # [M] [S] [R] [KICK]
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(4)
            for x in (*cells, lab):
                box.addWidget(x)
            cell = QWidget()
            cell.setLayout(box)
            pairs.append(("", cell))
        form.insertRow(drums_at, "Drums", self._row(pairs))   # under the Stems row
        self.perf_quant = QComboBox()
        self.perf_quant.addItems([name for name, _f in QUANT_GRIDS])
        self.perf_quant.setToolTip(
            "Where a voice, solo or stem switch, an event (E) and a burst (B) "
            "land while a section plays: at once, or on the loop's next "
            "sixteenth, eighth, beat, half bar or bar. With no section playing "
            "everything is at once. Remembered; quant_next in the Controls tab "
            "steps through it.")
        q = self.settings.value("perform/quant", QUANT_DEFAULT)
        if self.perf_quant.findText(str(q)) >= 0:
            self.perf_quant.setCurrentText(str(q))
        self.perf_quant.currentTextChanged.connect(self._quant_changed)
        reset_btn = QPushButton("all in (Shift+F8)")
        reset_btn.setToolTip("Every stem and every drum voice back in, no solo anywhere, "
                             "the voice racks' effects off and their decays and volumes at "
                             "1; the stems' racks are left as set")
        reset_btn.clicked.connect(self._voices_reset)
        form.insertRow(drums_at + 1, "Quantize",            # under the Drums row
                       self._row([("", self.perf_quant), ("", reset_btn)]))
        self.perf_ab = QSlider(Qt.Horizontal)
        self.perf_ab.setRange(0, 100)
        self.perf_ab.setValue(0)
        self.perf_ab.setToolTip("A/B: 0 = the tape through only, 100 = the section "
                                "only, equal power in between; the picture "
                                "dissolves with it (Picture = follow). With the "
                                "second video input on B (W) the tape's sound stays "
                                "whole and only the section comes in, since the "
                                "webcam is silent. Keys [ and ] "
                                "step by 10; a MIDI expression pedal drives it "
                                "through the Controls tab. Goes to full B on its "
                                "own when the video input (Video tab) is off.")
        self.perf_ab.valueChanged.connect(self._perf_ab_changed)
        self.perf_ab_lbl = QLabel("A 100 %  ·  B 0 %")
        self.perf_ab.setValue(100)                    # video in starts off: full B
        self.perf_ab_lbl.setProperty("role", "sub")
        form.addRow("A/B", self._row([("", self.perf_ab), ("", self.perf_ab_lbl),
                                      ("material", self.perf_material)]))
        # the section big, for the eyes on stage: what plays and the bar
        self.perf_meter = PerfMeter()
        self.perf_meter.setToolTip("What plays and where the loop is: the current bar lit, "
                                   "a sweep through it over the bar, a dot per beat, a mark "
                                   "after each 4-bar phrase (where a break lands), and under "
                                   "the number the sub bass's note in the bars that have one "
                                   "(the key note, its fifth, or the bar's own pitch with the "
                                   "Sections tab's per bar tick; the MIDI out's root notes "
                                   "play the same). A held "
                                   "repeat draws its window in yellow over the cells, with "
                                   "its own playhead and a chevron for the direction; the "
                                   "sweep underneath is the loop running on, where letting "
                                   "go lands.")
        form.addRow(self.perf_meter)
        # the small status line: kept for the code that writes it, not shown;
        # the meter's big line carries what it said
        self.perf_status = QLabel("no section")
        self.perf_status.hide()
        # in a scroll area, like the FX tabs: the page is the tallest and
        # would otherwise set the window's minimum height, which at a high
        # DPI scale can top the screen's work area and stop the window
        # from maximizing in one go; at full size it shows whole
        area = self._scrolling(self._wrap(form))
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return area

    def _tab_video(self):
        form = QFormLayout()
        self.video_jump = QCheckBox("jump to a random spot on every section")
        self.video_jump.setChecked(True)
        self.video_jump.setToolTip("The backdrop video seeks to a random place when a "
                                   "song's section changes (every 8 bars of the live "
                                   "clock too), so the picture moves with the music "
                                   "instead of running through; unticked it plays on. "
                                   "Instant on transcoded videos.")
        form.addRow("Playback", self.video_jump)
        self.video_switch = QCheckBox("switch between the ticked videos on "
                                      "drops, now and then on sections")
        self.video_switch.setChecked(True)
        self.video_switch.setToolTip(
            "Only with two or more videos ticked in the Videos tab. A drop "
            "may swap the clip once 4 bars have passed since the last swap; "
            "an ordinary section boundary swaps it about one time in three "
            "after 16 quiet bars.")
        form.addRow("", self.video_switch)
        self.video_audio = QCheckBox("use the audio of the ticked videos as "
                                     "sample material")
        self.video_audio.setToolTip(
            "The audio tracks of the videos ticked in the Videos tab (all of "
            "them when none is ticked) join the ticked samples for the next "
            "render, so drums, textures and chops are cut out of the film's "
            "own sound. Works with no samples ticked at all. Videos without "
            "an audio track are skipped. Ticking this sets Random start "
            "(Sections page) to 'all' if it was off, so cuts land anywhere in "
            "the film rather than at its first seconds.")
        self.video_audio.toggled.connect(self._video_audio_toggled)
        form.addRow("Video audio", self.video_audio)
        self.video_follow = QComboBox()
        self.video_follow.addItems(list(FOLLOW_GROUPS))
        self.video_follow.setCurrentText("varies")
        self.video_follow.setToolTip(
            "While a song built from video audio plays, the picture shows "
            "the frames the sound on the speakers was cut from: a hit cuts "
            "to the moment it was carved at, a texture runs (backwards, "
            "stretched) along with its loop, a chop jumps slice by slice. "
            "Pick which layers the picture follows. drums: the picture cuts "
            "on every kick and snare to the frame it was carved at and runs "
            "on from there until the next one (2 s at most), hats and glitches "
            "ignored, chops and textures filling a break. everything: a kick "
            "or snare wins over a hat, a hat over a chop, a chop over a "
            "texture (drums nearly always). varies: which layer leads is "
            "re-rolled at every section and every 4 bars, textures and chops "
            "a little more often than the drums, the hats rarely. Off: the "
            "backdrop behaves as usual.")
        form.addRow("", self._row([("picture follows", self.video_follow)]))
        # the picture under a section and how the A/B pedal blends it: the
        # Perform tab's rows once, here with the rest of the picture's choices
        self.perf_picture = QComboBox()
        self.perf_picture.addItems(["follow", "take", "live"])
        self.perf_picture.setToolTip(
            "What the screen shows while a section plays: follow = the picture "
            "dissolves from the live picture to the take frames with the A/B "
            "pedal, the way the sound does; take = the frames the sounds were "
            "cut from (needs takes with video); live = the live picture as it "
            "comes in. With the second video input on B (W), the webcam stands "
            "in for the take frames in all three.")
        self.perf_dissolve = QComboBox()
        self.perf_dissolve.addItems(BLEND_MODES)
        self.perf_dissolve.setToolTip(
            "How the tape and the B layer (the take frames, or the webcam with "
            "W) meet under the A/B pedal. All "
            "three are the tape alone at 0 and B alone at 100; mix is a "
            "plain dissolve, add and screen lay the two pictures over each "
            "other at full strength halfway (add clips bright on bright, "
            "screen never clips).")
        self.perf_dissolve.currentIndexChanged.connect(
            lambda i: setattr(self.backdrop, "override_blend", i))
        form.addRow("Picture", self._row([("", self.perf_picture),
                                          ("dissolve", self.perf_dissolve)]))
        self._refresh_through_devices()
        self.live_auto = QCheckBox("auto: tempo, beat and root note from the audio")
        self.live_auto.setChecked(True)
        self.live_auto.setToolTip(
            "Listens along: the tempo and beat phase from the onsets (kicks "
            "first), the root note from a running chroma for the tint. Needs "
            "about 4 s of music. Tapping T switches this off and follows "
            "your taps instead; X marks a drop by hand and restarts the bar. "
            "With Ableton Link on (Settings tab) the tempo is the session's "
            "and only the root note is taken from the audio.")
        self.live_status = QLabel("")
        self.live_status.setProperty("role", "sub")
        form.addRow("", self._row([("", self.live_auto), ("", self.live_status)]))
        self._refresh_live_devices()

        self.auto_hide = QCheckBox("hide the interface when the mouse stays still for")
        self.auto_hide.setChecked(True)
        self.auto_hide.setToolTip("In a window (not fullscreen): the interface and the "
                                  "pointer go, and the picture takes the whole window, once "
                                  "the mouse has not moved for the seconds next to this, "
                                  "whatever plays or does not; moving the mouse brings them "
                                  "back (a click, the wheel or a finger on the screen too). "
                                  "The keys do not: they play the show under a hidden "
                                  "interface, though typing into a text field keeps it. "
                                  "Unticked, the interface stays. In fullscreen (F11) there "
                                  "is no interface at all, tick or no tick: nothing brings "
                                  "it back by itself until fullscreen is left (Esc, or F11 "
                                  "again). By hand, the I key hides or shows the interface "
                                  "at once, in a window and in fullscreen alike, and it "
                                  "stays as the key left it until the key again: shown in "
                                  "fullscreen, hidden in a window whatever the mouse does. "
                                  "With the picture in a window of its own the interface "
                                  "never hides.")
        self.auto_hide.toggled.connect(self._arm_hide)
        self.hide_after = QDoubleSpinBox(minimum=1.0, maximum=600.0,
                                         singleStep=1.0, decimals=0,
                                         suffix=" s")
        self.hide_after.setValue(60.0)
        self.hide_after.setToolTip("How long the mouse must stay still before the "
                                   "interface hides (60 s as shipped). A change counts "
                                   "from now.")
        self.hide_after.valueChanged.connect(self._arm_hide)
        form.addRow("", self._pair(self.auto_hide, self.hide_after))
        self.video_window = QCheckBox("picture in a window of its own, the interface stays here")
        self.video_window.setToolTip(
            "For a projector: the picture opens in a second window, to drag onto "
            "the projector's screen, maximize, or put fullscreen (F11, or a "
            "double-click on it; Esc leaves). It opens on the other screen when "
            "there is one, and remembers where it was. The interface keeps this "
            "window and never hides. Closing the picture window brings the "
            "picture back here. Remembered.")
        self.video_window.toggled.connect(self._toggle_video_window)
        form.addRow("", self.video_window)

        self.shuffle_look = QCheckBox("new random look on every section")
        self.shuffle_look.setChecked(True)
        self.shuffle_look.setToolTip("Each section re-rolls which of the "
                                     "effects below are active and how hard")
        form.addRow("", self.shuffle_look)

        self.grade = {}
        for key, label, (lo, hi, step, val), tip in VIDEO_GRADE:
            sp = QDoubleSpinBox(minimum=lo, maximum=hi, singleStep=step, decimals=2)
            sp.setValue(val)
            sp.setToolTip(tip)
            sp.valueChanged.connect(self._apply_grade)
            self.grade[key] = sp
        keys = [k for k, *_ in VIDEO_GRADE]
        labels = {k: lbl for k, lbl, _, _ in VIDEO_GRADE}
        form.addRow("Source grade", self._row([(labels[k], self.grade[k]) for k in keys[:4]]))
        form.addRow("", self._row([(labels[k], self.grade[k]) for k in keys[4:]]))
        grade_hint = QLabel("colour correction of the picture itself, before every "
                            "effect and kept in video-only mode; neutral as set")
        grade_hint.setProperty("role", "sub")
        reset_btn = QPushButton("neutral")
        reset_btn.setToolTip("Back to no correction")
        reset_btn.clicked.connect(self._reset_grade)
        form.addRow("", self._row([("", grade_hint), ("", reset_btn)]))

        self.shader = QComboBox()
        self.shader.addItems(["off", "random"] + [p.stem for p in shader_files()])
        self.shader.setCurrentText("off")          # on once a song is generated
        self.shader.setToolTip("Generative shader layer drawn over the video "
                               "(OpenGL). random = a new one every section. "
                               "Keys: S toggles the layer, Space = next FX, "
                               "1-9 pick a shader, 0 = off. "
                               "Drop Shadertoy-style .frag files in shaders/")
        self.shader.currentIndexChanged.connect(
            lambda _i: self._apply_shader_choice())
        form.addRow("Shader", self.shader)
        self.shader_mix = self._prob_spin(0.5, "Opacity of the shader layer "
                                          "over the video")
        self.shader_mix.valueChanged.connect(
            lambda v: setattr(self.backdrop, "shader_mix", v))
        self.shader_blend = QComboBox()
        self.shader_blend.addItems(BLEND_MODES)
        self.shader_blend.setToolTip("How the shader layer meets the video at its "
                                     "opacity: mix is a plain crossfade, add and screen "
                                     "lay the two over each other (add clips bright on "
                                     "bright, screen never clips)")
        self.shader_blend.currentIndexChanged.connect(
            lambda i: setattr(self.backdrop, "shader_blend", i))
        form.addRow("Shader layer", self._row([("opacity", self.shader_mix),
                                               ("blend", self.shader_blend)]))
        self.video_plain = QCheckBox("video only: no effects, no shader layer (C)")
        self.video_plain.setToolTip(
            "Show the video as it is, for as long as this is ticked: every "
            "effect below and the shader layer are bypassed. The "
            "picture still follows the song (sample timeline, section jumps, "
            "clip switches, rewinds, the outro fade). Key C toggles it.")
        form.addRow("", self.video_plain)
        self.video_off = QCheckBox("video off: no picture, no decoding, no GPU work (V)")
        self.video_off.setToolTip(
            "For a night of sound only, or a weak machine: the clip and the "
            "capture devices are closed (free for other programs), the "
            "repaint stops, the effects, the shader layer and the section's "
            "frames cost nothing; the window shows its background. Songs, "
            "the live input, sections and the MIDI out run as usual; a take "
            "recorded meanwhile has sound only. Ticking it off brings back "
            "what was chosen. Remembered.")
        self.video_off.toggled.connect(self._toggle_video_off)
        form.addRow("", self.video_off)

        self.vfx = {}
        for key, label, default, tip in VIDEO_EFFECTS:
            self.vfx[key] = self._prob_spin(default, tip)
        self.reverse_len = QComboBox()
        self.reverse_len.addItems(list(REVERSE_LENGTHS))
        self.reverse_len.setToolTip("How long each rewind runs, from its "
                                    "downbeat; random picks per bar")
        rows = [("Color", ("color", "tint", "pump", "flash")),
                ("Pixels", ("pixel", "bits", "dither")),
                ("Tone", ("mono", "solar", "edges", "lines")),
                ("Grain", ("grain",)),
                ("Motion", ("zoom", "trails", "slit", "glitch", "rgb", "reverse")),
                ("Frame", ("vign", "kaleido", "clean"))]
        labels = {k: lbl for k, lbl, _, _ in VIDEO_EFFECTS}
        for title, keys in rows:
            pairs = [(labels[k], self.vfx[k]) for k in keys]
            if "reverse" in keys:
                pairs.append(("length", self.reverse_len))
            form.addRow(title, self._row(pairs))
        hint = QLabel("strength 0 = off; driven by the song's sections and "
                      "loudness, or by the live input and tap tempo")
        hint.setProperty("role", "sub")
        form.addRow("", hint)
        return self._wrap(form, self._randomize_video)

    def _tab_lfo(self):
        """Sixteen LFOs, every slot a row: on, destination (any knob of the
        Controls tab), shape, rate (a cycle length in bars, on the live
        clock), depth, phase, polarity, mode, and its wave right now. The
        rows are remembered as the stage setup, on states included."""
        self.lfo = LfoEngine(LFO_SLOTS, self._lfo_get, self._lfo_set,
                             lambda: (self.tempo.bpm, self.tempo.anchor))
        self.lfo_rows = []
        grid = QGridLayout()
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        heads = ["", "on", "destination", "shape", "rate", "depth", "phase", "pol.", "mode", ""]
        for c, head in enumerate(heads):
            lbl = QLabel(head)
            lbl.setProperty("role", "sub")
            grid.addWidget(lbl, 0, c)
        saved = self._lfo_saved()
        for i in range(LFO_SLOTS):
            r = i + 1
            st = saved[i] if i < len(saved) else {}
            num = QLabel(str(r))
            num.setProperty("role", "sub")
            on = QPushButton("on")
            on.setCheckable(True)
            on.setFixedWidth(36)
            on.setToolTip(f"LFO {r} in or out; out, its knob goes back where you set it. "
                          "Remembered. A MIDI button in the Controls tab's LFOs group.")
            dest = QComboBox()                # a knob always: off is the "on" button
            for ident, label in LFO_DESTS:
                dest.addItem(label, ident)
            dest.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            dest.setMinimumContentsLength(20)
            dest.setToolTip("The knob this LFO moves: any knob of the Controls tab. The "
                            "knob's own value is the centre; turn it, or its CC, while the "
                            "LFO runs and that is the new centre.")
            searchable(dest)
            shape = QComboBox()
            shape.addItems(LFO_SHAPES)
            shape.setToolTip("sine, triangle, saw up, saw down, square; random step (a new "
                             "value each cycle, held), random smooth (the same, glided), "
                             "random walk (a drift, each cycle a step from the last)")
            rate = QComboBox()
            rate.addItems([name for name, _b in LFO_RATES])
            rate.setToolTip("One cycle this long, on the live clock (a playing section's "
                            "bars, Link, the taps): every LFO is locked to the bar and in "
                            "phase with the others")
            depth = QSpinBox(minimum=-100, maximum=100, singleStep=5, suffix=" %")
            depth.setToolTip("How far the knob moves: ± half its range at 100 % (a centred "
                             "knob sweeps the whole range), the whole range upward in + "
                             "polarity; negative flips the wave. A MIDI knob in the LFOs "
                             "group sets 0 to 100 %, keeping the sign.")
            phase = QSpinBox(minimum=0, maximum=359, singleStep=45, suffix="°")
            phase.setToolTip("Where in the cycle the one lands: 180° puts two LFOs on "
                             "two knobs in opposition")
            pol = QComboBox()
            pol.addItems(["±", "+"])
            pol.setToolTip("± moves the knob either way around its value; + moves it from "
                           "its value upward only (a filter opening from where it sits)")
            mode = QComboBox()
            mode.addItems(LFO_MODES)
            mode.setToolTip("cycle: free on the clock. trig: restarts at a section start, "
                            "a drop or the retrigger button. one-shot: runs one cycle from "
                            "the trigger and holds its end, an envelope (its start before "
                            "any trigger).")
            bar = LfoBar()
            row = {"on": on, "dest": dest, "shape": shape, "rate": rate, "depth": depth,
                   "phase": phase, "pol": pol, "mode": mode, "bar": bar}
            self.lfo_rows.append(row)
            # the saved row, before the signals: nothing is written yet
            j = dest.findData(st.get("dest", ""))
            dest.setCurrentIndex(max(0, j))
            if st.get("shape") in LFO_SHAPES:
                shape.setCurrentText(st["shape"])
            rate.setCurrentText(st.get("rate", LFO_RATE_DEFAULT)
                                if rate.findText(str(st.get("rate", ""))) >= 0 else LFO_RATE_DEFAULT)
            depth.setValue(int(round(100 * float(st.get("depth", 0.5)))))
            phase.setValue(int(round(360 * float(st.get("phase", 0.0)))) % 360)
            pol.setCurrentIndex(1 if st.get("unipolar") else 0)
            if st.get("mode") in LFO_MODES:
                mode.setCurrentText(st["mode"])
            on.setChecked(bool(st.get("on", False)))
            self._lfo_push(i, save=False)
            on.toggled.connect(lambda _v, i=i: self._lfo_push(i))
            dest.currentIndexChanged.connect(lambda _v, i=i: self._lfo_push(i))
            for cb in (shape, rate, pol, mode):
                cb.currentTextChanged.connect(lambda _v, i=i: self._lfo_push(i))
            for sp in (depth, phase):
                sp.valueChanged.connect(lambda _v, i=i: self._lfo_push(i))
            for c, wdg in enumerate((num, on, dest, shape, rate, depth, phase, pol, mode, bar)):
                grid.addWidget(wdg, r, c)
        grid.setColumnStretch(2, 2)
        grid.setColumnStretch(3, 1)
        hint = self._info("An LFO moves a knob around where you set it, on the live clock, so "
                      "every LFO sits on the bar and in step with the others. The knob "
                      "wiggles on screen; its consumers (a rack, the picture, the A/B mix) "
                      "follow. Off writes the knob back. The depth knobs and the on "
                      "buttons are MIDI rows (Controls tab, LFOs group); Shift+L is the "
                      "panic: every LFO off.")
        off_btn = QPushButton("all off (Shift+L)")
        off_btn.setToolTip("Every LFO off, the knobs back where you set them")
        off_btn.clicked.connect(self._lfo_all_off)
        trig_btn = QPushButton("retrigger")
        trig_btn.setToolTip("Every trig and one-shot LFO restarts its cycle now")
        trig_btn.clicked.connect(lambda: self.lfo.trigger(time.monotonic()))
        self.lfo_status = QLabel("")
        self.lfo_status.setProperty("role", "sub")
        row = QHBoxLayout()
        row.setContentsMargins(8, 0, 8, 8)
        row.addWidget(self.lfo_status, stretch=1)
        row.addWidget(trig_btn)
        row.addWidget(off_btn)
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(grid)
        outer.addWidget(hint)
        outer.addLayout(row)
        outer.addStretch(1)
        page = QWidget()
        page.setLayout(outer)
        self._lfo_ticks = 0
        return self._scrolling(page)

    def _lfo_saved(self):
        try:
            rows = json.loads(self.settings.value("lfo/slots", "[]"))
            return rows if isinstance(rows, list) else []
        except (ValueError, TypeError):
            return []

    def _lfo_row_settings(self, i):
        r = self.lfo_rows[i]
        return {"on": r["on"].isChecked(), "dest": r["dest"].currentData() or "",
                "shape": r["shape"].currentText(), "rate": r["rate"].currentText(),
                "depth": r["depth"].value() / 100.0, "phase": r["phase"].value() / 360.0,
                "unipolar": r["pol"].currentIndex() == 1, "mode": r["mode"].currentText()}

    def _lfo_push(self, i, save=True):
        """Row i's widgets into the engine; the rows into the settings."""
        self.lfo.configure(i, **self._lfo_row_settings(i))
        if save:
            self.settings.setValue("lfo/slots", json.dumps(
                [self._lfo_row_settings(j) for j in range(LFO_SLOTS)]))

    def _lfo_all_off(self):
        for r in self.lfo_rows:
            r["on"].setChecked(False)

    def _lfo_depth_frac(self, i, x):
        """A CC on a slot's depth: 0 to 100 %, the sign as set."""
        sp = self.lfo_rows[i]["depth"]
        sign = -1 if sp.value() < 0 else 1
        sp.setValue(sign * round(100 * max(0.0, min(1.0, x))))

    def _lfo_get(self, ident):
        """A knob as 0..1 of its range, or None when there is nothing there."""
        w = self.knob_widgets.get(ident)
        if w is not None:
            lo, hi = w.minimum(), w.maximum()
            return (w.value() - lo) / (hi - lo) if hi > lo else None
        if ident == "shader_pick":
            files = self._shader_pool()
            n = len(files) + 1
            name = self.shader.currentText()
            idx = next((k + 1 for k, f in enumerate(files) if f.stem == name), 0)
            return (idx + 0.5) / n
        if ident == "burst_len":
            lo, hi = self.burst_len.minimum(), self.burst_len.maximum()
            return math.log(self.burst_len.value() / lo) / math.log(hi / lo)
        if ident in self.frag_combos:
            c = self.frag_combos[ident]
            return (c.currentIndex() + 0.5) / max(1, c.count())
        if ident == "rep_div":
            n = self.rep_div.count()
            return (self.rep_div.currentIndex() + 0.5) / n
        if ident.startswith("vst_"):
            return self.inserts.knob_value(int(ident[4:]) - 1)
        if ident.startswith("lfo_") and ident.endswith("_depth"):   # a macro on an LFO's depth
            try:
                return abs(self.lfo_rows[int(ident[4:-6]) - 1]["depth"].value()) / 100.0
            except (ValueError, IndexError):
                return None
        return None

    def _lfo_set(self, ident, x):
        act = self.actions.get(ident)
        if act is not None:
            act(x)

    def _lfo_tick(self):
        """The engine, 100 times a second, a scene morph in flight first
        (what it writes is the LFOs' new centre); the bars and the status a
        third of that."""
        now = time.monotonic()
        self._scene_tick(now)
        self.lfo.tick(now)
        self._lfo_ticks += 1
        if self._lfo_ticks % 3:
            return
        self._scene_status()
        on = []
        for i, (s, r) in enumerate(zip(self.lfo.slots, self.lfo_rows)):
            r["bar"].set_value(s.value if s.on else 0.0, s.on and s.out is not None)
            if s.on and s.dest:
                on.append(str(i + 1))
        self.lfo_status.setText("LFOs on: " + ", ".join(on) if on else "no LFO on")

    # ---------- macros ----------
    def _tab_macros(self):
        """Eight macros, every slot a row: a name, the knob, its value, the
        two capture buttons and an edit button; under them the
        destinations of the macro picked in the combo, eight rows of a
        knob with its lo and its hi. Everything is remembered."""
        self.macros = MacroEngine(MACRO_SLOTS, self._lfo_set, MACRO_ROWS)
        self.macros.load_json(self.settings.value("macros/slots", ""))
        self.macro_rows = []
        self._macro_save_timer = QTimer(self)      # a knob under an LFO moves 100 times a
        self._macro_save_timer.setSingleShot(True)  # second: the settings a little later
        self._macro_save_timer.setInterval(400)
        self._macro_save_timer.timeout.connect(self._macro_save_settings)
        grid = QGridLayout()
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        heads = ["", "name", "knob", "", "", "", "", ""]
        for c, head in enumerate(heads):
            lbl = QLabel(head)
            lbl.setProperty("role", "sub")
            grid.addWidget(lbl, 0, c)
        for i, mc in enumerate(self.macros.slots):
            r = i + 1
            num = QLabel(str(r))
            num.setProperty("role", "sub")
            name = QLineEdit(mc.name)
            name.setPlaceholderText(f"macro {r}")
            name.setToolTip("A name for the row and the status; the slot is the number")
            name.textEdited.connect(lambda t, i=i: self._macro_name_edited(i, t))
            knob = QSlider(Qt.Horizontal)
            knob.setRange(0, 1000)
            knob.setValue(int(round(1000 * mc.value)))
            knob.setMinimumWidth(120)
            knob.setToolTip(f"Macro {r}: every knob in its list follows, from its lo at the "
                            "left to its hi at the right. A MIDI knob in the Controls tab's "
                            "macros group, and a destination for an LFO.")
            knob.valueChanged.connect(lambda v, i=i: self._macro_moved(i, v))
            val = QLabel(f"{round(100 * mc.value)} %")
            val.setProperty("role", "sub")
            val.setFixedWidth(40)
            lo_btn = QPushButton("set lo")
            lo_btn.setFixedWidth(56)
            lo_btn.setToolTip(f"Every knob macro {r} points at takes the value it sits at "
                              "now as its lo: dial the quiet state by hand, press this")
            lo_btn.clicked.connect(lambda _c, i=i: self._macro_capture(i, "lo"))
            hi_btn = QPushButton("set hi")
            hi_btn.setFixedWidth(56)
            hi_btn.setToolTip(f"Every knob macro {r} points at takes the value it sits at "
                              "now as its hi: dial the peak by hand, press this")
            hi_btn.clicked.connect(lambda _c, i=i: self._macro_capture(i, "hi"))
            edit = QPushButton("edit")
            edit.setFixedWidth(44)
            edit.setToolTip(f"Macro {r}'s destinations in the list below")
            edit.clicked.connect(lambda _c, i=i: self.macro_pick.setCurrentIndex(i))
            info = QLabel("")
            info.setProperty("role", "sub")
            row = {"name": name, "knob": knob, "val": val, "lo": lo_btn, "hi": hi_btn,
                   "edit": edit, "info": info}
            self.macro_rows.append(row)
            cells = [num, name, knob, val, lo_btn, hi_btn, edit, info]
            for c, wdg in enumerate(cells):
                grid.addWidget(wdg, r, c)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 2)
        grid.setColumnStretch(len(heads) - 1, 1)
        # the destinations of one macro at a time
        pick_row = QHBoxLayout()
        pick_row.setContentsMargins(8, 4, 8, 0)
        pick_lbl = QLabel("destinations of")
        pick_lbl.setProperty("role", "sub")
        self.macro_pick = QComboBox()
        for mc in self.macros.slots:
            self.macro_pick.addItem(mc.label)
        self.macro_pick.setToolTip("Which macro the list below edits")
        self.macro_pick.currentIndexChanged.connect(self._macro_show)
        self.macro_status = QLabel("")
        self.macro_status.setProperty("role", "sub")
        pick_row.addWidget(pick_lbl)
        pick_row.addWidget(self.macro_pick)
        pick_row.addSpacing(12)
        pick_row.addWidget(self.macro_status, stretch=1)
        dgrid = QGridLayout()
        dgrid.setContentsMargins(8, 4, 8, 8)
        dgrid.setHorizontalSpacing(6)
        dgrid.setVerticalSpacing(4)
        for c, head in enumerate(["", "knob", "lo %", "hi %"]):
            lbl = QLabel(head)
            lbl.setProperty("role", "sub")
            dgrid.addWidget(lbl, 0, c)
        self.macro_dest_rows = []
        for j in range(MACRO_ROWS):
            num = QLabel(str(j + 1))
            num.setProperty("role", "sub")
            dest = QComboBox()                # empty = no knob on this row
            for ident, label in MACRO_DESTS:
                dest.addItem(label, ident)
            dest.setProperty("clearable", True)
            dest.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            dest.setMinimumContentsLength(20)
            dest.setToolTip("A knob this macro moves: any knob of the Controls tab but the "
                            "macros themselves. Delete the name and press Enter to drop "
                            "the knob from the row.")
            searchable(dest)
            dest.setCurrentIndex(-1)
            lo = QSpinBox()
            lo.setRange(0, 100)
            lo.setToolTip("Where the knob sits with the macro at 0, as a percentage of the "
                          "knob's range; above hi, the knob runs the other way. Changing it "
                          "writes the knob at the macro's value now, so you hear it.")
            hi = QSpinBox()
            hi.setRange(0, 100)
            hi.setValue(100)
            hi.setToolTip("Where the knob sits with the macro at 100 %, as a percentage of "
                          "the knob's range")
            dest.currentIndexChanged.connect(lambda _v, j=j: self._macro_dest_edited(j, False))
            lo.valueChanged.connect(lambda _v, j=j: self._macro_dest_edited(j, True))
            hi.valueChanged.connect(lambda _v, j=j: self._macro_dest_edited(j, True))
            self.macro_dest_rows.append({"dest": dest, "lo": lo, "hi": hi})
            for c, wdg in enumerate([num, dest, lo, hi]):
                dgrid.addWidget(wdg, j + 1, c)
        dgrid.setColumnStretch(1, 1)
        hint = self._info("A macro is one knob over many: each destination runs from its lo to "
                      "its hi as the macro goes from 0 to 100 %, set by the numbers or by "
                      "ear with set lo and set hi (every destination takes where it sits "
                      "now). The macro writes when it moves; a hand turn, a scene or an "
                      "LFO can move a destination in between, the next move takes it "
                      "back. An LFO on a macro wiggles the whole list. Every macro is a "
                      "MIDI knob (Controls tab, macros group).")
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(grid)
        outer.addLayout(pick_row)
        outer.addLayout(dgrid)
        outer.addWidget(hint)
        outer.addStretch(1)
        page = QWidget()
        page.setLayout(outer)
        self._macro_refresh_rows()
        self._macro_show(0)
        return self._scrolling(page)

    def _macro_save_settings(self):
        self.settings.setValue("macros/slots", self.macros.to_json())

    def _macro_refresh_rows(self):
        for mc, r in zip(self.macros.slots, self.macro_rows):
            n = len(mc.active)
            r["info"].setText(f"{n} knob{'s' if n != 1 else ''}" if n else "no knob")

    def _macro_name_edited(self, i, text):
        self.macros.slots[i].name = text
        self.macro_pick.setItemText(i, self.macros.slots[i].label)
        self._macro_save_settings()

    def _macro_moved(self, i, v):
        """The knob of macro i: every destination written, the row's
        value, the status, the settings a little later."""
        self.macros.move(i, v / 1000.0)
        self.macro_rows[i]["val"].setText(f"{round(v / 10)} %")
        self.macro_status.setText(self.macros.summary(i))
        self._macro_save_timer.start()

    def _macro_set_quiet(self, i, x):
        """Macro i's knob to x without the fan-out (a scene load, which
        carries the destinations itself)."""
        knob = self.macro_rows[i]["knob"]
        knob.blockSignals(True)
        try:
            knob.setValue(int(round(1000 * max(0.0, min(1.0, x)))))
        finally:
            knob.blockSignals(False)
        self.macros.move(i, knob.value() / 1000.0, write=False)
        self.macro_rows[i]["val"].setText(f"{round(knob.value() / 10)} %")
        self._macro_save_timer.start()

    def _macro_capture(self, i, which):
        """Every destination's lo or hi from where its knob sits now."""
        n = self.macros.capture(i, which, self._scene_knob)
        if self.macro_pick.currentIndex() == i:
            self._macro_show(i)
        self._macro_save_settings()
        label = self.macros.slots[i].label
        self.log.appendPlainText(f"macro: {label} {which} set from {n} knob{'s' if n != 1 else ''}"
                                 if n else f"macro: {label} has no knob to set")

    def _macro_show(self, i):
        """Macro i's destinations into the editor rows, quietly."""
        for d, r in zip(self.macros.slots[i].dests, self.macro_dest_rows):
            widgets = (r["dest"], r["lo"], r["hi"])
            for w in widgets:
                w.blockSignals(True)
            try:
                r["dest"].setCurrentIndex(r["dest"].findData(d.ident))   # -1: no knob
                r["lo"].setValue(int(round(100 * d.lo)))
                r["hi"].setValue(int(round(100 * d.hi)))
            finally:
                for w in widgets:
                    w.blockSignals(False)

    def _macro_dest_edited(self, j, write):
        """Row j of the editor into the macro it shows; a range change
        (`write`) sets that knob at the macro's value now, so it is heard;
        picking a knob leaves it where it sits until the macro moves."""
        i = self.macro_pick.currentIndex()
        r = self.macro_dest_rows[j]
        ident = r["dest"].currentData() or ""
        self.macros.assign(i, j, ident, r["lo"].value() / 100.0, r["hi"].value() / 100.0)
        if ident and write:
            d = self.macros.slots[i].dests[j]
            self._lfo_set(ident, max(0.0, min(1.0, d.at(self.macros.slots[i].value))))
        self._macro_refresh_rows()
        self._macro_save_settings()

    # ---------- scenes ----------
    def _tab_scenes(self):
        """Eight scenes, every slot a row: a name, what it carries (the four
        groups), save, load, and when it was saved. Below, the morph: off,
        a load sets every knob at once; on, the knobs glide over a time in
        bars at the live tempo. Everything is remembered."""
        self.scenes = SceneBank(SCENE_SLOTS)
        self.scenes.load_json(self.settings.value("scenes/slots", ""))
        self.scene_morph = None                  # a Morph in flight, or None
        self.scene_rows = []
        grid = QGridLayout()
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        heads = ["", "name", "carries", "", "", "", "", "", ""]
        for c, head in enumerate(heads):
            lbl = QLabel(head)
            lbl.setProperty("role", "sub")
            grid.addWidget(lbl, 0, c)
        for i, sc in enumerate(self.scenes.slots):
            r = i + 1
            num = QLabel(str(r))
            num.setProperty("role", "sub")
            name = QLineEdit(sc.name)
            name.setPlaceholderText(f"scene {r}")
            name.setToolTip("A name for the row and the status; the slot is the number")
            name.textEdited.connect(lambda t, i=i: self._scene_name_edited(i, t))
            ticks = {}
            for g in SCENE_GROUPS:
                cb = QCheckBox(SCENE_GROUP_LABELS[g])
                cb.setChecked(sc.ticks.get(g, True))
                cb.setToolTip({
                    "audio": "the racks, their volumes and their EQ, the main volume, the sync "
                             "delay, the A/B pedal, the burst length and volume, the VST knobs "
                             "and the inserts bypass",
                    "voices": "the drum voices in or out, the solos, the stems, the quantize "
                              "grid",
                    "lfo": "the sixteen LFO rows, on states included",
                    "video": "the source grade, every effect strength, the shader, its "
                             "opacity and blend, video-only, the picture mode and the "
                             "dissolve",
                    "mc": "the Model:Cycles tab: every track's knobs, menus and switches, "
                          "the delay and reverb, the retrig's settings (sent to the box as "
                          "they land)"}[g] + "; unticked, a load leaves it alone (a save "
                                              "keeps everything)")
                cb.toggled.connect(lambda on, i=i, g=g: self._scene_tick_changed(i, g, on))
                ticks[g] = cb
            save = QPushButton("save")
            save.setFixedWidth(48)
            save.setToolTip(f"The whole state as it is now into scene {r} (knobs an LFO "
                            "is on at their centre). A MIDI button in the Controls tab's "
                            "scenes group.")
            save.clicked.connect(lambda _c, i=i: self._scene_save(i))
            load = QPushButton("load")
            load.setFixedWidth(48)
            load.setToolTip(f"Scene {r} back: the ticked groups, the switches at once, the "
                            "knobs at once or gliding (morph below). A MIDI button in the "
                            "scenes group.")
            load.clicked.connect(lambda _c, i=i: self._scene_load(i))
            info = QLabel("")
            info.setProperty("role", "sub")
            row = {"name": name, "ticks": ticks, "save": save, "load": load, "info": info}
            self.scene_rows.append(row)
            cells = [num, name] + [ticks[g] for g in SCENE_GROUPS] + [save, load, info]
            for c, wdg in enumerate(cells):
                grid.addWidget(wdg, r, c)
        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(len(heads) - 1, 1)
        self.scene_morph_on = QCheckBox("morph")
        self.scene_morph_on.setChecked(self.settings.value("scenes/morph", False, type=bool))
        self.scene_morph_on.setToolTip("On, a load glides every knob that differs from where "
                                       "it sits to the scene's value over the time next to "
                                       "it; the switches (voices, stems, the shader, the LFO "
                                       "rows) flip at the start. Off, everything lands at "
                                       "once. A MIDI button in the scenes group.")
        self.scene_morph_on.toggled.connect(
            lambda on: self.settings.setValue("scenes/morph", bool(on)))
        self.scene_morph_bars = QComboBox()
        self.scene_morph_bars.addItems([name for name, _b in MORPH_BARS])
        b = self.settings.value("scenes/morph_bars", MORPH_DEFAULT)
        self.scene_morph_bars.setCurrentText(
            str(b) if self.scene_morph_bars.findText(str(b)) >= 0 else MORPH_DEFAULT)
        self.scene_morph_bars.setToolTip("How long the glide takes, in bars at the live tempo "
                                         "(a playing section's, Link's or the taps')")
        self.scene_morph_bars.currentTextChanged.connect(
            lambda t: self.settings.setValue("scenes/morph_bars", t))
        self.scene_status = QLabel("no scene loaded")
        self.scene_status.setProperty("role", "sub")
        hint = self._info("A scene is the live state: the racks, the voices, the LFOs, the "
                      "picture. Save keeps all of it; load applies the groups the row "
                      "ticks, so a scene with only video ticked is a look that leaves the "
                      "sound alone. Loading another scene mid-morph glides on from where "
                      "the knobs are. Each slot's save and load are MIDI buttons (Controls "
                      "tab, scenes group).")
        row = QHBoxLayout()
        row.setContentsMargins(8, 0, 8, 8)
        row.addWidget(self.scene_morph_on)
        row.addWidget(self.scene_morph_bars)
        row.addSpacing(12)
        row.addWidget(self.scene_status, stretch=1)
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(grid)
        outer.addLayout(row)
        outer.addWidget(hint)
        outer.addStretch(1)
        page = QWidget()
        page.setLayout(outer)
        self._scene_refresh_rows()
        return self._scrolling(page)

    def _scene_refresh_rows(self):
        for sc, r in zip(self.scenes.slots, self.scene_rows):
            if sc.empty:
                text = "empty"
            else:
                text = f"saved {sc.saved_at}" if sc.saved_at else "saved"
                if self.scenes.current == sc.i:
                    text = "loaded · " + text
            r["info"].setText(text)
            r["load"].setEnabled(not sc.empty)

    def _scene_save_settings(self):
        self.settings.setValue("scenes/slots", self.scenes.to_json())

    def _scene_name_edited(self, i, text):
        self.scenes.slots[i].name = text
        self._scene_save_settings()
        self._scene_status()

    def _scene_tick_changed(self, i, g, on):
        self.scenes.slots[i].ticks[g] = bool(on)
        self._scene_save_settings()

    # what a scene holds, group by group
    def _scene_knob_ids(self, g):
        if g == "audio":
            return ([f"afx_{ch}_{k}" for ch in ALL_CHANNELS for k, *_ in AUDIO_FX]
                    + [f"avol_{ch}" for ch in ALL_CHANNELS]
                    + [f"eq_{ch}_{k}" for ch in ALL_CHANNELS for k, *_ in EQ_BANDS]
                    + ["volume", "sync", "ab", "burst_len", "burst_vol"]
                    + list(self.frag_combos) + ["frag_motion", "frag_pitch", "frag_speed",
                                                "frag_repeats", "frag_shape", "frag_a",
                                                "frag_d", "frag_s", "frag_r",
                                                "freeze_size", "freeze_smear", "freeze_pitch",
                                                "freeze_a", "freeze_r"]
                    + [i for i in self.fxset if i not in self.frag_combos]
                    + [f"vst_{n}" for n in range(1, VST_KNOBS + 1)]
                    + [f"macro_{n}" for n in range(1, MACRO_SLOTS + 1)])
        if g == "video":
            return ([f"grade_{k}" for k, *_ in VIDEO_GRADE]
                    + [f"fx_{k}" for k, *_ in VIDEO_EFFECTS] + ["shader_mix"]
                    + [f"canvas_{k}" for k, *_ in CANVAS_KNOBS])
        if g == "mc":
            return ([self._mc_ident(t, key) for (t, key), w in self.mc.items()
                     if not isinstance(w, QCheckBox)] + list(MC_RETRIG_KNOBS))
        return []

    def _scene_knob(self, ident):
        """A knob as the LFOs read it, but at its centre when an LFO is on
        it: what you set, never the wiggle."""
        for s in self.lfo.slots:
            if s.on and s.dest == ident and s.base is not None:
                return s.base
        return self._lfo_get(ident)

    def _scene_switches(self, g):
        if g == "audio":
            return {"inserts": self.vst_bypass.isChecked()}
        if g == "voices":
            sw = {f"voice_{v}": not cb.isChecked() for v, cb in self.perf_voices.items()}
            sw.update({f"solo_{v}": b.isChecked() for v, b in self.perf_solos.items()})
            sw.update({f"stem_{st}": not cb.isChecked() for st, cb in self.perf_stems.items()})
            sw.update({f"stemsolo_{st}": b.isChecked() for st, b in self.perf_stem_solos.items()})
            sw["quant"] = self.perf_quant.currentText()
            return sw
        if g == "lfo":
            return {"lfo_rows": [self._lfo_row_settings(j) for j in range(LFO_SLOTS)]}
        if g == "mc":
            return {ident: cb.isChecked() for ident, cb in self.mc_toggles.items()}
        if g == "video":
            return {"shader": self.shader.currentText(),
                    "shader_blend": self.shader_blend.currentText(),
                    "video_plain": self.video_plain.isChecked(),
                    "picture": self.perf_picture.currentText(),
                    "dissolve": self.perf_dissolve.currentText(),
                    "canvas_fit": self.canvas_fit.currentText(),
                    "canvas_blend": self.canvas_blend.currentText(),
                    "canvas_bg": self.bg_mode.currentText(),
                    "canvas_bg_file": self.bg_file.text(),
                    "canvas_bg_colour": self._bg_colour.name()}
        return {}

    def _scene_capture(self):
        """The whole state now: {group: {"knobs": {id: 0..1}, "switches": {}}}."""
        state = {}
        for g in SCENE_GROUPS:
            knobs = {}
            for ident in self._scene_knob_ids(g):
                x = self._scene_knob(ident)
                if x is not None:
                    knobs[ident] = round(float(x), 6)
            state[g] = {"knobs": knobs, "switches": self._scene_switches(g)}
        return state

    def _scene_apply_switch(self, ident, val):
        """One switch of a scene back onto its widget."""
        if ident == "inserts":
            self.vst_bypass.setChecked(bool(val))
        elif ident.startswith("voice_") and ident[6:] in self.perf_voices:
            self.perf_voices[ident[6:]].setChecked(not bool(val))   # val: in; the M: out
        elif ident.startswith("solo_") and ident[5:] in self.perf_solos:
            self.perf_solos[ident[5:]].setChecked(bool(val))
        elif ident.startswith("stem_") and ident[5:] in self.perf_stems:
            self.perf_stems[ident[5:]].setChecked(not bool(val))   # val: in; the M: out
        elif ident.startswith("stemsolo_") and ident[9:] in self.perf_stem_solos:
            self.perf_stem_solos[ident[9:]].setChecked(bool(val))
        elif ident == "quant":
            if self.perf_quant.findText(str(val)) >= 0:
                self.perf_quant.setCurrentText(str(val))
        elif ident == "lfo_rows" and isinstance(val, list):
            self._scene_apply_lfo_rows(val)
        elif ident == "shader":
            name = str(val)
            if name == "off":
                self.select_shader_key(0)
            elif self.shader.findText(name) >= 0:
                self.shader.setCurrentText(name)
                self._shader_user_off = False
        elif ident == "shader_blend":
            if self.shader_blend.findText(str(val)) >= 0:
                self.shader_blend.setCurrentText(str(val))
        elif ident == "video_plain":
            self.video_plain.setChecked(bool(val))
        elif ident == "picture":
            if self.perf_picture.findText(str(val)) >= 0:
                self.perf_picture.setCurrentText(str(val))
        elif ident == "dissolve":
            if self.perf_dissolve.findText(str(val)) >= 0:
                self.perf_dissolve.setCurrentText(str(val))
        elif ident == "canvas_fit":
            if self.canvas_fit.findText(str(val)) >= 0:
                self.canvas_fit.setCurrentText(str(val))
        elif ident == "canvas_blend":
            if self.canvas_blend.findText(str(val)) >= 0:
                self.canvas_blend.setCurrentText(str(val))
        elif ident == "canvas_bg":
            if self.bg_mode.findText(str(val)) >= 0:
                self.bg_mode.setCurrentText(str(val))
        elif ident == "canvas_bg_file":
            self.bg_file.setText(str(val or ""))
            self._apply_background()
        elif ident == "canvas_bg_colour":
            c = QColor(str(val))
            if c.isValid():
                self._bg_colour = c
                self._apply_background()
        elif ident in self.mc_toggles:
            self.mc_toggles[ident].setChecked(bool(val))

    def _scene_apply_lfo_rows(self, rows):
        """The LFO rows of a scene onto the tab: the widgets quietly, then
        each row into the engine (a slot going off writes its centre back,
        a new destination too)."""
        for i, st in enumerate(rows[:LFO_SLOTS]):
            if not isinstance(st, dict):
                continue
            r = self.lfo_rows[i]
            widgets = [r[k] for k in ("on", "dest", "shape", "rate", "depth", "phase", "pol",
                                      "mode")]
            for w in widgets:
                w.blockSignals(True)
            try:
                j = r["dest"].findData(st.get("dest", ""))
                r["dest"].setCurrentIndex(max(0, j))
                if st.get("shape") in LFO_SHAPES:
                    r["shape"].setCurrentText(st["shape"])
                if r["rate"].findText(str(st.get("rate", ""))) >= 0:
                    r["rate"].setCurrentText(str(st["rate"]))
                r["depth"].setValue(int(round(100 * float(st.get("depth", 0.5)))))
                r["phase"].setValue(int(round(360 * float(st.get("phase", 0.0)))) % 360)
                r["pol"].setCurrentIndex(1 if st.get("unipolar") else 0)
                if st.get("mode") in LFO_MODES:
                    r["mode"].setCurrentText(st["mode"])
                r["on"].setChecked(bool(st.get("on", False)))
            finally:
                for w in widgets:
                    w.blockSignals(False)
            self._lfo_push(i)

    def _scene_save(self, i):
        """The state now into slot i (the name stays)."""
        sc = self.scenes.slots[i]
        sc.save(self._scene_capture())
        self.scenes.current = i
        self._scene_save_settings()
        self._scene_refresh_rows()
        self._scene_status()
        self.log.appendPlainText(f"scene: {sc.label} saved")

    def _scene_morph_secs(self):
        bars = dict(MORPH_BARS).get(self.scene_morph_bars.currentText(), 1.0)
        return bars * 4 * 60.0 / max(1e-6, self.tempo.bpm)

    def _scene_load(self, i):
        """Slot i back: the switches of its ticked groups at once, the knobs
        at once or as a morph from where they sit."""
        sc = self.scenes.slots[i]
        if sc.empty:
            self.log.appendPlainText(f"scene: {sc.label} is empty")
            return
        switches, knobs = sc.plan()
        for ident, val in switches.items():
            self._scene_apply_switch(ident, val)
        self.scenes.current = i
        if self.scene_morph_on.isChecked() and knobs:
            start = {ident: self._scene_knob(ident) for ident in knobs}
            self.scene_morph = Morph(time.monotonic(), self._scene_morph_secs(), start, knobs)
            if not self.scene_morph.pairs:
                self.scene_morph = None
        else:
            self.scene_morph = None
            for ident, x in knobs.items():
                self._scene_set(ident, x)
        self._scene_refresh_rows()
        self._scene_status()
        self.log.appendPlainText(f"scene: {sc.label} loaded"
                                 + (f", morph {self.scene_morph_bars.currentText()}"
                                    if self.scene_morph else ""))

    def _scene_tick(self, now):
        m = self.scene_morph
        if m is None:
            return
        for ident, x in m.step(now).items():
            self._scene_set(ident, x)
        if m.done:
            self.scene_morph = None

    def _scene_set(self, ident, x):
        """A knob of a scene onto its widget; a macro's own knob without
        its fan-out, the scene carrying the destinations itself."""
        if ident.startswith("macro_") and ident in self.knob_widgets:
            self._macro_set_quiet(int(ident[6:]) - 1, x)
        else:
            self._lfo_set(ident, x)

    def _scene_status(self):
        cur = self.scenes.current
        if cur is None:
            text = "no scene loaded"
        else:
            text = self.scenes.slots[cur].label
            if self.scene_morph is not None:
                text += (f" · morph {self.scene_morph_bars.currentText()}, "
                         f"{round(100 * self.scene_morph.frac)} %")
        if self.scene_status.text() != text:
            self.scene_status.setText(text)

    def _tab_canvas(self):
        """The canvas: the picture need not fill the screen. For a projector:
        the picture cropped (a tape's edges off), placed (slid, zoomed,
        tilted in perspective for a wall hit at an angle) and a background
        around it, a colour, a photo or a clip of its own. Then one tick per
        video effect and per shader: ticked it keeps to the canvas (the
        picture alone, the background untouched), unticked it works over
        the whole screen (a vignette darkens the wall's corners, a feedback
        shader rushes out of the picture onto the background). Every knob
        is a MIDI knob and an LFO or macro destination, the menus are
        buttons, every tick a MIDI button (Controls tab, groups 'canvas');
        the knobs and the background are part of a scene's video group,
        the ticks are remembered. OpenGL only."""
        form = QFormLayout()
        self.canvas_fit = QComboBox()
        self.canvas_fit.addItems(CANVAS_FITS)
        self.canvas_fit.setToolTip(
            "At zoom 100: fill = the picture covers the screen, its edges cut "
            "(as always before); fit = the whole picture shows, the background "
            "beside or above it")
        self.canvas_fit.currentIndexChanged.connect(self._apply_canvas)
        self.canvas_knobs = {}
        for key, label, (lo, hi, step, val), suffix, tip in CANVAS_KNOBS:
            sp = QDoubleSpinBox(minimum=lo, maximum=hi, singleStep=step, decimals=1,
                                suffix=suffix)
            sp.setValue(val)
            sp.setToolTip(tip)
            sp.valueChanged.connect(self._apply_canvas)
            self.canvas_knobs[key] = sp
        k = self.canvas_knobs
        labels = {key: lbl for key, lbl, *_ in CANVAS_KNOBS}
        neutral = QPushButton("neutral")
        neutral.setToolTip("The whole screen again: no crop, centred, zoom 100, no tilt")
        neutral.clicked.connect(self._canvas_neutral)
        form.addRow("Picture", self._row([("", self.canvas_fit), ("zoom", k["zoom"]),
                                          ("", neutral)]))
        form.addRow("Crop", self._row([(labels[c], k[c])
                                       for c in ("crop_l", "crop_r", "crop_t", "crop_b")]))
        form.addRow("Place", self._row([("x", k["x"]), ("y", k["y"]),
                                        ("tilt x", k["tilt_x"]), ("tilt y", k["tilt_y"])]))
        place_hint = QLabel("x and y slide the picture, the tilts are a keystone: a "
                            "perspective about the horizontal and the vertical axis")
        place_hint.setProperty("role", "sub")
        form.addRow("", place_hint)
        # the background
        self.bg_mode = QComboBox()
        self.bg_mode.addItems(BG_MODES)
        self.bg_mode.setToolTip("What is around the picture: a flat colour, or a file: "
                                "a photo, or a clip looping at its own pace")
        self.bg_mode.currentIndexChanged.connect(self._apply_background)
        self._bg_colour = QColor(16, 9, 7)
        self.bg_colour_btn = QPushButton("")
        self.bg_colour_btn.setToolTip("Pick the background colour")
        self.bg_colour_btn.clicked.connect(self._pick_bg_colour)
        self.bg_file = QLineEdit()
        self.bg_file.setReadOnly(True)
        self.bg_file.setPlaceholderText("a photo or a clip")
        self.bg_file.setToolTip("The background file: png, jpg, webp... for a photo; "
                                "mp4, mov, mkv... for a clip, looping, with its own "
                                "decoder, untouched by the song")
        browse = QPushButton("...")
        browse.setObjectName("small")
        browse.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        browse.setToolTip("Choose the background file")
        browse.clicked.connect(self._pick_bg_file)
        clear = QPushButton("none")
        clear.setObjectName("small")
        clear.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        clear.setToolTip("No file: the colour again")
        clear.clicked.connect(self._clear_bg_file)
        form.addRow("Background", self._row([("", self.bg_mode), ("colour", self.bg_colour_btn)]))
        form.addRow("", self._row([("file", self.bg_file), ("", browse), ("", clear)]))
        self.canvas_blend = QComboBox()
        self.canvas_blend.addItems(PIC_BLENDS)
        self.canvas_blend.setToolTip(
            "How the video meets the background: over = on top of it; add = a double "
            "exposure, bright on bright clips; multiply = the background's colour or "
            "picture tints the video (a blue background: a blue video); screen = the "
            "two lighten each other, never clipping; overlay = multiply in the dark, "
            "screen in the light; difference, lighten, darken as in a paint program. "
            "With mix and feather beside it the edge can disappear")
        self.canvas_blend.currentIndexChanged.connect(self._apply_canvas)
        form.addRow("Blend", self._row([("", self.canvas_blend), ("mix", k["mix"]),
                                        ("feather", k["feather"])]))
        # who keeps to the canvas
        fx_off, shd_off = self._keep_saved()
        labels = {key: lbl for key, lbl, _d, _t in VIDEO_EFFECTS}
        self.keep_fx = {}
        for key in KEEP_FX:
            cb = QCheckBox(labels.get(key, key))
            cb.setProperty("role", "pool")
            cb.setToolTip(f"{labels.get(key, key)}: ticked, inside the video alone; unticked, "
                          "over the whole screen, the background included")
            cb.setChecked(key not in fx_off)
            cb.toggled.connect(self._keep_changed)
            self.keep_fx[key] = cb
        form.addRow("Effects inside the video", self._pool_box(self.keep_fx))
        self.keep_shd = {}
        for p in shader_files():
            cb = QCheckBox(p.stem)
            cb.setProperty("role", "pool")
            cb.setToolTip(f"{p.name}: ticked, drawn inside the video alone, at its size; "
                          "unticked, drawn over the whole screen with the video a part "
                          "of it, so it runs out onto the background")
            cb.setChecked(p.stem not in shd_off)
            cb.toggled.connect(self._keep_changed)
            self.keep_shd[p.stem] = cb
        form.addRow("Shaders inside the video", self._pool_box(self.keep_shd))
        hint = self._info("the canvas is the video as placed above: cropped, slid, zoomed, "
                          "tilted. Ticked: the effect or shader stays inside it, the "
                          "background (colour, photo or clip) is never touched; unticked: "
                          "it works over the whole screen, a vignette darkens the wall's "
                          "corners, a feedback shader rushes out of the video onto the "
                          "background. All on, as at first: nothing ever touches the "
                          "background. Remembered; every tick is a "
                          "MIDI button in the Controls tab, every knob above a MIDI "
                          "knob, an LFO and a macro destination, and part of a scene's "
                          "video group. OpenGL only")
        form.addRow("", hint)
        self._apply_background()                     # the colour onto its button
        return self._scrolling(self._wrap(form))

    def _keep_saved(self):
        """The unticked keep boxes from the settings: (effects, shaders)."""
        try:
            keep = json.loads(self.settings.value("canvas/keep", "") or "{}")
            if not isinstance(keep, dict):
                keep = {}
        except (ValueError, TypeError):
            keep = {}
        return set(keep.get("fx_off", [])), set(keep.get("shaders_off", []))

    def _keep_changed(self, *_):
        self.settings.setValue("canvas/keep", json.dumps({
            "fx_off": [k for k, cb in self.keep_fx.items() if not cb.isChecked()],
            "shaders_off": [n for n, cb in self.keep_shd.items() if not cb.isChecked()]}))
        self._apply_keep()

    def _apply_keep(self):
        if hasattr(self, "backdrop"):
            self.backdrop.keep_fx = {k for k, cb in self.keep_fx.items() if cb.isChecked()}
            self.backdrop.keep_shaders = {n for n, cb in self.keep_shd.items()
                                          if cb.isChecked()}

    def _apply_canvas(self, *_):
        """The Canvas tab's knobs -> the backdrop, as one dict (fractions)."""
        if not hasattr(self, "backdrop"):
            return
        v = {key: sp.value() for key, sp in self.canvas_knobs.items()}
        self.backdrop.canvas = {
            "fit": self.canvas_fit.currentText(),
            "crop": tuple(v[c] / 100.0 for c in ("crop_l", "crop_r", "crop_t", "crop_b")),
            "x": v["x"] / 100.0, "y": v["y"] / 100.0, "zoom": v["zoom"] / 100.0,
            "tilt_x": v["tilt_x"], "tilt_y": v["tilt_y"],
            "blend": self.canvas_blend.currentIndex(), "mix": v["mix"] / 100.0,
            "feather": v["feather"] / 200.0}      # 100 % = the fade reaches the centre

    def _canvas_neutral(self):
        for key, _lbl, (_lo, _hi, _st, val), _sfx, _tip in CANVAS_KNOBS:
            self.canvas_knobs[key].setValue(val)
        self.canvas_blend.setCurrentIndex(0)

    def _apply_background(self, *_):
        """The background menu, colour and file -> the backdrop; the colour
        onto its button."""
        c = self._bg_colour
        self.bg_colour_btn.setText(c.name())
        self.bg_colour_btn.setStyleSheet(
            f"QPushButton {{ background: {c.name()}; "
            f"color: {'#1a1a1a' if c.lightness() > 110 else '#e6ddd8'}; }}")
        bd = getattr(self, "backdrop", None)
        if bd is not None and hasattr(bd, "set_background"):
            bd.set_background(self.bg_mode.currentText(), (c.redF(), c.greenF(), c.blueF()),
                              self.bg_file.text())

    def _pick_bg_colour(self):
        c = QColorDialog.getColor(self._bg_colour, self, "Background colour")
        if c.isValid():
            self._bg_colour = c
            if self.bg_mode.currentText() != "colour":
                self.bg_mode.setCurrentText("colour")     # applies
            else:
                self._apply_background()

    def _pick_bg_file(self):
        start = self.bg_file.text() or str(VIDEOS_DIR)
        path, _f = QFileDialog.getOpenFileName(
            self, "Background: a photo or a clip", start,
            "Pictures and clips (*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff "
            "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mpg *.mpeg);;All files (*)")
        if not path:
            return
        self.bg_file.setText(path)
        if self.bg_mode.currentText() != "file":
            self.bg_mode.setCurrentText("file")           # applies
        else:
            self._apply_background()
        self.log.appendPlainText(f"canvas: background {Path(path).name}")

    def _clear_bg_file(self):
        self.bg_file.setText("")
        self._apply_background()

    def _tab_video_fx(self):
        """The pool: which video effects and which shaders are in the show at
        all, for whoever cannot stand one of them. An unticked effect counts
        as strength 0 whatever its knob in the Video tab says (the knob greys
        out) and Randomize leaves it alone; an unticked shader never comes up
        by random, Space, the digit keys or the shader knob, only by name in
        the Video tab's combo. Every tick is a MIDI button (Controls tab,
        group 'video fx: the pool'), and the ticks are remembered."""
        try:
            pool = json.loads(self.settings.value("videofx/pool", "") or "{}")
        except ValueError:
            pool = {}
        fx_on, sh_off = set(pool.get("effects_on", [])), set(pool.get("shaders_off", []))
        form = QFormLayout()
        self.vfx_on = {}
        for key, label, _d, tip in VIDEO_EFFECTS:
            cb = QCheckBox(label)
            cb.setProperty("role", "pool")           # big: ticked by a finger on stage
            cb.setToolTip(tip)
            cb.setChecked(key in fx_on)              # all off until ticked
            cb.toggled.connect(lambda on, key=key: self._vfx_on_changed(key, on))
            self.vfx_on[key] = cb
        form.addRow("Effects", self._pool_box(self.vfx_on))
        self.shader_on = {}
        for p in shader_files():
            cb = QCheckBox(p.stem)
            cb.setProperty("role", "pool")
            cb.setToolTip(f"{p.name}: in the pool the random choice, Space, the digit "
                          "keys and the shader knob draw from")
            cb.setChecked(p.stem not in sh_off)
            cb.toggled.connect(lambda on, name=p.stem: self._shader_on_changed(name, on))
            self.shader_on[p.stem] = cb
        form.addRow("Shaders", self._pool_box(self.shader_on))
        hint = self._info("what is unticked is out of the show: an effect's strength counts "
                      "as 0 and its knob greys out in the Video tab; a shader is left "
                      "out of random, Space, the digit keys and the shader knob, and "
                      "only comes up when picked by name. With nothing playing, a "
                      "ticked effect runs on the clip at its strength, on the tap "
                      "tempo's clock. Remembered; every tick is also a MIDI button "
                      "in the Controls tab")
        form.addRow("", hint)
        for key, cb in self.vfx_on.items():
            self.vfx[key].setEnabled(cb.isChecked())
        return self._scrolling(self._wrap(form))     # the big ticks may outgrow the pane

    def _pool_box(self, boxes):
        """A grid of tick boxes, seven per column, with all / none below."""
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(4)
        for i, cb in enumerate(boxes.values()):
            grid.addWidget(cb, i % 7, i // 7)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        for text, on in (("all", True), ("none", False)):
            b = QPushButton(text)
            b.setToolTip("Every box ticked: the whole pool in the show" if on
                         else "Every box unticked: nothing of this kind in the show")
            b.setObjectName("small")
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            b.clicked.connect(lambda _c=False, on=on: [cb.setChecked(on) for cb in boxes.values()])
            row.addWidget(b)
        row.addStretch(1)
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        box.addLayout(grid)
        box.addLayout(row)
        w = QWidget()
        w.setLayout(box)
        return w

    def _vfx_on_changed(self, key, on):
        self.vfx[key].setEnabled(on)
        self._vfx_save()

    def _shader_on_changed(self, name, on):
        """A shader's tick (the tab or its MIDI pad) shows on screen: ticking
        one while the layer is off switches the layer on, in random mode over
        the pool, so with that one tick alone it is the one that shows;
        unticking the one on screen (or the one the combo names) draws
        another from the pool, and the last tick to go takes the layer off."""
        self._vfx_save()
        if not hasattr(self, "backdrop"):
            return
        choice = self.shader.currentText()
        cur = getattr(self.backdrop, "shader_path", None)
        if on:
            if choice == "off":
                self._shader_user_off = False
                self.shader.setCurrentText("random")   # draws from the pool
                self.log.appendPlainText(f"video: shader layer on, {name} joins the pool")
            elif choice == "random" and (cur is None or len(self._shader_pool()) == 1):
                self._pick_section_shader()             # nothing was showing
            return
        if not self._shader_pool():
            if choice in ("random", name):
                self._shader_user_off = True
                self.shader.setCurrentText("off")
                self.log.appendPlainText("video: the shader pool is empty, layer off")
            return
        if choice == name:                              # named on the combo: to the pool
            self.shader.setCurrentText("random")
        if (cur is not None and cur.stem == name) or choice == name:
            self._pick_section_shader()                 # the one on screen left the pool

    def _vfx_save(self):
        self.settings.setValue("videofx/pool", json.dumps({
            "effects_on": [k for k, cb in self.vfx_on.items() if cb.isChecked()],
            "shaders_off": [n for n, cb in self.shader_on.items() if not cb.isChecked()]}))

    # ---------- the clip by hand (MIDI) ----------
    def _show_clip(self, path):
        """Put `path` on screen now; the automatic switching starts its count
        from here. Nothing while a video input is on. A looped video's
        picture lets go for it."""
        self._loop_pic_release()
        if self.backdrop.set_video(path, random_start=self.video_jump.isChecked()) is None:
            return
        self._live_switch_t = time.monotonic()
        if self._song_playing():
            self._last_switch_ms = self._playhead_ms()
        self.log.appendPlainText(f"video: {Path(path).name}")

    def _video_step(self, delta):
        """The previous / next ticked video, in the Videos tab's order."""
        pool = self._song_videos()
        if not pool:
            return
        cur = self.backdrop.current
        i = pool.index(cur) if cur in pool else -1
        self._show_clip(pool[(i + delta) % len(pool)])

    def _video_random(self):
        """A random ticked video, never the same twice in a row and none
        again before every other one has had its turn: the pool is shuffled
        into a deck once, dealt from the top, and shuffled again when it
        runs out or when the ticks change."""
        pool = self._song_videos()
        if not pool:
            return
        if not self._video_deck or set(self._video_deck_pool) != set(pool):
            deck = list(pool)
            random.shuffle(deck)
            if len(deck) > 1 and deck[0] == self.backdrop.current:
                deck.append(deck.pop(0))           # not the one on screen first
            self._video_deck, self._video_deck_pool = deck, list(pool)
        self._show_clip(self._video_deck.pop(0))

    def _shader_pool(self):
        """The shader files ticked in the VideoFX tab, in list order (all of
        them before that tab exists)."""
        on = getattr(self, "shader_on", {})
        return [p for p in shader_files() if p.stem not in on or on[p.stem].isChecked()]

    def _randomize_video(self):
        self._shuffle(*[sp for k, sp in self.vfx.items() if self.vfx_on[k].isChecked()],
                      self.shader_blend, self.reverse_len)
        self.shader_mix.setValue(random.choice([0.3, 0.5, 0.7, 1.0]))
        self.shader.setCurrentText("random")
        self._look_idx = None                  # re-roll the look right away

    def _apply_grade(self, *_):
        """Grade spinboxes -> backdrop, as one dict."""
        if hasattr(self, "backdrop"):
            self.backdrop.grade = {k: sp.value() for k, sp in self.grade.items()}

    def _reset_grade(self):
        for (key, _, (_, _, _, val), _) in VIDEO_GRADE:
            self.grade[key].setValue(val)

    def _apply_shader_choice(self):
        """Combo -> backdrop. 'random' picks per section in _roll_look."""
        if not hasattr(self, "backdrop"):
            return
        choice = self.shader.currentText()
        if choice == "off":
            self.backdrop.set_shader(None)
        elif choice != "random":
            for p in shader_files():
                if p.stem == choice:
                    self.backdrop.set_shader(p)
        else:
            self._pick_section_shader()

    def toggle_shader(self):
        """S: shader layer off <-> back to the previous choice."""
        if self.shader.currentText() == "off":
            self.shader.setCurrentText(self._prev_shader_choice)
            self._shader_user_off = False
        else:
            self._prev_shader_choice = self.shader.currentText()
            self.shader.setCurrentText("off")
            self._shader_user_off = True
        self.log.appendPlainText(f"video: shader {self.shader.currentText()}")

    def select_shader_key(self, n):
        """Digit keys: 0 = shader layer off, 1..9 = the n-th shader file."""
        if n == 0:
            if self.shader.currentText() != "off":
                self._prev_shader_choice = self.shader.currentText()
            self.shader.setCurrentText("off")
            self._shader_user_off = True
        else:
            files = self._shader_pool()
            if n > len(files):
                return
            self.shader.setCurrentText(files[n - 1].stem)
            self._shader_user_off = False
        self.log.appendPlainText(f"video: key {n} -> shader "
                                 f"{self.shader.currentText()}")

    def next_video_fx(self):
        """Space: a new random effect look, plus the next shader (random when
        the combo says random). With the shader layer off (S) only the video
        effects cycle. Never brings the interface back."""
        files = self._shader_pool()
        choice = self.shader.currentText()
        if choice == "off":
            pass                               # shaders stay off
        elif choice == "random":
            self._pick_section_shader()
        elif files:
            names = [p.stem for p in files]
            nxt = names[(names.index(choice) + 1) % len(names)] \
                if choice in names else names[0]
            self.shader.setCurrentText(nxt)
        self._look_idx = None                  # re-roll the effect look
        cur = getattr(self.backdrop, "shader_path", None)
        shown = "off" if choice == "off" or cur is None else cur.stem
        self.log.appendPlainText(f"video: next fx -> new look, shader {shown}")

    def _pick_section_shader(self):
        files = self._shader_pool()
        if not files:                          # an empty pool: no layer
            self.backdrop.set_shader(None)
            return
        cur = getattr(self.backdrop, "shader_path", None)
        pool = [p for p in files if p != cur] or files
        self.backdrop.set_shader(random.choice(pool))

    def toggle_fullscreen(self):
        """Fullscreen on/off. Own flag rather than isFullScreen(): on Windows
        the window is kept a pixel taller than the screen while fullscreen
        (see _fullscreen_size), and Qt then no longer reports the state."""
        w = self.picture_win or self    # the picture's own window when it has one
        self._ui_key = None             # in or out: the interface is the rules' again
        if self._fullscreen:
            self._fullscreen = False
            self._fullscreen_size(w, 0)  # exact again, and once Qt has seen
            QApplication.processEvents()  # that it is fullscreen in its own
            w.showNormal()              # eyes again, it restores the frame
            if self._was_maximized:     # back to the maximized window it came from
                w.showMaximized()
            if w is self:
                self._show_ui()         # back to the desktop: interface back
                self._arm_hide()
            else:
                w.unsetCursor()
        else:
            self._fullscreen = True
            self._was_maximized = w.isMaximized()
            w.showFullScreen()
            self._fullscreen_size(w, 1)
            if w is self:
                self.hide_timer.stop()
                self._hide_ui(force=True)   # the picture alone, and nothing brings the
                                            # interface back before fullscreen is left
            else:
                w.setCursor(Qt.BlankCursor)  # no pointer over the projector

    def _fullscreen_size(self, w, extra):
        """Windows: a window exactly the size of its screen is handed to the
        display directly (the shell reports a D3D fullscreen application)
        and nothing else is composited over it any more: a combo's list
        opened out of sight behind the picture, working only by keyboard.
        One extra pixel of height keeps the window an ordinary one that
        happens to cover the screen (the taskbar still steps aside). Qt
        drops its fullscreen state when the size differs, so extra=0 puts
        the exact size back before showNormal(); Qt notices on the next
        event round and then restores the frame and the old geometry as
        usual. Nothing to do elsewhere."""
        if sys.platform != "win32":
            return
        import ctypes
        import ctypes.wintypes as wt

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT),
                        ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]
        u = ctypes.windll.user32
        h = wt.HWND(int(w.winId()))
        mon = u.MonitorFromWindow(h, 2)                     # MONITOR_DEFAULTTONEAREST
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if not (mon and u.GetMonitorInfoW(mon, ctypes.byref(mi))):
            return
        r = mi.rcMonitor
        u.SetWindowPos(h, None, r.left, r.top, r.right - r.left,
                       r.bottom - r.top + extra, 0x0004 | 0x0010)   # NOZORDER | NOACTIVATE
        # Windows 11 rounds the corners of an ordinary window, which the
        # fullscreen one now is: square them (DWMWA_WINDOW_CORNER_PREFERENCE,
        # DONOTROUND), back to the default on the way out; Windows 10 has no
        # such attribute and the call just fails
        pref = ctypes.c_int(1 if extra else 0)
        try:
            ctypes.windll.dwmapi.DwmSetWindowAttribute(h, 33, ctypes.byref(pref), 4)
        except OSError:
            pass

    def _live_io_rows(self, form):
        """The live I/O, below the song parameters in the Settings tab: the app's audio output
        (the stream every sound goes through), the live input, the video
        input and the audio analysis."""
        self.through_on = QCheckBox("live input: plays through its rack to the "
                                    "output (A)")
        self.through_on.setToolTip(
            "The live path of the show: the chosen input (the VHS grabber) "
            "joins the app's audio stream and reaches the output through the "
            "live rack (AudioFX), alongside the section engine and songs. "
            "Two 256-frame buffers make about 11 ms plus the devices' own "
            "latency. With audio analysis on, the analysis listens to this "
            "input. Key A toggles it; the stream reopens with or without the "
            "input, which stops a playing song.")
        self.through_on.toggled.connect(self._toggle_through)
        self.through_in = QComboBox()
        self.through_in.setToolTip("Hardware input: the grabber's audio")
        self.through_out = QComboBox()
        self.through_out.setToolTip(
            "The app's audio output: everything it plays (songs, the section "
            "engine, the live input) goes through this device and the racks. "
            "PortAudio devices: on Linux the (hw:x,y) entries are the cards "
            "themselves, exclusive and lowest latency, unavailable while "
            "PipeWire or another app plays through them; 'pipewire' and "
            "'default' share the desktop's routing at about 11 ms. Windows "
            "lists the WASAPI devices. When it cannot be opened, songs fall "
            "back to Qt's player, without racks.")
        self.through_block = QComboBox()
        self.through_block.addItems(["16", "48", "64", "96", "128", "160", "192", "256", "480",
                                     "512", "1024", "2048"])
        self.through_block.setToolTip(
            "Frames per block, the usual driver sizes: at 48 kHz 16 = 0.3 ms, 48 = "
            "1 ms, 64 = 1.3 ms, 96 = 2 ms, 128 = 2.7 ms, 160 = 3.3 ms, 192 = 4 ms, "
            "256 = 5.3 ms, 512 = 10.7 ms, 1024 = 21 ms, 2048 = 43 ms each "
            "way. 480 is WASAPI shared mode's 10 ms period. Python processes one "
            "block per round, so the sizes up to 128 want ASIO or an exclusive device and "
            "a quiet machine; raise the size if xruns appear. On ASIO match the "
            "driver panel's buffer.")
        self.through_sr = QComboBox()
        self.through_sr.addItems(["44100", "48000", "88200", "96000"])
        self.through_sr.setCurrentText("48000")
        self.through_sr.setToolTip(
            "Sample rate of the stream, in Hz. 48 kHz is the app's own: songs "
            "and stems are rendered at it and play without resampling, and the "
            "block sizes' times above are at it. At another rate the sections, "
            "songs and drum samples are resampled on their way in, and a block "
            "lasts proportionally less (256 frames at 96 kHz = 2.7 ms). Pick the "
            "rate the interface runs at (an ASIO driver's panel, or Windows' "
            "device format in shared mode); a device that refuses the rate falls "
            "back to its own, and the status line says which is in use. Remembered.")
        self.through_excl = QCheckBox("exclusive")
        self.through_excl.setChecked(True)
        self.through_excl.setToolTip(
            "Windows: open the devices in WASAPI exclusive mode, straight to the "
            "driver with no system mixer, the lowest latency Windows offers "
            "without ASIO; other apps lose the device while the stream is open. "
            "Falls back to shared mode (Windows converts) when a device refuses. "
            "No effect on Linux or macOS.")
        # only ever hidden here: shown before its row holds it, the box is a
        # window of its own for a moment (it flashed on the desktop at launch)
        if sys.platform != "win32":
            self.through_excl.hide()
        self.through_excl.toggled.connect(self._io_changed)
        self.through_api = QComboBox()
        self.through_api.setToolTip(
            "The audio driver model (PortAudio host API). ASIO, when the "
            "interface has a driver, is the one for the stage: one duplex "
            "stream at the buffer set in the driver's control panel, the "
            "lowest latency there is; input and output must then be the same "
            "device. WASAPI is Windows' own path. The device lists follow "
            "this choice.")
        if sys.platform != "win32":
            self.through_api.hide()             # as above, never shown before its row
        self.through_api.currentIndexChanged.connect(self._api_changed)
        self.through_sync = QSpinBox(minimum=0, maximum=2000, singleStep=5,
                                     suffix=" ms")
        self.through_sync.setValue(0)
        self.through_sync.setToolTip(
            "Lip sync: hold the sound back by this much so it meets the "
            "picture, which arrives late through the grabber, the decoder "
            "and the display. Adjust while watching a tape: mouths, cuts, "
            "hits. Changes live without a click. Typical: 60 to 150 ms.")
        self.through_sync.valueChanged.connect(self._through_sync_changed)
        # the input pairs (gacha_audio.IN_MIX): the interface's first three,
        # each with its switch, its level and the takes' and the tape's ticks
        sv = self.settings.value
        self.in_rows = []
        for k, name in enumerate(IN_NAMES, 1):
            on_d, _vol, takes_d, tape_d = IN_MIX[k - 1]
            on = QCheckBox("on")
            on.setChecked(sv(f"audio/in{k}_on", on_d, type=bool))
            on.setToolTip(
                f"Inputs {name} of the interface heard, or not. Off, the pair is silent "
                "in the mix but a take still records it while its takes tick is on (a "
                "record sampled with its fader down). Also a MIDI row. Remembered.")
            vol = QSlider(Qt.Horizontal)
            vol.setRange(0, 100)
            vol.setValue(int(sv(f"audio/in{k}_vol", 100)))
            vol.setMinimumWidth(60)
            vol.setToolTip(
                f"Level of inputs {name}, 0 to 100 %: unity at the top, the radio's "
                "taper below it. It is the level heard and the level the takes record. "
                "Also a MIDI row and an LFO destination. Remembered.")
            takes = QCheckBox("takes")
            takes.setChecked(sv(f"audio/in{k}_takes", takes_d, type=bool))
            takes.setToolTip(
                f"Ticked: a take (R) records inputs {name}, at the level set here, "
                "summed with the other pairs ticked; whether the pair is on or not. "
                "Remembered.")
            tape = QCheckBox("with the tape")
            tape.setChecked(sv(f"audio/in{k}_tape", tape_d, type=bool))
            tape.setToolTip(
                f"Ticked: inputs {name} are the tape, like the VHS deck: through the "
                "live rack and the sync delay, under the A side of the A/B pedal, heard "
                "by the audio analysis. Unticked: straight into the mix after the "
                "pedal, dry and on time, always heard; the way for a drum machine that "
                "plays the section's notes, which would otherwise fade out where the "
                "pedal brings the section in and wait for the picture. Remembered.")
            for key, w in (("on", on), ("takes", takes), ("tape", tape)):
                w.toggled.connect(lambda v, k=k, key=key: self._in_mix_changed(k, key, bool(v)))
            vol.valueChanged.connect(lambda v, k=k: self._in_mix_changed(k, "vol", int(v)))
            eq = self._io_eq_boxes(
                f"in{k}", f"inputs {name}",
                "on the pair as it comes in, before its level: in what is heard, in the "
                "takes and in what the analysis hears alike", "The source's sound")
            self.in_rows.append({"on": on, "vol": vol, "takes": takes, "tape": tape, "eq": eq})
        # outputs 3 and 4 (gacha_audio.AUX_SOURCES): what each one carries, in
        # a menu of ticks that stays open, and whether that leaves outputs 1-2
        self.aux_rows = []
        for o in (3, 4):
            btn = QToolButton()
            btn.setProperty("role", "pick")          # a box like the menus beside it
            btn.setPopupMode(QToolButton.InstantPopup)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setToolTip(
                f"What output {o} of the interface carries, on an interface that has "
                "one: tick any of the live bus, the drums, a single drum voice (the sub "
                "for a subwoofer), the layers, the chops, the events, the loop and the "
                "metronome's click. They are summed in mono, as they are in the mix "
                "(after their racks and the F keys), under the main volume and a "
                "limiter of the output's own. A voice alone is a live section's (a "
                "generated song's kit is its drums stem, whole). The master's inserts "
                "and the freeze are outputs 1-2's. The first tick, main, is not a part "
                f"of the mix but all of it: output {o} plays the "
                f"{'left' if o == 3 else 'right'} side of outputs 1-2 as they are, after "
                "the inserts, the main volume and the limiter; ticked on outputs 3 and 4 "
                "both, they are a second pair of outputs 1-2, with a volume of their own. "
                "The same menu is on the output's strip in the Mixer tab. Remembered.")
            menu = QMenu(btn)
            menu.setProperty("role", "pick")
            saved = set(str(sv(f"audio/out{o}", "") or "").split(","))
            ticks = {}
            for src in AUX_SOURCES:
                cb = QCheckBox(self._aux_label(src, o))
                cb.setChecked(src in saved)
                cb.setStyleSheet("padding: 3px 14px 3px 8px;")
                cb.toggled.connect(self._aux_changed)
                act = QWidgetAction(menu)            # a tick in the menu: it stays open
                act.setDefaultWidget(cb)
                menu.addAction(act)
                ticks[src] = cb
            btn.setMenu(menu)
            only = QCheckBox("only there")
            only.setChecked(sv(f"audio/out{o}_only", False, type=bool))
            only.setToolTip(
                f"Ticked: what output {o} carries leaves outputs 1-2, it is heard on "
                f"output {o} alone (the sub to a subwoofer and out of the main "
                "speakers, the click to a headphone and off the PA). A drum voice sent "
                "away leaves the kit's bus with it: its own rack still shapes it, the "
                "drums rack does not. Unticked: a copy, outputs 1-2 are as ever. The "
                "main pair, when the output carries it, is a copy either way. The "
                "show recording's bus files stay whole either way; its master is "
                "outputs 1-2. Remembered.")
            only.toggled.connect(self._aux_changed)
            vol = QSlider(Qt.Horizontal)
            vol.setRange(0, 100)
            vol.setValue(int(sv(f"audio/out{o}_vol", 100)))
            vol.setMinimumWidth(60)
            vol.setToolTip(
                f"Volume of output {o}, 0 to 100 %: the output's own, under the main "
                "volume and before the output's limiter; unity at the top, the inputs' "
                "taper below it. Outputs 1-2 are not touched. Also a fader of the Mixer "
                "tab, a MIDI row and an LFO destination. Remembered.")
            vol.valueChanged.connect(lambda v, o=o: self._aux_vol_changed(o, int(v)))
            self.aux_rows.append({"btn": btn, "ticks": ticks, "only": only, "vol": vol})
        self._aux_texts()
        # the outputs' EQ (gacha_audio.OUT_EQ): the racks' three bands on the
        # main pair and on outputs 3 and 4, a number in dB each; the Mixer
        # tab has them as faders (the bars over the out 3, out 4 and main
        # strips)
        items = []
        for name in OUT_EQ:
            items.append(("EQ (low mid high)  " if not items else "") + OUT_EQ_LABELS[name])
            items += [(sp, 1) for sp in self._io_eq_boxes(
                name, OUT_EQ_LABELS[name],
                "after the master inserts, before the main volume and the limiter"
                if name == "main" else
                "before the output's own limiter; it shapes the main pair's copy too when "
                "the output carries main (a boost on that copy has only the clip at full "
                "scale after it)", "For the room and the speakers")]
        self.out_eq_row = self._io_row(items)
        # ...and the radio's (gacha_audio.IN_EQ; the pairs' are in their rows)
        self.radio_eq_row = self._io_row(
            ["radio", "eq"] + [(sp, 1) for sp in self._io_eq_boxes(
                "radio", "the radio",
                "at the radio's own level, before it joins the tape's mix (the live rack, "
                "the A side of the pedal, the takes)", "The station's sound")] + [(QWidget(), 6)])
        self.through_status = QLabel("")
        self.through_status.setProperty("role", "sub")
        for combo in (self.through_out, self.through_in, self.through_block, self.through_sr):
            combo.currentIndexChanged.connect(self._io_changed)
        self.video_in = QComboBox()
        self.video_in.setToolTip(
            "Live video in: a capture device (a webcam, or a USB composite "
            "grabber with a VHS deck on it; V4L2 on Linux, DirectShow on "
            "Windows) replaces the clips as "
            "the backdrop. Everything else runs on it as usual: the effects, "
            "the shader layer, and rewinds jog the live picture "
            "through the last seconds captured. Clip changes are held off "
            "until this is back to off.")
        self.video_in.currentIndexChanged.connect(self._video_in_changed)
        self.video_in_mode = QComboBox()
        self.video_in_mode.setToolTip(
            "Capture mode of the device: frame size and pixel format or codec, "
            "as the driver offers them (largest first). 'default' leaves the "
            "choice to the driver. A VHS grabber wants its native 720x576 "
            "(PAL) or 720x480 (NTSC) raw mode; a webcam's mjpeg modes are "
            "cheaper to decode than h264 at the same size. Remembered.")
        self.video_in_mode.addItem("default", None)
        self.video_in_mode.currentIndexChanged.connect(self._video_mode_changed)
        self.video_in2 = QComboBox()
        self.video_in2.setToolTip(
            "A second capture device, a webcam next to the VHS grabber. Both "
            "are kept open at once (two USB devices, two decoder threads); "
            "W puts this one on the B side of the A/B pedal, where the "
            "section's take frames go otherwise, so the pedal dissolves the "
            "tape into the webcam. Must be another device than the first. Two devices on one "
            "USB 2.0 hub share its bandwidth: a grabber in its raw yuyv mode "
            "takes nearly all of it and the webcam then fails to open (I/O "
            "error in the log). Put them on different ports of the machine, "
            "or run the grabber in its 720x576 mjpeg mode.")
        self.video_in2.currentIndexChanged.connect(
            lambda *_: self._video_in_changed(second=True))
        self.video_in2_mode = QComboBox()
        self.video_in2_mode.setToolTip("Capture mode of the second device, as for "
                                       "the first. Remembered.")
        self.video_in2_mode.addItem("default", None)
        self.video_in2_mode.currentIndexChanged.connect(
            lambda *_: self._video_mode_changed(second=True))
        self.video_second = QCheckBox("second on B (W)")
        self.video_second.setToolTip(
            "Ticked: the second device's picture is the B side of the A/B "
            "pedal, in place of the section's take frames (a burst still "
            "shows its frame); the pedal at 0 is the tape, at 100 the webcam, "
            "with the Picture row's dissolve, and it works with no section "
            "playing too. The tape's sound is left whole by the pedal while "
            "this is on (the webcam is silent); the section still comes in. "
            "Off: B is the take frames again. Also a MIDI button "
            "in the picture group. Takes record the first input either way.")
        self.video_second.toggled.connect(self._toggle_video_second)
        self.live_on = QCheckBox("live: the audio drives the visuals "
                                 "instead of a song (L)")
        self.live_on.setToolTip(
            "VJ mode. Loudness comes from the chosen input (a mic, a line "
            "in, or on PipeWire/Pulse a monitor of what the machine plays) "
            "and the beat from tap tempo: press T on the beat four times, "
            "starting on the one. D restarts the bar on the current tempo. "
            "Every 8 bars count as a section for the look, shader and clip "
            "changes. Turning a song on switches live off.")
        self.live_on.toggled.connect(self._toggle_live)
        self.live_device = QComboBox()
        self.live_device.setToolTip("Capture device; the list follows what "
                                    "the system offers")
        self.live_level = QProgressBar()
        self.live_level.setRange(0, 100)
        self.live_level.setTextVisible(False)
        self.live_level.setFixedHeight(10)
        self.live_level.setToolTip("Normalised loudness, what the effects see")
        form.addRow("Audio output", self._row([("driver", self.through_api),
                                              ("device", self.through_out),
                                              ("block", self.through_block),
                                              ("rate", self.through_sr),
                                              ("", self.through_excl)]))
        self.aux_row = self._io_row(
            [w for o, r in zip((3, 4), self.aux_rows)
             for w in (f"output {o}", (r["btn"], 2), r["only"], (r["vol"], 1))])
        form.addRow("", self.aux_row)
        form.addRow("", self.out_eq_row)
        form.addRow("", self.through_status)
        self.rt_btn = QPushButton("test round-trip")
        self.rt_btn.setToolTip(
            "Measure the real in-to-out latency: plug a cable from an output of "
            "the interface into the live input, turn the input level up, stop "
            "any song, then press. A short 1 kHz burst goes out and the input "
            "is watched for it to come back; the result is the round trip "
            "through the device, its buffers and one processing block, what "
            "a guitar through the app experiences. The live input is muted "
            "during the test so the cable cannot feed back.")
        self.rt_btn.clicked.connect(self._ping_start)
        # a small button: hugs its text instead of stretching across the row
        self.rt_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.rt_btn.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        self.rt_lbl = QLabel("")
        self.rt_lbl.setProperty("role", "sub")
        # what is left of the row and no more: a long message is cut at the
        # row's end (the whole of it in the tooltip, _rt_say) and never
        # pushes the ticks before it narrower
        self.rt_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # the glitch test (gacha_glitch): a tone in the mix's place, the
        # stalls counted, the inputs listened to for it; and the driver's
        # margin measured, after which a late is a click
        self.gt_btn = QPushButton("glitch test")
        self.gt_btn.setCheckable(True)
        self.gt_btn.setToolTip(
            "Is the stream glitching? Music made of clicks cannot say. While this is on, "
            f"a steady {GLITCH_HZ:.0f} Hz tone goes out on every output in the place of the mix, at "
            "-20 dBFS under the main volume, and the engine goes on making the whole mix "
            "as before, unheard: start a section, put the racks and the plugins on, play "
            "the set, the load is the show's and a dropped or late buffer is a click in "
            "the tone that nobody can miss. The line under this row counts meanwhile, "
            "since the test began: over (buffers handed back after their period had "
            "ended), late (those past the driver's own margin: 1.0 period until it is "
            "measured, then a late is a click), busiest (the worst buffer, its wait and "
            "its work as a share of the period) and the longest gap between two "
            "buffers. With the live input on, every input is listened to for the tone: "
            "on an interface with a loopback pair (a MOTU M series: inputs 7-8), or with "
            "an output patched into an input, the line names the input and counts the "
            "glitches heard there, a break in the wave as a machine hears it, so a test "
            "can run for an hour unattended. The takes and the show recording go on with "
            "the mix, not the tone. Off again: the mix fades back.")
        self.gt_btn.toggled.connect(self._glitch_toggle)
        self.gt_measure = QPushButton("measure margin")
        self.gt_measure.setEnabled(False)
        self.gt_measure.setToolTip(
            "How late may a buffer be before this driver breaks the sound? With the "
            "glitch test on and the tone heard at an input, this holds single blocks "
            "back on purpose, longer and longer (0.6 to 3.5 periods, a dozen seconds, "
            "the tone clicks: that is the point), listens for which ones broke the wave, "
            "and keeps the figure in between as the driver's margin for this device, "
            "rate and block size. From then on late counts only the stalls past it, the "
            "ones that are heard; over keeps counting every missed deadline, and the "
            "test's own counts start again, without the stalls made here. A MOTU M6 at "
            "128 frames and 48 kHz measures 2.1 to 2.2 periods. Remembered.")
        self.gt_measure.clicked.connect(self._glitch_measure)
        self.gt_red = QCheckBox("red on a glitch")
        self.gt_red.setChecked(self.settings.value("audio/glitch_red", True, type=bool))
        self.gt_red.setToolTip(
            "The sound itself, watched while the show plays, with no tone and no timing "
            "in it: on an interface with a loopback pair (a MOTU M series returns "
            "outputs 1-2 on inputs 7-8) the engine holds every block it handed to the "
            "driver against the copy that comes back, sample for sample. A block that "
            "differs is a break in the sound as it left the machine, a buffer dropped, "
            "played twice or late: counted in the status line above (loopback 7-8: "
            "clean, or its glitches), written to the log with its time and to the file "
            "logs/glitches.log, counted in the report Gacha prints on its console when it "
            "closes (the last line: glitches during the performance), and with this "
            "ticked the interface turns red for three seconds (not while it is hidden "
            "over the picture). The stalls made by measure margin turn it red too, "
            "which shows it working, and are not counted. It needs the live input on "
            "and Gacha alone on the interface's outputs 1-2: another program playing "
            "there, or Windows' own sounds, is seen as other sound and not counted "
            "while it lasts, though one shorter than a second would pass for a glitch. "
            "Silence is not judged. The watch itself is the tick before this one: "
            "with it off there is nothing to turn red, and this is greyed. Remembered.")
        self.gt_red.toggled.connect(lambda on: self.settings.setValue("audio/glitch_red", on))
        self.gt_watch = QCheckBox("report glitches")
        self.gt_watch.setChecked(self.settings.value("audio/glitch_watch", True, type=bool))
        self.gt_watch.setToolTip(
            "The watch itself, run or not. Ticked (as shipped): on an interface with a "
            "loopback pair the engine holds every block that comes back against what it "
            "sent, and a break is counted, logged, kept in logs/glitches.log and in the "
            "report Gacha prints when it closes (red on a glitch, next to this, is only "
            "the red). What it costs the audio thread, timed: 3.5 millionths of a second a "
            "block, 0.13 % of a 128-frame block at 48 kHz, and it adds nothing to a "
            "callback that arrives late, which is what a stall is. Unticked: the engine "
            "compares nothing, keeps nothing and counts nothing, the status line says "
            "glitches not reported, nothing turns red, and the close's report says the "
            "count is not known (or for how long it was not watched) instead of a 0 nobody "
            "checked. "
            "The driver's own counts (late, over, busiest, underruns) go on either way: "
            "they are the timing, not this. Switching it on again looks for the copy "
            "afresh, and finding it is not a glitch. The glitch test and measure margin "
            "have their own ear and do not need it. Remembered on this machine.")
        self.gt_watch.toggled.connect(self._watch_changed)
        self.gt_red.setEnabled(self.gt_watch.isChecked())    # nothing to turn red without it
        for b in (self.gt_btn, self.gt_measure):
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            b.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        self.gt_lbl = QLabel("")
        self.gt_lbl.setProperty("role", "sub")
        self.gt_lbl.setWordWrap(True)
        self.gt_lbl.setVisible(False)
        self._gt_cal, self._gt_text, self._gt_hold = None, "", 0.0
        form.addRow("Audio input", self.through_on)
        # the clock cap sits here with the glitch tools: the Stats row, where
        # the other two machine ticks are, has no width left at a laptop's
        cap_gap = QWidget()
        cap_gap.setFixedWidth(10)
        form.addRow("", self._io_row([self.rt_btn, self.gt_btn, self.gt_measure, self.gt_watch,
                                      self.gt_red, cap_gap, self._cap_tick(), self.clock_cap_btn,
                                      (self.rt_lbl, 1)]))
        form.addRow("", self.gt_lbl)
        form.addRow("", self._row([("device", self.through_in),
                                   ("sync", self.through_sync)]))
        for name, r in zip(IN_NAMES, self.in_rows):
            r["row"] = self._io_row([f"inputs {name}", r["on"], "level", (r["vol"], 3),
                                     r["takes"], r["tape"], "eq"] + [(sp, 1) for sp in r["eq"]])
            form.addRow("", r["row"])
        form.addRow("", self.radio_eq_row)
        form.addRow("Video input", self._row([("device", self.video_in),
                                              ("mode", self.video_in_mode)]))
        form.addRow("", self._row([("second", self.video_in2),
                                   ("mode", self.video_in2_mode),
                                   ("", self.video_second)]))
        self.keep_takes = QCheckBox("keep the takes: written to videos/takes_<date>/ "
                                    "when the app quits")
        self.keep_takes.setToolTip(
            "The takes recorded with R stay in RAM during the show (encoding "
            "them to MJPEG while playing glitches the sound). On quit, with this "
            "ticked, every take not yet on disk is written by ffmpeg as a mov "
            "with its sound, a progress window showing; unticked they are "
            "forgotten. The Perform tab's save takes button writes them earlier, "
            "between pieces. A take with no picture (the radio's, or one made with the "
            "video input off) is a wav in samples/takes_<date>/ instead, a set of the "
            "Samples tab. Remembered.")
        self.keep_takes.setChecked(self.settings.value("takes/keep", True, type=bool))
        self.keep_takes.toggled.connect(lambda on: self.settings.setValue("takes/keep", on))
        self.level_takes = QCheckBox("level the takes: every take at -14 LUFS for the "
                                     "section engine, like the sample sets")
        self.level_takes.setToolTip(
            "A tape's level is whatever it was: with this ticked, each take's sound "
            "is brought to -14 LUFS integrated (ITU-R BS.1770, the silence gated "
            "out) before the section engine carves it, the loudness the sample sets "
            "are cut at, so a quiet tape and a loud one give drums at one level. "
            "The gain stops where the take's peak would pass -0.1 dBFS, so a take "
            "of hiss with one burst is not pushed into clipping; the log says what "
            "each take got. The files written to videos/ stay as recorded. Applies "
            "to the takes in RAM at once (the material is built again at the next "
            "N). Remembered.")
        self.level_takes.setChecked(self.settings.value("takes/level", True, type=bool))
        self.level_takes.toggled.connect(self._level_takes_changed)
        self.takes.set_level(self.level_takes.isChecked())
        form.addRow("Takes", self.keep_takes)
        form.addRow("", self.level_takes)
        form.addRow("Audio analysis", self.live_on)
        form.addRow("", self._row([("device", self.live_device),
                                   ("level", self.live_level)]))
        self.video_stats = QCheckBox("stats on screen: fps, cpu, memory, audio")
        self.video_stats.setToolTip(
            "A small readout in the top right corner of the picture, kept "
            "with the interface hidden: paint rate and GPU time of the "
            "backdrop, the video's frame rate, the machine's CPU and this "
            "app's share, memory used by the app (the takes live there) and "
            "left on the machine, and with the audio stream open its DSP load "
            "and xruns.")
        self.video_stats.toggled.connect(self._toggle_stats)
        gap, gap2, gap3 = QWidget(), QWidget(), QWidget()
        gap.setFixedWidth(18)
        gap2.setFixedWidth(18)
        gap3.setFixedWidth(18)
        # the programs started with Gacha, the core parking tick and the
        # audio thread's own core share the row: the tab is as tall as a
        # laptop's screen already
        form.addRow("Stats", self._io_row([self.video_stats, gap, "start with Gacha",
                                           self._apps_button(), gap2, self._unpark_tick(),
                                           gap3, self._own_core_tick(), (QWidget(), 1)]))

    def _tab_general(self):
        form = QFormLayout()
        self.duration = QSpinBox(minimum=10, maximum=600, value=180,
                                 suffix=" s")
        self.duration.setToolTip("Songs only: the length Generate aims for; sections are "
                                 "added until it is reached, so it lands within a "
                                 "section of it")
        form.addRow("Song duration", self.duration)

        self.seed_random = QCheckBox("random")
        self.seed_random.setChecked(True)
        self.seed_random.setToolTip("Songs only: every Generate rolls a new seed; untick "
                                    "to set one and get the same song again from the "
                                    "same samples and settings")
        self.seed = QSpinBox(minimum=0, maximum=999999, value=42)
        self.seed.setToolTip("The seed of the song's every random choice: the same "
                             "number with the same samples and settings renders the "
                             "same song, so a good one can be made again after a "
                             "tweak.")
        self.seed.setEnabled(False)
        self.seed_random.toggled.connect(lambda on: self.seed.setEnabled(not on))
        form.addRow("Seed", self._pair(self.seed, self.seed_random))

        self.all_samples = QCheckBox("use all")
        self.all_samples.setChecked(True)
        self.all_samples.setToolTip("Songs only: every ticked sample goes into the "
                                    "render; untick to draw a number of them at random "
                                    "per song, for variety between renders")
        self.num_samples = QSpinBox(minimum=1, maximum=9999, value=10)
        self.num_samples.setToolTip("How many of the ticked samples a song draws, at "
                                    "random, when 'use all' is off")
        self.num_samples.setEnabled(False)
        self.all_samples.toggled.connect(
            lambda on: self.num_samples.setEnabled(not on))
        form.addRow("Samples", self._pair(self.num_samples, self.all_samples))
        self._live_clock_rows(form)             # the BPM row, under the song rows
        gap = QWidget()
        gap.setFixedHeight(10)                  # a breath before the live I/O rows
        form.addRow("", gap)
        self._live_io_rows(form)
        # every remembered value forgotten, after a yes: the app restarts
        # with its defaults (the files, takes, renders and plugins stay)
        reset_btn = QPushButton("forget every saved setting...")
        reset_btn.setObjectName("small")
        reset_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        reset_btn.setToolTip("Every value Gacha remembers between launches (ports, the MIDI "
                             "map, the knobs, the pools, the scenes, the macros, the M:C "
                             "tab, the window) is forgotten and the app restarts with its "
                             "defaults; asks first. Samples, videos, takes, renders and "
                             "plugins on disk are untouched.")
        reset_btn.clicked.connect(self._reset_settings)
        # the same without the hardware and without a restart: the values,
        # the LFOs, the macros, the scenes, the M:C tab and the racks go
        # live, the sound card, the MIDI map and ports, the Erae, Link, the
        # video inputs and the pools stay
        values_btn = QPushButton("forget the values only...")
        values_btn.setObjectName("small")
        values_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        values_btn.setToolTip("A clean slate without touching the hardware: every knob, "
                              "tick and menu, the effect settings, the LFOs, the macros, "
                              "the scenes, the M:C tab, the VST inserts and the takes' "
                              "settings are forgotten, every knob lands on its default and the "
                              "MIDI map goes back to the stock one, here and now; the sound "
                              "card, the MIDI ports, the MIDI "
                              "out, the Erae, Link, the video inputs, the programs started "
                              "with Gacha and the ticked samples and videos stay; asks first.")
        values_btn.clicked.connect(lambda: self._reset_settings(values_only=True))
        # a set: the same values and the pools in a JSON file, for another
        # day or another machine; loading one lands it live
        save_btn = QPushButton("save set...")
        save_btn.setObjectName("small")
        save_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        save_btn.setToolTip("Write everything the values-only reset would forget, plus the "
                            "ticked samples and videos, to a JSON file (the sets folder by "
                            "default): the knobs, ticks and menus, the effect settings, the "
                            "LFOs, the macros, the scenes, the M:C tab, the VST inserts, the "
                            "takes' settings. The sound card, MIDI, the Erae, Link, the "
                            "video inputs and the programs started with Gacha are not in "
                            "it, so a set loads on any machine.")
        save_btn.clicked.connect(self._save_set)
        load_btn = QPushButton("load set...")
        load_btn.setObjectName("small")
        load_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        load_btn.setToolTip("Pick a set file: its values and pools replace the current ones "
                            "at once, every tab following, and are remembered for the next "
                            "launch. The hardware settings stay as they are.")
        load_btn.clicked.connect(self._load_set)
        gap2 = QWidget()
        gap2.setFixedHeight(10)
        form.addRow("", gap2)
        form.addRow("", self._row([("", save_btn), ("", load_btn),
                                   ("", values_btn), ("", reset_btn)]))
        self._mode_forms.append(form)
        return self._wrap(form)

    # the settings groups that are the hardware (the sound card, MIDI, the
    # Erae, Link, the video inputs) or this machine's alone (the programs
    # started with Gacha, the core parking tick, the clock cap): a set file never carries
    # them, and the values-only reset keeps them along with the pools
    HARDWARE_GROUPS = ("audio", "midi", "erae", "clock", "video", "apps", "power")

    # ---------- core parking held off while Gacha is open (gacha_power) ----------
    UNPARK_EVERY = 3000                         # ms between two looks at the active plan

    def _unpark_tick(self):
        """The Settings tab's "no core parking" tick, on the Stats row.
        Ticked, the active power plan keeps every core awake for as long as
        Gacha is open (Windows; the tick is not shown elsewhere): set at
        launch before the stream opens, looked at again every few seconds
        (another plan may become the active one), given back at the close.
        Ticked as shipped. The tick is in the settings as power/unpark;
        what the plans had, while it is owed to them, as power/owed."""
        self.power = gacha_power.Unpark(self.settings.value("power/owed", ""))
        self._unpark_failed = False             # the system said no: said once, not every look
        self._unpark_timer = QTimer(self)
        self._unpark_timer.setInterval(self.UNPARK_EVERY)
        self._unpark_timer.timeout.connect(self._unpark_hold)
        cb = self.unpark = QCheckBox("no core parking")
        cb.setToolTip(
            "Windows parks the processor cores it thinks are not needed, and waking one "
            "takes long enough to break the sound at a small buffer. Measured on a laptop "
            "with 19 of its 20 logical processors parked: a stream on ASIO at 128 frames, "
            "nothing playing, stalled 8 to 19 ms about once every two or three seconds, "
            "far more with another program at work, and not once with parking off; a "
            "larger buffer hides only the smaller of these stalls. Ticked, the active "
            "power plan keeps every core awake while Gacha is open, plugged in and on "
            "battery (its 'processor performance core parking min cores' at 100 %, what "
            "powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR CPMINCORES 100 "
            "sets; no administrator needed). A plan that becomes the active one later (a "
            "fan and power tool changing modes) is taken within a few seconds, and every "
            "plan gets its own values back when Gacha closes or the tick is cleared, at "
            "the next launch if Gacha was killed. The log says what was set, what was "
            "given back and how many processors are still parked. The cost measured: "
            "0.4 W at idle. Ticked as shipped; remembered on this machine, never part "
            "of a set.")
        if not gacha_power.available():                  # (hidden where it does not apply; never
            cb.hide()                                    # setVisible(True) here: the tick has no
                                                         # parent yet, and would flash as a window)
        cb.setChecked(gacha_power.available()            # on as shipped
                      and self.settings.value("power/unpark", True, type=bool))
        cb.toggled.connect(self._unpark_changed)
        return cb

    def _unpark_start(self):
        """At launch: the hold when the tick is on; what a Gacha that was
        killed still owes the plans when it is off."""
        if self.unpark.isChecked():
            self._unpark_hold()
            self._unpark_timer.start()
        elif self.power.owed:
            self._unpark_release()

    def _unpark_changed(self, on):
        self.settings.setValue("power/unpark", bool(on))
        self._unpark_failed = False
        if on:
            self._unpark_hold()
            self._unpark_timer.start()
        else:
            self._unpark_timer.stop()
            self._unpark_release()

    def _unpark_hold(self):
        """One look at the active plan (the timer's too): parking off where
        it is not, the plan's own values kept for the way back."""
        try:
            line = self.power.hold()
        except OSError as err:
            if not self._unpark_failed:
                self._unpark_failed = True
                self.log.appendPlainText(f"power: core parking stays as it is: {err}")
            return
        self._unpark_failed = False
        if line:
            self.settings.setValue("power/owed", self.power.dump())
            self.settings.sync()                # on disk now: it is what a crash leaves behind
            self.log.appendPlainText(line)
            QTimer.singleShot(2000, self._unpark_count)

    def _unpark_release(self):
        """Every plan touched gets its own values back."""
        try:
            lines = self.power.release()
        except OSError as err:
            lines = [f"power: a plan's core parking could not be given back: {err}"]
        if self.power.owed:
            self.settings.setValue("power/owed", self.power.dump())
        else:
            self.settings.remove("power/owed")
        self.settings.sync()
        if not getattr(self, "_closing", False):
            for line in lines:
                self.log.appendPlainText(line)
        return lines

    def _unpark_count(self):
        """A moment after a hold: did it take? The parked processors,
        counted, into the log."""
        if not getattr(self, "_closing", False) and self.unpark.isChecked():
            self.log.appendPlainText("power: " + gacha_power.said_parked())

    # ---------- the clock capped while Gacha is open (gacha_power.Cap) ----------
    CAP_PICKS = tuple(range(3000, 5001, 200))   # the caps on the button's menu, MHz

    def _cap_tick(self):
        """The Settings tab's "clock cap" tick and the button with its MHz,
        on the glitch tools' row after "red on a glitch". Ticked, the
        active power plan lets the cores the audio thread runs on (the
        performance cores where there are two kinds) go no faster than the
        button says for as long as Gacha is open: set at launch before the
        stream opens, looked at again every few seconds (another plan may
        become the active one), given back at the close. Shown where the
        plan's limit can be read (Windows). Ticked as shipped. In the
        settings: power/cap (the tick), power/cap_mhz (the button's value)
        and, while it is owed to them, what the plans had as
        power/cap_owed."""
        self.power_cap = gacha_power.Cap(self.settings.value("power/cap_owed", ""),
                                         self.settings.value("power/cap_mhz", gacha_power.CAP_MHZ))
        self._cap_failed = False                # the system said no: said once, not every look
        self._cap_seeing = False                # the clock is being measured (one at a time)
        self._cap_timer = QTimer(self)
        self._cap_timer.setInterval(self.UNPARK_EVERY)
        self._cap_timer.timeout.connect(self._cap_look)
        have = gacha_power.can_cap()
        cb = self.clock_cap = QCheckBox("clock cap")
        # a small button as the row's others (a box would be taller than the row)
        btn = self.clock_cap_btn = QPushButton(f"{self.power_cap.mhz} MHz")
        btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        btn.setStyleSheet("padding: 2px 8px; font-size: 11px;")
        menu = self.clock_cap_menu = QMenu(btn)
        menu.setProperty("role", "pick")
        self._cap_acts = {}                     # the menu's values: {MHz: its action}
        for mhz in sorted({*self.CAP_PICKS, self.power_cap.mhz}):
            act = menu.addAction(f"{mhz} MHz")
            act.setCheckable(True)
            act.setChecked(mhz == self.power_cap.mhz)
            act.triggered.connect(lambda _on=False, v=mhz: self._cap_pick(v))
            self._cap_acts[mhz] = act
        btn.setMenu(menu)
        tip = (
            "A processor that runs one core as fast as it can go takes its clock down the "
            "moment the other cores have work, and at its heat limit it does so in steps, "
            "each a short stop. Measured on a laptop with 6 performance and 8 efficiency "
            "cores and a 95 degree limit, the audio thread alone on its core: a buffer's "
            "work 1.0 ms with the rest of the machine idle and 1.5 ms with it busy, the "
            "core's clock falling from 190 to 145 % of nominal within a fifth of a second, "
            "and late buffers that no thread of Gacha explains. Ticked, "
            f"{gacha_power.cap_cores() if have else 'the processor'} (where the audio thread "
            "runs) may not go past the frequency on the button while Gacha is open: a clock "
            "that never goes up has nowhere to fall from. Measured with 3800 MHz: 142 % of "
            "nominal idle and 137 % loaded, the chip 5 to 15 degrees cooler, a buffer's work "
            "1.4 ms idle and 1.6 loaded (1.0 and 1.6 without). So the price is everything on "
            "those cores running at the cap at the most, a buffer's work and a section's "
            "render about 40 % longer on a quiet machine, and what it buys is a clock that "
            "no longer swings: it does not make a busy machine faster, and under a steady "
            "full load as many buffers came back late with it as without. Whether the swing "
            "is what clicks is for a set to say. It is the power plan's 'maximum processor "
            "frequency' (the one for efficiency class 1 on a processor with two kinds of "
            "core), plugged in and on battery; no administrator needed. A plan that becomes "
            "the active one later is taken within a few seconds, a new value from the "
            "button's menu at once, and every plan gets its own limit back when Gacha closes or the tick "
            "is cleared, at the next launch if Gacha was killed. The log says what was set, "
            "a few seconds later the clock the cores really ran at, and what was given "
            "back; the glitch log's session line says the cap. Ticked as shipped, at 3800 "
            "MHz (untick to leave the clock alone); remembered on this machine, never part "
            "of a set.")
        for w in (cb, btn):
            w.setToolTip(tip)
            if not have:                                # (never setVisible(True) on a widget with
                w.hide()                                # no parent yet: it flashes as a window)
        cb.setChecked(have                              # on as shipped
                      and self.settings.value("power/cap", True, type=bool))
        cb.toggled.connect(self._cap_changed)
        return cb

    def _cap_start(self):
        """At launch: the cap when the tick is on; what a Gacha that was
        killed still owes the plans when it is off."""
        if self.clock_cap.isChecked():
            self._cap_look()
            self._cap_timer.start()
        elif self.power_cap.owed:
            self._cap_release()

    def _cap_changed(self, on):
        self.settings.setValue("power/cap", bool(on))
        self._cap_failed = False
        if on:
            self._cap_look()
            self._cap_timer.start()
        else:
            self._cap_timer.stop()
            self._cap_release()
            self.glitch_log.capped_at(0)

    def _cap_pick(self, mhz):
        """A cap picked on the button's menu: remembered, on the button's
        face, and into the plan at once when the tick is on."""
        self.power_cap.mhz = gacha_power.Cap.fit(mhz)
        self.settings.setValue("power/cap_mhz", self.power_cap.mhz)
        self.clock_cap_btn.setText(f"{self.power_cap.mhz} MHz")
        for v, act in self._cap_acts.items():
            act.setChecked(v == self.power_cap.mhz)
        if self.clock_cap.isChecked():
            self._cap_look()

    def _cap_look(self):
        """One look at the active plan (the timer's too): the cap where it
        is not, the plan's own limits kept for the way back. The glitch
        log is told what holds, for the session's line."""
        try:
            line = self.power_cap.hold()
        except OSError as err:
            if not self._cap_failed:
                self._cap_failed = True
                self.log.appendPlainText(f"power: the clock stays as it is: {err}")
            self.glitch_log.capped_at(0)
            return
        self._cap_failed = False
        self.glitch_log.capped_at(self.power_cap.mhz)
        if line:
            self.settings.setValue("power/cap_owed", self.power_cap.dump())
            self.settings.sync()                # on disk now: it is what a crash leaves behind
            self.log.appendPlainText(line)
            self._cap_see()

    def _cap_release(self):
        """Every plan touched gets its own clock limit back."""
        try:
            lines = self.power_cap.release()
        except OSError as err:
            lines = [f"power: a plan's clock limit could not be given back: {err}"]
        if self.power_cap.owed:
            self.settings.setValue("power/cap_owed", self.power_cap.dump())
        else:
            self.settings.remove("power/cap_owed")
        self.settings.sync()
        if not getattr(self, "_closing", False):
            for line in lines:
                self.log.appendPlainText(line)
        return lines

    def _cap_see(self):
        """A moment after a hold: did it take? The clock the capped cores
        really ran at, measured over a second and a half on a thread of
        its own (the counters take a moment to open, and the window must
        not wait), then into the log."""
        if self._cap_seeing:
            return
        self._cap_seeing = True
        seen = []

        def see():
            time.sleep(1.0)                     # the plan's new value, taken by the system
            seen.append(gacha_power.clock_seen(1.5))

        threading.Thread(target=see, name="gacha-clock-seen", daemon=True).start()
        QTimer.singleShot(3200, lambda: self._cap_seen(seen, 0))

    def _cap_seen(self, seen, tries):
        if getattr(self, "_closing", False):
            return
        if not seen and tries < 12:
            QTimer.singleShot(500, lambda: self._cap_seen(seen, tries + 1))
            return
        self._cap_seeing = False
        if seen and self.clock_cap.isChecked():
            self.log.appendPlainText("power: " + gacha_power.said_clock(seen[0], self.power_cap.mhz))

    # ---------- a core of its own for the audio thread (gacha_audio.claim_core) ----------
    def _own_core_tick(self):
        """The Settings tab's "audio on its own core" tick, on the Stats
        row. Ticked, the engine's audio thread is kept to one performance
        core (the last one, both its threads) and every other thread of
        Gacha, the window's and the engine's, off that core. Shown where
        the machine has such a core to give (Windows, four performance
        cores or more). Ticked as shipped; in the settings as
        audio/own_core."""
        cb = self.own_core = QCheckBox("audio on its own core")
        self._placed_said = ""                  # the engine's word on it, as last put in the log
        numbers = audio_core()[2]
        span = "-".join(str(n) for n in (numbers[0], numbers[-1])) if len(numbers) > 1 else \
            "".join(str(n) for n in numbers)
        cb.setToolTip(
            "Windows moves the audio thread, which wakes for every buffer, to whatever "
            "processor is free at that moment: in a set at 128 frames it began six buffers "
            "in ten on another core than the one before, its caches cold, and now and then "
            "on an efficiency core, where about one buffer in ten came back late (a quarter "
            "of that set's stalls). Ticked, the thread has one performance core to itself "
            f"(processors {span} here: the last one, both its halves) and the rest of "
            "Gacha, the window with its video and its rendering and the engine's other "
            "threads, keeps off it, so nothing of ours takes the core's other half either. "
            "Measured on a MOTU M6 at 128 frames with eight other processes moving memory "
            "about: 250 stalls a minute as Windows places the thread, none on its own "
            "core; keeping it to the performance cores without clearing one made it worse "
            "(900). The window loses that one core for its own work. Other programs are "
            "not touched and may still use it. Ticked as shipped; remembered on this "
            "machine, never part of a set.")
        have = bool(numbers)
        if not have:                                    # (as the other two ticks: no setVisible(True)
            cb.hide()                                   # before the row takes it)
        cb.setChecked(have and self.settings.value("audio/own_core", True, type=bool))
        cb.toggled.connect(self._own_core_changed)
        return cb

    def _own_core_start(self):
        """At launch, before the stream opens: the window's own threads off
        the audio core when the tick is on."""
        if self.own_core.isChecked():
            self._own_core_window(True)

    def _own_core_window(self, on):
        """The window's part: its own threads off the audio core, or back.
        Said only when it does not take: the engine says the rest, once its
        audio thread has the core (_own_core_said)."""
        if not keep_off_audio_core(on) and on:
            self.log.appendPlainText("audio: the window could not be kept off the audio thread's core")

    def _own_core_changed(self, on):
        self.settings.setValue("audio/own_core", bool(on))
        self._own_core_window(bool(on))
        la = self.through
        if la is not None:
            la.own_core = bool(on)                       # the engine: its audio thread, its others
        if not on:
            self.log.appendPlainText("audio: the audio thread runs wherever Windows puts it again")

    def _own_core_said(self, s):
        """From the poll: the engine's own word that its audio thread has
        the core, into the log once a stream (and once more when the tick
        comes back on)."""
        placed = s.get("placed") or ""
        if placed != self._placed_said:
            self._placed_said = placed
            if placed:
                self.log.appendPlainText(f"audio: {placed}, the rest of Gacha kept off")

    # ---------- the programs started with Gacha (gacha_apps) ----------
    def _apps_button(self):
        """The Settings tab's "start with Gacha" button, on the Stats row
        (the tab has no height to spare for a list): its face says what is
        started, its menu holds a tick per program and stays open on them,
        then add, arguments, only if not running, remove and start now (a
        ticked program is started at every launch, as a double-click would,
        unless marked only if not running). Kept in the settings
        (apps/launch) as this machine's; empty until something is added."""
        self.apps = gacha_apps.load(self.settings.value("apps/launch", ""))
        self._apps_subs = []                    # the menu's submenus, to delete on a refill
        btn = self.apps_btn = QPushButton()
        btn.setObjectName("small")
        # as tall as the row's tick, no more: the button must not grow the tab
        btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Ignored)
        btn.setToolTip(
            "Programs started with Gacha: a fan and power tool, a virtual MIDI cable, "
            "the interface's mixer panel, anything this machine wants up for a show. "
            "The menu: add... picks a program (or a script, a shortcut, any file the "
            "system can open), and each one on the list has a tick. Every ticked one is "
            "started when the window opens, the way a double-click starts it, running "
            "already or not (a tool that keeps to one copy brings its window up), and "
            "stays when Gacha quits. Untick to keep an entry without starting it; "
            "arguments are what a program is started with after its name, as on a "
            "command line; only if not running leaves a program alone when it is up "
            "already, for one that would open a second copy; start now does what a "
            "launch does, and the log says what happened. Remembered on this machine, "
            "never part of a set.")
        self.apps_menu = QMenu(btn)
        self.apps_menu.setProperty("role", "pick")
        self.apps_menu.setToolTipsVisible(True)
        btn.setMenu(self.apps_menu)
        self._apps_fill()
        return btn

    def _apps_fill(self):
        """The menu from the entries: a tick each (a tick in a menu keeps it
        open), then the actions."""
        menu = self.apps_menu
        menu.clear()
        for sub in self._apps_subs:
            sub.deleteLater()
        self._apps_subs = []
        self.apps_ticks = []
        for i, e in enumerate(self.apps):
            there = os.path.exists(os.path.expanduser(e["path"]))
            cb = QCheckBox(gacha_apps.label(e) + ("" if there else "  (not found)"))
            cb.setChecked(e["on"])
            cb.setStyleSheet("padding: 3px 14px 3px 8px;")
            cb.setToolTip(e["path"] + (f"  {e['args']}" if e["args"] else ""))
            cb.toggled.connect(lambda on, i=i: self._apps_ticked(i, on))
            act = QWidgetAction(menu)
            act.setDefaultWidget(cb)
            menu.addAction(act)
            self.apps_ticks.append(cb)
        if self.apps:
            menu.addSeparator()
        menu.addAction("add...", self._apps_pick)
        self.apps_now = None
        self.apps_once = []                     # the "only if not running" ticks
        if self.apps:
            for title, slot, dots in (("arguments", self._apps_args, "..."),
                                      ("only if not running", None, ""),
                                      ("remove", self._apps_drop, "")):
                sub = menu.addMenu(title)
                sub.setProperty("role", "pick")
                for i, e in enumerate(self.apps):
                    if slot is None:            # a tick per program, the submenu staying open
                        cb = QCheckBox(gacha_apps.label(e))
                        cb.setChecked(e.get("once", False))
                        cb.setStyleSheet("padding: 3px 14px 3px 8px;")
                        cb.setToolTip("Ticked: left alone when it is running already. "
                                      "Unticked: started every time, as a double-click would.")
                        cb.toggled.connect(lambda on, i=i: self._apps_once(i, on))
                        act = QWidgetAction(sub)
                        act.setDefaultWidget(cb)
                        sub.addAction(act)
                        self.apps_once.append(cb)
                    else:
                        sub.addAction(gacha_apps.label(e) + dots,
                                      lambda _checked=False, i=i, slot=slot: slot(i))
                self._apps_subs.append(sub)
            self.apps_now = menu.addAction("start now", self._apps_start)
        self._apps_text()

    def _apps_text(self):
        """The button's face: none, the one program ticked, or how many."""
        names = [os.path.basename(e["path"].rstrip("/\\")) or e["path"]
                 for e in self.apps if e["on"]]
        self.apps_btn.setText(names[0] if len(names) == 1 else
                              f"{len(names)} programs" if names else "none")
        if self.apps_now is not None:
            self.apps_now.setEnabled(bool(names))

    def _apps_changed(self):
        """The list changed: into the settings, and the menu made again once
        the action that asked for it is done (it is one of the menu's)."""
        self.settings.setValue("apps/launch", gacha_apps.dump(self.apps))
        QTimer.singleShot(0, self._apps_fill)

    def _apps_once(self, i, on):
        if 0 <= i < len(self.apps):
            self.apps[i]["once"] = bool(on)
            self.settings.setValue("apps/launch", gacha_apps.dump(self.apps))

    def _apps_ticked(self, i, on):
        if 0 <= i < len(self.apps):
            self.apps[i]["on"] = bool(on)
            self.settings.setValue("apps/launch", gacha_apps.dump(self.apps))
            self._apps_text()

    def _apps_pick(self):
        start = self.settings.value("apps/folder", "") or gacha_apps.PICK_FOLDER
        if not start or not os.path.isdir(start):
            start = str(Path.home())
        paths, _f = QFileDialog.getOpenFileNames(self, "Start with Gacha", start,
                                                 gacha_apps.PICK_FILTER)
        self._apps_add(paths)

    def _apps_add(self, paths):
        """The picked files onto the list, ticked; one already there is not
        added twice."""
        have = {os.path.normcase(os.path.abspath(e["path"])) for e in self.apps}
        added = 0
        for p in paths:
            p = os.path.abspath(p)
            if os.path.normcase(p) in have:
                continue
            have.add(os.path.normcase(p))
            self.apps.append({"path": p, "args": "", "on": True, "once": False})
            added += 1
        if added:
            self.settings.setValue("apps/folder", os.path.dirname(self.apps[-1]["path"]))
            self._apps_changed()

    def _apps_args(self, i):
        if not 0 <= i < len(self.apps):
            return
        e = self.apps[i]
        text, ok = QInputDialog.getText(
            self, "Arguments", f"{os.path.basename(e['path'])} is started with:",
            QLineEdit.Normal, e["args"])
        if ok and text.strip() != e["args"]:
            e["args"] = text.strip()
            self._apps_changed()

    def _apps_drop(self, i):
        if 0 <= i < len(self.apps):
            del self.apps[i]
            self._apps_changed()

    def _apps_start(self):
        """The ticked programs, started on a thread of their own: the shell's
        call does not return while a program's administrator prompt waits
        for its answer, and the window must not wait with it."""
        todo = [dict(e) for e in self.apps if e["on"]]
        if todo:
            threading.Thread(target=self._apps_work, args=(todo,), daemon=True,
                             name="gacha-apps").start()

    def _apps_work(self, todo):
        for e in todo:
            for row in gacha_apps.launch([e]):
                try:
                    self.apps_said.emit(gacha_apps.say(row))
                except RuntimeError:            # the window went meanwhile
                    return
    KEEP_GROUPS = HARDWARE_GROUPS + ("samples", "videos")
    SET_VERSION = 1

    # the live state remembered between launches: the knobs and the
    # switches of the audio and video scene groups (the racks, the volumes,
    # the A/B, the grade, the video effects, the shader), not the voices (in
    # at launch, always) nor the VST knobs (the plugins keep their own state)
    LIVE_GROUPS = ("audio", "video")

    def _live_state(self):
        state = self._scene_capture()
        return {g: {"knobs": {k: v for k, v in state[g]["knobs"].items()
                              if not k.startswith("vst_")},
                    "switches": state[g]["switches"]} for g in self.LIVE_GROUPS}

    def _live_save(self, force=False):
        """The live state into the settings when it changed: the timer every
        few seconds, the close, a set saved."""
        if getattr(self, "_live_restoring", False):
            return
        text = json.dumps(self._live_state(), sort_keys=True)
        if force or text != getattr(self, "_live_saved", None):
            self._live_saved = text
            self.settings.setValue("live/state", text)

    def _live_restore(self, state=None):
        """The remembered live state (or `state`) onto the widgets, the way
        a scene lands: at launch, when a set is loaded, on a values reset."""
        if state is None:
            try:
                state = json.loads(self.settings.value("live/state", "") or "{}")
            except (ValueError, TypeError):
                state = {}
        if not isinstance(state, dict):
            return
        self._live_restoring = True
        try:
            for g in self.LIVE_GROUPS:
                part = state.get(g)
                if not isinstance(part, dict):
                    continue
                for ident, val in (part.get("switches") or {}).items():
                    self._scene_apply_switch(ident, val)
                for ident, x in (part.get("knobs") or {}).items():
                    if ident.startswith("vst_") or self._lfo_get(ident) is None:
                        continue
                    try:
                        self._scene_set(ident, float(x))
                    except (TypeError, ValueError):
                        pass
        finally:
            self._live_restoring = False
        self._live_saved = None

    def _flush_settings(self):
        """Every write still waiting on a timer, into the settings now."""
        for t in (self._mc_save_timer, self._macro_save_timer):
            if t.isActive():
                t.stop()
                t.timeout.emit()
        self._live_save(force=True)
        self._vst_save()
        self.settings.sync()

    def _sets_folder(self):
        folder = Path.cwd() / "sets"
        folder.mkdir(exist_ok=True)
        return folder

    def _save_set(self):
        """The values and the pools to a JSON file: every settings key that
        is not hardware, as the store holds it."""
        self._flush_settings()
        name = time.strftime("set %Y-%m-%d %H.%M.json")
        path, _f = QFileDialog.getSaveFileName(self, "Save the set",
                                               str(self._sets_folder() / name),
                                               "Gacha set (*.json)")
        if not path:
            return
        values = {k: self.settings.value(k) for k in self.settings.allKeys()
                  if k.split("/")[0] not in self.HARDWARE_GROUPS}
        data = {"gacha_set": self.SET_VERSION, "saved": time.strftime("%Y-%m-%d %H:%M"),
                "values": values}
        try:
            Path(path).write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
        except (OSError, TypeError, ValueError) as e:
            self.log.appendPlainText(f"set: not saved: {e}")
            return
        self.log.appendPlainText(f"set: {len(values)} values saved to {Path(path).name}")

    def _load_set(self):
        """A set file picked, its values and pools replace the current ones
        at once: into the settings, then into every tab. The hardware keys
        stay, the file's hardware keys, if any, are ignored."""
        path, _f = QFileDialog.getOpenFileName(self, "Load a set", str(self._sets_folder()),
                                               "Gacha set (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            values = data["values"]
            if not isinstance(values, dict) or "gacha_set" not in data:
                raise ValueError("not a Gacha set")
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.log.appendPlainText(f"set: not loaded: {e}")
            return
        values = {k: v for k, v in values.items()
                  if isinstance(k, str) and k.split("/")[0] not in self.HARDWARE_GROUPS}
        self._apply_values(values)
        self.log.appendPlainText(f"set: {Path(path).name} loaded, {len(values)} values "
                                 f"(saved {data.get('saved', '?')})")

    def _apply_values(self, values):
        """A set's values into the running app: the settings first (every
        value key gone, the set's written), then every widget that reads a
        remembered value is set from them again, as at build, so the
        engines follow through the widgets' own handlers and the settings
        hold the set for the next launch."""
        for key in self.settings.allKeys():
            if key.split("/")[0] not in self.HARDWARE_GROUPS:
                self.settings.remove(key)
        for key, val in values.items():
            self.settings.setValue(key, val)
        self.settings.sync()
        self._restore_values()

    @staticmethod
    def _slot_rows(text, n):
        """A remembered JSON list of slot records, one per slot, empty
        records for the missing ones, as JSON again."""
        try:
            rows = json.loads(text or "[]")
        except (ValueError, TypeError):
            rows = []
        if not isinstance(rows, list):
            rows = []
        rows = [r if isinstance(r, dict) else {} for r in rows[:n]]
        return rows + [{}] * (n - len(rows))

    def _restore_values(self):
        """Every remembered value from the settings into its widget, the
        way the tabs read them at build: the mirror of those reads, one
        place, for a set loaded live. A new remembered widget needs its
        line here."""
        sv = self.settings.value

        def combo(w, key, default):
            v = str(sv(key, default))
            w.setCurrentText(v if w.findText(v) >= 0 else str(default))

        # the effect settings
        for ident, _fx, _label, kind, _lo, _hi, default, _suffix, _what in FX_SETTINGS:
            w = self.fxset[ident]
            if kind == "list":
                combo(w, f"afx/{ident}", default)
            else:
                try:
                    v = float(sv(f"afx/{ident}", default))
                except (TypeError, ValueError):
                    v = float(default)
                w.setValue(int(round(v)) if kind == "int" else v)
        # the Perform tab and the takes
        self.take_pre.setValue(sv("takes/pre_roll", 0.0, type=float))
        self.keep_takes.setChecked(sv("takes/keep", True, type=bool))
        self.level_takes.setChecked(sv("takes/level", True, type=bool))
        self.perf_gap.setChecked(sv("perform/gap", False, type=bool))
        self.perf_auto_fx.setChecked(sv("perform/auto_fx", False, type=bool))
        self.perf_auto_fx_drums.setChecked(sv("perform/auto_fx_drums", False, type=bool))
        self.perf_auto_fx_mc.setChecked(sv("perform/auto_fx_mc", False, type=bool))
        self.perf_auto_song.setChecked(sv("perform/auto_song", False, type=bool))
        self.perf_auto_material.setChecked(sv("perform/auto_material", False, type=bool))
        combo(self.rep_div, "perform/rep_div", REPEAT_DEFAULT)
        combo(self.speed_sync, "perform/speed_sync", SPEED_SYNC_DEFAULT)
        combo(self.pitch_mode, "perform/pitch", PITCH_MODES[0])
        combo(self.brake_len, "perform/brake_len", BRAKE_DEFAULT)
        self.nudge_pct.setValue(sv("perform/nudge_pct", NUDGE_DEFAULT, type=int))
        combo(self.frag_div, "perform/frag_div", FRAG_DEFAULTS["div"])
        self._frag_fill_slices(str(sv("perform/frag_slice", "follow")))
        combo(self.frag_size, "perform/frag_size", FRAG_DEFAULTS["size"])
        combo(self.frag_rate, "perform/frag_rate", FRAG_DEFAULTS["rate"])
        for name in ("motion", "pitch", "speed", "repeats", "shape", "a", "d", "s", "r"):
            getattr(self, f"frag_{name}").setValue(
                sv(f"perform/frag_{name}", FRAG_DEFAULTS[name], type=int))
        combo(self.frag_dir, "perform/frag_dir", FRAG_DEFAULTS["dir"])
        combo(self.frag_play, "perform/frag_play", FRAG_DEFAULTS["play"])
        self._frag_changed()
        for name, d in (("size", 80), ("smear", 0), ("pitch", 0), ("a", 10), ("r", 250)):
            getattr(self, f"freeze_{name}").setValue(sv(f"perform/freeze_{name}", d, type=int))
        self.burst_len.setValue(sv("perform/burst_ms", 100.0, type=float))
        self.burst_vol.setValue(int(sv("perform/burst_vol", 100)))
        combo(self.perf_quant, "perform/quant", QUANT_DEFAULT)
        combo(self.perf_drum_kind, "perform/drum_kind", DRUM_SAME)
        combo(self.perf_break_kind, "perform/break_kind", "random")
        # the M:C tab: the cells, the modes, the FX channel, the retrig
        try:
            saved = json.loads(sv("mc/values", "") or "{}")
            if not isinstance(saved, dict):
                saved = {}
        except (ValueError, TypeError):
            saved = {}
        for (t, key), w in self.mc.items():
            v = saved.get(("fx_" if t == "fx" else f"{t}_") + key)
            default = MC_PARAM[key][3]
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v) if v is not None else bool(default))
                continue
            try:
                n = int(v) if v is not None else int(default)
            except (TypeError, ValueError):
                n = int(default)
            if isinstance(w, QComboBox):
                w.setCurrentIndex(max(0, min(w.count() - 1, n)))
            else:
                w.setValue(n)
        for t, m in self.mc_mode.items():
            try:
                n = int(saved.get(f"{t}_mode", 0))
            except (TypeError, ValueError):
                n = 0
            m.setCurrentIndex(max(0, min(m.count() - 1, n)))
        self.mc_fx_channel.setValue(sv("mc/fx_channel", 9, type=int))
        combo(self.mc_retrig_rate, "mc/retrig_rate", "1/16")
        combo(self.mc_retrig_len, "mc/retrig_len", "1 step")
        self.mc_retrig_fade.setValue(sv("mc/retrig_fade", 0, type=int))
        self.mc_retrig_vel.setValue(sv("mc/retrig_vel", 100, type=int))
        # the LFOs: the rows onto the tab and into the engine, the missing
        # ones off
        rows = self._lfo_saved()[:LFO_SLOTS]
        rows += [{"on": False, "dest": ""}] * (LFO_SLOTS - len(rows))
        self._scene_apply_lfo_rows(rows)
        # the macros: the engine, then the rows (the knobs through their
        # handler, so the destinations follow) and the editor
        self.macros.load_json(json.dumps(self._slot_rows(sv("macros/slots", ""), MACRO_SLOTS)))
        for mc, r in zip(self.macros.slots, self.macro_rows):
            r["name"].setText(mc.name)
            r["knob"].setValue(int(round(1000 * mc.value)))
            r["val"].setText(f"{round(100 * mc.value)} %")
        self._macro_refresh_rows()
        self._macro_show(self.macro_pick.currentIndex())
        self._macro_save_settings()
        # the scenes: the bank, the rows, the morph
        self.scenes.load_json(json.dumps(self._slot_rows(sv("scenes/slots", ""), SCENE_SLOTS)))
        self.scenes.current = None
        for sc, r in zip(self.scenes.slots, self.scene_rows):
            r["name"].setText(sc.name)
            for g, cb in r["ticks"].items():
                cb.setChecked(sc.ticks.get(g, True))
        self._scene_refresh_rows()
        self._scene_save_settings()
        self.scene_morph_on.setChecked(sv("scenes/morph", False, type=bool))
        combo(self.scene_morph_bars, "scenes/morph_bars", MORPH_DEFAULT)
        # the video FX pool: the effects through their handler (the knobs
        # grey out), the shaders quietly (no layer switching on a load)
        try:
            pool = json.loads(sv("videofx/pool", "") or "{}")
            if not isinstance(pool, dict):
                pool = {}
        except (ValueError, TypeError):
            pool = {}
        fx_on, sh_off = set(pool.get("effects_on", [])), set(pool.get("shaders_off", []))
        for key, cb in self.vfx_on.items():
            cb.setChecked(key in fx_on)
        for name, cb in self.shader_on.items():
            cb.blockSignals(True)
            cb.setChecked(name not in sh_off)
            cb.blockSignals(False)
        self._vfx_save()
        # the canvas: who keeps to it (the knobs and the background are in
        # the live state, below)
        fx_off, shd_off = self._keep_saved()
        for key, cb in self.keep_fx.items():
            cb.setChecked(key not in fx_off)
        for name, cb in self.keep_shd.items():
            cb.setChecked(name not in shd_off)
        # the VST inserts: the chain as the set has it (the text first:
        # removing writes the empty chain back)
        text = sv("vst/inserts", "")
        for ins in list(self.inserts.items):
            self._vst_remove(ins)
        self.settings.setValue("vst/inserts", text)
        self._vst_restore()
        # the pools
        self.samples_tree.restore()
        self.videos_tree.restore()
        # the live knobs and switches last, over everything above
        self._live_restore()
        self._flush_settings()

    def _reset_settings(self, values_only=False):
        """A confirmation, then: every setting cleared on the way out and
        the app started again (closing writes settings, so the wipe is
        last), or with values_only the values alone, live, the groups in
        KEEP_GROUPS (the sound card, MIDI, the Erae, Link, the video inputs,
        the pools) staying."""
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Warning)
        if values_only:
            ask.setWindowTitle("Forget the values?")
            ask.setText("Forget every saved value and put every knob at its default?")
            ask.setInformativeText("Every knob, tick and menu, the effect settings, the "
                                   "LFOs, the macros, the scenes, the M:C tab, the VST "
                                   "inserts and the takes' settings are forgotten, and the "
                                   "MIDI map goes back to the stock one. The "
                                   "sound card, the MIDI ports, the MIDI out, the "
                                   "Erae, Link, the video inputs, the programs started with "
                                   "Gacha and the ticked samples and videos stay, and so do "
                                   "the files on disk.")
        else:
            ask.setWindowTitle("Forget every saved setting?")
            ask.setText("Forget every saved setting and restart Gacha with its defaults?")
            ask.setInformativeText("Ports, the MIDI map, every knob and tick, the pools, the "
                                   "scenes, the macros, the M:C tab and the window are forgotten. "
                                   "Files on disk (samples, videos, takes, renders, plugins) stay.")
        ask.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        ask.setDefaultButton(QMessageBox.Cancel)
        if ask.exec() != QMessageBox.Yes:
            return
        if values_only:
            self._reset_values()
            return
        self._wipe_settings = "all"
        self.log.appendPlainText("settings: everything forgotten on the way out, restarting")
        self.close()

    def _reset_values(self):
        """The values-only reset, live: every key outside KEEP_GROUPS goes,
        every remembered widget reads its default again (as a set loads),
        the live knobs and switches land on what they were at build, and
        the MIDI map goes back to the stock one (the ports stay)."""
        for key in self.settings.allKeys():
            if key.split("/")[0] not in self.KEEP_GROUPS:
                self.settings.remove(key)
        self.settings.sync()
        self._restore_values()
        self._live_restore(self._live_defaults)
        self._midi_defaults()                   # the map too; the ports stay
        self._live_save(force=True)
        self.settings.sync()
        self.log.appendPlainText("settings: the values forgotten, every knob at its default, "
                                 "the stock MIDI map")

    def _live_clock_rows(self, form):
        """The one BPM: the live clock. It runs the visuals, the racks' delays
        and the section engine whenever no song plays, a generated song takes
        it unless random is ticked, and a song that plays sets it to its own;
        from the box, from taps, or shared with an Ableton Link session."""
        self.live_bpm = QDoubleSpinBox(minimum=40.0, maximum=240.0,
                                       singleStep=1.0, decimals=1, suffix=" bpm")
        self.live_bpm.setValue(self.tempo.bpm)
        self.live_bpm.setToolTip(
            "The tempo: of the visuals, the racks' delays and the section "
            "engine whenever no song plays, and of the next generated song "
            "unless random is ticked. Type it, tap it (T), or share it with "
            "Ableton Link (the button next to it); a song that starts playing "
            "sets it to its own.")
        self.live_bpm.valueChanged.connect(self._live_bpm_edited)
        self.bpm_random = QCheckBox("random")
        self.bpm_random.setChecked(True)
        self.bpm_random.setToolTip(
            "Generate picks a tempo between 60 and 180 for each song. Unticked, "
            "the song is rendered at the BPM shown here (the live clock, or the "
            "Link session's).")
        tap_btn = QPushButton("Tap (T)")
        tap_btn.setToolTip("Tap on the beat, four or more times, the first "
                           "one on the downbeat: the intervals set the tempo")
        tap_btn.clicked.connect(self.tap_tempo)
        down_btn = QPushButton("Downbeat (D)")
        down_btn.setToolTip(
            "Mark the one of the bar: the bar restarts now, tempo kept, so the "
            "bar count (the 8-bar sections, the shaders' iBar, the tint's walk) "
            "lines up with the music. Not sent over Link.")
        down_btn.clicked.connect(self.live_downbeat)
        # one row for the clock: the bpm, random, Link on/off, tap, downbeat
        # and Link's status, small buttons so it all fits
        self.link_on = QPushButton("Link off")
        self.link_on.setCheckable(True)
        self.link_on.setToolTip(
            "Ableton Link: on, the live clock joins the Link session on the "
            "network (Live, Traktor, drum machines...) and takes its bpm; "
            "typing in the box, tapping T or a playing section then changes "
            "the bpm for everyone. Start/stop is shared with the Perform "
            "tab's section: a peer's play starts the current section again, "
            "its stop stops it on the bar, and N / Shift+N here start and "
            "stop the peers. A section started from silence waits for the "
            "session's bar (the beat and meter here show it); alone in the "
            "session, the bar is ours. Remembered.")
        self.link_on.toggled.connect(self._link_toggled)
        self.link_play = QPushButton("▶")      # shows what a press sends
        self.link_play.setToolTip(
            "Play or stop, sent to the Link session: ▶ when the session is "
            "stopped, Live and the other peers start from their bar and, as "
            "for any peer's play, the current section starts again here (none "
            "yet: the log says so); ■ while it plays, the peers stop and the "
            "section here stops on the bar as with Shift+N. Needs Link on.")
        self.link_play.clicked.connect(self._link_press)
        self.link_play.setFixedWidth(28)              # just the icon
        self.link_play.setStyleSheet("padding: 2px 0px;")
        self.link_status = QLabel("off")
        self.link_status.setProperty("role", "sub")
        # the status takes what is left of the row and never widens the pane
        self.link_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # (the peers come first in its text, so a narrow screen loses the
        # transport glyph at the end, never the peers; the beat itself shows
        # on the Link button while it is on)
        for b in (self.link_on, self.link_play, tap_btn, down_btn):
            b.setObjectName("small")
        form.addRow("BPM", self._row([("", self.live_bpm), ("", self.bpm_random),
                                      ("", self.link_on), ("", self.link_play),
                                      ("", tap_btn), ("", down_btn), ("", self.link_status)]))
        if self.link is None:
            self.link_on.setEnabled(False)
            self.link_play.setEnabled(False)
            self.link_status.setText("no aalink")
            self.link_status.setToolTip(f"aalink not installed ({LINK_INSTALL_HINT})")
        else:
            self.link_on.setChecked(self.settings.value("clock/link", False, type=bool))

    def _tab_drums(self):
        form = QFormLayout()
        self.style = QComboBox()                # the music's style: the feel everything plays in
        self.style.addItems(["random", E.FEEL_DEFAULT] + sorted(E.DRUM_STYLES))
        self.style.setToolTip(
            "The style of the whole song or section, not the kit alone: its pattern "
            "family, and with it how the textures loop, where the chops land, how "
            "long the one-shots are, the swing, the fills, the sub (the README's "
            "feel table). "
            "four-floor (a kick on every beat, house), breakbeat (syncopated, the "
            "snare off the grid, lots of ghosts), boom-bap (hip hop's lazy "
            "backbeat), halftime (the snare on beat 3 only, trap hats), dnb "
            "(two-step, the kick on 1 and the and of 3), minimal (a few hits), ukg "
            "(2-step garage, no kick on beat 3, skippy hats), dembow (reggaeton's "
            "boom-ch-boom), one-drop (dub and reggae, everything on beat 3), "
            "footwork (juke, cells of kicks and a sparse clap), clave (afro-latin, "
            "the son clave 3-2 over a bombo kick), idm (irregular), hypnotic "
            "(Rrose's techno: a kick on every beat that never moves, no backbeat "
            "but a soft pulse at a count of 3, 5, 6 or 7 against it, rising or "
            "sinking across the bar, and hats that never stop), drone (a kick on the "
            "one and little else under long stretched textures, short bursts for "
            "chops, swells), glitch (bursts anywhere, crushed, chops and one-shots of "
            "a 16th or less, rolls), dub (steppers: the kick on the beat, the rim on 3, "
            "the skank, dub echoes, everything reversed more often than not), polyrhythm "
            "(counts against the four: the kick the four, the snare 3, 5, 6 or 7 even "
            "hits across the bar, the hats and the ride each on a short cycle of 5 to 11 "
            "16ths drifting across the bars, textures in loops of 3, 5 or 6 bars, chops "
            "at a count of 3, 5 or 7, delays at 3, 5 and 7 16ths, rolls in 3s and 5s), "
            "electro (808: the kick in 3-3-2 figures, a stab on the 8ths), acid (the sub a "
            "16th line with slides, a pitched chop line through the ladder), jungle (the "
            "break re-cut every bar, the reese), gabber (the kick driven, a stab on every "
            "beat, a hoover loop), jersey (the bed-squeak kick, chops in triplets), gqom "
            "(broken and dark, chants on the kick's rests), amapiano (the log drum as a "
            "pitched chop line, a heavy swing), jazz (the ride leads on a triplet swing, "
            "the kick feathered, comping), industrial (sequenced, driven, crushed), bruk "
            "(the snare displaced a 16th), ambient (hardly a beat, long textures, swells), "
            "motorik (the same bar forever), afrobeat (Tony Allen's kit under short guitar "
            "loops, the horn stabs chopped), cumbia (the caja on the offbeat 8ths, the "
            "guacharaca's chk-chk-chk, the kick on 1 and 3, the accordion's chord chopped on "
            "the offbeats). random picks one per song, or per live section; default is "
            "the engine before the styles had a feel (the knobs alone), under whatever "
            "kit the drums box says.")
        self.drum_style = QComboBox()           # the kit's pattern
        self.drum_style.addItems([self.DRUMS_SAME, "random"] + sorted(E.DRUM_STYLES))
        self.drum_style.setToolTip(
            "The kit's pattern alone: where the kick, snare, hats and ride fall on the "
            "grid. same as style plays the style's own kit (the usual); random draws "
            "one per song or section; or any kit under any style, a four-floor kit in "
            "the hypnotic feel, a dnb kit with the dub's echoes and skank.")
        form.addRow("Style", self._row([("", self.style), ("drums", self.drum_style)]))

        self.swing_random = QCheckBox("random (0–0.06)")
        self.swing_random.setChecked(True)
        self.swing_random.setToolTip("A swing drawn per song (or per live section) "
                                     "between none and 0.06 of a step, a light shuffle; "
                                     "untick to set one.")
        self.swing = QDoubleSpinBox(minimum=0.0, maximum=0.5, singleStep=0.01,
                                    decimals=2, value=0.1)
        self.swing.setToolTip("Delay of every offbeat 16th, as a fraction "
                              "of a step. 0.33 = triplet feel.")
        self.swing.setEnabled(False)
        self.swing_random.toggled.connect(
            lambda on: self.swing.setEnabled(not on))
        form.addRow("Swing", self._pair(self.swing, self.swing_random))
        self.humanize = self._prob_spin(0.5, "How much like a person the drums "
                                        "are played. Velocities wobble, "
                                        "downbeats lean in, offbeat 16ths sit "
                                        "back, timing drifts a few ms; soft "
                                        "hits come out duller and shorter, "
                                        "hard hits bite. 0 = machine")
        form.addRow("Humanize", self.humanize)

        self.mutation_chance = self._prob_spin(0.3, "Per bar, chance a drum "
                                               "pattern is mutated")
        self.mutation_amount = self._prob_spin(0.1, "Fraction of steps a "
                                               "mutation touches")
        form.addRow("Mutation", self._row([("chance", self.mutation_chance),
                                           ("amount", self.mutation_amount)]))

        self.glitch_chance = self._prob_spin(0.15, "Per bar, chance of a "
                                             "hihat stutter burst")
        self.break_chance = self._prob_spin(0.25, "Chance a middle section "
                                            "drops to a break")
        form.addRow("Glitch / break", self._row([("hihat", self.glitch_chance),
                                                 ("break", self.break_chance)]))

        self.gain = {}
        for role, val in (("kick", 0.95), ("snare", 0.8),
                          ("hihat", 0.45), ("ohat", 0.4), ("ride", 0.3)):
            self.gain[role] = QDoubleSpinBox(minimum=0.0, maximum=2.0,
                                             singleStep=0.05, decimals=2)
            self.gain[role].setValue(val)
        self.gain["ohat"].setToolTip("Open hihat, carved from the same sample "
                                     "as the closed one. 0 = no open hats")
        for role, what in (("kick", "the kick"), ("snare", "the snare"),
                           ("hihat", "the closed hihat"), ("ride", "the ride")):
            self.gain[role].setToolTip(
                f"Level of {what} carved out of the samples (each hit is a slice of "
                "a sample shaped into that drum), 1 = as carved, 0 = the voice left "
                "out of the pattern. Live, the Perform tab's M buttons mute a voice "
                "without a render.")
        self.kit_listen = QCheckBox("listen")
        self.kit_listen.setChecked(True)
        self.kit_listen.setToolTip(
            "On: every sample is listened to for its onsets and each drum takes the "
            "sample, and the spot in it, that sounds like it: the bassiest hit for the "
            "kick (its lowpass set just over the low peak found), a noisy one around "
            "1 kHz for the snare, the brightest for the hats and the ride; one of the "
            "four best, drawn, so seeds still differ. Off: random samples, each cut at "
            "its loudest transient, which tends to be a mid event, so the kit leans "
            "mid-high. Live, a change re-carves the material's kit at the next section.")
        form.addRow("Samples", self._row([(r, w) for r, w in self.gain.items()]
                                         + [("", self.kit_listen)]))

        # synthesized 909/808-style kit, layered on the same patterns
        self.synth = {}
        for role in ("kick", "snare", "hihat", "ohat", "ride"):
            self.synth[role] = QDoubleSpinBox(minimum=0.0, maximum=2.0,
                                              singleStep=0.05, decimals=2)
            self.synth[role].setValue(0.0)
            self.synth[role].setToolTip(
                f"Synthesized {role}: no sample involved. Plays the same "
                "pattern as the sample voice, so the two layer; set the "
                "sample volume to 0 for a pure drum machine")
        self.synth_style = QComboBox()
        self.synth_style.addItems(SYNTH_STYLES)
        self.synth_style.setToolTip("Flavour of the synth kit. auto follows "
                                    "the drum style: house for four-floor, "
                                    "ukg, minimal, one-drop, boom-bap; techno "
                                    "for halftime, idm, dembow, clave, hypnotic, drone, "
                                    "glitch, polyrhythm, acid, gabber, gqom, industrial, "
                                    "ambient, motorik; house for dub, electro, jersey, "
                                    "amapiano, jazz, bruk, afrobeat, cumbia; dnb for jungle and "
                                    "dnb, breakbeat, footwork. Picking a "
                                    "flavour sets the synth volumes to a mix "
                                    "that suits it; auto leaves them alone")
        self.synth_style.currentTextChanged.connect(self._apply_synth_preset)
        form.addRow("Synth", self._row([(r, w) for r, w in self.synth.items()]
                                       + [("style", self.synth_style)]))

        self.sub_level = self._prob_spin(0.6, "Synth sub under the kick, "
                                         "level relative to the mix. 0 = off")
        self.sub_phaser = self._prob_spin(0.5, "Phaser depth on the left "
                                          "oscillator. 0 = two dry sines")
        self.sub_pan = self._prob_spin(0.3, "Dry oscillator panned right, "
                                       "phased one panned left by this much. "
                                       "Keep low for a mono-safe sub")
        form.addRow("Sub bass", self._row([("level", self.sub_level),
                                           ("phaser", self.sub_phaser),
                                           ("pan", self.sub_pan)]))
        self.sub_chance = self._prob_spin(0.6, "Per bar, chance of a sub note "
                                          "on the bar's first kick")
        self.sub_release = QDoubleSpinBox(minimum=0.1, maximum=6.0,
                                          singleStep=0.1, decimals=1,
                                          suffix=" s")
        self.sub_release.setValue(1.5)
        self.sub_release.setToolTip("Release after a one-beat hold")
        self.sub_follow = QCheckBox("per bar")
        self.sub_follow.setToolTip(
            "Off: every sub note is the section's key note, two bars in ten its "
            "fifth, rolled. On: each bar's note is read off the textures of that "
            "bar, the key note unless the bar has clearly more of the fifth, the "
            "fourth or the relative key (a minor's third, a major's sixth), so the "
            "sub follows a loop that moves. The MIDI out's root notes (T5 and T6 "
            "on a Model:Cycles) play what the sub plays either way.")
        form.addRow("Sub notes", self._row([("chance", self.sub_chance),
                                            ("release", self.sub_release),
                                            ("", self.sub_follow)]))
        hint = QLabel("pitched to each section's key (the Krumhansl profiles on the "
                      "textures' chroma, major or minor), on the first kick of a bar")
        hint.setProperty("role", "sub")
        form.addRow("", hint)
        return form

    def _randomize_drums(self):
        # a concrete style, never "random" nor "default", the kit its own
        self.style.setCurrentIndex(random.randrange(2, self.style.count()))
        self.drum_style.setCurrentText(self.DRUMS_SAME)
        self._shuffle(self.swing_random, self.swing, self.humanize,
                      self.mutation_chance, self.mutation_amount,
                      self.glitch_chance, self.break_chance,
                      self.sub_level, self.sub_phaser, self.sub_pan,
                      self.sub_chance, *self.gain.values(),
                      *self.synth.values(), self.synth_style)
        self.sub_release.setValue(random.choice([0.5, 1.0, 1.5, 2.0, 3.0, 4.0]))

    def _tab_sections(self):
        form = QFormLayout()
        self.intro_style = QComboBox()
        self.intro_style.addItems(["random", "ambient", "sparse", "none", "build",
                                   "drums-first", "reverse-swell", "collage",
                                   "filtered"])
        self.intro_style.setToolTip(
            "How a song opens, and what a live intro section is shaped like: "
            "ambient (textures, the drums often left out), sparse (one voice, one "
            "texture), none (a plain groove from the start), build (the voices stack "
            "up bar by bar), drums-first (the kit alone, no textures), reverse-swell "
            "(a long reversed sample crescendos into the drop), collage (one-shots "
            "scattered like a field recording, no beat), filtered (a lowpass opens "
            "bar by bar, the club door). random picks one.")
        form.addRow("Intro style", self.intro_style)

        self.intro_cap = QCheckBox("cap at")
        self.intro_cap.setToolTip("Songs only: tick to cap the intro at the bars next to "
                                  "it; unticked the intro takes a section length of its "
                                  "own. A live intro is always 8 bars.")
        self.intro_bars = QSpinBox(minimum=0, maximum=8, value=4,
                                   suffix=" bars")
        self.intro_bars.setToolTip("0 = no intro section at all")
        self.intro_bars.setEnabled(False)
        self.intro_cap.toggled.connect(
            lambda on: self.intro_bars.setEnabled(on))
        form.addRow("Intro length", self._pair(self.intro_bars, self.intro_cap))

        self.outro_style = QComboBox()
        self.outro_style.addItems(["random", "none", "hall_wash", "dub_echo",
                                   "tape_stop", "filter_close",
                                   "shimmer_freeze", "bitcrush_collapse",
                                   "codec_rot", "glitch_stutter",
                                   "overdrive_bloom", "smear"])
        self.outro_style.setToolTip("How the song ends: an effect blends in "
                                    "over the last bars and rings out past "
                                    "the end. none = hard stop, loopable")
        form.addRow("Outro style", self.outro_style)

        self.outro_tail_auto = QCheckBox("auto")
        self.outro_tail_auto.setChecked(True)
        self.outro_tail_auto.setToolTip("The ring-out's length from the outro style "
                                        "(2.5 to 7 s); untick to set it. A live outro "
                                        "keeps it inside its 8 bars, 4 bars at most.")
        self.outro_tail = QDoubleSpinBox(minimum=0.5, maximum=12.0,
                                         singleStep=0.5, decimals=1,
                                         suffix=" s")
        self.outro_tail.setValue(4.0)
        self.outro_tail.setEnabled(False)
        self.outro_tail_auto.toggled.connect(
            lambda on: self.outro_tail.setEnabled(not on))
        self.outro_tail.setToolTip("Ring-out appended past the last bar. "
                                   "auto = per style, 2.5 to 7 s")
        form.addRow("Outro tail", self._pair(self.outro_tail,
                                             self.outro_tail_auto))

        self.outro_bars = QDoubleSpinBox(minimum=0.25, maximum=16.0,
                                         singleStep=0.5, decimals=2)
        self.outro_bars.setValue(2.0)
        self.outro_bars.setToolTip("The effect blends in over the last N bars")
        self.outro_wet = self._prob_spin(1.0, "Maximum wetness of the ending "
                                         "effect")
        self.outro_amount = self._prob_spin(0.5, "Per-style primary knob: "
                                            "decay, feedback or crush depth")
        form.addRow("Outro mix", self._row([("bars", self.outro_bars),
                                            ("wet", self.outro_wet),
                                            ("amount", self.outro_amount)]))

        self.section_bars = QLineEdit("4, 4, 8, 8, 16")
        self.section_bars.setValidator(QRegularExpressionValidator(
            QRegularExpression(r"^\s*\d+(\s*,\s*\d+)*\s*,?\s*$")))
        self.section_bars.setToolTip("Bar lengths a section can have, picked "
                                     "at random. Repeat a value to make it "
                                     "more likely.")
        form.addRow("Section lengths", self.section_bars)
        hint = QLabel("comma-separated bars, repeats = weight")
        hint.setProperty("role", "sub")
        form.addRow("", hint)

        self.fade_in = QDoubleSpinBox(minimum=0.0, maximum=10.0,
                                      singleStep=0.1, decimals=2, suffix=" s")
        self.fade_in.setValue(0.3)
        self.fade_in.setToolTip("Songs only: a fade on the whole song's start")
        self.fade_out = QDoubleSpinBox(minimum=0.0, maximum=20.0,
                                       singleStep=0.5, decimals=2, suffix=" s")
        self.fade_out.setValue(0.03)
        self.fade_out.setToolTip("Default 0.03 s is only a click guard so "
                                 "the outro stays loopable in the Arrange tab")
        form.addRow("Fades", self._row([("in", self.fade_in),
                                        ("out", self.fade_out)]))

        self.cymbal_chance = self._prob_spin(0.3, "Per drop: reverse cymbal "
                                             "swell with an opening filter")
        self.repeat_chance = self._prob_spin(0.25, "Per drop: DJ beat-repeat "
                                             "roll on the last bar before it")
        self.gap_chance = self._prob_spin(0.0, "Per drop: half a beat to two "
                                          "beats of silence right before it")
        form.addRow("Drop FX", self._row([("cymbal", self.cymbal_chance),
                                          ("repeat", self.repeat_chance),
                                          ("gap", self.gap_chance)]))
        hint2 = QLabel("chance per drop, 0 = off")
        hint2.setProperty("role", "sub")
        form.addRow("", hint2)
        return form

    def _tab_sections_layers(self):
        """The sections, the drums and the layers & effects on one page, a
        rule between them, one Randomize for all three."""
        forms = (self._tab_sections(), self._tab_drums(), self._tab_layers())
        self._mode_forms.extend(forms)
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 8, 8)
        for i, form in enumerate(forms):
            form.setContentsMargins(8, 8, 8, 8)
            form.setVerticalSpacing(6)
            if i:
                hr = QFrame()
                hr.setFrameShape(QFrame.HLine)
                hr.setStyleSheet("color: rgba(255, 255, 255, 50);")
                outer.addWidget(hr)
            outer.addLayout(form)
        outer.addStretch(1)
        btn = QPushButton("Randomize")
        btn.setToolTip("Random value for every control on this page, within its range")
        btn.clicked.connect(self._randomize_sections)
        btn.clicked.connect(self._randomize_drums)
        btn.clicked.connect(self._randomize_layers)
        legend = QLabel(f"{MODE_SONG} the generated songs only; the rest the live render "
                        "reads at N as well")
        legend.setProperty("role", "sub")
        legend.setToolTip("The mark after a row's name, or after a box's own label when "
                          "the row mixes both.")
        row = QHBoxLayout()
        row.addWidget(legend)
        row.addStretch(1)
        row.addWidget(btn)
        outer.addLayout(row)
        w = QWidget()
        w.setLayout(outer)
        return self._scrolling(w)      # three forms outgrow the pane

    def _mode_mark(self, label):
        """The faint note after a label's text, no taller than the text, and
        what it means as the tip."""
        if label.property("mode_marked"):
            return
        label.setProperty("mode_marked", True)
        label.setTextFormat(Qt.RichText)
        label.setText(f'{html.escape(label.text())}&nbsp;<span style="font-size: 10px; '
                      f'color: rgba(242,233,229,0.3)">{MODE_SONG}</span>')
        label.setToolTip(MODE_TIP)

    @staticmethod
    def _inside_box(w, top, kinds):
        """Whether `w` sits inside another box (the line edit of a spinbox or
        a combo), looking up to `top`."""
        par = w.parentWidget()
        while par is not None:
            if isinstance(par, kinds):            # top itself may be the box
                return True
            if par is top:
                break
            par = par.parentWidget()
        return False

    def _mark_modes(self, forms):
        """The marks on the Sections and Settings pages: the controls only a
        song uses (its structure, its length, its seed, its sample count),
        against what gacha_section reads off the knobs (and the pans and the
        styles the live render takes), which is the rest and goes unmarked.
        A row of song-only boxes is marked once at its name; a row that
        mixes both marks the song boxes' own labels and leaves the name
        bare, a song box with no label of its own getting the tip alone."""
        song = {self.intro_bars, self.intro_cap, self.section_bars, self.fade_in,
                self.fade_out, self.cymbal_chance, self.repeat_chance, self.gap_chance,
                self.break_chance, *self.synth.values(), self.synth_style,
                self.duration, self.seed, self.seed_random, self.num_samples,
                self.all_samples, self.bpm_random}
        kinds = (QAbstractSpinBox, QComboBox, QCheckBox, QLineEdit)
        for form in forms:
            for i in range(form.rowCount()):
                li = form.itemAt(i, QFormLayout.LabelRole)
                fi = form.itemAt(i, QFormLayout.FieldRole)
                if li is None or fi is None or li.widget() is None or fi.widget() is None:
                    continue
                label, field = li.widget(), fi.widget()
                if not isinstance(label, QLabel) or not label.text():
                    continue
                boxes = [w for w in [field, *field.findChildren(QWidget)]
                         if isinstance(w, kinds) and not self._inside_box(w, field, kinds)]
                if not boxes or not any(w in song for w in boxes):
                    continue
                if all(w in song for w in boxes):
                    self._mode_mark(label)
                    continue
                lay = field.layout()
                prev = None
                for j in range(lay.count() if lay is not None else 0):
                    w = lay.itemAt(j).widget()
                    if w in song and isinstance(prev, QLabel):
                        self._mode_mark(prev)
                    elif w in song:
                        w.setToolTip(f"{w.toolTip()}\n\n{MODE_SONG} {MODE_TIP}".strip())
                    if w is not None:
                        prev = w

    def _randomize_sections(self):
        self._shuffle(self.intro_style, self.intro_bars, self.cymbal_chance,
                      self.repeat_chance, self.gap_chance, self.outro_amount)
        # outro: a concrete ending (never "random"/"none"), musical values
        self.outro_style.setCurrentIndex(
            random.randrange(2, self.outro_style.count()))
        self.outro_tail_auto.setChecked(True)
        self.outro_bars.setValue(random.choice([1.0, 2.0, 2.0, 4.0]))
        self.outro_wet.setValue(random.choice([0.7, 0.85, 1.0, 1.0]))
        # fades: round, musical values rather than 3.32 s
        self.fade_in.setValue(random.choice([0.0, 0.3, 0.3, 0.5, 1.0, 2.0]))
        self.fade_out.setValue(random.choice([0.03, 0.03, 2.0, 4.0, 6.0, 8.0]))
        self.intro_cap.setChecked(True)        # keep intros short: 0-8 bars
        pool = [1, 2, 2, 3, 4, 4, 4, 6, 8, 8, 8, 12, 16, 16, 32]
        bars = sorted(random.choice(pool) for _ in range(random.randint(1, 5)))
        self.section_bars.setText(", ".join(map(str, bars)))

    def _tab_layers(self):
        form = QFormLayout()
        self.layers_min = QSpinBox(minimum=0, maximum=8, value=1)
        self.layers_max = QSpinBox(minimum=0, maximum=8, value=3)
        for w in (self.layers_min, self.layers_max):
            w.setToolTip(
                "A texture is a long cut of a sample looped under the drums for the "
                "whole section (the layers stem): maybe reversed, maybe stretched to "
                "whole bars, through a random effect chain, panned, at a level from "
                "the row below. A groove section gets between min and max of them, "
                "drawn at random; a break more, a sparse or build section one, a "
                "dense one max plus one, a heavy one plus two, an insane one plus three, "
                "an overload plus five, some intros none. 0 and 0 = no textures at all.")
        form.addRow("Textures / section",
                    self._row([("min", self.layers_min),
                               ("max", self.layers_max)]))

        self.level_min = self._prob_spin(0.18, "Quietest texture gain")
        self.level_max = self._prob_spin(0.4, "Loudest texture gain")
        form.addRow("Texture level", self._row([("min", self.level_min),
                                                ("max", self.level_max)]))

        self.chop_chance = self._prob_spin(0.6, "Per section, chance of a "
                                           "rhythmic chop layer")
        self.chop_gain = QDoubleSpinBox(minimum=0.0, maximum=2.0,
                                        singleStep=0.05, decimals=2)
        self.chop_gain.setValue(0.4)
        self.chop_gain.setToolTip("Level of the chops: a sample cut into eight slices "
                                  "and replayed on a 16th-note pattern, through one "
                                  "effect chain (the chops stem)")
        form.addRow("Chops", self._row([("chance", self.chop_chance),
                                        ("gain", self.chop_gain)]))

        self.reverse_chance = self._prob_spin(0.35, "Chance a texture plays "
                                              "backwards")
        self.stretch_chance = self._prob_spin(0.3, "Chance a texture is "
                                              "time-stretched to whole bars")
        form.addRow("Reverse / stretch",
                    self._row([("rev", self.reverse_chance),
                               ("stretch", self.stretch_chance)]))

        self.saturation = self._prob_spin(0.5, "Drive of the gain-compensated "
                                          "texture saturator. It never gets "
                                          "louder, only denser. 0 removes it "
                                          "from the effect pool.")
        form.addRow("Saturation", self.saturation)

        self.random_start = QComboBox()
        self.random_start.addItems(RANDOM_START_MODES)
        self.random_start.setToolTip(
            "Where cuts are taken from a sample. off: from its beginning. "
            "one-shots: the leftover one-shot events start at a random point. "
            "all: background textures and collage hits too, so long recordings "
            "with a quiet opening contribute their whole length.")
        form.addRow("Random start", self.random_start)

        self.fx_min = QSpinBox(minimum=1, maximum=9, value=1)
        self.fx_max = QSpinBox(minimum=1, maximum=9, value=3)
        for w in (self.fx_min, self.fx_max):
            w.setToolTip(
                "Every texture, chop layer and one-shot goes through a chain of "
                "effects drawn at random from a pool (a tempo-synced delay, reverb, "
                "chorus, phaser, the saturator, bitcrush, a resonant filter, a pitch "
                "shift): between min and max of them, in a random order. 1 to 1 is "
                "one effect, cleaner; 3 and up is a wash.")
        form.addRow("Effects / chain", self._row([("min", self.fx_min),
                                                  ("max", self.fx_max)]))

        self.pan_drums = self._pan_spin(0.3)
        self.pan_layers = self._pan_spin(0.6)
        self.pan_events = self._pan_spin(0.5)
        self.pan_drums.setToolTip("How far from the centre a drum hit may land, 0 to 1 "
                                  "(the kick stays in the middle; the hat stutter "
                                  "sweeps across): each hit drawn at random within it")
        self.pan_layers.setToolTip("How far from the centre a texture may sit, 0 to 1, "
                                   "drawn at random per texture")
        self.pan_events.setToolTip("How far from the centre the one-shots, the chops "
                                   "and the collage hits may land, 0 to 1")
        form.addRow("Pan", self._row([("drums", self.pan_drums),
                                      ("layers", self.pan_layers),
                                      ("events", self.pan_events)]))
        return form

    def _randomize_layers(self):
        self._shuffle(self.layers_min, self.layers_max,
                      self.level_min, self.level_max,
                      self.chop_chance, self.chop_gain,
                      self.reverse_chance, self.stretch_chance,
                      self.random_start,
                      self.saturation, self.fx_min, self.fx_max,
                      self.pan_drums, self.pan_layers, self.pan_events)
        self._order(self.layers_min, self.layers_max)
        self._order(self.level_min, self.level_max)
        self._order(self.fx_min, self.fx_max)

    # ---------- mixer tab ----------
    @staticmethod
    def _scrolling(widget):
        """A page that scrolls when the pane is narrower than its content."""
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.NoFrame)
        area.setWidget(widget)
        return area

    def _build_mixer(self):
        self.mixer_renders = QListWidget()
        self.mixer_renders.currentItemChanged.connect(self._mixer_load_sections)
        self.mixer_sections = QListWidget()
        self.mixer_sections.itemDoubleClicked.connect(self._audition_section)
        self.arrangement = QListWidget()
        self.arrangement.itemDoubleClicked.connect(self._audition_section)

        add_btn = QPushButton("Add to final →")
        add_btn.setToolTip("The selected section of the render on the left onto the "
                           "end of the final arrangement; sections from different "
                           "renders can be mixed, and one added as often as wanted")
        add_btn.clicked.connect(self._arr_add)
        up_btn = QPushButton("↑")
        up_btn.setToolTip("Move the selected section of the final one place earlier")
        up_btn.clicked.connect(lambda: self._arr_move(-1))
        down_btn = QPushButton("↓")
        down_btn.setToolTip("Move the selected section of the final one place later")
        down_btn.clicked.connect(lambda: self._arr_move(1))
        del_btn = QPushButton("Remove")
        del_btn.setToolTip("Take the selected section out of the final arrangement")
        del_btn.clicked.connect(self._arr_remove)
        clear_btn = QPushButton("Clear")
        clear_btn.setToolTip("Empty the final arrangement")
        clear_btn.clicked.connect(self.arrangement.clear)
        render_btn = QPushButton("Render final")
        render_btn.setToolTip("Write the arrangement as one stitched track, the "
                              "sections joined with seamless crossfades, listed with "
                              "the renders")
        render_btn.setMinimumHeight(32)
        render_btn.clicked.connect(self._render_final)

        col1 = QVBoxLayout()
        col1.addWidget(QLabel("Renders (with section data)"))
        col1.addWidget(self.mixer_renders)

        col2 = QVBoxLayout()
        col2.addWidget(QLabel("Sections — double-click to listen"))
        col2.addWidget(self.mixer_sections)
        col2.addWidget(add_btn)

        arr_btns = QHBoxLayout()
        for b in (up_btn, down_btn, del_btn, clear_btn):
            arr_btns.addWidget(b)
        col3 = QVBoxLayout()
        col3.addWidget(QLabel("Final arrangement"))
        col3.addWidget(self.arrangement)
        col3.addLayout(arr_btns)
        col3.addWidget(render_btn)

        lay = QHBoxLayout()
        for col in (col1, col2, col3):
            lay.addLayout(col, stretch=1)
        w = QWidget()
        w.setLayout(lay)
        return w

    def _mixer_load_sections(self, item, _prev=None):
        self.mixer_sections.clear()
        if not item:
            return
        wav = Path(item.data(Qt.UserRole))
        try:
            meta = json.loads(wav.with_suffix(".json").read_text())
        except Exception:
            return
        for s in meta["sections"]:
            label = (f"sec{s['i']} · {s['kind']} · {s['bars']} bars · "
                     f"{self._fmt(s['start_sec'] * 1000)}–"
                     f"{self._fmt(s['end_sec'] * 1000)}")
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, {"wav": str(wav), "label": label,
                                     "name": wav.stem, "bpm": meta["bpm"],
                                     "start": s["start_sec"],
                                     "end": s["end_sec"]})
            self.mixer_sections.addItem(it)

    def _audition_section(self, item):
        d = item.data(Qt.UserRole)
        self._segment = (int(d["start"] * 1000), int(d["end"] * 1000))
        self._load_sections(d["wav"])
        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(d["wav"]))
        self.player.play()          # seek happens once media is loaded
        self.now_playing.setText(f"{Path(d['wav']).name} [{d['label']}]")

    def _arr_add(self):
        item = self.mixer_sections.currentItem()
        if not item:
            return
        d = item.data(Qt.UserRole)
        it = QListWidgetItem(f"{d['name']} ({d['bpm']} BPM) · {d['label']}")
        it.setData(Qt.UserRole, d)
        self.arrangement.addItem(it)

    def _arr_remove(self):
        row = self.arrangement.currentRow()
        if row >= 0:
            self.arrangement.takeItem(row)

    def _arr_move(self, delta):
        row = self.arrangement.currentRow()
        new = row + delta
        if row < 0 or not (0 <= new < self.arrangement.count()):
            return
        item = self.arrangement.takeItem(row)
        self.arrangement.insertItem(new, item)
        self.arrangement.setCurrentRow(new)

    def _render_final(self):
        n = self.arrangement.count()
        if n == 0:
            self.log.appendPlainText("arrange: arrangement is empty")
            return
        sr = 44100
        fade = int(0.03 * sr)       # 30 ms equal-power crossfade at each seam
        parts = []
        for i in range(n):
            d = self.arrangement.item(i).data(Qt.UserRole)
            audio, _ = sf.read(d["wav"], dtype="float32", always_2d=True,
                               start=int(d["start"] * sr),
                               stop=int(d["end"] * sr))
            parts.append(audio)
        out = parts[0]
        f_in = np.sqrt(np.linspace(0, 1, fade))[:, None]
        for p in parts[1:]:
            k = min(fade, len(out), len(p))
            out[-k:] *= f_in[fade - k:][::-1]
            p = p.copy()
            p[:k] *= f_in[:k]
            merged = np.vstack([out[:-k], out[-k:] + p[:k], p[k:]])
            out = merged
        peak = np.abs(out).max()
        if peak > 0:
            out = out / peak * 0.95
        OUT_DIR.mkdir(exist_ok=True)
        path = OUT_DIR / f"final_{time.strftime('%Y%m%d_%H%M%S')}.wav"
        sf.write(path, out, sr, subtype="PCM_16")
        self.log.appendPlainText(
            f"✔ final mix: {path.name} ({len(out)/sr:.1f}s, {n} sections)")
        self.refresh_lists()
        self._segment = None
        self._load_sections(path)
        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.player.play()
        self.now_playing.setText(path.name)

    # ---------- the recordings tab ----------
    def _build_recordings(self):
        """The Recordings tab of the lists pane: the performances recorded
        with Ctrl+R (recordings/, gacha_showrec), the newest first, to
        listen to again on the player bar. A recording plays round the mix
        (AppPlayer.setRecording): its master as it was recorded, or its
        buses, whatever the racks are at. Under the list, the parts to
        hear, then the selected recording's sections (its meta.json) and
        the glitches heard while it was made (logs/glitches.log), to jump
        to. The folder is read on a thread, the first time the tab is
        shown and at every Refresh after."""
        self._recs = {}                             # folder name -> its row of gacha_showrec.listing()
        self._rec_glitches = {}                     # folder name -> the glitches heard in it
        self._recs_seen = False                     # the tab was shown once: the folder is read
        self._recs_asked = 0                        # the readings asked for
        self._recs_select = None                    # a folder name to select when the list comes
        self._rec_marks_of = None                   # the folder name the marks list shows
        self._rec_sec_rows = []                     # ...its sections: (ms, the list's row)
        self._rec_sec_now = -1                      # ...and the one the playhead is in
        self._rec_bold = None                       # the folder name of the row in bold (it plays)
        self._rec_starved = 0                       # the engine's late reads already said
        self.recs_listed.connect(self._recs_fill)
        master, buses = gacha_showrec.MASTER, gacha_showrec.BUSES
        tree = self.recs_tree = QTreeWidget()
        tree.setColumnCount(4)
        tree.setHeaderLabels(["recorded", "length", "sections", "glitches"])
        tree.setRootIsDecorated(False)
        tree.setUniformRowHeights(True)
        tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        hdr = tree.header()
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(20)
        hdr.setStyleSheet("font-size: 12px;")       # its words small, the counts' columns narrow:
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)    # the date has the pane's width
        for col, w in ((1, 50), (2, 52), (3, 50)):
            hdr.setSectionResizeMode(col, QHeaderView.Fixed)
            hdr.resizeSection(col, w)
        tree.setToolTip(
            "The performances recorded with Ctrl+R (the folders of recordings/), the newest "
            "first. Double-click one to listen to it on the player bar below: it plays "
            "round the mix, after the racks, the inserts and the limiter, under the Vol "
            "slider alone, so it sounds as it was recorded whatever the knobs are at now, "
            "and what else plays is simply added. Nothing moves the picture, the tempo or "
            "the MIDI out. Not while a performance is being recorded. Several rows can be "
            "selected (Ctrl, Shift) to delete them; a right-click has the menu.")
        tree.itemDoubleClicked.connect(lambda it, _col: self._rec_play(it.data(0, Qt.UserRole)))
        tree.currentItemChanged.connect(lambda cur, _prev: self._rec_marks_fill(cur))
        tree.setContextMenuPolicy(Qt.CustomContextMenu)
        tree.customContextMenuRequested.connect(self._rec_menu)
        self.rec_parts = {}
        for part in gacha_showrec.PARTS:
            b = QPushButton(part)
            b.setCheckable(True)
            b.setChecked(part == master)
            if part == master:
                b.setObjectName("small")
                b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                b.setMinimumWidth(72)               # (lit, its word is in bold: wider than its hint)
            else:                                   # six in a row of the pane: tight, and they
                b.setObjectName("part")             # give way before the pane does
                b.setMinimumWidth(1)
            if part == master:
                b.setToolTip("Listen to the master: master.wav, the output as the room heard "
                             "it, sample for sample at a Vol of 100")
            else:
                b.setToolTip(f"Listen to the {part} bus instead of the master ({part}.flac): "
                             "as it was recorded, after its rack and its F key, before the "
                             "freeze, the inserts, the volume and the limiter. Several lit "
                             "are summed (all six: the show before its master chain); where "
                             "the sum would pass full scale it is turned down, not clipped. "
                             "With none lit, the master again. A change while it plays is "
                             "heard at once, from the same place.")
            b.clicked.connect(lambda _on, p=part: self._rec_part_clicked(p))
            self.rec_parts[part] = b
        open_btn = QPushButton("Open folder")
        open_btn.setObjectName("small")
        open_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        open_btn.setToolTip("The selected recording's folder in the file manager (its master, "
                            "its buses, midi.mid, meta.json); recordings/ itself with none "
                            "selected")
        open_btn.clicked.connect(self._rec_open_folder)
        del_btn = QPushButton("Delete\u2026")
        del_btn.setObjectName("small")
        del_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        del_btn.setToolTip("Move the selected recordings, each its whole folder, to the bin, "
                           "after a question")
        del_btn.clicked.connect(self._rec_delete)
        rowa = QHBoxLayout()
        rowa.setContentsMargins(0, 4, 0, 0)
        rowa.setSpacing(6)
        rowa.addWidget(self.rec_parts[master])
        rowa.addStretch(1)
        rowa.addWidget(open_btn)
        rowa.addWidget(del_btn)
        rowb = QHBoxLayout()
        rowb.setContentsMargins(0, 0, 0, 4)
        rowb.setSpacing(2)
        for part in buses:                          # each as wide as its word, the row's spare
            rowb.addWidget(self.rec_parts[part])    # width shared out
        self.rec_marks = QListWidget()
        self.rec_marks.setToolTip(
            "The selected recording's sections, each where it landed, and in red the "
            "glitches the loop watch heard while it was recorded (logs/glitches.log). "
            "Double-click to listen from there: a section from its first beat, a glitch "
            "from 3 seconds before (the log has its place to the second, noted a moment "
            "after it). The section the playhead is in is in bold.")
        self.rec_marks.itemDoubleClicked.connect(self._rec_mark_jump)
        marks_lbl = QLabel("Sections and glitches: double-click to listen")
        marks_lbl.setProperty("role", "sub")
        marks_lbl.setMinimumWidth(1)
        self.recs_status = QLabel("")
        self.recs_status.setProperty("role", "sub")
        self.recs_status.setMinimumWidth(1)
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addWidget(tree, stretch=3)
        box.addLayout(rowa)
        box.addLayout(rowb)
        box.addWidget(marks_lbl)
        box.addWidget(self.rec_marks, stretch=2)
        box.addWidget(self.recs_status)
        self.recs_page = QWidget()
        self.recs_page.setLayout(box)
        return self.recs_page

    def _recs_open(self):
        """The Recordings tab shown: the first time, the folder is read."""
        if not self._recs_seen:
            self._recs_seen = True
            self._recs_refresh()

    def _recs_refresh(self, select=None):
        """The recordings folder and the glitch log read again, on a thread
        (a folder the disk has not seen for a while takes it half a second,
        and the picture must not wait for it); the list follows when they
        are (_recs_fill). Before the tab was ever shown nothing is read:
        it will be then. `select`: a folder name to select in the list."""
        if select:
            self._recs_select = select
        if not self._recs_seen:
            return
        self._recs_asked += 1
        n = self._recs_asked
        skip = (self._show_rec["folder"].name,) if self._show_rec is not None else ()
        base, log = RECORDINGS_DIR, LOGS_DIR / "glitches.log"
        self.recs_status.setText("reading\u2026")

        def work():                                  # nothing of Qt here but the signal
            try:
                res = (n, gacha_showrec.listing(base, skip), gacha_showrec.glitch_marks(log), None)
            except Exception as e:                   # noqa: BLE001 - said in the tab
                res = (n, [], {}, str(e) or type(e).__name__)
            try:
                self.recs_listed.emit(res)
            except RuntimeError:                     # the window closed meanwhile
                pass
        threading.Thread(target=work, name="gacha-recordings", daemon=True).start()

    @staticmethod
    def _size_text(n):
        return f"{n / 2 ** 30:.1f} GB" if n >= 2 ** 30 else f"{n / 2 ** 20:.0f} MB"

    @staticmethod
    def _rec_when(when):
        """A recording's date and time as the list and the player bar say
        it, in the width they have: without the year when it is this one."""
        return when[5:] if when.startswith(time.strftime("%Y-")) else when

    @staticmethod
    def _rec_long(seconds):
        s = int(seconds)
        if s >= 3600:
            return f"{s // 3600} h {s % 3600 // 60:02d}"
        return f"{s // 60} min" if s >= 60 else f"{s} s"

    def _recs_fill(self, res):
        """The list from a reading of the folder: the row that was the
        current one stays so (or the one asked for), the selection too."""
        n, rows, glitches, err = res
        if n != self._recs_asked:
            return                                   # a later reading is on its way
        tree = self.recs_tree
        cur = tree.currentItem()
        keep = self._recs_select or (cur.data(0, Qt.UserRole) if cur is not None else None)
        self._recs_select = None
        chosen = {it.data(0, Qt.UserRole) for it in tree.selectedItems()}
        self._recs = {r["name"]: r for r in rows}
        self._rec_glitches = glitches
        self._rec_bold = None
        red = QBrush(QColor(255, 120, 90))
        right = Qt.AlignRight | Qt.AlignVCenter
        tree.blockSignals(True)
        tree.clear()
        for r in rows:
            g = len(glitches.get(r["name"], ()))
            it = QTreeWidgetItem([self._rec_when(r["when"]), self._fmt(r["seconds"] * 1000.0),
                                  str(len(r["sections"])) if r["sections"] else "",
                                  str(g) if g else ""])
            it.setData(0, Qt.UserRole, r["name"])
            tip = (f"{r['folder']}\n"
                   f"{', '.join(gacha_showrec.part_file(p) for p in r['parts'])}  \u00b7  "
                   f"{self._size_text(r['size'])}"
                   + (f"  \u00b7  {r['bpm']:g} bpm" if isinstance(r["bpm"], (int, float)) else ""))
            if not r["whole"]:
                tip += ("\nIt was not stopped (no meta.json): no sections, and its length is "
                        "read from the file")
            if r["clipped"]:
                tip += (f"\n{r['clipped']} samples passed full scale in the buses and are "
                        "clipped in their files (the master had its limiter)")
            if r["error"]:
                tip += f"\nWhile it recorded: {r['error']}"
            if g:
                tip += f"\n{g} glitch{'es' if g > 1 else ''} heard while it was recorded"
            for col in range(4):
                it.setToolTip(col, tip)
                if col:
                    it.setTextAlignment(col, right)
            if g:
                it.setForeground(3, red)
            tree.addTopLevelItem(it)
            if r["name"] == keep:
                tree.setCurrentItem(it)
            elif r["name"] in chosen:
                it.setSelected(True)
        tree.blockSignals(False)
        self._rec_marks_fill(tree.currentItem())
        self._rec_faces()
        if err:
            self.recs_status.setText(f"recordings/ could not be read: {err}")
        elif not rows:
            self.recs_status.setText("no recording yet: Ctrl+R, or record performance on "
                                     "the Perform tab, makes one")
        else:
            self.recs_status.setText(
                f"{len(rows)} recording{'s' if len(rows) > 1 else ''}  \u00b7  "
                f"{self._size_text(sum(r['size'] for r in rows))}  \u00b7  "
                f"{self._rec_long(sum(r['seconds'] for r in rows))}")

    def _rec_marks_fill(self, item):
        """The marks list: the sections and the glitches of the recording
        in `item` (a row of the list), in the order of their times."""
        lst = self.rec_marks
        lst.clear()
        self._rec_sec_rows, self._rec_sec_now = [], -1
        name = item.data(0, Qt.UserRole) if item is not None else None
        self._rec_marks_of = name
        r = self._recs.get(name)
        if r is None:
            return
        rows = [(t, 0, what, None) for t, what in r["sections"]]
        heard = {}                                   # the glitches, those of one second as one
        for t, cause, around in self._rec_glitches.get(name, ()):
            g = heard.setdefault(int(t), [0, "", ""])
            g[0] += 1
            g[1], g[2] = g[1] or cause, g[2] or around
        rows += [(float(t), 1, None, g) for t, g in heard.items()]
        red = QBrush(QColor(255, 120, 90))
        for t, kind, what, g in sorted(rows, key=lambda x: (x[0], x[1])):
            if kind == 0:
                it = QListWidgetItem(f"{self._fmt(t * 1000.0)}  {what}")
                it.setData(Qt.UserRole, (name, int(t * 1000.0)))
                self._rec_sec_rows.append((int(t * 1000.0), lst.count()))
            else:
                it = QListWidgetItem(f"{self._fmt(t * 1000.0)}  glitch"
                                     + (f" \u00d7{g[0]}" if g[0] > 1 else "")
                                     + (f" ({g[1]})" if g[1] else ""))
                it.setData(Qt.UserRole, (name, int(max(0.0, t - 3.0) * 1000.0)))
                it.setForeground(red)
                it.setToolTip((f"around it: {g[2]}\n" if g[2] else "")
                              + "A double-click listens from 3 s before it. The whole line "
                                "is in logs/glitches.log.")
            lst.addItem(it)
        if self.player.replaying:
            self._rec_at(self.player.position())

    def _rec_at(self, pos):
        """The section the playhead is in, bold in the marks list, when the
        list shows the recording that plays."""
        rows, rec = self._rec_sec_rows, self.player.recording
        if not rows or rec is None or Path(rec[0]).name != self._rec_marks_of:
            now = -1
        else:
            now = bisect.bisect_right([ms for ms, _row in rows], pos) - 1
        if now == self._rec_sec_now:
            return
        for k, bold in ((self._rec_sec_now, False), (now, True)):
            it = self.rec_marks.item(rows[k][1]) if 0 <= k < len(rows) else None
            if it is not None:
                f = it.font()
                f.setBold(bold)
                it.setFont(f)
        self._rec_sec_now = now

    def _rec_parts(self):
        """The parts to hear, as the buttons say: the master, or the lit buses."""
        b = self.rec_parts
        if b[gacha_showrec.MASTER].isChecked():
            return (gacha_showrec.MASTER,)
        return tuple(p for p in gacha_showrec.BUSES if b[p].isChecked()) or (gacha_showrec.MASTER,)

    def _rec_part_clicked(self, part):
        """A part's button: the master is alone or out (a click on it puts
        every bus out; with no bus lit it comes back), and the recording
        that plays follows at once, from where it is."""
        b, master, buses = self.rec_parts, gacha_showrec.MASTER, gacha_showrec.BUSES
        if part == master:
            for p in buses:
                b[p].setChecked(False)
            b[master].setChecked(True)
        else:
            b[master].setChecked(not any(b[p].isChecked() for p in buses))
        if self.player.replaying:
            parts = self._rec_parts()
            self.player.setParts(parts)
            self._rec_note_qt(parts)
            self._rec_faces()

    def _rec_note_qt(self, parts):
        if len(parts) > 1 and not self.player.on_stream:
            self.log.appendPlainText("recordings: buses are summed by the audio stream, which is "
                                     f"not open (Settings tab): {parts[0]} plays alone")

    def _rec_blocked(self):
        """True, with a line in the log, while the performance is being
        recorded: nothing but the performance is on the outputs then."""
        if self._show_rec is None:
            return False
        self.log.appendPlainText("recordings: not while the performance is being recorded "
                                 "(Ctrl+R stops it)")
        return True

    def _rec_play(self, name, ms=0):
        """Listen to the recording in the folder `name` of recordings/,
        from `ms`: the parts the buttons say, on the player bar."""
        r = self._recs.get(name)
        if r is None or self._rec_blocked():
            return
        parts = self._rec_parts()
        self._song_let_go()
        self.player.stop()
        self.player.setRecording(str(r["folder"]), parts, int(ms))
        self.player.play()
        self._rec_starved = 0
        self._rec_note_qt(parts)
        self._rec_faces()

    def _rec_faces(self):
        """The recording the player holds: its row in bold, its name and
        its parts over the player bar."""
        rec = self.player.recording
        name = Path(rec[0]).name if rec is not None else None
        if name != self._rec_bold:
            tree = self.recs_tree
            for i in range(tree.topLevelItemCount()):
                it = tree.topLevelItem(i)
                on = it.data(0, Qt.UserRole) == name
                f = it.font(0)
                if f.bold() != on:
                    f.setBold(on)
                    it.setFont(0, f)
            self._rec_bold = name
        if rec is not None:
            r = self._recs.get(name)
            parts = rec[1]
            self.now_playing.setText(
                f"{self._rec_when(r['when']) if r else name} ["
                + (" + ".join(parts) if len(parts) < 3 else f"{len(parts)} buses") + "]")

    def _rec_mark_jump(self, item):
        """A section or a glitch double-clicked: listen from there."""
        d = item.data(Qt.UserRole)
        if not d:
            return
        name, ms = d
        rec = self.player.recording
        if rec is None or Path(rec[0]).name != name:
            self._rec_play(name, ms)
        elif not self._rec_blocked():
            self.player.setPosition(ms)
            if self.player.playbackState() != QMediaPlayer.PlayingState:
                self.player.play()

    def _rec_open_folder(self):
        it = self.recs_tree.currentItem()
        r = self._recs.get(it.data(0, Qt.UserRole)) if it is not None else None
        target = Path(r["folder"]) if r else RECORDINGS_DIR
        if target.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
        else:
            self.log.appendPlainText(f"recordings: {target} is not there")

    def _rec_menu(self, pos):
        it = self.recs_tree.itemAt(pos)
        if it is None:
            return
        n = len(self.recs_tree.selectedItems())
        menu = QMenu(self.recs_tree)
        listen = menu.addAction("Listen")
        folder = menu.addAction("Open its folder")
        menu.addSeparator()
        delete = menu.addAction("Delete\u2026" if n <= 1 else f"Delete the {n} selected\u2026")
        act = menu.exec(self.recs_tree.viewport().mapToGlobal(pos))
        if act is listen:
            self._rec_play(it.data(0, Qt.UserRole))
        elif act is folder:
            self.recs_tree.setCurrentItem(it)
            self._rec_open_folder()
        elif act is delete:
            self._rec_delete()

    def _rec_delete(self):
        """The selected recordings to the bin, after a question; one that
        the player holds is let go of first (the engine has its files
        open). Where the bin will not take a folder, a second question
        before it is deleted for good."""
        rows = [self._recs[n] for n in (it.data(0, Qt.UserRole) for it in self.recs_tree.selectedItems())
                if n in self._recs]
        if not rows:
            return
        one = len(rows) == 1
        size = self._size_text(sum(r["size"] for r in rows))
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Warning)
        ask.setWindowTitle("Delete the recording?" if one else "Delete the recordings?")
        ask.setText(f"Move the recording of {rows[0]['when']} to the bin?" if one
                    else f"Move {len(rows)} recordings to the bin?")
        ask.setInformativeText(
            (f"Its folder, {size}" if one else f"Their folders, {size} in all")
            + ": the master, the buses, the MIDI file and the sections. "
            + ("It" if one else "They") + " can be taken back out of the bin.")
        ask.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        ask.setDefaultButton(QMessageBox.Cancel)
        if ask.exec() != QMessageBox.Yes:
            return
        left = []
        for r in rows:
            held = self.player.recording
            if held is not None and Path(held[0]) == Path(r["folder"]):
                try:
                    self.player.closeRecording()     # its files closed in the engine
                except RuntimeError as e:            # the engine did not answer
                    self.log.appendPlainText(f"recordings: {e}")
                self.now_playing.setText("\u2014")
            if not QFile.moveToTrash(str(r["folder"])):
                left.append(r)
        gone = len(rows) - len(left)
        if gone:
            self.log.appendPlainText(f"recordings: {gone} moved to the bin")
        if left:
            ask = QMessageBox(self)
            ask.setIcon(QMessageBox.Warning)
            ask.setWindowTitle("Delete for good?")
            ask.setText(f"{len(left)} could not be moved to the bin. Delete "
                        + ("it" if len(left) == 1 else "them") + " for good?")
            ask.setInformativeText("No bin on that disk, or a file of it is open in another "
                                   "program. Deleted this way nothing brings "
                                   + ("it" if len(left) == 1 else "them") + " back: "
                                   + ", ".join(r["name"] for r in left[:6])
                                   + ("\u2026" if len(left) > 6 else ""))
            ask.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
            ask.setDefaultButton(QMessageBox.Cancel)
            if ask.exec() == QMessageBox.Yes:
                for r in left:
                    try:
                        shutil.rmtree(r["folder"])
                        self.log.appendPlainText(f"recordings: {r['name']} deleted")
                    except OSError as e:
                        self.log.appendPlainText(f"recordings: {r['name']} not deleted: {e}")
        self._recs_refresh()

    # ---------- small ui helpers ----------
    @staticmethod
    def _pair(widget, check):
        box = QHBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(widget)
        box.addWidget(check)
        w = QWidget()
        w.setLayout(box)
        return w

    @staticmethod
    def _row(pairs):
        """Several labelled widgets side by side: [("kick", spin), ...]."""
        box = QHBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        for i, (name, widget) in enumerate(pairs):
            if i:
                box.addSpacing(6)
            if len(pairs) >= 3 and isinstance(widget, QAbstractSpinBox):
                # crowded rows: drop the arrows, keep typing / wheel / keys
                widget.setButtonSymbols(QAbstractSpinBox.NoButtons)
            if name:                     # no empty label, it would pad the widget
                lbl = QLabel(name)
                lbl.setProperty("role", "sub")
                box.addWidget(lbl)
            box.addWidget(widget, stretch=1)
        w = QWidget()
        w.setLayout(box)
        return w

    @staticmethod
    def _io_row(items):
        """A row of the live I/O with its widgets at their own widths: a
        text is a small label, a widget itself, (widget, n) takes n shares
        of the spare width."""
        box = QHBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        for it in items:
            if isinstance(it, str):
                lbl = QLabel(it)
                lbl.setProperty("role", "sub")
                box.addWidget(lbl)
            elif isinstance(it, tuple):
                box.addWidget(it[0], stretch=it[1])
            else:
                box.addWidget(it)
        w = QWidget()
        w.setLayout(box)
        return w

    # a key named at the end of a button's or a tick's text: "(N)", "(Shift+G)",
    # "(F11)", "(/)"; a range like "(0-0.06)" is not one
    KEY_IN_TEXT = re.compile(r"^(.*\S) \(((?:Shift\+|Ctrl\+|Alt\+)*(?:F\d{1,2}|[A-Z]|[-=,./;'\[\]\\`]))\)$")

    def _keys_into_tips(self):
        """The keyboard shortcut off every button's and tick's text and into
        its tooltip, as a last line, so the faces stay short. The texts set
        later (record / stop, next section) are written without one."""
        for w in [*self.findChildren(QPushButton), *self.findChildren(QCheckBox)]:
            m = self.KEY_IN_TEXT.match(w.text())
            if m is None:
                continue
            text, key = m.groups()
            w.setText(text)
            tip = w.toolTip().rstrip()
            w.setToolTip(f"{tip}\n\nKey: {key}" if tip else f"Key: {key}")

    @staticmethod
    def _info(text):
        """A hint as an info panel: a faint circled i, the text wrapped
        beside it, in a soft box with a little padding."""
        panel = QFrame()
        panel.setObjectName("info")
        box = QHBoxLayout(panel)
        box.setContentsMargins(10, 6, 10, 6)
        box.setSpacing(8)
        icon = QLabel("\u24d8")
        icon.setObjectName("info_icon")
        body = QLabel(text)
        body.setProperty("role", "sub")
        body.setWordWrap(True)
        box.addWidget(icon, alignment=Qt.AlignTop)
        box.addWidget(body, stretch=1)
        return panel

    @staticmethod
    def _wrap(form, randomize=None):
        """Form in a tab page; optional randomize callback gets a button
        pinned to the bottom-right corner."""
        form.setContentsMargins(8, 8, 8, 8)
        form.setVerticalSpacing(6)
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 8, 8)
        outer.addLayout(form)
        outer.addStretch(1)
        if randomize is not None:
            btn = QPushButton("Randomize")
            btn.setToolTip("Random value for every control on this tab, "
                           "within its range")
            btn.clicked.connect(randomize)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(btn)
            outer.addLayout(row)
        w = QWidget()
        w.setLayout(outer)
        return w

    @staticmethod
    def _shuffle(*widgets):
        """Random value for each widget, respecting its own range."""
        for w in widgets:
            if isinstance(w, QDoubleSpinBox):
                w.setValue(round(random.uniform(w.minimum(), w.maximum()),
                                 w.decimals()))
            elif isinstance(w, QSpinBox):
                w.setValue(random.randint(w.minimum(), w.maximum()))
            elif isinstance(w, QComboBox):
                w.setCurrentIndex(random.randrange(w.count()))
            elif isinstance(w, QCheckBox):
                w.setChecked(random.random() < 0.5)

    @staticmethod
    def _order(lo, hi):
        """Keep a min/max spinbox pair sorted."""
        if lo.value() > hi.value():
            a, b = lo.value(), hi.value()
            lo.setValue(b)
            hi.setValue(a)

    @staticmethod
    def _pan_spin(val):
        s = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.1)
        s.setValue(val)
        return s

    @staticmethod
    def _prob_spin(val, tip=""):
        s = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.05,
                           decimals=2)
        s.setValue(val)
        if tip:
            s.setToolTip(tip)
        return s

    # synth volumes that suit each flavour: house rides the open hat, techno
    # is kick first, drum and bass is a snare music
    SYNTH_PRESETS = {
        "house": {"kick": 0.9, "snare": 0.55, "hihat": 0.35, "ohat": 0.45, "ride": 0.15},
        "techno": {"kick": 1.0, "snare": 0.4, "hihat": 0.45, "ohat": 0.3, "ride": 0.1},
        "dnb": {"kick": 0.8, "snare": 0.85, "hihat": 0.4, "ohat": 0.25, "ride": 0.2},
    }

    def _apply_synth_preset(self, style):
        for role, val in self.SYNTH_PRESETS.get(style, {}).items():
            self.synth[role].setValue(val)

    # ---------- generation ----------
    def _knobs_dict(self):
        """The Generate tab's knobs as the engine's dict (songs and live
        sections read the same values)."""
        knobs = {"humanize": self.humanize.value(),
                 "outro_bars": self.outro_bars.value(),
                 "outro_wet": self.outro_wet.value(),
                 "outro_amount": self.outro_amount.value(),
                 "mutation_chance": self.mutation_chance.value(),
                 "mutation_amount": self.mutation_amount.value(),
                 "glitch_chance": self.glitch_chance.value(),
                 "break_chance": self.break_chance.value(),
                 "fade_in": self.fade_in.value(),
                 "fade_out": self.fade_out.value(),
                 "cymbal_chance": self.cymbal_chance.value(),
                 "repeat_chance": self.repeat_chance.value(),
                 "gap_chance": self.gap_chance.value(),
                 "layers_min": self.layers_min.value(),
                 "layers_max": self.layers_max.value(),
                 "layer_level_min": self.level_min.value(),
                 "layer_level_max": self.level_max.value(),
                 "chop_chance": self.chop_chance.value(),
                 "chop_gain": self.chop_gain.value(),
                 "fx_min": self.fx_min.value(),
                 "fx_max": self.fx_max.value(),
                 "reverse_chance": self.reverse_chance.value(),
                 "stretch_chance": self.stretch_chance.value(),
                 "saturation": self.saturation.value(),
                 "random_start": self.random_start.currentText(),
                 "sub_level": self.sub_level.value(),
                 "sub_phaser": self.sub_phaser.value(),
                 "sub_pan": self.sub_pan.value(),
                 "sub_chance": self.sub_chance.value(),
                 "sub_release": self.sub_release.value(),
                 "sub_follow": self.sub_follow.isChecked(),
                 "kit_listen": self.kit_listen.isChecked()}
        for role, w in self.gain.items():
            knobs[f"gain_{role}"] = w.value()
        for role, w in self.synth.items():
            knobs[f"synth_{role}"] = w.value()
        knobs["synth_style"] = self.synth_style.currentText()
        if not self.swing_random.isChecked():
            knobs["swing"] = self.swing.value()
        if not self.outro_tail_auto.isChecked():
            knobs["outro_tail"] = self.outro_tail.value()
        bars = [int(b) for b in
                self.section_bars.text().replace(" ", "").split(",")
                if b.isdigit() and int(b) >= 1]
        if bars:
            knobs["section_bars"] = bars
        return knobs

    def _knobs(self):
        """Knobs object from the Generate tab, for gacha_section."""
        return E.Knobs(**{k: v for k, v in self._knobs_dict().items()
                          if k in E.Knobs.__dataclass_fields__}).sanitized()

    DRUMS_SAME = "same as style"        # the drums box's default: the style's own kit

    def _style_kw(self):
        """The Style box (the music's style, a feel) and the drums box (the
        kit's pattern) as the engine takes them, (drum_style, feel): a
        named style with its own kit is both; random with its own kit is a
        random kit whose feel follows; default (the knobs alone) under a
        random kit; and any kit under any style."""
        style, drums = self.style.currentText(), self.drum_style.currentText()
        if drums == self.DRUMS_SAME:
            if style in E.STYLE_FEEL:
                return style, style
            return "random", (E.FEEL_SAME if style == "random" else E.FEEL_DEFAULT)
        return drums, style

    def _section_kw(self):
        """The Generate tab's compose settings a live section takes as well:
        the pans, the style and the kit. Read on the GUI thread."""
        drum_style, feel = self._style_kw()
        return {"pan_drums": min(1.0, abs(self.pan_drums.value())),
                "pan_layers": min(1.0, abs(self.pan_layers.value())),
                "pan_events": min(1.0, abs(self.pan_events.value())),
                "drum_style": drum_style,
                "feel": feel,
                "intro_style": self.perf_intro.currentText(),      # the Perform tab's copies:
                "outro_style": self.perf_outro.currentText(),      # never none
                "drum_kind": self.perf_drum_kind.currentText()}    # the drums' own rung

    def generate(self):
        self._show_log()                        # watch the render as it goes
        samples = self.checked_samples()
        video_audio = [str(p) for p in self._song_videos()] \
            if self.video_audio.isChecked() else []
        if not samples and not video_audio:
            # nothing ticked: the ticked videos' own sound, if they have any
            with_audio = [p for p in self._song_videos() if video_has_audio(p)]
            if with_audio:
                self.log.appendPlainText(
                    f"no samples ticked: using the audio of {len(with_audio)} video"
                    f"{'s' if len(with_audio) != 1 else ''} as the material "
                    "(video audio switched on, Video tab)")
                self.video_audio.setChecked(True)
                video_audio = [str(p) for p in self._song_videos()]
            else:
                self.log.appendPlainText(
                    "✗ nothing to build from: no samples ticked, and the ticked "
                    "videos have no audio track. Tick samples in the Samples tab, "
                    "or tick a video with sound in the Videos tab")
                return
        job = {"count": 1,                      # one song a Generate
               "duration": self.duration.value(),
               "samples": samples,
               "video_audio": video_audio,
               "intro_style": self.intro_style.currentText(),
               "outro_style": self.outro_style.currentText(),
               "drum_style": self._style_kw()[0],
               "feel": self._style_kw()[1],
               "pan_drums": self.pan_drums.value(),
               "pan_layers": self.pan_layers.value(),
               "pan_events": self.pan_events.value(),
               "seed": None if self.seed_random.isChecked() else self.seed.value(),
               "bpm": None if self.bpm_random.isChecked() else self._song_bpm()}
        if not self.all_samples.isChecked():
            job["num_samples"] = self.num_samples.value()
        if self.intro_cap.isChecked():
            job["intro_bars"] = self.intro_bars.value()
        knobs = self._knobs_dict()
        job["knobs"] = knobs

        sets = sorted({Path(sample_name(f)).parent.as_posix() for f in samples})
        summary = {k: v for k, v in job.items() if k not in ("samples", "knobs")}
        self.log.appendPlainText(
            f"$ gacha_engine.py  {len(samples)} samples from {', '.join(sets)}  "
            + " ".join(f"{k}={v}" for k, v in summary.items() if v is not None))

        self.generate_btn.setEnabled(False)
        self.generate_btn.setText("Rendering…")
        self.worker = RenderWorker(job)
        self.worker.line.connect(self.log.appendPlainText)
        self.worker.finished_ok.connect(self._render_done)
        self.worker.start()

    def _render_done(self, ok):
        self.generate_btn.setEnabled(True)
        self.generate_btn.setText("Generate song")
        self.refresh_lists()
        if ok and self.outputs_list.count():
            self._shader_user_off = False              # a fresh song: the show is on
            newest = self.outputs_list.item(0)
            self.outputs_list.setCurrentItem(newest)
            self._play_item(newest)          # listen right away
        elif not ok:
            self.log.appendPlainText("✗ render failed")

    # ---------- sample / video libraries ----------
    def checked_samples(self):
        return self.samples_tree.checked()

    def _on_samples_changed(self):
        n = len(self.samples_tree.checked())
        self.samples_status.setText(
            f"{n} / {self.samples_tree.total} samples selected for the next render")
        if hasattr(self, "num_samples"):
            self.num_samples.setMaximum(max(1, n))

    def _song_videos(self):
        """Backdrop pool for songs: the ticked videos, never the stock clip
        unless it is the only one. Nothing ticked falls back to every video
        so the backdrop never goes dark."""
        pool = [Path(p) for p in self.videos_tree.checked()] or video_files()
        return [f for f in pool if f != DEFAULT_VIDEO] or pool

    def _on_videos_changed(self):
        n = len(self.videos_tree.checked())
        how = ("any clip may play" if n == 0 else "this video only" if n == 1
               else "switching between them on drops")
        self.videos_status.setText(
            f"{n} / {self.videos_tree.total} videos selected, {how}")

    # ---------- the loop: a file of the lists on the clock's bar ----------
    LOOP_LEAD = 0.06            # s: started from silence, the bar is put this far ahead,
                                # so the loop's first hit is whole
    LOOP_OFF = 0.004            # the clock this far off the fit's tempo: fitted anew
    LOOP_SETTLE = 0.4           # s the tempo must have held still before that

    def _build_loop_row(self, kind):
        """Under a list (`kind` "samples" or "videos"): how its files are
        looped, the loop sign before a name: the fit, the reading of the
        tempo, and what the loop is doing."""
        sv = self.settings.value
        stretch = QComboBox()
        stretch.addItems(list(gacha_loop.STRETCHES))
        default = "smooth" if kind == "videos" else "beats"
        saved = str(sv(f"loop/{kind}_stretch", default))
        stretch.setCurrentText(saved if saved in gacha_loop.STRETCHES else default)
        stretch.setToolTip(
            "How a looped file is brought to the clock's tempo. beats: its hits are found and "
            "each one copied untouched to its place on the new grid (drum loops: the attacks "
            "stay the file's own). smooth: Rubber Band, a stretch for sound that is not hits "
            "(a voice, a chord, a video's sound); it softens drums a little and takes a "
            "second or two. tape: the speed of a record, the pitch going with the tempo. "
            "The loop playing is fitted again at once; remembered.")
        speed = QComboBox()
        speed.addItems(list(gacha_loop.SPEEDS))
        saved = str(sv(f"loop/{kind}_speed", "auto"))
        speed.setCurrentText(saved if saved in gacha_loop.SPEEDS else "auto")
        speed.setToolTip(
            "How the file's tempo is read against the clock's. auto: at the octave nearest "
            "the clock (a 60 bpm loop under 120 plays as it is, over twice the bars; never "
            "stretched by more than 1.41). x1: as found, a beat of the loop a beat of the "
            "clock. x2: twice as fast as that. x1/2: half. Remembered.")
        status = QLabel("")
        status.setProperty("role", "sub")
        status.setMinimumWidth(1)
        for w in (stretch, speed):
            w.currentTextChanged.connect(lambda _t, kind=kind: self._loop_settings(kind))
        self.loop_ui[kind] = (stretch, speed, status)
        lbl = QLabel("loop")
        lbl.setProperty("role", "sub")
        lbl.setToolTip("The loop sign before a name loops that file on the clock's bar, its "
                       "sound brought to the clock's tempo (the number beside the sign is the "
                       "file's own): one loop at a time, through the loop rack of the AudioFX "
                       "tab, not under the A/B pedal. It starts and stops with the clock "
                       "(Shift+N). Ctrl+L loops the selected file, Ctrl+. and Ctrl+, step "
                       "through its folder on the bar.")
        row = QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 0)
        row.addWidget(lbl)
        row.addWidget(stretch)
        row.addWidget(speed)
        row.addWidget(status, stretch=1)
        return row

    def _loop_settings(self, kind):
        stretch, speed, _st = self.loop_ui[kind]
        self.settings.setValue(f"loop/{kind}_stretch", stretch.currentText())
        self.settings.setValue(f"loop/{kind}_speed", speed.currentText())

    def _loop_combo_next(self, i):
        """The next entry of the loop's fit (0) or speed (1) menu, on the
        list the loop is from (the Samples one with none)."""
        self._combo_next(self.loop_ui["videos" if self._loop_video else "samples"][i])

    def _loop_tree(self):
        return self.videos_tree if self._loop_video else self.samples_tree

    def _add_samples_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "A folder of samples or loops to list", str(Path.home()))
        if folder:
            self.samples_tree.add_folder(folder)
            self.log.appendPlainText(f"samples: {folder} listed (its files stay where they are)")

    def loop_toggle(self, path, video=False):
        """The loop sign of a file (or the loop key on it): that file
        looped on the bar, in place of the loop playing if any; the loop's
        own file: the loop off."""
        la = self.through
        if la is None or not la.running:
            self.log.appendPlainText("loop: the audio output is not open (Settings tab)")
            return
        path = str(path)
        if path == self._loop_key:
            self.loop_off()
            return
        if self._loop_pic is not None:
            self._loop_pic_release()
        self._loop_key, self._loop_video = path, bool(video)
        self._loop_fit = None
        self._loop_ask(replace=False)

    def loop_off(self):
        """The loop stopped on the bar (at once with nothing to wait for)
        and let go."""
        la = self.through
        if la is not None and la.running and self._loop_key is not None:
            la.loop.stop(forget=True)
            self.log.appendPlainText("loop: off")
        self._loop_key, self._loop_job, self._loop_fit, self._loop_info = None, None, None, None
        self._loop_pic_release()

    def loop_key(self):
        """Ctrl+L: the loop off when one is on, else the selected file of
        the list in view looped."""
        if self._loop_key is not None:
            self.loop_off()
            return
        trees = sorted((self.samples_tree, self.videos_tree), key=lambda t: not t.isVisible())
        for tree in trees:
            item = tree.currentItem()
            if item is not None and item.data(0, Qt.UserRole):
                self.loop_toggle(item.data(0, Qt.UserRole), video=tree is self.videos_tree)
                return
        self.log.appendPlainText("loop: select a file in the Samples or the Videos list first")

    def loop_step(self, delta):
        """The next (or the previous) file of the loop's folder looped
        instead, on the bar; with no loop, of the selected file's."""
        tree, cur = self._loop_tree(), self._loop_key
        if cur is None:
            for t in sorted((self.samples_tree, self.videos_tree), key=lambda t: not t.isVisible()):
                item = t.currentItem()
                if item is not None and item.data(0, Qt.UserRole):
                    tree, cur = t, item.data(0, Qt.UserRole)
                    break
        files = tree.files_near(cur) if cur else []
        if not files:
            self.log.appendPlainText("loop: select a file in the Samples or the Videos list first")
            return
        nxt = files[(files.index(cur) + delta) % len(files)] if cur in files else files[0]
        tree.select(nxt)
        if nxt != self._loop_key:
            self.loop_toggle(nxt, video=tree is self.videos_tree)

    def _loop_ask(self, replace):
        """The loop's file read and fitted to the clock's tempo, on a
        thread; `replace`: the same loop again (another tempo, another
        fit), taken in place."""
        la = self.through
        stretch, speed, _st = self.loop_ui["videos" if self._loop_video else "samples"]
        # the octave the playing loop is read at stays its own through a
        # tempo change (auto would turn 4 bars into 8 at some tempo, mid
        # loop); the speed menu moved, or another file: read anew
        fit, keep = self._loop_fit, None
        if replace and self._loop_info is not None and fit is not None \
                and fit[0] == self._loop_key and fit[3] == speed.currentText():
            keep = self._loop_info[1]
        job = (self._loop_key, round(self.tempo.bpm, 1), stretch.currentText(),
               speed.currentText(), int(la.sr), bool(replace), keep)
        self._loop_job = job
        threading.Thread(target=self._loop_work, args=(job,), daemon=True,
                         name="gacha-loop").start()

    def _loop_work(self, job):
        """The loader thread: nothing of Qt here."""
        path, bpm, stretch, speed, sr, _replace, keep = job
        try:
            src = self._loop_sources.get((path, sr))
            if src is None:
                src = gacha_loop.prepare(path, sr)
            if keep is None:
                k, beats = gacha_loop.fold(src.bpm, src.beats, bpm, speed)
            else:
                k, beats = keep, src.beats * 2.0 ** keep
            y, hits = gacha_loop.render(src.x, sr, gacha_loop.loop_frames(beats, bpm, sr),
                                        stretch, src.hits)
            self._loop_results.append(("ok", job, src, k, beats, y, hits))
        except Exception as e:
            self._loop_results.append(("error", job, str(e) or type(e).__name__))

    def _loop_play(self):
        """The loop starts: on the bar of what runs (the section, the one
        queued, the clock), or, from silence, with the clock, whose bar
        starts with it."""
        la = self.through
        pl = la.player
        if not (pl.playing or pl.pending is not None or self._clock_run):
            t0 = self._link_bar_t0()
            if t0 is None:
                t0 = time.monotonic() + (0.0 if self._link_active() else self.LOOP_LEAD)
            self.tempo.downbeat(t0)
            self._clock_run = True
            la.clock_cmd = ("start", t0)
            self._link_transport(True)
            self.lfo.trigger(t0)
        self._loop_clock(la)
        la.loop.play()

    def _loop_clock(self, la):
        """The clock as it is now into the engine, ahead of the poll that
        does it every 20 ms: a start that follows must find it there."""
        la.metro.beat_s = self.tempo.beat_ms / 1000.0
        la.metro.anchor = self.tempo.anchor

    def _loop_resume(self, la):
        """The clock starts (Shift+N): the loop with it, if one waits."""
        fit = self._loop_fit
        if self._loop_key is not None and fit is not None and fit[0] == self._loop_key:
            self._loop_clock(la)
            la.loop.play()

    def _loop_reset(self):
        """The stream went: the engine has no loop any more."""
        self._loop_key, self._loop_job, self._loop_fit, self._loop_info = None, None, None, None
        self._loop_state = None
        self._loop_results.clear()
        self._loop_pic_release()
        for tree in (self.samples_tree, self.videos_tree):
            tree.set_loop(None, None)
        for _s, _p, status in self.loop_ui.values():
            status.setText("")

    def _poll_loop(self):
        """20 ms, with the perform poll: the loader's results into the
        engine, the lists' loop signs, and the loop fitted again when the
        clock's tempo or the fit's menus moved."""
        la = self.through
        la = la if la is not None and la.running else None
        while self._loop_results:
            res = self._loop_results.popleft()
            job = res[1]
            if res[0] == "ok":                         # read once, kept for the next tempo
                self._loop_sources[(job[0], job[4])] = res[2]
                while len(self._loop_sources) > 6:
                    self._loop_sources.pop(next(iter(self._loop_sources)))
                tree = self.videos_tree if job[0] in self.videos_tree._items else self.samples_tree
                tree.set_tempo(job[0], res[2].bpm, res[2].source)
            if job != self._loop_job:                  # asked for something else since
                continue
            self._loop_job = None
            path, bpm, stretch, speed, sr, replace, _keep = job
            if res[0] == "error" or la is None or int(la.sr) != sr:
                if res[0] == "error":
                    self.log.appendPlainText(f"loop: {Path(path).name}: {res[2]}")
                if not replace:
                    self._loop_key, self._loop_fit, self._loop_info = None, None, None
                continue
            _ok, _job, src, k, beats, y, hits = res
            la.loop.load({"loop": y}, float(beats), path, [int(h) for h in hits], replace=replace)
            self._loop_fit, self._loop_info = job, (src, k, beats)
            if not replace:
                if self._loop_video:
                    self._loop_pic = Path(path)
                    self._loop_pic_t = 0.0
                self._loop_play()
                bars = beats / 4.0
                self.log.appendPlainText(
                    f"loop: {Path(path).name}, {src.bpm:.1f} bpm (from its {src.source})"
                    + (f" read as {src.bpm * 2.0 ** k:.1f}" if k else "")
                    + f", at {bpm:g}: {bars:g} bar{'s' if bars != 1 else ''}, {stretch}")
        st = la.loop.state() if la is not None else None
        st = st if isinstance(st, dict) else None
        self._loop_state = st
        key = self._loop_key
        if key is None or la is None:
            state = None
        elif self._loop_job is not None and not self._loop_job[5]:
            state = "wait"                             # being read and fitted
        elif st is not None and st.get("key") == key and st.get("sounding"):
            state = "on"
        elif st is not None and (st.get("next") == key or (st.get("key") == key and st.get("want"))):
            state = "wait"                             # in the engine, waiting for its bar
        else:
            state = "armed"                            # stopped with the clock: it comes back with it
        tree, other = (self.videos_tree, self.samples_tree) if self._loop_video \
            else (self.samples_tree, self.videos_tree)
        tree.set_loop(key if state else None, state)
        other.set_loop(None, None)
        self._loop_status(state, st)
        fit = self._loop_fit
        if key is None or la is None or fit is None or fit[0] != key or self._loop_job is not None:
            self._loop_tempo_t = 0.0
            return
        stretch, speed, _st = self.loop_ui["videos" if self._loop_video else "samples"]
        now = time.monotonic()
        if (fit[2], fit[3]) != (stretch.currentText(), speed.currentText()):
            self._loop_ask(replace=True)               # another fit, another reading: at once
        elif abs(self.tempo.bpm / fit[1] - 1.0) > self.LOOP_OFF:
            # the clock moved: the engine follows at once (the read speeds up
            # or slows down), the loop is fitted to the new tempo once that
            # has held still a moment
            if self._loop_tempo_t == 0.0 or abs(self.tempo.bpm - self._loop_tempo_bpm) > 0.05:
                self._loop_tempo_t, self._loop_tempo_bpm = now, self.tempo.bpm
            elif now - self._loop_tempo_t > self.LOOP_SETTLE:
                self._loop_tempo_t = 0.0
                self._loop_ask(replace=True)
        else:
            self._loop_tempo_t = 0.0

    def _loop_status(self, state, st):
        """The loop row's line under the list the loop is from."""
        text = ""
        info, fit = self._loop_info, self._loop_fit
        if state == "wait" and (info is None or fit is None or fit[0] != self._loop_key):
            text = f"{Path(self._loop_key).name}: reading..."
        elif state and info is not None and fit is not None:
            src, k, beats = info
            bars = beats / 4.0
            what = {"on": "playing", "wait": "on the next bar", "armed": "waits for the clock"}[state]
            read = f" (as {src.bpm * 2.0 ** k:.0f})" if k else ""
            text = (f"{src.bpm:.1f}{read} \u2192 {fit[1]:g} bpm \u00b7 {bars:g} "
                    f"bar{'s' if bars != 1 else ''} \u00b7 {what}")
            if state == "on" and st is not None and st.get("master") == "sec":
                text += " \u00b7 on the section"
        mine = "videos" if self._loop_video else "samples"
        for kind, (_s, _p, status) in self.loop_ui.items():
            want = text if kind == mine else ""
            if status.text() != want:
                status.setText(want)

    def _loop_pic_release(self):
        """The picture is no longer the loop's: the clips switch and jump
        again as they do."""
        self._loop_pic = None
        self.backdrop.pinned = None
        src = getattr(self.backdrop, "source", None)
        if src is not None:
            src.catch_up = True

    def _loop_picture(self):
        """A video looped: its picture on the place its sound is at. The
        clip is put on (and kept on: no switch, no jump), run at the speed
        its sound was fitted by, and sought back when it has drifted.
        Returns that speed, or None with nothing to hold (no video loop
        sounding, the picture a camera)."""
        path, st, info = self._loop_pic, self._loop_state, self._loop_info
        src = getattr(self.backdrop, "source", None)
        la = self.through
        if path is None or st is None or info is None or src is None or la is None \
                or st.get("key") != str(path) or not st.get("sounding") or not st.get("beats") \
                or not st.get("bps") or self.backdrop.live_source() is not None:
            if self.backdrop.pinned is not None:
                self.backdrop.pinned = None
                if src is not None:
                    src.catch_up = True
            return None
        if self.backdrop.current != path:
            if self.backdrop.set_video(path) is None:
                return None
            self._loop_pic_t = 0.0
        self.backdrop.pinned = path
        src.catch_up = False                           # slower on purpose: nothing to catch up
        now = time.monotonic()
        beats, bps = float(st["beats"]), float(st["bps"])
        # the place heard now: the last block's, on by the time since, back
        # by what is written and not yet heard
        b = (st["beat"] + (now - st["t"] - la.out_latency_ms / 1000.0) * bps) % beats
        seconds = info[0].seconds                      # the file's own length, as looped
        want = b / beats * seconds
        if now - self._loop_pic_t > 0.25 and src.duration:
            d = abs(src.position() - want % src.duration)
            if min(d, src.duration - d) > 0.12:
                src.seek(want)
                self._loop_pic_t = now
        return seconds * bps / beats

    def _video_state(self):
        """The backdrop's state for the frame being drawn (_video_look),
        and over it a looped video's own speed: its picture stays with its
        sound unless an effect runs it backwards or a song's timeline has
        the clip."""
        st = self._video_look()
        if self._loop_pic is not None:
            speed = self._loop_picture()
            if speed is not None and not (st and (st.get("reverse") or "speed" in st)):
                st = dict(st) if st else {}
                st["speed"] = speed
        return st

    def _build_prep_row(self):
        """Under the Samples tree: the sample prep tool (gacha_prep.py),
        which cuts a recording of single notes into a note-named set."""
        self.prep_window = None
        btn = QPushButton("Prepare samples…")
        btn.setObjectName("small")
        btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        btn.setToolTip("Cut a recording (or a video's sound) into one-shot samples: "
                       "every note found, cropped, pitched, brought to one loudness "
                       "and written as a new set here, G2 as G2 in the filename")
        btn.clicked.connect(self._open_prep)
        add = QPushButton("Add folder\u2026")
        add.setObjectName("small")
        add.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        add.setToolTip("List a folder from anywhere on the disk here, its files left where "
                       "they are (a library of drum loops need not be copied into samples/): "
                       "a node marked with an arrow, its files unticked until you tick "
                       "them; right-click the node to take it off the list again")
        add.clicked.connect(self._add_samples_folder)
        row = QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 0)
        row.addWidget(btn)
        row.addWidget(add)
        row.addStretch(1)
        return row

    def _open_prep(self):
        if self.prep_window is None:
            from gacha_prep import PrepWindow
            self.prep_window = PrepWindow()
            self.prep_window.exported.connect(lambda _folder: self.refresh_lists())
        self.prep_window.show()
        self.prep_window.raise_()
        self.prep_window.activateWindow()

    def _build_fetch_row(self):
        """Under the Videos tree: a URL and a Fetch button. yt-dlp pulls
        the clip into videos/web/ and gacha_transcode.py makes it seek
        fast, both on a worker thread (see gacha_fetch.py)."""
        self.fetch_worker = None
        self.fetch_url = QLineEdit()
        self.fetch_url.setPlaceholderText("paste a video URL (YouTube, Vimeo, ...)")
        self.fetch_url.setClearButtonEnabled(True)
        self.fetch_url.returnPressed.connect(self._fetch_video)
        self.fetch_btn = QPushButton("Fetch")
        self.fetch_btn.setObjectName("small")
        self.fetch_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.fetch_btn.clicked.connect(self._fetch_video)
        tip = ("Download the video at this URL with yt-dlp into videos/web/ "
               "(best picture up to 1080p, one video, never a whole playlist), "
               "then transcode it for instant seeking when ffprobe is installed. "
               "Progress in the Help tab's log; the clip shows up here when done")
        if not fetch_available():
            tip += f"  (yt-dlp is not installed: {FETCH_INSTALL_HINT})"
            self.fetch_url.setPlaceholderText(f"yt-dlp missing: {FETCH_INSTALL_HINT}")
            self.fetch_url.setEnabled(False)
            self.fetch_btn.setEnabled(False)
        self.fetch_url.setToolTip(tip)
        self.fetch_btn.setToolTip(tip)
        row = QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 0)
        row.setSpacing(6)
        row.addWidget(self.fetch_url, stretch=1)
        row.addWidget(self.fetch_btn)
        return row

    def _fetch_video(self):
        url = self.fetch_url.text().strip()
        if self.fetch_worker is not None and self.fetch_worker.isRunning():
            return
        if not looks_like_url(url):
            self.videos_status.setText("that is not a http(s) URL")
            return
        self.fetch_btn.setEnabled(False)
        self.fetch_btn.setText("Fetching…")
        self.videos_status.setText("fetching…")
        self.fetch_worker = FetchWorker(url)
        self.fetch_worker.line.connect(self.log.appendPlainText)
        self.fetch_worker.progress.connect(self._fetch_progress)
        self.fetch_worker.done.connect(self._fetch_done)
        self.fetch_worker.start()

    def _fetch_progress(self, pct):
        self.videos_status.setText(f"fetching {pct:.0f} %" if pct >= 0
                                   else "downloaded, transcoding…")

    def _fetch_done(self, ok, path):
        self.fetch_btn.setEnabled(True)
        self.fetch_btn.setText("Fetch")
        if ok:
            self.fetch_url.clear()
            self.videos_tree.refresh()
            self.log.appendPlainText(f"✔ in the Videos tab: {self.videos_tree.name(path)}")
        else:
            self.log.appendPlainText("✗ fetch failed, see the lines above")
        self._on_videos_changed()

    def _build_split_row(self):
        """Under the fetch row: a long video (a film, a tape) cut into
        parts of so many seconds, as the set folder videos/<name>/, so the
        ticks choose which stretches of it a show may use (gacha_split.py,
        ffmpeg on a worker thread)."""
        self.split_worker = None
        self.split_secs = QSpinBox()
        self.split_secs.setRange(5, 3600)
        self.split_secs.setValue(int(self.settings.value("videos/split_secs", SPLIT_SECONDS)))
        self.split_secs.setSuffix(" s")
        self.split_secs.setToolTip("Length of one part, in seconds")
        self.split_seek = QCheckBox("seek fast")
        self.split_seek.setChecked(self.settings.value("videos/split_seek", False, type=bool))
        self.split_seek.setToolTip(
            "Ticked, the parts are re-encoded as 1080p 30 fps MJPEG (.mov), the "
            "spec gacha_transcode.py writes: a seek lands in 15 ms on the downbeat "
            "and the cuts are exact, but it takes minutes and the parts weigh "
            "about 100 MB a minute. Unticked, the picture and the sound are copied "
            "as they are: a 2 GB film is in parts in under a minute, the cuts land on "
            "the keyframes so a part runs a few seconds long, and seeks stay as "
            "slow as in the original.")
        self.split_btn = QPushButton("Split")
        self.split_btn.setObjectName("small")
        self.split_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.split_btn.setToolTip(
            "Cut the video selected above into parts of this length, written as the "
            "set folder videos/<name>/ (<name>_001, _002, ...), one line each here, so "
            "the ticks choose which stretches of a long film a show may use. The film "
            "itself stays where it is: untick it once the parts are in. Splitting the "
            "same video again replaces its earlier parts. Progress in the Help tab's log")
        self.split_btn.clicked.connect(self._split_video)
        row = QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 0)
        row.setSpacing(6)
        row.addWidget(QLabel("parts of"))
        row.addWidget(self.split_secs)
        row.addWidget(self.split_seek)
        row.addStretch(1)
        row.addWidget(self.split_btn)
        return row

    def _split_video(self):
        if self.split_worker is not None and self.split_worker.isRunning():
            return
        item = self.videos_tree.currentItem()
        path = item.data(0, Qt.UserRole) if item is not None else ""
        if not path:
            self.videos_status.setText("select a video in the list first")
            return
        secs, seek = self.split_secs.value(), self.split_seek.isChecked()
        self.settings.setValue("videos/split_secs", secs)
        self.settings.setValue("videos/split_seek", seek)
        self.split_btn.setEnabled(False)
        self.split_btn.setText("Splitting…")
        self.videos_status.setText("splitting…")
        self.split_worker = SplitWorker(path, secs, seek)
        self.split_worker.line.connect(self.log.appendPlainText)
        self.split_worker.progress.connect(
            lambda pct: self.videos_status.setText(f"splitting {pct:.0f} %"))
        self.split_worker.done.connect(self._split_done)
        self.split_worker.start()

    def _split_done(self, ok, folder):
        self.split_btn.setEnabled(True)
        self.split_btn.setText("Split")
        if ok:
            self.videos_tree.refresh()
            self.log.appendPlainText(f"✔ in the Videos tab as {Path(folder).name}/: "
                                     "tick the parts to use, untick the whole film")
        else:
            self.log.appendPlainText("✗ split failed, see the lines above")
        self._on_videos_changed()

    # ---------- the radio (gacha_radio) ----------
    RADIO_LIMIT = 300           # stations a search brings back at the most
    RADIO_TAGS = 500            # genres in the menu, the most used first
    RADIO_LIT = QColor(255, 130, 60)    # the station on, in the list: the loop sign's colour

    def _build_radio(self):
        """The Radio tab of the lists pane: the stations of radio-browser.info
        by name, genre (the directory's tags) and country, the starred ones,
        and the one playing into the live input's place (gacha_radio).
        Nothing here touches the network before the tab is first opened or
        the radio asked for."""
        sv = self.settings.value
        try:
            favs = json.loads(sv("radio/favs", "[]") or "[]")
        except ValueError:
            favs = []
        self._radio_favs = [s for s in favs if isinstance(s, dict) and s.get("url")]
        self._radio_rows = []                       # the list's stations, row by row
        self.radio_name = QLineEdit(str(sv("radio/name", "")))
        self.radio_name.setPlaceholderText("name")
        self.radio_name.setClearButtonEnabled(True)
        self.radio_name.setToolTip("Stations whose name holds this (any part, case blind); "
                                   "empty, any name. Enter searches.")
        self.radio_name.returnPressed.connect(self.radio_search)
        self.radio_tag = QComboBox()
        self.radio_tag.setEditable(True)
        self.radio_tag.setInsertPolicy(QComboBox.NoInsert)
        self.radio_tag.lineEdit().setPlaceholderText("genre")
        self.radio_tag.lineEdit().setClearButtonEnabled(True)
        comp = QCompleter(self.radio_tag.model(), self.radio_tag)
        comp.setCompletionMode(QCompleter.PopupCompletion)
        comp.setFilterMode(Qt.MatchContains)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        self.radio_tag.setCompleter(comp)
        pop = comp.popup()                 # a window of its own, above a fullscreen picture
        pop.setWindowFlags(pop.windowFlags() | Qt.WindowStaysOnTopHint)
        self.radio_tag.setCurrentIndex(-1)
        self.radio_tag.setEditText(str(sv("radio/tag", "")))
        self.radio_tag.setToolTip(
            "The genre: a tag of the directory, the stations' own words (techno, dub, "
            "jazz, news, 80s...). The menu holds the most used; type to narrow it, or "
            "type any word: a station is in when one of its tags holds it (tech finds "
            "techno and tech house). Several, with commas: every one of them, whole "
            "(dub, reggae). Empty, any genre. Enter searches.")
        self.radio_tag.lineEdit().returnPressed.connect(self.radio_search)
        self.radio_tag.activated.connect(lambda _i: self.radio_search())
        self.radio_country = QComboBox()
        self.radio_country.addItem("any country", "")
        cc = str(sv("radio/country", ""))
        if cc:                                      # its name comes with the list
            self.radio_country.addItem(cc, cc)
            self.radio_country.setCurrentIndex(1)
        self.radio_country.setToolTip("The country the station is from; any country at the "
                                      "top of the list.")
        searchable(self.radio_country)
        self.radio_country.currentIndexChanged.connect(lambda _i: self.radio_search())
        self.radio_order = QComboBox()
        self.radio_order.addItems(list(gacha_radio.ORDERS))
        order = str(sv("radio/order", "popular"))
        self.radio_order.setCurrentText(order if order in gacha_radio.ORDERS else "popular")
        self.radio_order.setToolTip(
            "The order of what is found: popular (the most listened to through the "
            "directory), trending (gaining listeners), votes, bitrate (the best sound "
            "first), name, random (another draw at every search: a way to land somewhere "
            "unknown).")
        self.radio_order.activated.connect(lambda _i: self.radio_search())
        for combo in (self.radio_tag, self.radio_country, self.radio_order):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(7)
        self.radio_favs_btn = QPushButton("★")
        self.radio_favs_btn.setObjectName("small")
        self.radio_favs_btn.setCheckable(True)
        self.radio_favs_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.radio_favs_btn.setToolTip(
            "Lit: the list is your starred stations, the set you prepared, in the order "
            "you starred them (no network needed to show them). Out: what the search "
            "found. A click on a row's star adds or removes it.")
        self.radio_favs_btn.toggled.connect(self._radio_view)
        search = QPushButton("Search")
        search.setObjectName("small")
        search.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        search.setToolTip("Ask radio-browser.info for the stations matching the name, the "
                          "genre and the country above (each one optional), the ones its own "
                          "checks found playing")
        search.clicked.connect(lambda _=False: self.radio_search(force=True))
        tree = self.radio_list = RadioList()
        tree.setColumnCount(5)
        tree.setHeaderLabels(["", "station", "", "kbps", "genres"])
        tree.setRootIsDecorated(False)
        tree.setUniformRowHeights(True)
        hdr = tree.header()
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(20)
        for col, mode, w in ((0, QHeaderView.Fixed, 28), (1, QHeaderView.Stretch, 0),
                             (2, QHeaderView.Fixed, 34), (3, QHeaderView.Fixed, 46),
                             (4, QHeaderView.Stretch, 0)):
            hdr.setSectionResizeMode(col, mode)
            if w:
                hdr.resizeSection(col, w)
        tree.setToolTip("Double-click a station to tune it in: it plays into the live "
                        "input's place, through the live rack, on the A side of the A/B "
                        "pedal, and R records takes from it. A double-click on another "
                        "one changes station; the star before a name keeps it.")
        tree.itemDoubleClicked.connect(self._radio_double)
        tree.itemClicked.connect(self._radio_clicked)
        self.radio_found = QLabel("")
        self.radio_found.setProperty("role", "sub")
        self.radio_found.setMinimumWidth(1)
        self.radio_btn = QPushButton("▶ radio (O)")
        self.radio_btn.setObjectName("small")
        self.radio_btn.setCheckable(True)
        self.radio_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.radio_btn.setToolTip(
            "The radio on or off (key O, a MIDI button in the Controls tab). On: the "
            "row selected here, or with none the station last tuned in. It is the tape "
            "of the show: it plays through the live rack (AudioFX tab, the live "
            "column: its effects and its volume), it is the A side of the A/B pedal "
            "against the section on B, R records takes from it with their pre-roll, "
            "and the audio analysis reads its tempo and root. With the hardware live "
            "input on as well, the two are summed. Tuned in with nothing playing, the "
            "pedal goes to A so it is heard; with a section on, the pedal is left "
            "where it is, yours to bring the radio in.")
        self.radio_btn.clicked.connect(lambda _=False: self.radio_toggle())
        self.radio_vol = QSlider(Qt.Horizontal)
        self.radio_vol.setRange(0, 100)
        self.radio_vol.setValue(int(sv("radio/vol", 80)))
        self.radio_vol.setMinimumWidth(60)
        self.radio_vol.setMaximumWidth(160)
        self.radio_vol.setToolTip(
            "Level of the radio before the live rack, unity at the top, a gentle taper "
            "like the racks' volumes. Stations are mastered hot, well above a tape or "
            "the sample sets: 80 by default. A MIDI knob in the Controls tab; remembered.")
        self.radio_vol.valueChanged.connect(self._radio_vol_changed)
        self.radio_status = QLabel("off")
        self.radio_status.setProperty("role", "sub")
        self.radio_status.setMinimumWidth(1)
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 4, 0, 0)
        row1.setSpacing(6)
        row1.addWidget(self.radio_name, stretch=1)
        row1.addWidget(self.radio_tag, stretch=1)
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 4)
        row2.setSpacing(6)
        row2.addWidget(self.radio_country, stretch=1)
        row2.addWidget(self.radio_order)
        row2.addWidget(self.radio_favs_btn)
        row2.addWidget(search)
        row3 = QHBoxLayout()
        row3.setContentsMargins(0, 4, 0, 0)
        row3.setSpacing(6)
        row3.addWidget(self.radio_btn)
        lvl = QLabel("level")
        lvl.setProperty("role", "sub")
        row3.addWidget(lvl)
        row3.addWidget(self.radio_vol, stretch=2)
        row3.addStretch(1)
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addLayout(row1)
        box.addLayout(row2)
        box.addWidget(tree, stretch=1)
        box.addWidget(self.radio_found)
        box.addLayout(row3)
        box.addWidget(self.radio_status)             # a line of its own: the pane is narrow
        self.radio_page = QWidget()
        self.radio_page.setLayout(box)
        return self.radio_page

    def _lists_tab_changed(self, i):
        if self.lists_tabs.widget(i) is self.radio_page:
            self._radio_open()
        elif self.lists_tabs.widget(i) is self.recs_page:
            self._recs_open()

    def _radio_open(self):
        """The Radio tab shown: the first time, the genres and the countries
        are asked for and the list filled, with the starred stations or,
        with none, the search as it was last left."""
        if self._radio_lists:
            return
        self._radio_lists = True
        self._radio_ask("lists")
        if self._radio_favs:
            self.radio_favs_btn.setChecked(True)
        else:
            self.radio_search(force=True)

    def _radio_ask(self, what, n=0, key=None):
        self._radio_pending += 1
        threading.Thread(target=self._radio_work, args=(what, n, key), daemon=True,
                         name="gacha-radio-api").start()
        if not self._radio_timer.isActive():
            self._radio_timer.start(250)

    def _radio_work(self, what, n, key):
        """A thread of the directory's: nothing of Qt here."""
        try:
            if what == "lists":
                res = (self.radio_api.tags(self.RADIO_TAGS), self.radio_api.countries())
            else:
                name, tag, cc, order = key
                res = self.radio_api.search(name, tag, cc, order, limit=self.RADIO_LIMIT)
            self._radio_results.append((what, n, res))
        except Exception as e:                       # noqa: BLE001 - said in the tab and the log
            self._radio_results.append(("error", n, (what, str(e) or type(e).__name__)))

    def radio_search(self, force=False):
        """The stations by the tab's filters, asked of the directory on a
        thread; the list shows them when they come (_poll_radio)."""
        key = (self.radio_name.text().strip(), self.radio_tag.currentText().strip(),
               self.radio_country.currentData() or "", self.radio_order.currentText())
        now = time.monotonic()
        if not force and key == self._radio_asked[0] and now - self._radio_asked[1] < 1.0:
            return                                   # Enter and the menu both said it
        self._radio_asked = (key, now)
        for k, v in zip(("name", "tag", "country", "order"), key):
            self.settings.setValue(f"radio/{k}", v)
        if self.radio_favs_btn.isChecked():          # the search's own view
            self.radio_favs_btn.blockSignals(True)
            self.radio_favs_btn.setChecked(False)
            self.radio_favs_btn.blockSignals(False)
            self._radio_fill(self._radio_found)
        self._radio_query += 1
        self.radio_found.setText("searching...")
        self._radio_ask("stations", self._radio_query, key)

    def _radio_menus(self, tags, countries):
        """The genres and the countries, as the directory has them, into
        the two menus; what was typed or chosen stays."""
        text = self.radio_tag.currentText()
        self.radio_tag.blockSignals(True)
        self.radio_tag.clear()
        for name, count in tags:
            self.radio_tag.addItem(name)
            self.radio_tag.setItemData(self.radio_tag.count() - 1,
                                       f"{count} stations", Qt.ToolTipRole)
        self.radio_tag.setCurrentIndex(-1)
        self.radio_tag.setEditText(text)
        self.radio_tag.blockSignals(False)
        cc = self.radio_country.currentData() or ""
        self.radio_country.blockSignals(True)
        self.radio_country.clear()
        self.radio_country.addItem("any country", "")
        for name, code, count in countries:
            name = name[4:] if name.startswith("The ") else name
            self.radio_country.addItem(f"{name} ({code})", code)
            self.radio_country.setItemData(self.radio_country.count() - 1,
                                           f"{count} stations", Qt.ToolTipRole)
        self.radio_country.setCurrentIndex(max(0, self.radio_country.findData(cc)))
        self.radio_country.blockSignals(False)

    def _radio_view(self, favs):
        """The star button: the list is the starred stations, or what the
        search found (asked now, when nothing was yet)."""
        if favs:
            self._radio_fill(self._radio_favs)
            n = len(self._radio_favs)
            self.radio_found.setText(f"{n} starred" if n else
                                     "none starred yet: click the star before a station's name")
        elif self._radio_asked[0] is None:
            self.radio_search(force=True)
        else:
            self._radio_fill(self._radio_found)
            self.radio_found.setText(self._radio_count(self._radio_found))

    def _radio_count(self, stations):
        n = len(stations)
        if not n:
            return "no station matches"
        return f"{n} station{'s' if n > 1 else ''}" + (", the first found: narrow the search "
                                                       "for the rest" if n >= self.RADIO_LIMIT else "")

    def _radio_fill(self, stations):
        """The list's rows: these stations, in this order."""
        tree = self.radio_list
        tree.clear()
        self._radio_rows = list(stations)
        starred = {s["url"] for s in self._radio_favs}
        items = []
        for st in self._radio_rows:
            kbps = st.get("kbps") or 0
            it = QTreeWidgetItem(["★" if st["url"] in starred else "☆", st["name"],
                                  st.get("cc", ""), str(kbps) if kbps else "",
                                  st.get("tags", "")])
            it.setTextAlignment(0, Qt.AlignCenter)
            it.setTextAlignment(3, Qt.AlignRight | Qt.AlignVCenter)
            tip = "\n".join(x for x in (
                st["name"], st.get("country", ""),
                " ".join(x for x in (st.get("codec", ""), f"{kbps} kbps" if kbps else "",
                                     "HLS" if st.get("hls") else "") if x),
                st.get("tags", ""), st["url"]) if x)
            it.setToolTip(0, "Starred stations are the list the star button shows: a click "
                             "adds this one or takes it off")
            for col in range(1, 5):
                it.setToolTip(col, tip)
            items.append(it)
        tree.addTopLevelItems(items)
        self._radio_mark()

    def _radio_mark(self):
        """The row of the station on, lit."""
        on = self._radio_station["url"] if self._radio_station is not None else None
        for i, st in enumerate(self._radio_rows):
            it = self.radio_list.topLevelItem(i)
            if it is None:
                break
            lit = st["url"] == on
            if bool(it.data(1, Qt.UserRole)) != lit:
                it.setData(1, Qt.UserRole, lit)
                it.setForeground(1, QBrush(self.RADIO_LIT) if lit else QBrush())
                f = it.font(1)
                f.setBold(lit)
                it.setFont(1, f)

    def _radio_row(self, item):
        i = self.radio_list.indexOfTopLevelItem(item) if item is not None else -1
        return self._radio_rows[i] if 0 <= i < len(self._radio_rows) else None

    def _radio_double(self, item, col):
        st = self._radio_row(item)
        if st is not None and col != 0:              # (the star takes its own clicks)
            self.radio_play(st)

    def _radio_clicked(self, item, col):
        """A click on a row's star: starred, or not any more."""
        st = self._radio_row(item)
        if st is None or col != 0:
            return
        if any(s["url"] == st["url"] for s in self._radio_favs):
            self._radio_favs = [s for s in self._radio_favs if s["url"] != st["url"]]
            item.setText(0, "☆")
        else:
            self._radio_favs.append(dict(st))
            item.setText(0, "★")
        self.settings.setValue("radio/favs", json.dumps(self._radio_favs))
        if self.radio_favs_btn.isChecked():
            self.radio_found.setText(f"{len(self._radio_favs)} starred (a station taken off "
                                     "stays in view until the list is shown again)")

    def _radio_vol_changed(self, v):
        self.settings.setValue("radio/vol", int(v))
        la = self.through
        if la is not None and la.running:
            la.radio.gain = (v / 100.0) ** 2

    def _radio_send(self, la):
        """The station handed to the engine of this stream."""
        st = self._radio_station
        la.radio.gain = (self.radio_vol.value() / 100.0) ** 2
        la.radio.play(st["url"], st["name"], E.ffmpeg_exe(), gacha_radio.USER_AGENT)
        self._radio_sent = (la, st["url"], time.monotonic())

    def _radio_last(self):
        try:
            st = json.loads(self.settings.value("radio/last", "") or "null")
        except ValueError:
            st = None
        return st if isinstance(st, dict) and st.get("url") and st.get("name") else None

    def radio_play(self, st):
        """Tune this station in (in place of the one on): into the live
        input's place of the audio stream. With nothing playing the pedal
        goes to A, where the radio is; with a section on it stays."""
        la = self.through
        if la is None or not la.running:
            self.log.appendPlainText("radio: the audio output is not open (Settings tab)")
            self._radio_faces()
            return
        self._radio_station = dict(st)
        self._radio_titled = None
        self.settings.setValue("radio/last", json.dumps(self._radio_station))
        self._radio_send(la)
        threading.Thread(target=self.radio_api.click, args=(st.get("uuid", ""),), daemon=True,
                         name="gacha-radio-api").start()   # the directory counts its listeners
        what = ", ".join(x for x in (st.get("cc", ""), st.get("codec", ""),
                                     f"{st['kbps']} kbps" if st.get("kbps") else "") if x)
        line = f"radio: {st['name']}" + (f" ({what})" if what else "")
        pl = la.player
        if self.perf_ab.value() >= 100:
            if pl.playing or pl.pending is not None:
                line += "  ·  on A, and the pedal is on B: bring it in with [ or the pedal"
            else:
                self.perf_ab.setValue(0)             # nothing on B to lose: heard at once
                self._radio_moved_ab = True
                line += "  ·  A/B to A"
        self.log.appendPlainText(line)
        self.radio_status.setText(f"{st['name']}: connecting...")
        self._live_follow_input()
        self._radio_faces()
        if not self._radio_timer.isActive():
            self._radio_timer.start(250)

    def radio_stop(self, note="off"):
        """The radio off (a short fade in the engine). The pedal goes back
        to B when tuning in moved it and nothing plays that would jump."""
        if self._radio_station is None:
            return
        self._radio_station, self._radio_sent = None, None
        la = self.through
        if la is not None and la.running:
            la.radio.stop()
            pl = la.player
            if self._radio_moved_ab and not la.in_name and self.perf_ab.value() == 0 \
                    and not pl.playing and pl.pending is None \
                    and self.backdrop.live_source() is None:
                self.perf_ab.setValue(100)           # A is empty again: full B, as without a tape
        self._radio_moved_ab = False
        self.radio_status.setText(note)
        if note == "off":
            self.log.appendPlainText("radio: off")
        self._live_follow_input()
        self._radio_faces()

    def radio_toggle(self):
        """O / the button / a MIDI button: the radio off, or on with the row
        selected in the Radio tab when it is in view, else the station last
        tuned in."""
        if self._radio_station is not None:
            self.radio_stop()
            return
        st = self._radio_row(self.radio_list.currentItem()) if self.radio_list.isVisible() \
            else None
        st = st or self._radio_last()
        if st is None:
            self.log.appendPlainText("radio: no station yet: double-click one in the Radio tab")
            self._radio_faces()
            return
        self.radio_play(st)

    def radio_step(self, delta):
        """The next (or the previous) station of the Radio tab's list tuned
        in instead; the starred ones when the tab was never opened."""
        if not self._radio_rows and self._radio_favs:
            self.radio_favs_btn.setChecked(True)
        rows = self._radio_rows
        if not rows:
            self.log.appendPlainText("radio: the Radio tab's list is empty: search, or star "
                                     "some stations")
            return
        on = self._radio_station["url"] if self._radio_station is not None else None
        i = next((k for k, s in enumerate(rows) if s["url"] == on), None)
        if i is None:
            i = self.radio_list.indexOfTopLevelItem(self.radio_list.currentItem())
            i = i - delta if i >= 0 else (-1 if delta > 0 else 0)    # the selected row first
        i = (i + delta) % len(rows)
        item = self.radio_list.topLevelItem(i)
        self.radio_list.setCurrentItem(item)
        self.radio_list.scrollToItem(item)
        self.radio_play(rows[i])

    def _radio_faces(self):
        on = self._radio_station is not None
        self.radio_btn.setChecked(on)
        self.radio_btn.setText("■ radio (O)" if on else "▶ radio (O)")
        self._radio_mark()

    def _poll_radio(self):
        """Four times a second while the radio or a search is on: the
        directory's answers into the tab, and the engine's word on the
        station (its status line, an error, the station handed over again
        when the stream was reopened)."""
        while self._radio_results:
            what, n, res = self._radio_results.popleft()
            self._radio_pending -= 1
            if what == "lists":
                self._radio_menus(*res)
            elif what == "stations":
                if n != self._radio_query:           # asked for something else since
                    continue
                self._radio_found = res
                if not self.radio_favs_btn.isChecked():
                    self._radio_fill(res)
                    self.radio_found.setText(self._radio_count(res))
            else:
                kind, text = res
                if kind == "lists":
                    self._radio_lists = False        # asked again the next time the tab opens
                if kind == "lists" or n == self._radio_query:
                    self.radio_found.setText(text)
                    self.log.appendPlainText(f"radio: {text}")
        want = self._radio_station
        if want is None:
            if self._radio_pending <= 0:
                self._radio_timer.stop()
            return
        la = self.through
        if la is None or not la.running:
            self.radio_status.setText(f"{want['name']}: waiting for the audio output")
            return
        st = la.radio.state()
        if not isinstance(st, dict) or st.get("url") != want["url"]:
            sent = self._radio_sent                  # not there (yet): a stream reopened has
            if sent is None or sent[0] is not la or sent[1] != want["url"] \
                    or time.monotonic() - sent[2] > 3.0:     # no station, so it gets it again
                self._radio_send(la)
            return
        status = st.get("status")
        if status == "error":
            why = st.get("error") or "no sound came"
            self.log.appendPlainText(f"radio: {want['name']}: {why}")
            self.radio_stop(note=f"✗ {want['name']}: {why}")
            return
        title = st.get("title") or ""
        if title and title != self._radio_titled and title.lower() not in want["name"].lower():
            self._radio_titled = title
            self.log.appendPlainText(f"radio: on air as it was tuned in: {title}")
        if status == "playing":
            text = f"▶ {want['name']}  ·  {st.get('buffer_s', 0):.0f} s ahead"
            if st.get("dropouts"):
                text += f"  ·  ran dry {st['dropouts']}x"
        else:
            text = f"{want['name']}: {status}..."
        self.radio_status.setText(text)

    def _stream_input(self):
        """What the audio stream carries as its live sound, named for the
        status lines: the hardware input, the radio, both, or "" for none."""
        la = self.through
        if la is None:
            return ""
        parts = [self.through_in.currentText()] if la.in_name else []
        if self._radio_station is not None:
            parts.append("radio")
        return " + ".join(parts)

    def _live_follow_input(self, restart=False):
        """The audio analysis listens to the stream's live sound when it has
        one (the hardware input, the radio: fed from the stream's own
        blocks), else to its own capture device. `restart`: the stream was
        reopened, the analyzer starts over at its rate."""
        if not self.live_on.isChecked():
            return
        name = self._stream_input()
        if name:
            if restart or not self.live.external:
                self.live.start_external(name, self.through.sr)
            else:
                self.live.device_name = name
        elif self.live.external:
            err = self.live.start(self.live_device.currentData())
            if err:
                self.log.appendPlainText(f"live: {err}")

    def _show_video(self, path):
        """Double-click in the Videos tab: loop that clip right now (its
        picture; a looped video's picture lets go for it)."""
        self._loop_pic_release()
        self.backdrop.set_video(Path(path))

    # ---------- live input (VJ mode) ----------
    LIVE_SECTION_BARS = 8       # bars per pseudo-section on the live clock
    # the analyzer's loudness-based drop detector is off: on rendered songs
    # it found 4 drops in 22 and fired falsely every 30-60 s. X marks drops.
    LIVE_AUTO_DROPS = False

    def _live_active(self):
        return self.live_on.isChecked() and self.live.running

    def _refresh_live_devices(self):
        """Fill the device combo, keeping the current pick when it survives."""
        cur = self.live_device.currentText()
        self.live_device.blockSignals(True)
        self.live_device.clear()
        for name, dev in audio_inputs():
            self.live_device.addItem(name, dev)
        if cur:
            i = self.live_device.findText(cur)
            if i >= 0:
                self.live_device.setCurrentIndex(i)
        self.live_device.blockSignals(False)
        cams = video_inputs()
        gone = []
        for second, combo in ((False, self.video_in), (True, self.video_in2)):
            cur = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("off", None)
            for name, dev in cams:
                combo.addItem(name, dev)
            if cur:
                i = combo.findData(cur)
                if i >= 0:
                    combo.setCurrentIndex(i)
            combo.blockSignals(False)
            if combo.currentData() != cur:
                gone.append(second)
        if hasattr(self, "through_in"):
            self._refresh_through_devices()
        for second in gone:
            self._video_in_changed(second=second)    # the device went away

    def _video_audio_toggled(self, on):
        """Video audio on: a soundtrack is one long take, so cuts should
        start anywhere in it, not always at its first seconds."""
        if on and self.random_start.currentText() == "off":
            self.random_start.setCurrentText("all")
            self.log.appendPlainText("video audio: random start set to 'all' "
                                     "so cuts land anywhere in the film")

    def _video_widgets(self, second):
        """(device combo, mode combo, settings key, backdrop setter, name)
        of the first or the second video input."""
        bd = getattr(self, "backdrop", None)
        if second:
            return (self.video_in2, self.video_in2_mode, "video/in2_mode",
                    bd.set_second if bd is not None else None, "video input 2")
        return (self.video_in, self.video_in_mode, "video/in_mode",
                bd.set_input if bd is not None else None, "video input")

    def _video_in_changed(self, *_, second=False):
        """A video input combo -> backdrop: a capture device, or off (back
        to clips for the first; the second just closes). The mode list
        follows the device; the remembered mode is re-picked. The two inputs
        must be different devices: DirectShow and V4L2 open a device once."""
        combo, modes, key, apply, name = self._video_widgets(second)
        dev = combo.currentData()
        other = (self.video_in if second else self.video_in2).currentData()
        if dev and dev == other:
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
            dev = None
            if hasattr(self, "log"):
                self.log.appendPlainText(f"{name}: that device is already the other "
                                         "input; pick another one")
        want = self.settings.value(key, "")
        modes.blockSignals(True)
        modes.clear()
        modes.addItem("default", None)
        if dev:
            for label, opts in video_input_modes(dev):
                modes.addItem(label, opts)
            i = modes.findText(want) if want else -1
            modes.setCurrentIndex(max(0, i))
        modes.blockSignals(False)
        modes.setEnabled(bool(dev))
        if apply is not None:
            apply(dev, modes.currentData())
        if not second and not dev and hasattr(self, "perf_ab")                 and self.perf_ab.value() != 100:
            self.perf_ab.setValue(100)                # no live picture: full B
            if hasattr(self, "log"):
                self.log.appendPlainText(f"{name}: off, A/B to full B")
        if second and hasattr(self, "through"):
            self._sync_hold_tape()
        if second and hasattr(self, "log"):
            if dev:
                self.log.appendPlainText(
                    f"{name}: {combo.currentText()}, W puts it on the B side"
                    if not self.video_second.isChecked() else
                    f"{name}: {combo.currentText()}, on the B side of the pedal")
            elif self.video_second.isChecked():
                self.log.appendPlainText(f"{name}: off, B is the take frames again")

    def _video_mode_changed(self, *_, second=False):
        """Another capture mode: the device is reopened with it."""
        combo, modes, key, apply, name = self._video_widgets(second)
        self.settings.setValue(key, modes.currentText() if modes.currentData() else "")
        dev = combo.currentData()
        if dev and apply is not None:
            apply(dev, modes.currentData())
            self.log.appendPlainText(f"{name}: {combo.currentText()} at "
                                     f"{modes.currentText()}")

    def _toggle_video_second(self, on):
        """W / the tick / a pad: the second input's picture as the B side of
        the pedal, in place of the take frames, or the take frames again."""
        if not hasattr(self, "backdrop"):
            return
        self.backdrop.set_second_on_b(on)
        self._sync_hold_tape()
        if on and not self.video_in2.currentData():
            self.log.appendPlainText("video input: no second device chosen, B stays "
                                     "the take frames (pick one next to 'second')")
        elif on:
            self.log.appendPlainText(f"video input: {self.video_in2.currentText()} on "
                                     "the B side of the pedal (W back to the take frames)")
        else:
            self.log.appendPlainText("video input: B is the take frames again")

    def _toggle_video_window(self, on):
        """The picture into a window of its own and back. The backdrop (the
        GL widget) moves between the two windows, its context made anew on
        the way (a black blink); the interface takes the main window's
        centre meanwhile, with the backdrop's own margins, and never hides.
        Fullscreen, from then on, is the picture window's."""
        self.settings.setValue("video/window", on)
        if not hasattr(self, "backdrop") or on == (self.picture_win is not None):
            return
        if self._fullscreen:
            self.toggle_fullscreen()            # whichever window had it
        self.hide_timer.stop()
        self._ui_key = None                     # hidden by its key or not: it shows
        self._show_ui()
        if on:
            win = PictureWindow(self)
            self.takeCentralWidget()            # the backdrop, kept
            self.backdrop.layout().removeWidget(self.ui)
            frame = QWidget()
            frame.setStyleSheet("background: #100907;")
            lay = QVBoxLayout(frame)
            lay.setContentsMargins(10, 10, 10, 10)
            lay.addWidget(self.ui)
            self.setCentralWidget(frame)
            win.lay.addWidget(self.backdrop)
            self.backdrop.detached = True
            self.picture_win = win
            geo = self.settings.value("video/window_geometry")
            if not (geo and win.restoreGeometry(geo)):
                others = [sc for sc in QApplication.screens() if sc is not self.screen()]
                if others:                      # the projector: the whole other screen
                    win.setGeometry(others[0].availableGeometry())
                else:
                    win.resize(960, 540)
                    win.move(self.pos() + QPoint(60, 60))
            win.show()
            self.ui.show()
            self.log.appendPlainText("video: the picture in its own window (F11 or a "
                                     "double-click there for fullscreen)")
        else:
            win = self.picture_win
            self.picture_win = None
            self.settings.setValue("video/window_geometry", win.saveGeometry())
            frame = self.takeCentralWidget()
            frame.layout().removeWidget(self.ui)
            win.lay.removeWidget(self.backdrop)
            self.backdrop.layout().addWidget(self.ui)
            self.backdrop.detached = False
            self.setCentralWidget(self.backdrop)
            self.ui.show()
            win.hide()
            win.deleteLater()
            frame.deleteLater()
            self.log.appendPlainText("video: the picture back in the main window")
            self._arm_hide()

    def _toggle_video_off(self, on):
        """V / the tick / a pad: the whole picture off (decoders closed, no
        repaint) or back on as it was."""
        self.settings.setValue("video/off", on)
        if not hasattr(self, "backdrop"):
            return
        self.backdrop.set_enabled(not on)
        if on:
            self.log.appendPlainText("video: off, decoders closed, no GPU work (V brings it back)")
        else:
            self.log.appendPlainText("video: on again")

    def _webcam_b(self):
        """The second video input stands in for the take frames on B."""
        return self.video_second.isChecked() and bool(self.video_in2.currentData())

    def _sync_hold_tape(self):
        """Webcam on B: the pedal moves the picture only, the tape's sound
        stays whole (the webcam brings none in); the section still comes in
        with the pedal. Off: equal power tape against section as usual."""
        if self.through is not None:
            self.through.hold_tape = self._webcam_b()

    def _toggle_live(self, on):
        """Live mode on: the song stops and its analysis is dropped, the
        input opens, the clock restarts on a downbeat and the clip is
        re-picked as for a new song. Off: capture closes, songs work again."""
        self._sec_idx = -1
        if on:
            if not self.player.replaying:            # (a recording listened to plays round the
                self.player.stop()                   # mix: the live input leaves it be)
            self._sections, self._sec_bounds, self._env = [], [], None
            self._outro = None
            name = self._stream_input()
            if name:                                 # the stream carries the live sound
                err = self.live.start_external(name, self.through.sr)
            else:
                err = self.live.start(self.live_device.currentData())
            if err:
                self.log.appendPlainText(f"live: {err}")
                self.live_on.setChecked(False)
                return
            self.tempo.downbeat()
            self._live_drop_t = None        # monotonic time of the last drop
            self._live_switch_t = time.monotonic()   # last clip switch
            self._last_beat_sync = None     # analyzer beat already applied
            self._last_auto_drop = None
            self._pick_song_video()
            self._look_idx = None
            if self.shader.currentText() == "off" and not self._shader_user_off:
                self.shader.setCurrentText(self._prev_shader_choice)
            self._live_timer.start(50)
            self.log.appendPlainText(
                f"live: on, {self.live.device_name}, {self.tempo.bpm:.1f} bpm. "
                "Tap T on the beat, D restarts the bar, L switches off")
        else:
            self._live_timer.stop()
            if self.live.running:
                self.live.stop()
                self.log.appendPlainText("live: off")
            self.live_level.setValue(0)

    # ---------- perform: live sections ----------
    def _perf_material_key(self):
        mode = self.perf_material.currentIndex()
        take_ids = tuple(t.idx for t in self.takes.takes if len(t.audio))
        listen = self.kit_listen.isChecked()           # the kit carved by ear, or not
        if take_ids and mode != 2:
            return ("takes", take_ids, listen)
        if mode == 1:
            return None
        # only what is ticked: the samples, and the ticked videos' soundtracks
        # when Video audio (Video tab) says so or no sample is ticked, as for
        # a song; nothing ticked anywhere is no material, never the whole folder
        files = tuple(str(p) for p in self.samples_tree.checked())
        videos = ()
        if self.video_audio.isChecked() or not files:
            videos = tuple(str(p) for p in self.videos_tree.checked())
        return ("samples", files, videos, listen) if files or videos else None

    def _perf_bank(self, key):
        """Material for `key`, built if needed (call on the render thread);
        the key's last field says whether the kit is carved by ear."""
        if self._perf_material and self._perf_material[0] == key:
            return self._perf_material[1]
        if key[0] == "takes":
            bank = self.takes.bank()
        else:
            import contextlib, io
            files = list(key[1])
            with contextlib.redirect_stdout(io.StringIO()):
                if key[2]:                       # the videos' soundtracks, extracted
                    tracks = E.extract_video_audio(key[2])   # once and cached (ffmpeg)
                    files += [E.VIDEO_AUDIO_DIR / n for n in tracks]
                bank = E.load_samples(files)
        mat = Material(bank, seed=random.randrange(1 << 30),
                       knobs=E.Knobs(kit_listen=bool(key[-1])))
        self._perf_material = (key, mat)
        return mat

    def _perf_key(self):
        """What a section is rendered from: the material, the kind, the
        tempo, and the Generate tab's knobs as of now, so a section rendered
        ahead with other knobs (a sub chance turned down, say) is stale and
        gets rendered again rather than played."""
        kind = self.perf_kind.currentText()
        stamp = (tuple(sorted(self._knobs_dict().items())),
                 tuple(sorted(self._section_kw().items())))
        return (self._perf_material_key(), kind, round(self.tempo.bpm, 1), stamp)

    PERF_RESTAMP_S = 0.5       # knobs quiet this long before the next section is redone

    def _perf_refresh_ready(self):
        """Every so often from the poll: the section rendered ahead no longer
        matches the knobs (or the kind, the tempo, the material) and the
        knobs have settled: render it again, so N still lands at once."""
        now = time.monotonic()
        key = self._perf_key()
        if key != self._perf_key_last:
            self._perf_key_last, self._perf_key_t = key, now
            return
        if (self._perf_ready is not None and self._perf_ready[0] != key
                and self._perf_busy is None and key[0] is not None
                and now - self._perf_key_t >= self.PERF_RESTAMP_S
                and self.through is not None and self.through.running):
            if self._perf_start("section", key):
                self.log.appendPlainText("perform: settings changed, the next section "
                                         "is rendered again")

    def _perf_render(self, key, kind_choice, knobs=None, kw=None):
        """Render thread: a section for `key`, stems resampled to the audio
        thread's rate; result lands in _perf_result. `knobs` and `kw` are the
        Generate tab as of the press (the sub, the gains, the chances, the
        pans, the drum style...)."""
        try:
            mat = self._perf_bank(key[0])
            if knobs is not None:
                mat.k = knobs                         # carving is cached, the knobs are live
            if not mat.ok:
                self._perf_result = ("error", "no material with sound (record a take, "
                                              "or tick samples or videos with sound)")
                return
            kind = random.choice(KINDS) if kind_choice == "random" else kind_choice
            sec = render_section(mat, seed=random.randrange(1 << 30), bpm=key[2],
                                 bars=8, kind=kind, **(kw or {}))
            sec.knobs, sec.kw, sec.mat_key = mat.k, dict(kw or {}), key[0]   # for a shuffle
            sr = self.through.sr if self.through is not None else 48000
            stems = {}
            for name, data in sec.stems.items():
                d = data if sr == E.SR else resample_poly(data, sr // 300, E.SR // 300, axis=0)
                stems[name] = np.ascontiguousarray(d.T.astype(np.float32))
            sec.swell = None                          # the break's cymbal swell, a bar
            try:
                sw = render_swell(mat, random.randrange(1 << 30), sec.bpm)
                if sw is not None:
                    if sr != E.SR:
                        sw = resample_poly(sw, sr // 300, E.SR // 300, axis=0)
                    sec.swell = np.ascontiguousarray(sw.T.astype(np.float32))
            except Exception as e:                    # noqa: BLE001 - a break without it
                print(f"perform: no swell for this section ({e})")
            self._perf_result = ("section", key, sec, stems)
        except Exception as e:                        # noqa: BLE001
            self._perf_result = ("error", f"render failed: {e}")

    def _perf_render_shot(self, key, knobs=None, kw=None):
        try:
            mat = self._perf_bank(key[0])
            if knobs is not None:
                mat.k = knobs
            if not mat.ok:
                self._perf_result = ("error", "no material with sound")
                return
            cur = self._perf_current                  # the playing section's feel, else the box's
            style = getattr(cur[0], "feel", None) if cur else None
            if not style:
                style = (kw or {}).get("feel")
                if style not in E.STYLE_FEEL:
                    style = (kw or {}).get("drum_style")
            shot = render_oneshot(mat, random.randrange(1 << 30), 60.0 / key[2],
                                  (kw or {}).get("pan_events", 0.5), E.style_feel(style))
            sr = self.through.sr if self.through is not None else 48000
            clip = shot["clip"] * shot["gain"]
            if sr != E.SR:
                clip = resample_poly(clip, sr // 300, E.SR // 300, axis=0)
            self._perf_result = ("shot", np.ascontiguousarray(clip.T.astype(np.float32)), shot)
        except Exception as e:                        # noqa: BLE001
            self._perf_result = ("error", f"one-shot failed: {e}")

    def perform_shuffle(self, part):
        """Randomize, F5-F8 (or the button; the code says shuffle): `part`
        (drums, layers, chops, events)
        of the current section rendered again from the material,
        a new sound in that part, the other three untouched, the loop
        where it is: on the next bar. A voice (KIT_PARTS, the R buttons):
        another sample carved into that drum, the hits as they are. The
        render takes a second, after whatever renders now; several
        presses queue up, one of each part (pressed again before it
        lands, the press is the same one)."""
        if self.through is None or not self.through.running:
            self.log.appendPlainText("perform: the audio output is not open (Settings tab)")
            self._shuffle_faces()
            return
        if self._perf_current is None:
            self.log.appendPlainText("randomize: no section yet, press N for one")
            self._shuffle_faces()
            return
        busy = self._perf_busy
        if part in self._shuffle_queue or part in self._shuffle_landing \
                or (busy is not None and busy[0] == "shuffle" and busy[1] == part):
            self._shuffle_faces()                     # pressed twice: one new sound
            return
        self._shuffle_queue.append(part)
        self._did(f"randomize {part} pressed")
        self._shuffle_kick()
        self._shuffle_faces()

    def _shuffle_faces(self):
        """The four buttons say where their shuffle is: queued, rendering,
        on its way to the bar, or nothing (plain, unlit)."""
        busy = self._perf_busy
        for part, btn in self.perf_shuffles.items():
            if busy is not None and busy[0] == "shuffle" and busy[1] == part:
                face = "rendering..."
            elif part in self._shuffle_landing:
                face = "on the bar..."
            elif part in self._shuffle_queue:
                face = "queued..."
            else:
                face = "randomize"
            if btn.text() != face:
                btn.setText(face)
            btn.setChecked(face != "randomize")
        for part, btn in self.perf_randoms.items():
            btn.setChecked(part in self._shuffle_queue or part in self._shuffle_landing
                           or (busy is not None and busy[0] == "shuffle" and busy[1] == part))

    def _shuffle_kick(self):
        """The next shuffle asked, once the render thread is free."""
        if not self._shuffle_queue or self._perf_busy is not None:
            return
        cur = self._perf_current
        if cur is None:
            self._shuffle_queue.clear()
            return
        part = self._shuffle_queue.pop(0)
        sec, stems, _sr = cur
        salts, force = dict(sec.salts), set(sec.force)
        kit_salts = dict(getattr(sec, "kit_salts", {}))
        if part in KIT_PARTS:                         # the sound only
            kit_salts[part] = kit_salts.get(part, 0) + 1
        else:
            salts[part] = salts.get(part, 0) + 1
            force.add(part)
        mat_key = self._perf_material_key() or getattr(sec, "mat_key", None)
        if mat_key is None:
            self.log.appendPlainText("randomize: no material (record a take, or tick samples or videos)")
            self._shuffle_faces()
            return
        self._perf_busy = ("shuffle", part)
        threading.Thread(target=self._perf_render_shuffle,
                         args=(mat_key, sec, stems, part, salts, force, kit_salts),
                         daemon=True, name="gacha-render").start()
        self.log.appendPlainText(f"randomize {part}: rendering...")

    def _perf_render_shuffle(self, mat_key, sec, stems, part, salts, force, kit_salts):
        """Render thread: `sec` again with the same seed, kind, tempo,
        knobs and shape, `part`'s salt moved on (and that part forced in),
        then only that part's stems (SHUFFLE_STEMS: the sub with the drums,
        the layers and the chops) into a copy of `stems` at the player's
        rate, its events in place
        of the old part's. Lands in _perf_result."""
        try:
            mat = self._perf_bank(mat_key)
            mat.k = getattr(sec, "knobs", mat.k)
            if not mat.ok:
                self._perf_result = ("error", "no material with sound")
                return
            kw = dict(getattr(sec, "kw", {}))
            if sec.kind == "intro" and sec.style:        # the shape pinned, not drawn again
                kw["intro_style"] = sec.style
            elif sec.kind == "outro" and sec.style:
                kw["outro_style"] = sec.style
            new = render_section(mat, seed=sec.seed, bpm=sec.bpm, bars=sec.bars, kind=sec.kind,
                                 salts=salts, force=force, kit_salts=kit_salts, **kw)
            sr = self.through.sr if self.through is not None else 48000
            out = dict(stems)
            for name in SHUFFLE_STEMS[part]:
                d = new.stems[name]
                d = d if sr == E.SR else resample_poly(d, sr // 300, E.SR // 300, axis=0)
                out[name] = np.ascontiguousarray(d.T.astype(np.float32))
            roles = set(SHUFFLE_ROLES[part])
            events = sorted([e for e in sec.events if e[5] not in roles]
                            + [e for e in new.events if e[5] in roles], key=lambda e: e[0])
            self._perf_result = ("shuffle", part, sec, new, out, events, salts, force, kit_salts)
        except Exception as e:                        # noqa: BLE001
            self._perf_result = ("error", f"randomize failed: {e}")

    SHUFFLE_NOTES = {"drums": ("drums", "sub"), "layers": ("layer", "sub"),
                     "chops": ("chops",), "events": ("event", "swell", "collage")}

    def _perf_shuffled(self, part, sec, new, out, events, salts, force, kit_salts):
        """A shuffle's render landed: into the section it was for, if that
        is still the current one, and onto the player on the bar if it plays."""
        cur = self._perf_current
        if cur is None or cur[0] is not sec:
            self.log.appendPlainText(f"randomize {part}: the section moved on, dropped")
            self._shuffle_faces()
            return
        heads = self.SHUFFLE_NOTES.get(part, ())
        own = lambda note: note.split(" ", 1)[0] in heads   # noqa: E731
        sec.salts, sec.force, sec.events, sec.kit_salts = salts, force, events, kit_salts
        sec.notes = [n for n in sec.notes if not own(n)] + [n for n in new.notes if own(n)]
        starts = dict(getattr(sec, "onsets", None) or {})   # where the samples start (the decay)
        for name in SHUFFLE_STEMS[part]:
            sec.stems[name] = new.stems[name]
            starts[name] = list((getattr(new, "onsets", None) or {}).get(name, ()))
        sec.onsets = starts
        if "sub" in SHUFFLE_STEMS[part]:              # the sub rendered again: its key and notes
            sec.root, sec.mode = new.root, getattr(new, "mode", None)
            sec.sub_notes = dict(getattr(new, "sub_notes", {}))
        self._perf_current = (sec, out, cur[2])
        self._pad_cache.clear()                       # the pads follow the section's kit
        if part in KIT_PARTS:
            srcs = sorted({e[1] for e in new.events if e[5] == part})
            what = f"{part} <- {', '.join(srcs)}" if srcs else "not in this section"
        else:
            what = "; ".join(n for n in new.notes if own(n)) or "nothing in it"
        la = self.through
        pl = la.player if la is not None and la.running else None
        if self._perf_playing is sec and pl is not None and pl.playing:
            t, t0 = time.time(), time.perf_counter()
            pl.replace(out, events, style=getattr(sec, "drum_style", None),
                       root=getattr(sec, "root", None), mode=getattr(sec, "mode", None),
                       sub=getattr(sec, "sub_notes", None), onsets=sec.onsets)
            self._did(f"randomize {part} handed to the engine", time.perf_counter() - t0, t)
            self._shuffle_landing.append(part)
            self.log.appendPlainText(f"randomize {part}: {what}; on the bar")
        else:
            self.log.appendPlainText(f"randomize {part}: {what}; with the next start")
        self._shuffle_faces()

    def _perf_start(self, what, key):
        if self._perf_busy is not None:
            return False
        self._perf_busy = (what, key)
        target = self._perf_render if what == "section" else self._perf_render_shot
        # the Generate tab as of this press, read here: Qt widgets stay on
        # this thread; so a kick gain or a pan moved between two N lands
        knobs, kw = self._knobs(), self._section_kw()
        args = (key, self.perf_kind.currentText(), knobs, kw) if what == "section" \
            else (key, knobs, kw)
        threading.Thread(target=target, args=args, daemon=True, name="gacha-render").start()
        return True

    def perform_next(self):
        """N: the next section, on the bar. Uses the pre-rendered one when it
        matches the material, kind and tempo; else renders and plays when done."""
        if self.through is None or not self.through.running:
            self.log.appendPlainText("perform: the audio output is not open (Settings tab)")
            return
        key = self._perf_key()
        if key[0] is None:
            self.log.appendPlainText("perform: no material (record a take, or tick samples or videos)")
            return
        self._did("next section asked")
        if self._perf_ready is not None and self._perf_ready[0] == key:
            self._perf_play(*self._perf_ready[1:])
            self._perf_ready = None
            self._perf_start("section", key)          # the one after, ahead of time
        else:
            self._perf_want = True
            self._perf_ready = None
            if not self._perf_start("section", key):
                self.perf_status.setText("rendering, the next lands when ready...")

    def _perf_play(self, sec, stems):
        pl = self.through.player
        bar_t0 = None
        if not pl.playing:                  # from silence: the running clock's bar, or Link's
            bar_t0 = self._clock_bar_t0() if self._clock_run else self._link_bar_t0()
        if not pl.playing:                  # from silence: a new song for the picture too,
            self._pick_song_video()         # a ticked video instead of whatever was on
            self._live_switch_t = time.monotonic()
        # an outro is entered at its second half: four bars of groove into
        # the ending effect and the ring-out, then the stop
        start_bar = sec.bars // 2 if sec.kind == "outro" else 0
        self._auto_mc_arm(sec)              # the box's moves for it, armed before it is queued
        t, t0 = time.time(), time.perf_counter()
        pl.queue(stems, sec.events, sec.bpm, sec.bars, bar_t0, start_bar,
                 style=getattr(sec, "drum_style", None), root=getattr(sec, "root", None),
                 mode=getattr(sec, "mode", None), sub=getattr(sec, "sub_notes", None),
                 onsets=getattr(sec, "onsets", None))   # where its samples start: the decay
        self._did("next section handed to the engine", time.perf_counter() - t0, t)
        if self._shuffle_landing:                     # the queued section replaces everything
            self._shuffle_landing = []
            self._shuffle_faces()
        self._perf_playing = sec
        self._perf_current = (sec, stems, self.through.sr)   # what a start brings back
        self.perf_next_btn.setText("next section")           # from here on N moves on
        self._auto_fx_pending = (self._auto_fx_styles(sec),      # applied as it lands on the bar
                                 getattr(sec, "seed", None))
        wait = "" if bar_t0 is None or bar_t0 <= time.monotonic() \
            else f", on the Link bar in {bar_t0 - time.monotonic():.1f} s"
        self.log.appendPlainText(f"section: {sec.kind} {sec.bpm:.0f} bpm, "
                                 f"{'; '.join(sec.notes)}{wait}")

    LINK_GRACE = 0.25          # beats: this far past the session's bar, start late into it

    def _link_bar_t0(self):
        """Starting a section from silence with Link on: the monotonic time
        of the session's bar to start it on, the next one, or the one that
        began less than LINK_GRACE beats ago (a peer's play is seen a poll
        late), the loop then entered that far in. Alone in the session the
        session's bar is moved to now instead and the start is immediate
        (None), so the peers that join later share our bar."""
        if not self._link_active():
            return None
        if self.link.peers == 0:
            self.link.restart_bar()
            return None
        bpm, _beat, phase = self.link.snapshot()
        now = time.monotonic()
        beat_s = 60.0 / max(20.0, bpm)
        if phase < self.LINK_GRACE:
            return now - phase * beat_s
        return now + (LinkClock.QUANTUM - phase) * beat_s

    def perform_stop(self):
        """Shift+N: stop the section on the bar, and the clock with it; with
        none playing, stop the clock when it runs, else start it (a Link
        peer's stop and play do the same)."""
        la = self.through
        pl = la.player if la is not None and la.running else None
        if pl is None:                                 # N says so too: nothing can start
            self.log.appendPlainText("perform: the audio output is not open (Settings tab)")
        if pl is not None and not pl.playing and pl.pending is None:
            if self._clock_run:
                self._clock_stop("stop")
            else:
                self.perform_start()
            return
        if self._clock_run and pl is not None and not pl.playing:
            self._clock_stop("stop")                   # queued, never sounded: the clock stops now
        self._clock_run = False                        # (playing: the engine's Stop leaves with the clear)
        self._perf_want = False                        # a render on its way stays quiet
        if la is not None:
            la.player.clear()
            if la.running:
                la.loop.stop()                         # the loop with it, on the same bar; it
                                                       # stays, and comes back with the clock
        if self._shuffle_landing:                      # it is in the section, for the next start
            self._shuffle_landing = []
            self._shuffle_faces()
        self._perf_playing = None
        self._perf_hold = None
        self.backdrop.override = None
        self.perf_status.setText("no section")

    def perform_start(self, source="stop"):
        """Start the clock: its bar restarts now (on the Link session's bar
        with peers), a MIDI Start leaves on it and the peers get play; the
        current section, the one that played last (stopped by Shift+N or a
        Link peer), comes back on that bar as it was, nothing new is
        rendered. With none the clock runs alone and N lands on its bar."""
        la = self.through
        if la is None or not la.running:
            self.log.appendPlainText("perform: the audio output is not open (Settings tab)")
            return False
        pl = la.player
        if pl.playing or pl.pending is not None or self._clock_run:
            return True                                # already on, or on its way
        t0 = self._link_bar_t0()                       # the session's bar, or (alone) ours, now
        if t0 is None:
            t0 = time.monotonic()
            if self._loop_fit is not None and not self._link_active():
                t0 += self.LOOP_LEAD                   # a loop waits: its first hit whole
        self.tempo.downbeat(t0)
        self._clock_run = True
        la.clock_cmd = ("start", t0)
        self._link_transport(True)
        self._loop_resume(la)                          # the loop that stopped with the clock
        cur = self._perf_current
        if cur is None or cur[2] != la.sr:
            self.log.appendPlainText(f"{source}: the clock starts, N for a section")
            return True
        sec, stems, _sr = cur
        self._perf_play(sec, stems)
        self.log.appendPlainText(f"{source}: the clock starts, the section again with it")
        return True

    def _clock_stop(self, source):
        """The clock stopped with no section on: a MIDI Stop, the peers get
        stop, the clock runs free again (the bar keeps counting)."""
        self._clock_run = False
        la = self.through
        if la is not None and la.running:
            la.clock_cmd = ("stop",)
            la.loop.stop(now=True)                     # the loop with it; it stays for the start
        self._link_transport(False)
        self.log.appendPlainText(f"{source}: the clock stops")

    @staticmethod
    def _heard(la, t):
        """When what the engine rendered at monotonic `t` is heard: the
        clock's downbeat is a heard time (a section starts on it as heard,
        the MIDI clock ticks on it, the loop sits on it)."""
        return t + la.out_latency_ms / 1000.0

    def _clock_bar_t0(self):
        """The clock running: the monotonic time of its bar to land a
        section on, the next one, or the one that began less than
        LINK_GRACE beats ago (entered that far in, as with a Link bar)."""
        now = time.monotonic()
        bar_s = 4 * 60.0 / max(1e-6, self.tempo.bpm)
        k = math.floor((now - self.tempo.anchor) / bar_s)
        t0 = self.tempo.anchor + k * bar_s
        if now - t0 < self.LINK_GRACE * bar_s / 4:
            return t0
        return t0 + bar_s

    PAD_ROLL = 4                   # a hat stutter pad: this many hits, a 1/32 apart

    def perform_hit(self, role, vel=1.0):
        """A drum pad: `role`'s hit from the material (the kit the sections
        are carved from), at `vel` 0..1 (the velocity layer and the gain),
        into its voice's rack on the quantize grid, over the tape whatever
        the pedal says, and its note to the MIDI out at the same instant.
        No material: the note alone (a Model:Cycles plays it)."""
        la = self.through
        if la is None or not la.running:
            self.log.appendPlainText("perform: the audio output is not open (Settings tab)")
            return
        vel = max(0.0, min(1.0, float(vel)))
        clip = None
        mat = self._perf_material[1] if self._perf_material else None
        src = "hihat" if role == "glitch" else role
        sec = self._perf_current[0] if self._perf_current else None
        salt = getattr(sec, "kit_salts", {}).get(role, 0) if sec is not None else 0
        variants = mat.kit_for(src, salt)[0] if mat is not None else []   # the section's sound
        if variants:
            rr = self._pad_rr.get(src, 0)
            self._pad_rr[src] = rr + 1
            layer = 0 if vel < 0.5 else 1 if vel < 0.85 else 2
            key = (id(mat), src, salt, rr % len(variants), layer, la.sr)
            clip = self._pad_cache.get(key)
            if clip is None:
                hit = variants[rr % len(variants)][layer]
                if la.sr != E.SR:
                    hit = resample_poly(hit, la.sr // 300, E.SR // 300, axis=0)
                clip = np.ascontiguousarray(hit.T.astype(np.float32))
                if role == "glitch":                   # the stutter: a short roll of the hat
                    step = int(la.sr * 60.0 / max(1e-6, self.tempo.bpm) / 8)
                    n = clip.shape[1] + step * (self.PAD_ROLL - 1)
                    roll = np.zeros((2, n), np.float32)
                    for k in range(self.PAD_ROLL):
                        roll[:, k * step:k * step + clip.shape[1]] += clip * (0.9 ** k)
                    clip = roll
                if len(self._pad_cache) > 64:
                    self._pad_cache.clear()
                self._pad_cache[key] = clip
            clip = clip * (0.4 + 0.6 * vel)
        la.pad_hit(role, clip, vel)
        self.perf_status.setText(f"{VOICE_LABELS.get(role, role)} hit, {vel:.2f}")

    def perform_event(self):
        """E: a one-shot from the material, on the quantize grid."""
        if self.through is None or not self.through.running:
            self.log.appendPlainText("perform: the audio output is not open (Settings tab)")
            return
        key = self._perf_key()
        if key[0] is None:
            return
        self._perf_start("shot", key)

    def perform_break(self, kind="glitch"):
        """A break of `kind` (gacha_audio.BREAK_KINDS; None: the Break row's
        box, random drawing one) on the 4-bar phrase's last bar, then the
        next section on the one (the pre-rendered one when it fits); a
        rewind brings the same section back instead and queues nothing."""
        if self.through is None or not self.through.running:
            self.log.appendPlainText("perform: the audio output is not open (Settings tab)")
            return
        if kind is None:
            kind = self.perf_break_kind.currentText()
        if kind == "random":
            kind = random.choice(BREAK_KINDS)
        if kind == "break":
            kind = "repeat"
        pl = self.through.player
        if pl.playing and not pl.filling:
            swell = getattr(self._perf_playing, "swell", None) if kind == "repeat" else None
            self._did(f"break ({kind}) armed")
            pl.fill(kind, swell)
            if kind == "rewind":
                self.log.appendPlainText("rewind: on the phrase's last bar, then the same "
                                         "section from the top" + (", or the one queued"
                                                                   if pl.pending else ""))
                return                                 # no next: the loop starts over
            self.log.appendPlainText(f"{kind}: on the phrase's last bar, then next"
                                     + ("" if kind != "repeat" or swell is not None
                                        else " (no swell for this section)"))
        self.perform_next()                            # queued: lands when the break ends

    BURST_MIN_SHOW = 0.08          # s: a 10 ms burst still flashes two screen frames

    def perform_burst(self):
        """B: `burst_len` ms of the material from a random spot, on the
        quantize grid, over the tape; the frame it was cut from takes the
        picture while it sounds."""
        if self.through is None or not self.through.running:
            self.log.appendPlainText("perform: the audio output is not open (Settings tab)")
            return
        key = self._perf_key()
        if key[0] is None:
            self.log.appendPlainText("perform: no material (record a take, or tick samples or videos)")
            return
        length = self.burst_len.value() / 1000.0
        take = None
        if key[0][0] == "takes":
            takes = [t for t in self.takes.takes if len(t.audio)]
            pool = [t for t in takes if t.frames] or takes
            take = random.choice(pool)
            audio, src = take.engine_audio(), take.name
        else:                                          # rehearsal: the sample bank
            if not (self._perf_material and self._perf_material[0] == key[0]):
                self.log.appendPlainText("burst: material not loaded yet, fire an event "
                                         "(E) or a section (N) first")
                return
            mat = self._perf_material[1]
            src = random.choice(mat.names)
            audio = mat.bank[src]
        off = random.uniform(0.0, max(0.0, len(audio) / E.SR - length))
        clip = cut_burst(audio, E.SR, off, length, self.through.sr)
        self._did("burst")
        num = self.through.player.fire(clip, now=True)
        frame = take is not None and bool(take.frames)
        self._burst = (num, max(length, self.BURST_MIN_SHOW), take, off) if frame else None
        self.log.appendPlainText(f"burst <- {src} @ {off:.1f} s, {length * 1000:.0f} ms"
                                 + ("" if frame else " (no picture)"))

    def _burst_gain(self):
        """The bursts' volume as the engine's burst_gain: the slider's square
        (the racks' taper, unity at the top)."""
        return (self.burst_vol.value() / 100.0) ** 2

    def _burst_vol_changed(self, value):
        """The bursts' volume: remembered, and to the engine, which ramps to it."""
        self.settings.setValue("perform/burst_vol", int(value))
        la = getattr(self, "through", None)
        if la is not None:
            la.burst_gain = self._burst_gain()

    def _burst_len_frac(self, x):
        """A knob over 10 ms .. 1 s on a log scale: halfway is 100 ms."""
        lo, hi = self.burst_len.minimum(), self.burst_len.maximum()
        self.burst_len.setValue(lo * (hi / lo) ** max(0.0, min(1.0, x)))

    def _burst_frame(self):
        """The burst's picture while it sounds: the take's frames running
        from the cut point, in step with the sound, from the moment the
        player started it (on the grid). None before and once it is over."""
        if self._burst is not None:
            num, show, take, off = self._burst
            la = self.through
            fired = la.player.burst_fired if la is not None else None
            if fired is None or fired[0] < num:
                return None                        # waiting for the grid
            t0 = fired[1]
            now = time.monotonic()
            if now < t0 + show:
                return take.frame_at(off + max(0.0, now - t0))
            self._burst = None
        return None

    def _perf_stem(self, stem, on):
        """F1-F4: a stem in or out, for the section and a song alike, on
        the quantize grid."""
        if self.through is not None:
            self.through.switch("stem", stem, on)

    def _perf_stem_solo(self, stem, on):
        """A stem soloed (Ctrl+Shift+F1-F4): the others out while any is,
        on the grid, for the section and a song alike."""
        if self.through is not None:
            self.through.switch("stem_solo", stem, on)

    def _perf_voice(self, v, on):
        """A drum voice in or out, on the grid; its MIDI notes with it."""
        if self.through is not None:
            self.through.switch("voice", v, on)

    def _perf_solo(self, v, on):
        if self.through is not None:
            self.through.switch("solo", v, on)

    def _voices_reset(self):
        """Shift+F8: every stem and every voice in, no solo anywhere, the
        voice racks clean, each knob at its rest (the effects 0, the decay
        1; the stems' racks are the mix: left alone)."""
        for stem in STEMS:
            self.perf_stem_solos[stem].setChecked(False)
            self.perf_stems[stem].setChecked(False)   # the M off: the stem in
        for v in VOICES:
            self.perf_solos[v].setChecked(False)
            self.perf_voices[v].setChecked(False)     # the M off: the voice in
            for key, *_ in AUDIO_FX:
                self.afx[(v, key)].setValue(AFX_REST[key])
            self.afx[(v, "vol")].setValue(1.0)

    # ---- auto song: the set played by itself over the style and the feel
    def _auto_song_changed(self, on, pl=None):
        """The tick: on, a plan for the section playing from where it is;
        off, everything auto song holds let go (its mutes, the repeat run,
        the freeze) and the plan dropped."""
        self.settings.setValue("perform/auto_song", bool(on))
        self.perf_auto_material.setEnabled(bool(on))   # auto material is auto song's
        if not on:
            self._auto_song_release()
            self.log.appendPlainText("auto song: off")
            return
        if pl is None:
            pl = self._player()
        if pl is not None and pl.playing:
            self._auto_song_plan(pl, start_bar=pl.pos_s() * pl.bpm / 240.0)
        else:
            self.log.appendPlainText("auto song: on, waiting for a section (N)")

    def _auto_song_plan(self, pl, start_bar=0.0, only_if_stale=False):
        """A section's plan (AUTO_SONG): the bars to the next change, a
        plain next or a break of a random kind; the next section's kinds
        set in the boxes now, so it renders ahead and lands on the bar
        (never an intro, an outro or a kind in AUTO_SONG["skip_kinds"]:
        overload); and the moves on the way: a stem out
        for a beat to two bars, a stem's decay ridden for one to four bars
        (closing, opening or held; inside the loop's pass, on whole bars)
        or, in a pass without that, its decay random raised (held, rising
        or falling),
        rarely the repeat held in one of three
        shapes (auto_song_run), a freeze for an eighth, a burst, none of
        them over the change. `start_bar`: where the loop is now (the tick
        turned on mid-section); the timeline counts bars from the loop's
        current pass. `only_if_stale` keeps a plan made this half second
        (a drop that came with a swap)."""
        if not getattr(self, "perf_auto_song", None) or not self.perf_auto_song.isChecked():
            return
        a = self._auto_song
        if only_if_stale and a is not None and time.monotonic() - a["t0"] < 0.5:
            return
        self._auto_song_release()
        C = AUTO_SONG
        bars = int(getattr(pl, "bars", 8) or 8)
        cur = float(start_bar)
        lens = [(L, w) for L, w in C["lengths"] if L >= cur + 4]
        if lens:
            T = random.choices([L for L, _w in lens], [w for _L, w in lens])[0]
        else:
            T = int(math.ceil((cur + 4) / bars)) * bars
        how = "break" if random.random() < C["break"] else "next"
        kind = random.choice(BREAK_KINDS) if how == "break" else None
        said = []
        pool = [x for x in KINDS if x not in C["skip_kinds"]]   # the kinds it may draw
        if how == "break" or random.random() < C["kind_next"]:
            now_k = self.perf_kind.currentText()
            k = random.choice([x for x in pool if x != now_k] or pool)
            self.perf_kind.setCurrentText(k)
            said.append(f"next kind {k}")
        if random.random() < C["drum_kind"]:
            dk = random.choices(list(DRUM_KINDS[:2]) + pool, [4, 2] + [1] * len(pool))[0]
            if dk != self.perf_drum_kind.currentText():
                self.perf_drum_kind.setCurrentText(dk)
                said.append(f"drum kind {dk}")
        if self.perf_auto_material.isChecked() and random.random() < C["material"]:
            drawn = self._auto_song_material()
            if drawn:
                said.append(drawn)
        first_ok, last_ok = max(1.0, cur + 0.5), float(T - 2)
        events = []
        stems = [s for s, _w in C["mute_stems"]]
        s_w = [w for _s, w in C["mute_stems"]]
        m_len = [L for L, _w in C["mute_bars"]]
        m_w = [w for _L, w in C["mute_bars"]]
        for p in range(max(1, T // bars)):
            if random.random() < C["mute_pass"]:
                b = p * bars + random.randrange(bars * 4) / 4.0
                L = random.choices(m_len, m_w)[0]
                if first_ok <= b and b + L <= last_ok:
                    events.append((b, "mute", (random.choices(stems, s_w)[0], L)))
        rides = []                                         # (bar, what, stem, bars, amount, shape)
        for p in range(max(1, T // bars)):                 # a pass: a decay ride, else maybe a
            for what, amount in (("decay", C["decay_depth"]), ("rand", C["rand_amount"])):   # random one
                if random.random() >= C[f"{what}_pass"]:
                    continue
                L = random.choices(*zip(*C[f"{what}_bars"]))[0]
                if L >= bars:                              # a ride is a part of the loop
                    continue
                b = float(p * bars + random.randrange(int(bars - L) + 1))   # ends inside its pass
                if first_ok <= b - self.AUTO_DECAY_LEAD and b + L <= last_ok:
                    rides.append((b, what, random.choices(*zip(*C[f"{what}_stems"]))[0], L,
                                  round(random.uniform(*amount), 2),
                                  random.choices(*zip(*C[f"{what}_shapes"]))[0]))
                    break                                  # one ride a pass
        ladder = None
        run = auto_song_run()                              # the shape, if it is held at all
        total = sum(h for _d, h in run)
        if random.random() < C["ladder"]:
            lo, hi = int(math.ceil(first_ok)), int(math.floor(last_ok - total))
            if hi >= lo:
                ladder = float(random.randint(lo, hi))
                events.append((ladder, "ladder", ()))
        if last_ok - first_ok >= 0.5:
            if random.random() < C["freeze"]:
                events.append((random.randrange(int(first_ok * 4), int(last_ok * 4)) / 4.0,
                               "freeze", (0.125,)))
            if random.random() < C["burst"]:
                events.append((random.randrange(int(first_ok * 16), int(last_ok * 16)) / 16.0,
                               "burst", ()))
        if ladder is not None:                            # nothing else over the run
            def clear(e):
                end = e[0] + (e[2][1] if e[1] == "mute" else e[2][0] if e[1] == "freeze" else 0.0)
                return e[1] == "ladder" or end <= ladder or e[0] >= ladder + total
            events = [e for e in events if clear(e)]
            rides = [r for r in rides if r[0] + r[3] <= ladder or r[0] >= ladder + total]
        for b, what, stem, L, amount, shape in rides:      # armed a beat ahead, taken out a beat after
            events.append((b - self.AUTO_DECAY_LEAD, what, (stem, L, amount, shape, b)))
            events.append((b + L + self.AUTO_DECAY_LEAD, what + "_end", (stem, b)))
        events.sort(key=lambda e: e[0])
        self._auto_song = {"T": T, "how": how, "kind": kind, "events": events, "loops": 0,
                           "last": None, "t": cur, "fired": False, "muted": {}, "ladder": None,
                           "run": run, "freeze_until": None, "t0": time.monotonic(),
                           "bars": bars}
        self.log.appendPlainText(
            f"auto song: {how}{' ' + kind if kind else ''} at bar {T}"
            + (f" ({', '.join(said)})" if said else "")
            + (f"; {len(events) - len(rides)} move(s) on the way" if events else ""))

    AUTO_DECAY_LEAD = 0.25         # bars: a decay ride is handed to the engine this long before
                                   # its bar and taken out this long after its end

    def _auto_song_material(self):
        """Auto material: the material's tree (the samples, or the videos
        when they are the material) ticked anew, one to four of its files
        at random (AUTO_SONG["material_n"]), the rest unticked; takes as the
        material are left alone. The next section renders from it (the
        key changes, _perf_refresh_ready). Returns a word for the log, or
        None when nothing was drawn."""
        key = self._perf_material_key()
        if key is None or key[0] != "samples":
            return None
        tree = self.samples_tree if key[1] else self.videos_tree
        leaves = tree._leaves()
        if not leaves:
            return None
        C = AUTO_SONG
        n = random.choices([k for k, _w in C["material_n"]], [w for _k, w in C["material_n"]])[0]
        pick = set(random.sample(range(len(leaves)), min(n, len(leaves))))
        tree._loading = True                           # one save, one changed signal
        try:
            for i, it in enumerate(leaves):
                it.setCheckState(0, Qt.Checked if i in pick else Qt.Unchecked)
        finally:
            tree._loading = False
        tree._on_changed()
        what = "videos" if tree is self.videos_tree else "samples"
        names = ", ".join(tree.name(leaves[i].data(0, Qt.UserRole)) for i in sorted(pick))
        return f"{what} <- {names}"

    def _auto_song_tick(self, pl):
        """Every poll while a section plays: the bars since the plan's
        pass (the loop's wraps counted), the change on its bar (a break two
        bars before it, so it waits for the phrase's last bar; a next in
        the bar before it), the moves at their bar, and the ends of what is
        held: the mutes, the repeat run's steps, the freeze."""
        a = self._auto_song
        if a is None or not self.perf_auto_song.isChecked():
            return
        bars = int(pl.bars or 8)
        bar_pos = pl.pos_s() * pl.bpm / 240.0
        if pl.filling:                                   # a break owns the bar
            a["last"] = None
            return
        if a["last"] is not None and bar_pos < a["last"] - bars / 2.0:
            a["loops"] += 1                              # the loop came round
        a["last"] = bar_pos
        t = a["t"] = a["loops"] * bars + bar_pos
        if not a["fired"]:
            if a["how"] == "break" and t >= a["T"] - 2:
                a["fired"] = True
                self._auto_did(self.perform_break, a["kind"])
            elif a["how"] == "next" and t >= a["T"] - 1:
                a["fired"] = True
                self._auto_did(self.perform_next)
        while a["events"] and a["events"][0][0] <= t:
            at, what, args = a["events"].pop(0)
            self._auto_did(self._auto_song_do, what, args, at)
        for stem, until in list(a["muted"].items()):
            if t >= until:
                del a["muted"][stem]
                cb = self.perf_stems.get(stem)
                if cb is not None and cb.isChecked():
                    cb.setChecked(False)
        lad = a["ladder"]
        while lad is not None and t >= lad["next"]:        # a stage, or several in one poll
            lad["stage"] += 1
            if lad["stage"] < len(a["run"]):
                div, hold = a["run"][lad["stage"]]
                self.rep_div.setCurrentText(div)
                lad["next"] += hold
            else:
                a["ladder"] = None
                self._rep_hold("auto", False)
                self.rep_div.setCurrentText(lad["div"])
                lad = None
        if a["freeze_until"] is not None and t >= a["freeze_until"]:
            a["freeze_until"] = None
            self._freeze_hold("auto", False)

    def _auto_song_do(self, what, args, at):
        """One of the plan's moves, at its bar `at`: a stem out (never one
        you muted, one at a time), the repeat run (not while you hold the
        repeat), a freeze (not while you hold it), a burst, a ride on a
        stem's decay or its decay random handed to the engine (a beat ahead
        of its bar) or taken out."""
        a = self._auto_song
        if what == "mute":
            stem, L = args
            cb = self.perf_stems.get(stem)
            if cb is None or cb.isChecked() or a["muted"]:
                return
            cb.setChecked(True)
            self._did(f"stem {stem} out")
            a["muted"][stem] = at + L
            self.log.appendPlainText(f"auto song: {stem} out for {L:g} bar{'s' if L > 1 else ''}")
        elif what == "ladder":
            if self._rep_sources or a["ladder"] is not None:
                return
            run = a["run"]
            div, hold = run[0]
            a["ladder"] = {"stage": 0, "next": at + hold, "div": self.rep_div.currentText()}
            self.rep_div.setCurrentText(div)
            self._did("the repeat run")
            self._rep_hold("auto", True)
            shape = ", ".join(dict.fromkeys(d for d, _h in run))
            self.log.appendPlainText(f"auto song: the repeat, {shape} over "
                                     f"{sum(h for _d, h in run):g} bar(s)")
        elif what == "freeze":
            if self._freeze_sources:
                return
            self._did("a freeze")
            self._freeze_hold("auto", True)
            a["freeze_until"] = at + float(args[0])
            self.log.appendPlainText("auto song: a freeze for an eighth")
        elif what == "burst":
            self.perform_burst()
            self.log.appendPlainText("auto song: a burst")
        elif what in ("decay", "rand"):
            # a ride: a move on the stem's decay knob, or on its decay random,
            # run by the audio engine on the loop like auto fx's (the decay in
            # force is the knob's times 1 - the move, the random the larger of
            # the knob and the move), so the stem is whole again on the very
            # bar line; the knob itself is never written
            stem, L, amount, shape, b = args
            cb = self.perf_stems.get(stem)
            if cb is None or cb.isChecked():           # out (yours or ours): nothing to ride
                return
            dest = f"afx_{stem}_{'decay' if what == 'decay' else 'decayrnd'}"
            self._auto_song_moves.append((dest, (b % a["bars"]) * 4.0, L * 4.0, amount,
                                          {"close": "in", "rise": "in", "open": "out",
                                           "fall": "out"}.get(shape, "hold")))
            self._did(f"{stem} decay{'' if what == 'decay' else ' random'} ride")
            self._auto_fx_send()
            span = f"{L:g} bar{'s' if L > 1 else ''}"
            if what == "decay":
                word = {"close": "closing over", "open": "cut short, opening over"}.get(
                    shape, "cut short for")
                self.log.appendPlainText(f"auto song: {stem} decay {word} {span}, down to "
                                         f"{1.0 - amount:.2f} of its knob")
            else:
                word = {"rise": "rising over", "fall": "falling over"}.get(shape, "for")
                self.log.appendPlainText(f"auto song: {stem} decay random {word} {span}, "
                                         f"{round(100 * amount)} % of its samples cut short "
                                         "at its height")
        elif what in ("decay_end", "rand_end"):
            stem, b = args
            dest = f"afx_{stem}_{'decay' if what == 'decay_end' else 'decayrnd'}"
            start = (b % a["bars"]) * 4.0
            keep = [m for m in self._auto_song_moves if (m[0], m[1]) != (dest, start)]
            if len(keep) != len(self._auto_song_moves):
                self._auto_song_moves = keep
                self._auto_fx_send()

    def _auto_song_release(self):
        """What auto song holds, let go: its mutes (yours stay), the repeat
        run (the division back), the freeze, a decay ride in the engine; the
        plan dropped."""
        a = self._auto_song
        self._auto_song = None
        if self._auto_song_moves:
            self._auto_song_moves = []
            self._auto_fx_send()
        if a is None:
            return
        for stem in list(a["muted"]):
            cb = self.perf_stems.get(stem)
            if cb is not None and cb.isChecked():
                cb.setChecked(False)
        if a["ladder"] is not None:
            self._rep_hold("auto", False)
            self.rep_div.setCurrentText(a["ladder"]["div"])
        if a["freeze_until"] is not None:
            self._freeze_hold("auto", False)

    def _auto_song_stop(self):
        """The section stopped: nothing to conduct until the next one."""
        if self._auto_song is not None:
            self._auto_song_release()

    def _auto_song_note(self, pl):
        """The status line's word on the plan: the bars to the change."""
        a = self._auto_song
        if a is None or not getattr(self, "perf_auto_song", None) \
                or not self.perf_auto_song.isChecked():
            return ""
        left = max(0, int(math.ceil(a["T"] - a["t"])))
        what = f"{a['how']}{' ' + a['kind'] if a['kind'] else ''}"
        return f"auto song: {what} in {left} bar{'s' if left != 1 else ''}"

    def _perf_gap_changed(self, on):
        self.settings.setValue("perform/gap", bool(on))
        if self.through is not None:
            self.through.player.gap = bool(on)

    AUTO_FX_GROUPS = {"stems": STEMS, "drums": VOICES}   # a tick's racks

    @staticmethod
    def _auto_fx_styles(sec, feel=None, drum_style=None):
        """The style each auto fx group draws from, {group: style}: the
        stems follow the section's feel (it shapes the layers, the chops
        and the events), the drum voices, and auto fx m:c with them, the
        drum style (it shapes the kit); the two are one unless the Feel
        box says otherwise, and either stands in for the other when
        missing. `sec` a Section, or None with the two names given (a
        song's)."""
        if sec is not None:
            feel = getattr(sec, "feel", None)
            drum_style = getattr(sec, "drum_style", None)
        return {"stems": feel or drum_style, "drums": drum_style or feel}

    def _lfo_held(self):
        """The knob ids the LFO slots that are on hold right now."""
        return {r["dest"].currentData() for r in self.lfo_rows if r["on"].isChecked()}

    def _auto_fx_changed(self, group, on):
        """A tick: on, the section playing gets that group's racks now; off,
        everything that group set is cleared at once (its LFO slots off,
        its moves stopped, its racks' effect knobs to 0), the other tick's
        work left as it is."""
        self.settings.setValue("perform/auto_fx", self.perf_auto_fx.isChecked())
        self.settings.setValue("perform/auto_fx_drums", self.perf_auto_fx_drums.isChecked())
        if not on:
            self._auto_fx_clear(group)
            self.log.appendPlainText(f"auto fx {group}: off, its racks and LFOs cleared")
            return
        sec = self._perf_playing
        if sec is not None:
            self._auto_fx_apply(self._auto_fx_styles(sec), getattr(sec, "seed", None), only=group)

    def _auto_fx_clear(self, group):
        """Everything auto fx set for `group`: its LFO slots switched off
        (the knob back to its centre), its moves dropped, then its racks'
        knobs to their rest, the effects 0 and the voices' decays 1 (the
        volumes stay, and the stems' decays: AFX_OWN; a knob one of your
        own LFOs holds is left to it)."""
        channels, own = self.AUTO_FX_GROUPS[group], AFX_OWN[group]
        for i in [i for i, g in self._auto_fx_lfos.items() if g == group]:
            self.lfo_rows[i]["on"].setChecked(False)
            del self._auto_fx_lfos[i]
        g = self._auto_fx_gest
        if g is not None:
            keep = [m for m in g.gestures if m[0][4:].split("_", 1)[0] not in channels]
            base = {d: v for d, v in g.base.items() if d[4:].split("_", 1)[0] not in channels}
            self._auto_fx_gest = gacha_autofx.Gestures(keep, g.loop / 4, base) if keep else None
            self._auto_fx_send()
        held = self._lfo_held()                       # yours: ours for this group are off now
        for (ch, key), sp in self.afx.items():
            if ch in channels and key not in own and f"afx_{ch}_{key}" not in held:
                sp.setValue(AFX_REST[key])

    def _auto_fx_apply(self, styles, seed=None, only=None):
        """Auto fx: the racks of the ticked groups (the four stems, the
        drum voices; `only` one of them) cleared, then each group's style's
        plan (gacha_autofx.plan; `styles` {group: style} as _auto_fx_styles
        gives it, or one name for both) onto their knobs in the AudioFX
        grids, so the racks take it and the grids show it, its LFOs into
        free slots, its moves onto the loop clock. The live input's rack
        is left alone, a group not redrawn keeps what it has, and a knob
        one of your own LFOs holds is left to it: not set, not cleared,
        no LFO of ours on it, no move."""
        A = gacha_autofx
        if styles is None or isinstance(styles, str):
            styles = {"stems": styles, "drums": styles}
        groups = []
        if getattr(self, "perf_auto_fx", None) and self.perf_auto_fx.isChecked() \
                and only in (None, "stems") and styles.get("stems"):
            groups.append(("stems", STEMS, A.AUTO_FX, A.AUTO_LFO, A.AUTO_GESTURES, A.DEFAULT_GESTURES))
        if getattr(self, "perf_auto_fx_drums", None) and self.perf_auto_fx_drums.isChecked() \
                and only in (None, "drums") and styles.get("drums"):
            groups.append(("drums", VOICES, A.AUTO_FX_VOICES, A.AUTO_LFO_VOICES,
                           A.AUTO_GESTURES_VOICES, A.DEFAULT_GESTURES_VOICES))
        if not groups or not hasattr(self, "afx"):
            return
        rng = random.Random(seed) if seed is not None else random.Random()
        for name, *_ in groups:                       # last section's work for these groups: gone
            self._auto_fx_clear(name)
        bars = getattr(self._perf_playing, "bars", 8) or 8
        old = self._auto_fx_gest                      # the other group's moves, kept
        base = dict(old.base) if old is not None else {}
        moves = list(old.gestures) if old is not None else []
        said = []
        for name, channels, t_fx, t_lfo, t_moves, t_default in groups:
            style = styles[name]
            # the knobs your LFOs hold (ours for this group are off since the
            # clear): never set, never given an LFO of ours; the draws are made
            # all the same, so the section's seed alone decides them
            held = self._lfo_held()
            own = AFX_OWN[name]
            p = A.plan(style, rng, t_fx, channels)
            p = {(ch, key): v for (ch, key), v in p.items()
                 if key not in own and f"afx_{ch}_{key}" not in held}
            for (ch, key), sp in self.afx.items():
                if ch in channels and key not in own and f"afx_{ch}_{key}" not in held:
                    sp.setValue(p.get((ch, key), AFX_REST[key]))
            lfos = [l for l in A.plan_lfos(style, rng, t_lfo, channels) if l["dest"] not in held]
            placed = self._auto_fx_place_lfos(lfos, name)
            if len(lfos) > len(placed):
                self.log.appendPlainText(f"auto fx: {len(lfos) - len(placed)} LFO(s) left out, "
                                         "no slot off")
            # the moves in time, run by the audio engine on the loop; a knob an
            # LFO holds, ours or yours, is the LFO's
            held = self._lfo_held()
            group_moves = A.plan_gestures(style, rng, bars, exclude=held, table=t_moves,
                                          default=t_default, channels=channels)
            moves += group_moves
            base.update({f"afx_{ch}_{key}": v for (ch, key), v in p.items()})
            said.append(f"{name} ({style}): {A.describe(p, placed)}"
                        + (f", {len(group_moves)} moves" if group_moves else ""))
        self._auto_fx_gest = A.Gestures(moves, bars, base) if moves else None
        self._auto_fx_send()
        self.log.appendPlainText("auto fx " + " | ".join(said))

    def _auto_fx_place_lfos(self, lfos, group):
        """The plan's LFOs into slots that are off, never a player's; the
        rows set and switched on, the engine taking them; what was placed."""
        free = [i for i, r in enumerate(self.lfo_rows) if not r["on"].isChecked()]
        placed = []
        for l, i in zip(lfos, free):
            r = self.lfo_rows[i]
            j = r["dest"].findData(l["dest"])
            if j < 0:
                continue
            r["dest"].setCurrentIndex(j)
            r["shape"].setCurrentText(l["shape"])
            r["rate"].setCurrentText(l["rate"])
            r["depth"].setValue(int(round(100 * l["depth"])))
            r["phase"].setValue(0)
            r["pol"].setCurrentIndex(1 if l["unipolar"] else 0)
            r["mode"].setCurrentText(l["mode"])
            r["on"].setChecked(True)
            self._auto_fx_lfos[i] = group
            placed.append(l)
        return placed

    def _auto_fx_send(self):
        """The moves to the audio engine, which runs them per block on the
        player's own loop position (LiveAudio.set_moves): auto fx's, and
        auto song's decay rides with them; none, it stops."""
        la = self.through
        if la is None:
            return
        g = self._auto_fx_gest
        moves = (list(g.gestures) if g is not None else []) + list(self._auto_song_moves)
        if not moves:
            la.set_moves(None)
        else:
            la.set_moves(moves, g.loop / 4.0 if g is not None
                         else float(getattr(self._perf_playing, "bars", 8) or 8))

    def _auto_fx_show(self):
        """The moves the engine runs, on the AudioFX grid: each cell a
        move is on shows its amount, lit (the knob's value untouched)."""
        la = self.through
        vals = {}
        if la is not None and la.running \
                and (self._auto_fx_gest is not None or self._auto_song_moves):
            vals = la.move_values or {}
        cells = set()
        for dest, v in vals.items():
            sp = self.afx.get(tuple(dest[4:].split("_", 1)))
            if isinstance(sp, AfxSpin):
                sp.show_move(v)
                cells.add(sp)
        for sp in self._auto_fx_shown - cells:
            sp.show_move(None)
        self._auto_fx_shown = cells

    def _auto_fx_idle(self):
        """The section stopped: the engine's moves off, the grid as set, the
        box's values back and the M:C tab's cells and retrig buttons their
        own again (the poll no longer refreshes them, so here, once)."""
        self._auto_fx_gest = None
        self._auto_song_moves = []                   # auto song's decay rides with them
        self._auto_fx_send()
        if self._auto_mc_running:                    # (the engine stopped its retrigs)
            self._auto_mc_back(self._auto_mc_running)
            self._auto_mc_running = set()            # nothing of ours on the box any more
        self._auto_mc_rt_until = {}
        self._auto_mc_show()                         # nothing held: every lit cell and button back
        for sp in self._auto_fx_shown:
            sp.show_move(None)
        self._auto_fx_shown = set()

    # ---- auto fx m:c: the Model:Cycles moved for the style
    def _auto_mc_changed(self, on):
        """The tick: on, the section playing gets the box's moves now (and
        each one queued from here on); off, the box gets the tab back."""
        self.settings.setValue("perform/auto_fx_mc", bool(on))
        if not on:
            self._auto_mc_off()
            self.log.appendPlainText("auto fx m:c: off, the box has the M:C tab's values back")
            return
        sec = self._perf_playing
        la = self.through
        if sec is not None and la is not None and la.running and la.player.playing:
            self._auto_mc_arm(sec, now=True)

    def _auto_mc_restore_rows(self, keys):
        """(channel, cc, value) giving the box the M:C tab's values for
        `keys`, (track, key) with a track named by its drum or "fx"."""
        out = []
        for track, key in keys:
            t = "fx" if track == "fx" else CYCLES_CHANNELS.get(track)
            if (t, key) not in self.mc:
                continue
            cc, _label, kind, _d, _w = MC_PARAM[key]
            ch = self.mc_fx_channel.value() if t == "fx" else t
            out.append((ch, cc, int(cycles_cc_value(kind, self._mc_value(t, key)))))
        return out

    def _auto_mc_arm(self, sec, now=False):
        """Auto fx m:c for `sec`: its plan (gacha_autofx.plan_mc, from the
        section's seed, its drum style, its drum kind) compiled on the M:C tab's
        values and handed to the engine, armed for the section's bar (`now`:
        at once, for the one playing); the knobs the section before moved and
        this one does not get the tab's values back as it lands."""
        la = self.through
        if la is None or not la.running or not hasattr(self, "mc")                 or not self.perf_auto_fx_mc.isChecked():
            return                                    # (unticking gave the box its values back)
        old = self._auto_mc_running
        A = gacha_autofx
        style = self._auto_fx_styles(sec)["drums"]    # the kit's own, as the voices' racks
        rung = getattr(sec, "drum_kind", None) or getattr(sec, "kind", "groove")
        seed = getattr(sec, "seed", None)
        rng = random.Random(f"{seed}:mc") if seed is not None else random.Random()
        bars = getattr(sec, "bars", 8) or 8
        tracks = {role: t for t, role in MC_ROLE.items()}
        held = self._lfo_held()
        exclude = {(role, key) for role, t in tracks.items() for key in A.MC_KEYS
                   if self._mc_ident(t, key) in held}
        exclude |= {("fx", key) for key in A.MC_FX_KEYS if self._mc_ident("fx", key) in held}
        plan = A.plan_mc(style, rng, bars, rung, exclude)
        base = {(role, key): self._mc_value(t, key) for role, t in tracks.items()
                for key in A.MC_KEYS if (t, key) in self.mc}
        base.update({("fx", key): self._mc_value("fx", key) for key in A.MC_FX_KEYS
                     if ("fx", key) in self.mc})
        voicing = self.midi_out_voicing.isChecked()   # the retrig's note as the hits': the map's,
        shift = root_shift(sec.root) if voicing and getattr(sec, "root", None) else 0
        notes = {}                                    # moved into the key with the voicing
        for role in tracks:
            note = self.midi_out_notes[role].value()
            if note < 0:                              # the drum's note off: no hits, no retrig
                continue
            if voicing:
                note += shift + 12 * self.midi_out_oct[role].value()
            notes[role] = min(127, max(0, note))
        rows, _touched = A.compile_mc(plan, base, bars, self.mc_fx_channel.value(), notes)
        off = sorted({r[0] for r in plan["retrigs"] if r[0] not in notes})
        keys = {(t, k) for t, k, *_ in plan["moves"]} | set(plan["held"])
        restore = self._auto_mc_restore_rows(old - keys)
        la.set_mc_moves(rows, bars, restore, on_swap=not now)
        if now:
            self._auto_mc_running, self._auto_mc_armed = keys, None
        else:
            self._auto_mc_armed = keys
        mo = getattr(self, "midi_out", None)
        closed = "" if mo is not None and mo.is_open \
            else " (the MIDI out is closed, Controls tab: nothing reaches the box)"
        left = f" (no retrig on {', '.join(off)}: the note is off)" if off else ""
        self.log.appendPlainText(f"auto fx m:c ({style}, {rung}): {A.describe_mc(plan)}{left}{closed}")

    MC_BY_CC = {cc: key for key, cc, *_ in CYCLES_PARAMS + CYCLES_FX_PARAMS}
    MC_FX_KEYS = {key for key, *_ in CYCLES_FX_PARAMS}
    MC_LIT = "rgba(255, 150, 110, 200)"
    MC_RT_LIT = ("QPushButton { background: rgba(80, 200, 255, 230); color: rgb(10, 20, 30); "
                 "font-weight: bold; border: 1px solid rgba(200, 240, 255, 250); }")
    MC_RT_HOLD_S = 0.3             # an auto retrig's button stays lit at least this long

    def _auto_mc_show(self):
        """What auto fx m:c holds the box at, on the M:C tab, as the AudioFX
        grid shows its moves: a cell whose knob it holds at another value
        than the cell's own shows that value, lit (a switch lit full when
        held on, outlined when held off), the cell's value untouched; a
        track's retrig button lit while an auto retrig runs on it."""
        if not hasattr(self, "mc"):
            return
        la = self.through
        vals, rts = {}, []
        if la is not None and la.running and self._auto_mc_running:
            vals = la.mc_values or {}
            rts = la.mc_retrigs or []
        shown = {}
        for k, v in vals.items():
            try:
                ch, cc = (int(x) for x in str(k).split("_"))
            except ValueError:
                continue
            key = self.MC_BY_CC.get(cc)
            t = "fx" if key in self.MC_FX_KEYS else ch
            w = self.mc.get((t, key))
            if w is None or isinstance(w, QComboBox):
                continue
            mine = self._mc_value(t, key)
            if (bool(v) if isinstance(w, QCheckBox) else int(v)) == mine:
                continue                              # back at the cell's own value
            shown[w] = v
        for w, v in shown.items():
            if isinstance(w, McSpin):
                w.show_move(v)
            elif self._auto_mc_shown.get(w) != v:
                w.setStyleSheet(f"QCheckBox::indicator {{ background: {self.MC_LIT}; }}" if v
                                else f"QCheckBox::indicator {{ border: 2px solid {self.MC_LIT}; }}")
        for w in set(self._auto_mc_shown) - set(shown):
            if isinstance(w, McSpin):
                w.show_move(None)
            else:
                w.setStyleSheet("")
        self._auto_mc_shown = shown
        now = time.monotonic()
        for t in rts:                                 # held lit a moment: a 16th's roll
            self._auto_mc_rt_until[t] = now + self.MC_RT_HOLD_S   # falls between two polls
        for t, b in getattr(self, "mc_retrig_btns", {}).items():
            on = self._auto_mc_rt_until.get(t, 0.0) > now and not self._mc_retrig_src[t]
            if bool(b.property("auto_lit")) != on:    # (a hand's shows as its own: checked)
                b.setProperty("auto_lit", on)
                b.setText("auto" if on else "hold")
                b.setStyleSheet(self.MC_RT_LIT if on else "")

    def _auto_mc_off(self):
        """Every auto fx m:c move stopped, now and armed, what the MIDI out
        holds of them taken back, the box given the tab's values for the
        knobs they touched; again a moment later for what was on its way."""
        keys = self._auto_mc_running | (self._auto_mc_armed or set())
        self._auto_mc_running, self._auto_mc_armed = set(), None
        la = self.through
        if la is not None and la.running:
            la.set_mc_moves(None)
        self._auto_mc_back(keys)

    def _auto_mc_back(self, keys):
        """The MIDI out's timed auto fx m:c CCs and retrigs not yet out taken
        back, and the box given the tab's values for `keys`; again a moment
        later for what the engine still had on its way."""
        mo = getattr(self, "midi_out", None)
        keys = set(keys)

        def back():
            if mo is None or not mo.is_open:
                return
            mo.drop_scheduled()
            for ch, cc, v in self._auto_mc_restore_rows(keys):
                mo.cc(ch, cc, v, force=True)
        back()
        QTimer.singleShot(200, back)

    # ---- the repeat
    def _rep_hold(self, source, on):
        """The repeat held (`on`) or let go by `source`: "key", "midi" or
        "ui" (the latching button). It sounds while any of them holds it."""
        if on:
            self._rep_sources.add(source)
        else:
            self._rep_sources.discard(source)
        self._rep_apply()

    def _rep_apply(self):
        """Push the repeat (division, position, direction) to the player
        while it is held, or let it go; the button shows the hold."""
        held = bool(self._rep_sources)
        if self.rep_btn.isChecked() != held:
            self.rep_btn.blockSignals(True)
            self.rep_btn.setChecked(held)
            self.rep_btn.blockSignals(False)
        la = self.through
        if la is None or not la.running:
            return
        pl = la.player
        if held and pl.playing:
            pl.set_repeat(dict(REPEAT_DIVS).get(self.rep_div.currentText(), 1.0),
                          self.rep_pos.value(), self.rep_rev.isChecked())
        else:
            # let go on the next bar, so the cells roll out in time (at
            # once with the quantize grid off)
            pl.clear_repeat(1.0 if la.quant > 0 else 0.0)

    def _rep_div_changed(self, name):
        self.settings.setValue("perform/rep_div", name)
        self._rep_apply()

    def _rep_div_step(self, d):
        """- and =: the division one finer (d = 1) or coarser, no wrap."""
        i = self.rep_div.currentIndex() + d
        self.rep_div.setCurrentIndex(max(0, min(self.rep_div.count() - 1, i)))

    def _rep_div_frac(self, x):
        """A knob over the divisions: 4 bars at the bottom, 1/64 at the top."""
        n = self.rep_div.count()
        self.rep_div.setCurrentIndex(min(n - 1, int(max(0.0, min(1.0, x)) * n)))

    def _rep_pos_changed(self, v):
        self.rep_pos_lbl.setText(f"{v:+d}" if v else "0")
        self._rep_apply()

    # ---------- the speed: gears, tape stop, nudge, pitch ----------
    def _player(self):
        la = self.through
        return la.player if la is not None and la.running else None

    def _speed_toggled(self, gear, on):
        """Half or double time pressed: the other one off, the player told
        (it lands on the grid)."""
        other = self.double_btn if gear == "half" else self.half_btn
        if on and other.isChecked():
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        self._speed_apply()

    def _speed_apply(self):
        pl = self._player()
        if pl is None:
            return
        gear = "half" if self.half_btn.isChecked() else \
            "double" if self.double_btn.isChecked() else None
        pl.speed_sync = dict(SPEED_SYNCS).get(self.speed_sync.currentText(), 1.0)
        pl.locked = self.pitch_mode.currentText() == "locked"
        pl.brake_bars = dict(BRAKE_LENS).get(self.brake_len.currentText(), 1.0)
        pl.set_speed(gear)

    def _speed_sync_changed(self, name):
        self.settings.setValue("perform/speed_sync", name)
        self._speed_apply()

    def _pitch_changed(self, name):
        self.settings.setValue("perform/pitch", name)
        self._speed_apply()

    def _brake_len_changed(self, name):
        self.settings.setValue("perform/brake_len", name)
        self._speed_apply()

    def _brake_hold(self, source, on):
        """The tape stop held (`on`) or let go by `source`: "key", "midi" or
        "ui" (the latching button). It brakes while any of them holds it."""
        if on:
            self._brake_sources.add(source)
        else:
            self._brake_sources.discard(source)
        held = bool(self._brake_sources)
        if self.brake_btn.isChecked() != held:
            self.brake_btn.blockSignals(True)
            self.brake_btn.setChecked(held)
            self.brake_btn.blockSignals(False)
        pl = self._player()
        if pl is not None:
            pl.brake_bars = dict(BRAKE_LENS).get(self.brake_len.currentText(), 1.0)
            pl.set_brake(held and pl.playing)

    def _nudge_hold(self, sign, source, on):
        """A nudge held or let go; the rate follows at the next poll."""
        if on:
            self._nudge_sources[sign].add(source)
        else:
            self._nudge_sources[sign].discard(source)
        if on and self._link_active():
            self.log.appendPlainText("nudge: not under Link, the session owns the beat")

    def _nudge_factor(self):
        """The rate's nudge: 1 ± the amount while held (none under Link)."""
        if self._link_active():
            return 1.0
        f = 1.0
        pct = self.nudge_pct.value() / 100.0
        if self._nudge_sources[1]:
            f *= 1.0 + pct
        if self._nudge_sources[-1]:
            f *= 1.0 - pct
        return f

    def _frag_fill_slices(self, want=None):
        """The slice pick: follow, then one entry per slice of the division."""
        cur = want if want is not None else self.frag_slice.currentText()
        div = int(self.frag_div.currentText() or 16)
        self.frag_slice.blockSignals(True)
        self.frag_slice.clear()
        self.frag_slice.addItems(["follow"] + [str(k) for k in range(1, div + 1)])
        self.frag_slice.setCurrentText(cur if self.frag_slice.findText(cur) >= 0 else "follow")
        self.frag_slice.blockSignals(False)

    def _frag_div_changed(self, _text):
        self._frag_fill_slices()
        self._frag_changed()

    def _frag_changed(self, *_a):
        """The Fragments rows into the engine, and remembered."""
        f = {"div": int(self.frag_div.currentText() or 16),
             "size": dict(FRAG_UNITS).get(self.frag_size.currentText(), 1 / 16),
             "rate": dict(FRAG_RATES).get(self.frag_rate.currentText(), 0.0),
             "motion": self.frag_motion.value() / 100.0,
             "pitch": float(self.frag_pitch.value()),
             "speed": self.frag_speed.value() / 100.0,
             "repeats": int(self.frag_repeats.value()),
             "shape": self.frag_shape.value() / 100.0,
             "dir": self.frag_dir.currentText(),
             "play": self.frag_play.currentText(),
             "attack": self.frag_a.value() / 1000.0,
             "decay": self.frag_d.value() / 1000.0,
             "sustain": self.frag_s.value() / 100.0,
             "release": self.frag_r.value() / 1000.0}
        self._engine_set("frag_set", FRAGMENTS, f)
        st = self.settings.setValue
        st("perform/frag_div", f["div"])
        st("perform/frag_slice", self.frag_slice.currentText())
        for name, w in (("size", self.frag_size), ("rate", self.frag_rate),
                        ("dir", self.frag_dir), ("play", self.frag_play)):
            st(f"perform/frag_{name}", w.currentText())
        for name, w in (("motion", self.frag_motion), ("pitch", self.frag_pitch),
                        ("speed", self.frag_speed), ("repeats", self.frag_repeats),
                        ("shape", self.frag_shape), ("a", self.frag_a), ("d", self.frag_d),
                        ("s", self.frag_s), ("r", self.frag_r)):
            st(f"perform/frag_{name}", int(w.value()))

    def _freeze_changed(self, *_a):
        """The Freeze row into the master freeze, and remembered."""
        self._engine_set("freeze_set", FREEZE, {
            "size_ms": float(self.freeze_size.value()),
            "smear": self.freeze_smear.value() / 100.0,
            "pitch": float(self.freeze_pitch.value()),
            "attack": self.freeze_a.value() / 1000.0,
            "release": self.freeze_r.value() / 1000.0})
        st = self.settings.setValue
        for name, w in (("size", self.freeze_size), ("smear", self.freeze_smear),
                        ("pitch", self.freeze_pitch), ("a", self.freeze_a),
                        ("r", self.freeze_r)):
            st(f"perform/freeze_{name}", int(w.value()))

    def _freeze_hold(self, source, on):
        """The freeze held (`on`) or let go by `source`: "key", "midi" or
        "ui" (the latching button). It holds while any of them holds it;
        the audio stream's master freeze and the picture both read it."""
        if on:
            self._freeze_sources.add(source)
        else:
            self._freeze_sources.discard(source)
        held = bool(self._freeze_sources)
        if self.freeze_btn.isChecked() != held:
            self.freeze_btn.blockSignals(True)
            self.freeze_btn.setChecked(held)
            self.freeze_btn.blockSignals(False)
        la = self.through
        if la is not None:
            la.freeze.held = held

    def _frag_hold(self, key, source, on):
        """Slice `key` (1..32, or 0 for the slice under the playhead) held
        (`on`) or let go by `source`: "key", "midi" or "ui". The voice
        plays while any source holds that key."""
        srcs = self._frag_sources.setdefault(key, set())
        was = bool(srcs)
        if on:
            srcs.add(source)
        else:
            srcs.discard(source)
        held = bool(srcs)
        pl = self._player()
        if pl is not None and held != was:
            if held:
                if pl.playing:
                    pl.frag.press(key)
            else:
                pl.frag.release(key)
        if key == self._frag_pick_key and self.frag_btn.isChecked() != held:
            self.frag_btn.blockSignals(True)
            self.frag_btn.setChecked(held)
            self.frag_btn.blockSignals(False)

    def _frag_hold_pick(self, source, on):
        """The F key and the button: the slice picked in the Perform tab
        (follow = the one under the playhead), the key fixed at the press
        so the let-go releases the same voice."""
        if on and not any(self._frag_sources.get(self._frag_pick_key, ())):
            pick = self.frag_slice.currentText()
            self._frag_pick_key = int(pick) if pick.isdigit() else 0
        self._frag_hold(self._frag_pick_key, source, on)

    def _frag_release_all(self):
        """Every held slice let go (a stop): the sources and the voices."""
        for key, srcs in list(self._frag_sources.items()):
            if srcs:
                srcs.clear()
                self._frag_hold(key, "ui", False)
        pl = self._player()
        if pl is not None:
            pl.frag.clear()

    def _frag_note(self):
        """The fragments for the status: 'fragments 3/16 · 1/16 · dense ·
        motion 100 %' or ''."""
        pl = self._player()
        fs = pl.frag_state() if pl is not None else None
        if fs is None:
            return ""
        parts = [f"fragments {fs['slice']}/{fs['div']}", self.frag_size.currentText(),
                 self.frag_rate.currentText(), f"motion {self.frag_motion.value()} %"]
        if self.frag_speed.value() != 100:
            parts.append("frozen" if self.frag_speed.value() == 0
                         else f"speed {self.frag_speed.value()} %")
        if self.frag_pitch.value():
            parts.append(f"{self.frag_pitch.value():+d} st")
        if fs["voices"] > 1:
            parts.append(f"{fs['voices']} voices")
        return " · ".join(parts)

    def _speed_note(self, pl):
        """The speed for the status: '' or ' · half time', ' · tape stop
        42 %', ' · nudge +4 %', ' · 126/120 bpm'."""
        parts = []
        hs = pl.head_state()
        if hs["mode"] == "brake":
            parts.append(f"tape stop {round(100 * hs['rate'])} %")
        elif hs["mode"] == "half":
            parts.append("half time")
        elif hs["mode"] == "double":
            parts.append("double time")
        nf = self._nudge_factor()
        if nf != 1.0:
            parts.append(f"nudge {'+' if nf > 1 else '-'}{self.nudge_pct.value()} %")
        if self._freeze_sources:
            parts.append("frozen")
        if abs(self.tempo.bpm - pl.bpm) > 0.05:
            parts.append(f"{self.tempo.bpm:.0f}/{pl.bpm:.0f} bpm")
        if parts and pl.locked and hs["mode"] != "brake":
            parts.append("at pitch")
        return "".join(" · " + p for p in parts)

    def _head_phase(self):
        """(beat phase, bar phase) of what sounds under a gear or a tape
        stop, for the shaders, or None when the head is the transport."""
        pl = self._player()
        if pl is None or not pl.playing or pl.head_state()["mode"] is None \
                or not pl.beat_frames:
            return None
        h = pl.heard_s() * pl.sr
        bf = pl.beat_frames
        return (h % bf) / bf, (h % (4 * bf)) / (4 * bf)

    def _quant_frac(self):
        """The quantize grid as a fraction of a bar, 0 = at once."""
        return dict(QUANT_GRIDS).get(self.perf_quant.currentText(), 0.0)

    def _quant_changed(self, name):
        self.settings.setValue("perform/quant", name)
        if self.through is not None:
            self.through.quant = self._quant_frac()

    def _voices_audible(self):
        """The drum voices in, as the switches ask (the sound follows on
        the grid): in, and not soloed out."""
        solo = {v for v, b in self.perf_solos.items() if b.isChecked()}
        return {v for v, cb in self.perf_voices.items()
                if not cb.isChecked() and (not solo or v in solo)}

    def _push_voices(self, la):
        """The voices' switches, the solos and the grid into a fresh stream."""
        for v, cb in self.perf_voices.items():
            la.voice_on[v] = not cb.isChecked()       # the M button: lit while out
        la.voice_solo = {v for v, b in self.perf_solos.items() if b.isChecked()}
        la.quant = self._quant_frac()
        la.player.gap = self.perf_gap.isChecked()

    def _perf_ab_changed(self, v):
        self.perf_ab_lbl.setText(f"A {100 - v} %  ·  B {v} %")
        if self.through is not None:
            self.through.ab = v / 100.0

    def _poll_perform(self):
        """20 ms: collect render results, keep the live clock on the section,
        and put the take's frames on screen for the sound that plays."""
        r, self._perf_result = self._perf_result, None
        self._perf_poll_n += 1
        self._poll_loop()
        if self._perf_poll_n % 10 == 0:                # 5 times a second: the knobs
            self._perf_refresh_ready()
        if r is not None:
            what = r[0]
            self._perf_busy = None
            if what == "error":
                self.log.appendPlainText(f"perform: {r[1]}")
                self._perf_want = False
            elif what == "shot":
                if self.through is not None:
                    self._did("event (one-shot) handed to the engine")
                    self.through.player.fire(r[1])
                    self.log.appendPlainText(f"event <- {r[2]['src']}")
            elif what == "section":
                _, key, sec, stems = r
                if self._perf_want and self.through is not None and key == self._perf_key():
                    self._perf_want = False
                    self._perf_play(sec, stems)
                    self._perf_start("section", key)  # pre-render the one after
                else:
                    self._perf_ready = (key, sec, stems)
            elif what == "shuffle":
                self._perf_shuffled(*r[1:])
            self._shuffle_kick()                       # a shuffle waiting its turn
            self._shuffle_faces()
        la = self.through
        pl = la.player if la is not None and la.running else None
        burst = self._burst_frame()
        if burst is not None:                          # a burst: its frame, whole
            self.backdrop.override = burst
            self.backdrop.override_ab = 1.0
        if pl is None or not pl.playing:
            if self._perf_sounding:                    # our section just stopped (on the bar,
                self._perf_sounding = False            # or the output closed): the clock and
                self._clock_run = False                # the peers stop with it (the engine's
                self._link_transport(False)            # Stop left on the clear)
                self._auto_fx_idle()                   # the engine's moves off, the grid as set
                self._auto_song_stop()                 # nothing to conduct until the next one
                if "ui" in self._rep_sources:          # the latched repeat ends with it
                    self._rep_hold("ui", False)
                if "ui" in self._brake_sources:        # and the latched tape stop
                    self._brake_hold("ui", False)
                if any(self._frag_sources.values()):   # and the fragments held
                    self._frag_release_all()
                for btn in (self.half_btn, self.double_btn):   # the gears start over
                    if btn.isChecked():
                        btn.setChecked(False)
            if self.backdrop.override is not None and burst is None:
                self.backdrop.override = None
            if burst is None and self._webcam_b():     # webcam on B: the pedal works
                self.backdrop.override_ab = float(la.ab) if la is not None \
                    else self.perf_ab.value() / 100.0  # without a stream, the slider
            if self._perf_playing is not None and pl is None:
                self._perf_playing = None
            if pl is None:
                self._clock_run = False                # no stream: no transport
            wait = pl.waiting_for() if pl is not None else None
            if wait is not None:                       # a timed start: the clock's or Link's bar
                self.perf_status.setText(
                    f"starts on the bar in {max(0.0, wait - time.monotonic()):.1f} s...")
                self.perf_meter.set_state("waiting for the bar...")
            elif self._perf_busy:
                self.perf_status.setText("rendering...")
                self.perf_meter.set_state("rendering...")
            elif self._clock_run:
                self.perf_status.setText("clock running, N for a section")
                self.perf_meter.set_state("clock running")
            else:
                self.perf_meter.set_state("no section")
            base = "play" if self._perf_current is None else "next section"
            txt = f"{base}: rendering... (N)" if self._perf_busy else f"{base} (N)"
            if self.perf_next_btn.text() != txt:         # the render's word on the button here too
                self.perf_next_btn.setText(txt)
            # the stop button: a press stops what is on its way, else starts
            # the clock (the engine's proxy shows `pending` as a bare True,
            # never the tuple: a timed start is read off waiting_for())
            if self._clock_run or wait is not None:
                stop_txt = "stop clock"                      # the clock runs, or a start is on its way
            else:
                stop_txt = "start clock"
            if self.perf_stop_btn.text() != stop_txt:
                self.perf_stop_btn.setText(stop_txt)
            return
        self._perf_sounding = True
        if pl.swapped:                                 # the live clock follows the loop
            pl.swapped = False
            self._did("section on the bar")
            self._show_rec_mark(pl)
            if self._rep_sources:                      # still held: on the new section too
                self._rep_apply()
            self.lfo.trigger(time.monotonic())         # trig and one-shot LFOs restart
            if self._auto_mc_armed is not None:        # the box's moves went live with it
                self._auto_mc_running, self._auto_mc_armed = self._auto_mc_armed, None
            if self._auto_fx_pending:                  # the racks for the section, on its bar
                styles, seed = self._auto_fx_pending
                self._auto_fx_pending = None
                self._auto_fx_apply(styles, seed)
            self._auto_song_plan(pl)                   # auto song: this section's plan
            self.tempo.set_bpm(pl.bpm)
            self.tempo.anchor = self._heard(la, pl.loop_t0) if pl.loop_t0 else time.monotonic()
            self._show_live_bpm()
            self._link_push(pl.bpm)                    # and so does the Link session
            self._link_transport(True)                 # which plays now, if it did not
            self._speed_apply()                        # the gears, the pitch, the sync
            if self._brake_sources:                    # still held: on the new one too
                self._brake_hold("ui", "ui" in self._brake_sources)
        # the transport's rate: the clock's tempo over the section's (a
        # tempo change, Link's or the box's, is followed without a render)
        # times a held nudge; and the clock's bar on the transport, so the
        # shaders, the LFOs and the meter slide with a nudge
        pl.set_rate(self.tempo.bpm / max(1e-6, pl.bpm) * self._nudge_factor())
        if pl.loop_t0 and not pl.filling:
            bar_s = 4 * 60.0 / self.tempo.bpm
            off = (self._heard(la, pl.loop_t0) - self.tempo.anchor) % bar_s
            if off > bar_s / 2:
                off -= bar_s
            if abs(off) > 0.002:
                self.tempo.anchor += off
        if pl.replaced:                                # the shuffles handed over landed, on the bar
            pl.replaced = False
            if self._shuffle_landing:                  # (the last carries the ones before it)
                self.log.appendPlainText(f"randomize {', '.join(self._shuffle_landing)}: in")
                self._did(f"randomize {', '.join(self._shuffle_landing)} on the bar")
                self._shuffle_landing = []
                self._shuffle_faces()
        if pl.dropped:                                 # a break ended here: the drop
            pl.dropped = False
            self._did("a break's drop")
            self._auto_song_plan(pl, only_if_stale=True)   # a rewind's re-drop: a plan anew
            self._perf_drop_t = time.monotonic()
            self.lfo.trigger(self._perf_drop_t)
            if self._live_active():
                self._live_drop(self._perf_drop_t)     # flash, iDrop, maybe a new clip
            else:
                self._drop_clip(self._perf_drop_t)     # the clock is the loop's: clip only
        sec = self._perf_playing
        pos = pl.pos_s()
        bar_pos = pos * pl.bpm / 60.0 / 4                # bars into the loop
        bar = int(bar_pos) + 1
        self._auto_fx_show()                             # the engine's auto fx moves, on the grid
        self._auto_mc_show()                             # and the box's, on the M:C tab
        self._auto_song_tick(pl)                         # auto song: its moves on their bars
        busy = self._perf_busy
        ready = "next ready" if self._perf_ready else (
            "" if not busy else f"randomizing {busy[1]}..." if busy[0] == "shuffle" else "rendering next...")
        # the render's word on the N button itself, the meter's line stays the music's
        state = "ready" if self._perf_ready else ready
        txt = f"next section: {state} (N)" if state else "next section (N)"
        if self.perf_next_btn.text() != txt:
            self.perf_next_btn.setText(txt)
        if self.perf_stop_btn.text() != "stop clock":    # playing: a press stops it, and the section
            self.perf_stop_btn.setText("stop clock")
        note = self._auto_song_note(pl)
        if note:
            ready = f"{ready}  ·  {note}" if ready else note
        if self._shuffle_landing:
            landing = ", ".join(self._shuffle_landing) + " on the bar..."
            ready = f"{landing}  ·  {ready}" if ready else landing
        if sec is None:                                # stop asked: it lands on the bar
            self.perf_status.setText("stopping on the bar...")
            big = "stopping on the bar..."
        elif pl.filling:
            self.perf_status.setText(f"{pl.fill_state()['kind']}...  ·  {ready}")
            big = f"{pl.fill_state()['kind']}..."
        elif pl.fill_armed:                            # waiting for the phrase's last bar
            on = min(pl.bars, ((bar - 1) // PHRASE_BARS + 1) * PHRASE_BARS)
            self.perf_status.setText(
                f"{pl.fill_armed[0]} on bar {on}  ·  bar {bar}/{pl.bars}  ·  {ready}")
            big = f"{pl.fill_armed[0]} on bar {on}"
        elif pl.frag_state() is not None:              # a slice as grains over the loop
            big = self._frag_note() + self._speed_note(pl)
            self.perf_status.setText(f"{big}  ·  bar {bar}/{pl.bars}  ·  {ready}")
        elif pl.repeat is not None:                    # a held repeat over the loop
            _div, off, rev = pl.repeat
            big = (f"repeat {self.rep_div.currentText()}" + (f" {off:+d}" if off else "")
                   + (" reversed" if rev else "") + self._speed_note(pl))
            self.perf_status.setText(f"{big}  ·  bar {bar}/{pl.bars}  ·  {ready}")
        else:
            root = f" in {sec.root}" if getattr(sec, "root", None) else ""
            if root and getattr(sec, "mode", None) == "minor":
                root += " minor"
            spd = self._speed_note(pl)
            self.perf_status.setText(
                f"playing {sec.kind}{root} {pl.bpm:.0f} bpm{spd}  ·  bar {bar}/{pl.bars}"
                f"  ·  {ready}")
            kind = sec.kind + (f" {sec.style}" if getattr(sec, "style", None) else "")
            style = getattr(sec, "feel", None) or getattr(sec, "drum_style", None) or ""
            if style and getattr(sec, "drum_style", None) and sec.drum_style != style:
                style += f" ({sec.drum_style} drums)"   # "afrobeat - heavy in E minor | drum - dense at 120 bpm"
            big = (f"{style} - {kind}" if style else kind) + root
            if sec.kind not in EXTRA_KINDS:               # the drums' energy, the section's unless its own
                big += f" | drums - {getattr(sec, 'drum_kind', None) or sec.kind}"
            big += f" at {pl.bpm:.0f} bpm{spd}"
            if note:                                   # auto song's word stays on the line
                big += f" | {note}"
            # an outro: silent by its last bar, the sections stop there
            if sec.kind == "outro" and bar >= pl.bars and pl.pending is None:
                self.perform_stop()                    # _perf_playing is None from here
                big = f"{kind}{root}  ·  ending"
        win = pl.repeat_window()
        if win is not None:                            # the window, in bars
            bar_frames = 4 * pl.beat_frames
            win = (win[0] / bar_frames, win[1] / bar_frames, win[2],
                   pl.heard_s() * pl.bpm / 60.0 / 4)
        if pl.head_state()["mode"] is not None and pl.repeat is None:
            bar_pos = (pl.heard_s() * pl.bpm / 60.0 / 4) % max(1, pl.bars)   # what sounds
        self.perf_meter.set_state(big, pl.bars, bar_pos, win, getattr(sec, "sub_notes", None))
        # picture: the frame the sounding sample was cut from, dissolved into
        # the live picture by the A/B pedal (follow), or pinned to either side
        mode = self.perf_picture.currentText()
        ab = 1.0 if mode == "take" else (0.0 if mode == "live" else float(la.ab))
        if burst is not None:
            return
        if self._webcam_b():                           # the webcam stands in for the take frames
            self._perf_hold = None
            self.backdrop.override = None
            self.backdrop.override_ab = ab
            return
        heard = pl.heard_s()                           # a repeat: its cell's frame
        fr = self._perf_frame(heard) if (ab > 0.0 and sec is not None) else None
        if fr is not None:
            self._perf_hold = fr
        elif ab > 0.0 and sec is not None:            # a gap between events, the
            fr = self._perf_hold or self._perf_any_frame(heard)   # loop's seam: hold, no tape
        else:
            self._perf_hold = None
        self.backdrop.override = fr
        self.backdrop.override_ab = ab if fr is not None else 0.0

    def _perf_frame(self, pos):
        """Frame of the take the loudest-priority event sounding at `pos`
        (seconds into the loop) was cut from, or None (no video in it)."""
        sec = self._perf_playing
        if sec is None:                              # gone in this very tick (an outro's end)
            return None
        takes = {t.name: t for t in self.takes.takes}
        order = {"kick": 0, "snare": 0, "hihat": 0, "ohat": 0, "ride": 0, "glitch": 0,
                 "chop": 1, "oneshot": 1, "texture": 2}
        aud = self._voices_audible()                 # a voice out does not cut the picture
        best = None
        for t, src, off, dur, rate, role, *_vel in sec.events:
            if role in VOICE_LABELS and role not in aud:
                continue
            if t <= pos < t + dur and src in takes and takes[src].frames:
                pri = order.get(role, 3)
                if best is None or pri < best[0]:
                    best = (pri, t, src, off, rate)
        if best is None:
            return None
        _, t, src, off, rate = best
        return takes[src].frame_at(off + (pos - t) * rate)

    def _perf_any_frame(self, pos):
        """Before any event with a picture has sounded: a frame from the
        first take with video, at the loop position, so the pedal on B never
        shows the tape. None when no take has video."""
        for t in self.takes.takes:
            if t.frames:
                return t.frame_at(pos % max(t.seconds, 1e-3))
        return None

    # ---------- takes ----------
    def toggle_take(self):
        """R / the button / a footswitch later: start or stop a take."""
        audio = self.through if (self.through is not None and self.through.running
                                and (self.through.in_name      # the input, or the radio
                                     or self._radio_station is not None)) else None   # in its place
        video = self.backdrop.live_source()       # the capture device on screen
        if not self.takes.recording and audio is None and video is None:
            self.log.appendPlainText("take: nothing to record, switch the live input, "
                                     "the radio and/or the video input on")
            self.rec_btn.setChecked(False)
            return
        self.takes.pre_roll = self.take_pre.value()
        self.takes.limit = self.take_limit.value()
        take = self.takes.toggle(audio, video)
        if take is not None:
            self._log_take(take)
        elif self.takes.recording:
            what = " + ".join(w for w, on in (("audio", audio is not None),
                                              ("video", video is not None)) if on)
            self.log.appendPlainText(f"take {len(self.takes.takes) + 1}: recording {what} "
                                     f"(pre-roll {self.takes.pre_roll:.0f} s, "
                                     f"limit {self.takes.limit:.0f} s)")

    # ---------- the performance recording ----------
    def toggle_show_record(self):
        """Ctrl+R / the button / a MIDI button: start or stop recording the
        performance (gacha_showrec)."""
        if self._show_rec is not None:
            self._show_record_stop()
            return
        la = self.through
        if la is None or not la.running:
            self.log.appendPlainText("recording: the audio stream is not open (Settings, audio)")
            self._show_rec_faces()
            return
        if self.player.replaying and self.player.playbackState() != QMediaPlayer.StoppedState:
            self.player.stop()                       # the recording is the performance's alone
            self.log.appendPlainText("recordings: the one listened to stopped, the performance "
                                     "is being recorded")
        try:
            folder = show_rec_folder(RECORDINGS_DIR)
        except OSError as e:
            self.log.appendPlainText(f"recording: {e}")
            self._show_rec_faces()
            return
        try:
            err = la.show_rec_start(str(folder))
        except RuntimeError as e:                    # the engine did not answer
            err = str(e)
        if err:
            self.log.appendPlainText(f"recording: {err}")
            try:
                folder.rmdir()                       # nothing in it
            except OSError:
                pass
            self._show_rec_faces()
            return
        rec = {"folder": folder, "midi": [], "marks": [], "bpm": float(self.tempo.bpm),
               "lead_ms": float(self.midi_out_lead.value()),
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "mono": time.monotonic()}
        self._show_rec = rec
        self.midi_out.tap = rec["midi"].append       # what leaves the port from now on
        sec = self._perf_playing
        if sec is not None and la.player.playing:    # the section under way: a mark at 0
            rec["marks"].append((None, self._show_rec_label(sec)))
        self._show_rec_timer.start(500)
        self._show_rec_faces()
        self.log.appendPlainText(f"recording: {folder.name}/ (master, 6 buses, MIDI)")

    def _show_record_stop(self):
        rec, self._show_rec = self._show_rec, None
        self.midi_out.tap = None
        self._show_rec_timer.stop()
        la = self.through
        info = None
        if la is not None:
            try:
                info = la.show_rec_stop()
            except Exception as e:
                self.log.appendPlainText(f"recording: stop failed: {e}")
        self._show_rec_faces()
        folder = rec["folder"]
        if not info:
            self.log.appendPlainText(f"recording: {folder.name}/ the engine had none running")
            return
        t0, t0m = info.get("t0"), info.get("t0_mono")
        marks = [(0.0 if t is None else max(0.0, t - t0m), text)
                 for t, text in rec["marks"]] if t0m is not None else []
        n_midi = 0
        if t0 is not None:
            try:
                n_midi = show_rec_midi(folder / "midi.mid", rec["midi"], t0,
                                       rec["lead_ms"] / 1000.0, rec["bpm"], marks)
            except Exception as e:
                self.log.appendPlainText(f"recording: midi.mid not written: {e}")
        show_rec_meta(folder / "meta.json", info, started=rec["started"], bpm=rec["bpm"],
                      midi_messages=n_midi, midi_lead_ms=rec["lead_ms"],
                      sections=[{"t": round(t, 3), "what": text} for t, text in marks])
        clipped = sum((info.get("clipped") or {}).values())
        self.log.appendPlainText(
            f"✔ recording: {folder.name}/ {info.get('seconds', 0.0):.1f} s, "
            f"{n_midi} MIDI messages, {len(marks)} sections"
            + (f"  ·  {clipped} samples clipped in the buses" if clipped else "")
            + (f"  ·  error: {info['error']}" if info.get("error") else ""))
        self._recs_refresh(select=folder.name)       # in the Recordings tab, to listen to again

    @staticmethod
    def _show_rec_label(sec):
        bits = [getattr(sec, "kind", None), getattr(sec, "drum_style", None)]
        bpm = getattr(sec, "bpm", None)
        text = " ".join(str(b) for b in bits if b)
        return (f"{text} {bpm:g} bpm" if bpm else text) or "section"

    def _show_rec_mark(self, pl):
        """A section landed (the swap): its moment and name for the
        recording's markers."""
        rec, sec = self._show_rec, self._perf_playing
        if rec is None or sec is None:
            return
        t = pl.loop_t0 or time.monotonic()
        rec["marks"].append((t, self._show_rec_label(sec)))

    def _show_rec_faces(self):
        on = self._show_rec is not None
        self.show_rec_btn.setChecked(on)
        self.show_rec_btn.setText("■ 0:00:00" if on else "● record performance")

    def _poll_show_record(self):
        rec, la = self._show_rec, self.through
        if rec is None:
            return
        st = la.show_rec_state() if la is not None else None
        if not isinstance(st, dict):
            return
        s = int(st.get("s") or 0)
        self.show_rec_btn.setText(f"■ {s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}")
        if st.get("error") and not rec.get("error_logged"):   # disk full, the drive gone
            rec["error_logged"] = True
            self.log.appendPlainText(f"recording: {st['error']}, the files stop there")

    def discard_take(self):
        """Shift+R / the button / a pad: the take recording is dropped, nothing
        kept; otherwise the last take is forgotten (RAM only)."""
        gone = self.takes.discard_last()
        if gone is None:
            self.log.appendPlainText("takes: nothing to forget")
        elif gone == "recording":
            self.log.appendPlainText("take: recording dropped, nothing kept")
        else:
            n = len(self.takes.takes)
            self.log.appendPlainText(
                f"{gone.name}: forgotten ({gone.seconds:.1f} s)  ·  {n} take{'s' if n != 1 else ''} left"
                + ("  ·  its file in videos/ stays" if gone.saved else ""))

    def clear_takes(self):
        """Ctrl+Shift+R / the button / a pad: every take forgotten, RAM only."""
        was_rec = self.takes.recording
        n = self.takes.clear()
        if not n and not was_rec:
            self.log.appendPlainText("takes: nothing to forget")
        else:
            self.log.appendPlainText(
                f"takes: {n} take{'s' if n != 1 else ''} forgotten"
                + (", the recording dropped" if was_rec else "")
                + "  ·  files already in videos/ stay")

    def _level_takes_changed(self, on):
        """The Settings tick: the takes levelled or left as recorded, the
        ones in RAM included; the material is carved again at the next N."""
        self.settings.setValue("takes/level", on)
        self.takes.set_level(on)
        self._perf_material = None
        self.log.appendPlainText("takes: levelled to -14 LUFS for the sections" if on
                                 else "takes: as recorded")

    def _log_take(self, take):
        level = ""
        if take.level and len(take.audio):
            take.engine_audio()                       # levelled now, the gain known
            level = f", {take.level_db:+.1f} dB to -14 LUFS"
        self.log.appendPlainText(
            f"{take.name}: {take.seconds:.1f} s, {len(take.frames)} frames, "
            f"{take.nbytes / 1e9:.2f} GB{level}  ·  {len(self.takes.takes)} takes, "
            f"{self.takes.nbytes / 1e9:.1f} GB in RAM"
            + ("  (limit reached)" if self.takes.limit_hit else ""))

    def _takes_changed(self):
        rec = self.takes.recording
        self.rec_btn.setChecked(rec)
        self.rec_btn.setText("■ stop" if rec else "● record")
        if rec:
            self._take_timer.start(100)
        else:
            self._take_timer.start(3000)             # the free memory, kept fresh
            self._show_take_status()

    def _show_take_status(self):
        """The takes line, idle: the takes in RAM and what the machine has
        left for more (the recording and the engine share it)."""
        n = len(self.takes.takes)
        free = f"{self._free_memory_gb():.1f} GB free"
        self.take_status.setText(
            f"no takes  ·  {free}" if not n else
            f"{n} take{'s' if n > 1 else ''}, {sum(t.seconds for t in self.takes.takes):.0f} s, "
            f"{self.takes.nbytes / 1e9:.1f} GB in RAM, {free}"
            + (f"  ·  writing {self.takes.pending} to disk" if self.takes.pending
               else (f"  ·  {len(self.takes.unsaved())} not on disk yet"
                     if self.takes.unsaved() else "")))

    def _poll_take(self):
        was = self.takes.recording
        self.takes.tick()
        if was and not self.takes.recording:           # the limit stopped it
            self._log_take(self.takes.takes[-1])
            return
        if not self.takes.recording:                   # idle: the line every few seconds
            self._show_take_status()
            return
        self.take_status.setText(f"● recording {self.takes.elapsed:.1f} s / "
                                 f"{self.takes.limit:.0f} s  ·  "
                                 f"{self._free_memory_gb():.1f} GB free")

    def _save_takes(self):
        todo = self.takes.unsaved()
        if not todo:
            self.log.appendPlainText("takes: nothing to save" if not self.takes.takes
                                     else "takes: all on disk already")
            return
        self.takes.save(self.takes.archive_dir, takes=todo)
        self.log.appendPlainText(f"takes: writing {len(todo)} take(s) to "
                                 f"{self._rel(self.takes.archive_dir)}/ in the background")

    def _flush_takes(self):
        """Quit: the takes still only in RAM are encoded now (the MJPEG mov by
        ffmpeg, on the archive worker) when the Settings tab says to keep
        them, a progress window counting them down; cancel quits without
        the rest. This is what keeps the encode out of the show."""
        todo = self.takes.unsaved() if self.keep_takes.isChecked() else []
        if todo:
            self.takes.save(self.takes.archive_dir, takes=todo)
        total = self.takes.pending
        if not total:
            return
        folder = self._rel(self.takes.archive_dir)
        dlg = QProgressDialog(f"writing {total} take(s) to {folder}/ ...",
                              "quit without the rest", 0, total, self)
        dlg.setWindowTitle("gacha: keeping the takes")
        dlg.setMinimumDuration(0)
        dlg.setValue(0)
        dlg.show()
        while self.takes.pending and not dlg.wasCanceled():
            dlg.setValue(total - self.takes.pending)
            QApplication.processEvents()
            time.sleep(0.05)
        if self.takes.pending:
            print(f"takes: quit with {self.takes.pending} take(s) not written", file=sys.stderr)
        dlg.close()

    def _take_saved(self, take, paths, err):
        """The archive worker finished a take (queued to the GUI thread)."""
        if err:
            self.log.appendPlainText(f"{take.name}: not saved: {err}")
        else:
            names = ", ".join(self._rel(p) for p in paths) or "nothing"
            self.log.appendPlainText(f"{take.name}: saved {names}")
        if any(str(p).lower().endswith(VIDEO_EXTS) for p in paths):
            self.videos_tree.refresh()             # the set folder shows up in Videos
        elif paths:
            self.samples_tree.refresh()            # sound alone (the radio's): in Samples
        if self.takes.pending == 0 and not self.takes.recording:
            self._takes_changed()                  # back to the plain status line

    @staticmethod
    def _rel(p):
        try:
            return Path(p).relative_to(BASE).as_posix()
        except ValueError:
            return str(p)

    # ---------- the audio stream ----------
    def _set_volume(self, v):
        self.audio_out.setVolume(v / 100)
        if self.through is not None:
            self.through.gain = v / 100

    def _through_sync_changed(self, ms):
        if self.through is not None:
            self.through.delay_ms = ms

    def _in_mix(self):
        """The input rows as the engine's in_mix (gacha_audio.IN_MIX): per
        pair (on, volume, takes, tape), the volume the slider's square
        (the radio's taper, unity at the top)."""
        return tuple((r["on"].isChecked(), (r["vol"].value() / 100.0) ** 2,
                      r["takes"].isChecked(), r["tape"].isChecked()) for r in self.in_rows)

    def _in_mix_changed(self, k, key, value):
        """A switch, a level or a tick of input pair `k` (1..): remembered,
        and the whole mix to the engine, which ramps to it."""
        self.settings.setValue(f"audio/in{k}_{key}", value)
        la = getattr(self, "through", None)
        if la is not None:
            la.in_mix = self._in_mix()

    def _aux(self):
        """Outputs 3 and 4 as the engine's (aux, aux_only): the sources
        ticked for each, and whether they leave outputs 1-2 for it."""
        return (tuple(tuple(s for s in AUX_SOURCES if r["ticks"][s].isChecked())
                      for r in self.aux_rows),
                tuple(r["only"].isChecked() for r in self.aux_rows))

    @staticmethod
    def _aux_label(src, o):
        """A source as output `o`'s menus name it: the main pair with the
        side of it this output plays."""
        if src == AUX_MAIN:
            return f"{AUX_LABELS[src]} (the {'left' if o == 3 else 'right'} side)"
        return AUX_LABELS[src]

    def _aux_texts(self):
        """Each output's button says what it carries, the Settings tab's in
        full, the one on its strip in the Mixer tab in a word."""
        for o, r in zip((3, 4), self.aux_rows):
            names = [AUX_SHORT[s] for s in AUX_SOURCES if r["ticks"][s].isChecked()]
            text = ", ".join(names) if names else "nothing"
            r["btn"].setText(text if len(text) <= 36 else f"{len(names)} sources")
            b = r.get("mix_btn")
            if b is not None:
                b.setText(names[0] if len(names) == 1 else f"{len(names)} src" if names
                          else "none")
                only = r["only"].isChecked() and any(n != AUX_SHORT[AUX_MAIN] for n in names)
                b.setToolTip(f"What output {o} carries: {text}"
                             + (", out of outputs 1-2" if only else "")
                             + ". Press to choose: a tick per source (the menu stays open), "
                             "main for the same as outputs 1-2, and whether what it carries "
                             "leaves outputs 1-2. The Settings tab's menu, here.")

    def _aux_changed(self, *_):
        aux, only = self._aux()
        for o, srcs, flag in zip((3, 4), aux, only):
            self.settings.setValue(f"audio/out{o}", ",".join(srcs))
            self.settings.setValue(f"audio/out{o}_only", flag)
        self._aux_texts()
        la = getattr(self, "through", None)
        if la is not None:
            la.aux, la.aux_only = aux, only

    def _aux_gain(self):
        """Outputs 3 and 4's volumes as the engine's aux_gain: each slider's
        square (the inputs' taper, unity at the top)."""
        return tuple((r["vol"].value() / 100.0) ** 2 for r in self.aux_rows)

    def _aux_vol_changed(self, o, value):
        """The volume of output `o` (3 or 4): remembered, and both to the
        engine, which ramps to them."""
        self.settings.setValue(f"audio/out{o}_vol", value)
        la = getattr(self, "through", None)
        if la is not None:
            la.aux_gain = self._aux_gain()

    def _io_widths(self, n_in, n_out):
        """The rows of what the open device lacks greyed: an input pair past
        its inputs, outputs 3 and 4 on a device of two; their strips in the
        Mixer tab with them."""
        for k, r in enumerate(self.in_rows):
            has = k == 0 or n_in >= 2 * (k + 1)
            r["row"].setEnabled(has)
            self.mix_strips[f"in{k + 1}"].setEnabled(has)
        self.aux_row.setEnabled(n_out >= 4)
        for name in OUT_NAMES:
            self.mix_strips[f"out{name}"].setEnabled(n_out >= 4)
            for band, *_ in EQ_BANDS:
                self.eq[(f"out{name}", band)].setEnabled(n_out >= 4)

    def _refresh_through_devices(self):
        """Hardware devices pedalboard can open, the grabber preselected."""
        apis = audio_apis()
        if [self.through_api.itemText(i) for i in range(self.through_api.count())] != apis:
            want = self.through_api.currentText() or self.settings.value("audio/api", "") or (apis[0] if apis else "")
            self.through_api.blockSignals(True)
            self.through_api.clear()
            self.through_api.addItems(apis)
            if self.through_api.findText(want) >= 0:
                self.through_api.setCurrentText(want)
            self.through_api.blockSignals(False)
        api = self.through_api.currentText() or None
        self.through_excl.setVisible(sys.platform == "win32" and api != "ASIO")
        ins, outs = audio_devices(api)
        saved = {self.through_in: self.settings.value("audio/in", None),
                 self.through_out: self.settings.value("audio/out", None)}
        for combo, items, prefer in ((self.through_in, ins, ("MS210x", "USB Video", "Grabber")),
                                     (self.through_out, outs, ("pipewire", "default"))):
            cur = combo.currentData()
            if cur is None and saved[combo]:
                cur = saved[combo]
            combo.blockSignals(True)
            combo.clear()
            if combo is self.through_in:
                combo.addItem("(none: output only)", "")   # songs and sections only
                if cur == "":
                    cur = None
            for short, full in items:
                combo.addItem(short, full)
            i = combo.findData(cur) if cur else -1
            if i < 0:
                for k, (short, _) in enumerate(items):
                    if any(p in short for p in prefer):
                        i = k + (1 if combo is self.through_in else 0)
                        break
            if i < 0 and combo is self.through_in and items:
                i = 1                                  # a real input if there is one
            combo.setCurrentIndex(max(0, i))
            combo.blockSignals(False)

    def _rt_say(self, text):
        """The round-trip test's word, next to its button: on the label,
        and whole in its tooltip (the label has what the row has left)."""
        self.rt_lbl.setText(text)
        self.rt_lbl.setToolTip(text)

    def _ping_start(self):
        """The round-trip test: needs the stream open with a live input."""
        la = self.through
        if la is None or not la.running:
            self._rt_say("the audio output is not open")
            return
        if not la.in_name:
            self._rt_say("tick the live input first, with a cable from an output "
                         "into it")
            return
        self._rt_say("measuring...")
        self.rt_btn.setEnabled(False)
        la.ping()
        self._ping_polls = 0
        QTimer.singleShot(200, self._ping_poll)

    def _ping_poll(self):
        la = self.through
        r = la.ping_result if la is not None else None
        self._ping_polls += 1
        if r is None and self._ping_polls < 20 and la is not None and la.running:
            QTimer.singleShot(200, self._ping_poll)
            return
        self.rt_btn.setEnabled(True)
        if r is None:
            self._rt_say("no result (stream stopped?)")
            return
        self._rt_say(r["msg"])
        self.log.appendPlainText(f"audio: round-trip test: {r['msg']}")

    # ---- the sound watched (gacha_glitch.LoopWatch): the status, the log, the red
    GLITCH_RED_MS = 3000                             # how long the interface stays red

    def _watch_changed(self, on):
        """The Settings tab's "report glitches" tick: the engine's loop
        watch run or not, here and at every stream opened from now on."""
        self.settings.setValue("audio/glitch_watch", bool(on))
        self.gt_red.setEnabled(bool(on))
        la = self.through
        if la is not None:
            la.watch.on = bool(on)
        self.log.appendPlainText(
            "audio: report glitches is on: outputs 1-2 watched against their loopback copy"
            if on else
            "audio: report glitches is off: nothing is compared or counted, and the "
            "close's report will say so")

    def _did(self, what, took=None, t=None):
        """Something was pressed, or handed to the engine: kept by the
        glitch log, which says what was done around a glitch on its line
        (SessionLog.did). The conductor's own are marked "(auto song)"."""
        self.glitch_log.did(what + getattr(self, "_did_by", ""), took, t)

    def _auto_did(self, fn, *args):
        """`fn(*args)` as auto song's doing: what it presses is logged as its."""
        self._did_by = " (auto song)"
        try:
            return fn(*args)
        finally:
            self._did_by = ""

    def _watch_show(self, s):
        """From the poll: the loop watch's part of the status line (""
        while no loopback copy has ever been found, "glitches not reported"
        with the tick off), and what is new since the last look: a glitch
        into the log and the interface red, a stall made on purpose red only."""
        lw = s.get("loop") or {}
        heard = int(lw.get("glitches") or 0)
        rec = self._show_rec                         # a glitch while the show is recorded: where
        note = "" if rec is None else (f"recording {rec['folder'].name} at "
                                       f"{self._fmt(1000 * (time.monotonic() - rec['mono']))}")
        new, new_made = self.glitch_log.poll(s, note)    # kept: logs/glitches.log, the close's report
        if not lw.get("on", True):
            return "glitches not reported"
        pair = lw.get("pair")
        if not pair:
            return ""
        if new > 0:
            last = self.glitch_log.events[-1]
            why = self.glitch_log.cause(last, stages=False)     # waited, held or worked,
            stage = (last.get("stall") or {}).get("stage")      # and where the work went
            if why and stage:
                why += f", the heaviest stage: {stage}"
            self.log.appendPlainText(
                f"audio: glitch heard at {time.strftime('%H:%M:%S')} on the loopback (inputs {pair}-"
                f"{pair + 1}): {heard} so far  ·  late {s.get('late', 0)}  over {s.get('over', 0)}  "
                f"busiest {s.get('use', 0.0):.0%}" + (f"  ·  {why}" if why else ""))
        if new > 0 or new_made > 0:
            self._glitch_red()
        state = lw.get("state")
        if state == "other":
            what = "other sound on outputs 1-2, not watching"
        elif heard:
            age = lw.get("age")
            ago = "" if age is None else (f", the last {age:.0f} s ago" if age < 120
                                          else f", the last {age / 60:.0f} min ago")
            what = f"{heard} glitch{'es' if heard != 1 else ''}{ago}"
        else:
            what = "clean"
        return f"loopback {pair}-{pair + 1}: {what}"

    def _glitch_red(self):
        """The interface red for a moment: a veil over the window, the
        mouse through it. Not while the interface is hidden over the
        picture, nor with the tick off."""
        if not self.gt_red.isChecked() or not self.ui.isVisible():
            return
        veil = getattr(self, "_red_veil", None)
        if veil is None:
            veil = self._red_veil = QWidget(self)
            veil.setAttribute(Qt.WA_TransparentForMouseEvents)
            veil.setAttribute(Qt.WA_StyledBackground, True)
            veil.setStyleSheet("background: rgba(235, 0, 0, 125);")
            self._red_timer = QTimer(self)
            self._red_timer.setSingleShot(True)
            self._red_timer.timeout.connect(veil.hide)
        central = self.centralWidget()
        veil.setGeometry(central.geometry() if central is not None else self.rect())
        veil.show()
        veil.raise_()
        self._red_timer.start(self.GLITCH_RED_MS)

    # ---- the glitch test (gacha_glitch): the tone, the counts, the margin
    GT_HOLDS = tuple(round(0.6 + 0.1 * i, 1) for i in range(30))   # periods a block is held, in turn

    def _margin_key(self):
        """The driver's margin belongs to a device at a rate and a block size."""
        return "|".join((self.through_api.currentText(), str(self.through_out.currentData() or ""),
                         self.through_sr.currentText(), self.through_block.currentText()))

    def _margin(self):
        """The margin measured for the stream as chosen, in periods; 1.0
        while there is none (every missed deadline then counts as late)."""
        try:
            return max(1.0, float(json.loads(self.settings.value("audio/margins", "{}") or "{}")
                                  .get(self._margin_key(), 1.0)))
        except (ValueError, TypeError, AttributeError):
            return 1.0

    def _glitch_say(self, text):
        self.gt_lbl.setText(text)
        self.gt_lbl.setVisible(bool(text))

    def _glitch_toggle(self, on):
        """The glitch test on or off: the tone in the mix's place."""
        la = self.through
        if on and (la is None or not la.running):
            self.gt_btn.blockSignals(True)
            self.gt_btn.setChecked(False)
            self.gt_btn.blockSignals(False)
            self._glitch_say("the audio output is not open")
            return
        if la is not None:
            la.glitch.on = bool(on)
        self.gt_measure.setEnabled(bool(on))
        self.rt_btn.setEnabled(not on)               # the round trip's burst would not get out
        self._gt_cal = None
        if on:
            self._gt_text = ""
            self._glitch_say("tone on...")
            self.log.appendPlainText(f"audio: glitch test on: a {GLITCH_HZ:.0f} Hz tone in the mix's place")
        elif self._gt_text:
            self._glitch_say("test over  ·  " + self._gt_text)
            self.log.appendPlainText("audio: glitch test over: " + self._gt_text)

    def _glitch_reset(self):
        """The stream is going: the test with it."""
        self._gt_cal = None
        if self.gt_btn.isChecked():
            self.gt_btn.blockSignals(True)
            self.gt_btn.setChecked(False)
            self.gt_btn.blockSignals(False)
            self.gt_measure.setEnabled(False)
            self.rt_btn.setEnabled(True)
            if self._gt_text:
                self._glitch_say("test over (the stream reopened)  ·  " + self._gt_text)

    def _glitch_text(self, st):
        """The test's line: how long, what the timing counted, what was heard."""
        m, s = divmod(int(st["secs"]), 60)
        parts = [f"tone {m}:{s:02d}"]
        if st["timed"]:
            margin = (f"past the margin, {st['limit']:.1f} periods: clicks" if st["limit"] > 1.0
                      else "margin not measured: any missed deadline")
            parts += [f"late {st['late']} ({margin})", f"over {st['over']}",
                      f"busiest {st['use']:.0%}", f"longest gap {st['gap_ms']:.1f} ms"]
        if st["xruns"] or not st["timed"]:
            parts.append(f"xruns {st['xruns']}")
        if st["heard"] is not None:
            n = st["glitches"]
            parts.append(f"heard on input {st['heard']}: "
                         + ("clean" if not n else f"{n} glitch{'es' if n != 1 else ''}"))
        elif st["inputs"]:
            parts.append("not heard at an input: by ear only")
        else:
            parts.append("live input off: by ear only")
        return "  ·  ".join(parts)

    def _glitch_show(self, la):
        """From the poll, five times a second while the test is on."""
        st = la.test_state()
        if st is None:
            return
        self._gt_text = self._glitch_text(st)
        cal = self._gt_cal
        if time.monotonic() < self._gt_hold:             # a verdict just given stays up a moment
            return
        if cal is not None:
            self._glitch_say(f"measuring the driver's margin, stall {min(cal['i'] + 1, len(self.GT_HOLDS))} "
                             f"of up to {len(self.GT_HOLDS)}...  ·  " + self._gt_text)
        else:
            self._glitch_say(self._gt_text)

    def _glitch_measure(self):
        """Measure the driver's margin: blocks held back longer and
        longer, the tone listened to for the ones that broke it."""
        la = self.through
        st = la.test_state() if la is not None and la.running else None
        if st is None or not self.gt_btn.isChecked():
            return
        if st["heard"] is None or not st["timed"]:
            self._glitch_say("the margin can only be measured with the tone heard at an input, on a "
                             "driver that calls the app (ASIO): tick the live input, and use an "
                             "interface's loopback pair or patch an output into an input  ·  "
                             + self._gt_text)
            return
        self._gt_cal = {"i": 0, "rows": [], "wait": None, "tries": 0}
        self.gt_measure.setEnabled(False)
        self._glitch_measure_step()

    def _glitch_measure_step(self):
        cal, la = self._gt_cal, self.through
        if cal is None:
            return
        st = la.test_state() if la is not None and la.running else None
        if st is None or st["heard"] is None or not self.gt_btn.isChecked():
            self._gt_cal = None                          # the test went, or the tone was lost
            self.gt_measure.setEnabled(self.gt_btn.isChecked())
            self._glitch_say("margin not measured: the tone was lost  ·  " + self._gt_text)
            return
        if cal["wait"] is not None:
            made, heard = cal["wait"]
            if st["stalled"][0] <= made:                 # not taken yet: a moment more
                cal["tries"] += 1
                if cal["tries"] > 20:
                    self._gt_cal = None
                    self.gt_measure.setEnabled(True)
                    self._glitch_say("margin not measured: the engine did not answer  ·  " + self._gt_text)
                    return
                QTimer.singleShot(100, self._glitch_measure_step)
                return
            cal["rows"].append((float(st["stalled"][1]), st["glitches"] > heard))
            cal["wait"], cal["i"] = None, cal["i"] + 1
        rows = cal["rows"]
        if cal["i"] >= len(self.GT_HOLDS) or (len(rows) >= 5 and all(g for _u, g in rows[-5:])):
            self._glitch_measured()
            return
        cal["wait"], cal["tries"] = (st["stalled"][0], st["glitches"]), 0
        la.stall = self.GT_HOLDS[cal["i"]]
        QTimer.singleShot(450, self._glitch_measure_step)

    @staticmethod
    def _margin_from(rows):
        """The margin out of [(use, broke)]: the use that parts the stalls
        that left the sound whole from those that broke it with the
        fewest on the wrong side (a glitch of the machine's own in the
        middle of the run is one such), halfway between its neighbours.
        (margin, whole up to, broken from); margin None when no stall
        broke it."""
        whole = sorted(u for u, g in rows if not g)
        broke = sorted(u for u, g in rows if g)
        if not broke:
            return None, (whole[-1] if whole else None), None
        if not whole:
            return 1.0, None, broke[0]
        uses = sorted(u for u, _g in rows)
        cuts = [(a + b) / 2.0 for a, b in zip(uses, uses[1:])] + [uses[0] - 0.05, uses[-1] + 0.05]
        best = min(cuts, key=lambda c: (sum(1 for u in whole if u > c) + sum(1 for u in broke if u < c),
                                        abs(c - (whole[-1] + broke[0]) / 2.0)))
        lo = max((u for u in whole if u < best), default=None)
        hi = min((u for u in broke if u > best), default=None)
        return max(1.0, best), lo, hi

    def _glitch_measured(self):
        """The run is over: the margin kept for this device, rate and block, and handed to the engine."""
        cal, la = self._gt_cal, self.through
        self._gt_cal = None
        self.gt_measure.setEnabled(self.gt_btn.isChecked())
        margin, lo, hi = self._margin_from(cal["rows"])
        n = len(cal["rows"])
        if margin is None:
            text = (f"no margin found: the sound stayed whole through {n} stalls of up to "
                    f"{lo:.1f} periods; late keeps counting from {self._margin():.1f}")
        else:
            try:
                saved = json.loads(self.settings.value("audio/margins", "{}") or "{}")
            except ValueError:
                saved = {}
            saved[self._margin_key()] = round(margin, 2)
            self.settings.setValue("audio/margins", json.dumps(saved))
            if la is not None:
                la.set_margin(float(margin))             # ...and the test's counts start again
            text = (f"margin {margin:.1f} periods ({n} stalls: whole "
                    + (f"up to {lo:.2f}" if lo is not None else "never")
                    + (f", broken from {hi:.2f}" if hi is not None else "")
                    + "): from here on a late is a click, and the counts start again")
        self.log.appendPlainText(f"audio: glitch test: {text}")
        self._glitch_say(text + "  ·  " + self._gt_text)
        self._gt_hold = time.monotonic() + 6.0           # the verdict stays up a moment

    def _toggle_through(self, on):
        """A: the live input joins the stream, or leaves it."""
        self._reopen_stream()

    def _api_changed(self, *_):
        """Another driver model: the device lists change with it."""
        self.settings.setValue("audio/api", self.through_api.currentText())
        self.through_in.blockSignals(True)
        self.through_out.blockSignals(True)
        self.through_in.clear()
        self.through_out.clear()
        self.through_in.blockSignals(False)
        self.through_out.blockSignals(False)
        self._refresh_through_devices()
        self._io_changed()

    def _io_changed(self, *_):
        if getattr(self, "_io_ready", False):
            self._reopen_stream()

    def _reopen_stream(self):
        """Open, or reopen, the app's audio stream on the chosen output, with
        the live input when ticked. Every sound the app makes goes through
        it (racks, stems, F1-F4); while it is not running, songs fall back to
        Qt's player. The choices are remembered."""
        out_name = self.through_out.currentData()
        in_name = self.through_in.currentData() if self.through_on.isChecked() else None
        self.settings.setValue("audio/out", out_name or "")
        self.settings.setValue("audio/in", self.through_in.currentData() or "")
        self.settings.setValue("audio/block", self.through_block.currentText())
        self.settings.setValue("audio/sr", self.through_sr.currentText())
        self.settings.setValue("audio/live_in", self.through_on.isChecked())
        self.settings.setValue("audio/exclusive", self.through_excl.isChecked())
        if self.through is not None:
            if self.player.on_stream and self.player.playbackState() != QMediaPlayer.StoppedState:
                self.player.stop()
                self.log.appendPlainText("audio: stream reopening, the "
                                         + ("recording listened to" if self.player.replaying
                                            else "song") + " stopped")
            self._through_timer.stop()
            if self._show_rec is not None:
                self._show_record_stop()               # its files closed before the stream goes
            self._glitch_reset()                       # the glitch test goes with its stream
            self.through.stop()
            self.through = None
            self._loop_reset()                         # the loop went with its engine
        if not out_name:
            why = audio_status() or "no output device chosen"
            self.through_status.setText(f"not open: {why}. Songs play through Qt, no racks")
            if why != getattr(self, "_audio_why_logged", None):
                self._audio_why_logged = why
                self.log.appendPlainText(f"audio: {why}")
            self._update_afx_status()
            return
        self.through = AudioProxy(in_name or None, out_name, int(self.through_block.currentText()),
                                 sr=int(self.through_sr.currentText()),
                                 exclusive=self.through_excl.isChecked(),
                                 api=self.through_api.currentText() or None)
        self.through.gain = self.vol.value() / 100
        self.through.freeze.held = bool(self._freeze_sources)
        self.through.delay_ms = self.through_sync.value()
        self.through.ab = self.perf_ab.value() / 100.0
        self.through.hold_tape = self._webcam_b()
        for stem, cb in self.perf_stems.items():
            self.through.stem_in[stem] = not cb.isChecked()   # the M: lit while out
        self.through.stem_solo = {st for st, b in self.perf_stem_solos.items() if b.isChecked()}
        self._push_voices(self.through)
        self._push_afx()
        self._push_engine_sets()
        self.through.in_mix = self._in_mix()
        self.through.aux, self.through.aux_only = self._aux()
        self.through.aux_gain = self._aux_gain()
        self.through.burst_gain = self._burst_gain()
        self.through.meters = self._mix_shown()        # the Mixer tab in view: its meters
        self.through.set_margin(self._margin())        # the driver's margin, if it was measured
        self.through.watch.on = self.gt_watch.isChecked()   # the loop watch, run or not
        self.through.own_core = self.own_core.isChecked()   # the audio thread on a core of its own
        self._placed_said = ""                              # (said again for this stream)
        self.through.inserts = self.inserts
        self._midi_out_apply()
        self.through.start()
        self.through_status.setText("opening...")
        self._through_ticks = 0
        self._through_error = None
        self._through_timer.start(20)
        src = self.through_in.currentText() if in_name else "output only"
        self.log.appendPlainText(f"audio: {src} -> {self.through_out.currentText()}, "
                                 f"{self.through.block} frames at {self.through.sr} Hz")
        self.glitch_log.stream(", ".join(p for p in (
            self.through_api.currentText(), self.through_out.currentText(),
            f"{self.through.sr} Hz", f"block {self.through.block}") if p))
        self._live_follow_input(restart=True)        # the analysis follows the input
        QTimer.singleShot(2500, self._update_afx_status)

    def _poll_through(self):
        la = self.through
        if la is None:
            return
        if not la.running:
            if la.error and la.error != self._through_error:
                self._through_error = la.error
                self.log.appendPlainText(f"audio: {la.error}; songs play through Qt, "
                                         "no racks, until the output can be opened")
                self.through_status.setText(f"not open: {la.error}")
                self._through_timer.stop()
                self._update_afx_status()
            return
        if self._live_active() and self.live.external:
            for block, t in la.drain():
                self.live.feed(block, t)
        # the racks' delays follow the playing song, else the live clock
        song_on = self.player.streaming and self.player.playbackState() == QMediaPlayer.PlayingState
        la.beat_s = (self._beat_ms if song_on else self.tempo.beat_ms) / 1000.0
        la.metro.beat_s = self.tempo.beat_ms / 1000.0     # the metronome: the live clock
        la.metro.anchor = self.tempo.anchor
        self._through_ticks += 1
        if self._through_ticks % 10 == 0:
            s = la.stats()
            db = lambda p: f"{20 * math.log10(max(p, 1e-5)):.0f} dB"
            tag = "in" if la.in_name else "radio" if self._radio_station is not None else ""
            src = f"{tag} {db(s['in_peak'])}" if tag else "output only"
            peaks = s.get("in_peaks") or ()
            if la.in_name and len(peaks) > 1:          # each pair as it comes in
                src += "  (" + "  ".join(f"{n} {db(p)}" for n, p in zip(IN_NAMES, peaks)) + ")"
            n_in, n_out = s.get("n_in", 0), s.get("n_out", 2)
            self._io_widths(n_in, n_out)
            aux = ""
            if n_out >= 4:                             # outputs 3 and 4 beside the main pair
                a3, a4 = s.get("aux_peak") or (0.0, 0.0)
                aux = f"  (3 {db(a3)}  4 {db(a4)})"
            mode = f"{s['mode']}  ·  " if s.get("mode") else ""
            timing = f"late {s['late']}"
            if s.get("host"):                          # a driver that calls us (gacha_glitch.Cadence):
                timing += f"  over {s['over']}  busiest {s['use']:.0%}"   # the stalls, the worst lately
                if s["host"] != la.block:              # its buffer is not our block
                    timing += f"  (driver buffer {s['host']} frames)"
            text = (f"{mode}{src}  out {db(s['out_peak'])}{aux}  ·  dsp {s['load']:.0%} "
                    f"peak {s['peak']:.0%}  ·  "
                    f"buffers {s['buffer_ms']:.1f} ms  ·  sync {s['delay_ms']:.0f} ms  ·  "
                    f"overflows {s['dropped']}  underruns {s['underruns']}  {timing}  "
                    f"gap {s['gap_ms']:.1f} ms")
            self._own_core_said(s)                     # the audio thread's own core, into the log
            watch = self._watch_show(s)                # the sound itself against the loopback's copy
            if watch:
                text += f"  ·  {watch}"
            src = self.backdrop.live_source()
            lat = src.capture_latency_ms if src is not None else None
            if lat is not None:
                # what the picture is already late by before paint and display
                text += f"  ·  picture {lat:.0f} ms + paint + display"
            self.through_status.setText(text)
            if self.gt_btn.isChecked():                # the glitch test's own line
                self._glitch_show(la)

    def _update_live_meter(self):
        self.live_level.setValue(int(100 * self.live.loud))
        an = self.live.analyzer
        if self._link_active():
            root = NOTE_NAMES[an.root] if an is not None and an.root >= 0 else "-"
            self.live_status.setText(f"{self.tempo.bpm:.1f} bpm from link, root {root}")
        elif an is not None and self.live_auto.isChecked():
            bpm = f"{an.bpm:.0f} bpm" if an.bpm else "listening..."
            key = NOTE_NAMES[an.root] if an.root >= 0 else "-"
            self.live_status.setText(f"{bpm}, root {key}")
        else:
            self.live_status.setText(f"{self.tempo.bpm:.0f} bpm, tapped")

    def _follow_analyzer(self, now):
        """Auto mode: pull the clock toward the analyzer's tempo and beat
        each time it has a new estimate, and take its drops."""
        an = self.live.analyzer
        if an is None:
            return
        if an.bpm and an.beat_time is not None \
                and an.beat_time != self._last_beat_sync \
                and not self._link_active():          # Link owns tempo and beat then
            self._last_beat_sync = an.beat_time
            self.tempo.align(an.bpm, an.beat_time)
            self._show_live_bpm()
        if self.LIVE_AUTO_DROPS and an.drop_time is not None \
                and an.drop_time != self._last_auto_drop:
            self._last_auto_drop = an.drop_time
            self._live_drop(an.drop_time)

    def live_drop_key(self):
        """X: a drop, by hand, on the one."""
        if self._live_active():
            self._live_drop(time.monotonic())

    def _live_drop(self, t):
        """A drop at monotonic time t: the flash and the shaders' iDrop, the
        bar restarts there (drops land on the one), and as in a song the
        clip may switch, or jumps. The restart also counts as a new section,
        so the look and the shader roll again."""
        self._live_drop_t = t
        self.tempo.downbeat(t)
        self._drop_clip(t)
        self.lfo.trigger(t)

    def _drop_clip(self, t):
        """The picture's part of a drop at monotonic time t: a new clip once
        4 bars have passed since the last switch, else a jump."""
        bars_since = (t - self._live_switch_t) / (4 * self.tempo.beat_ms / 1000)
        if self.video_switch.isChecked() and len(self._song_videos()) > 1 \
                and bars_since >= 4:
            self.backdrop.pick_random()
            self._live_switch_t = t
        elif self.video_jump.isChecked():
            self.backdrop.jump()

    def _live_bpm_edited(self, bpm):
        self.tempo.set_bpm(bpm)
        self._link_push(bpm)

    def _song_bpm(self):
        """The clock's tempo for a render: whole when it is (clean file
        names), else to a tenth."""
        bpm = round(self.tempo.bpm, 1)
        return int(bpm) if bpm == int(bpm) else bpm

    def _show_live_bpm(self):
        """The bpm box shows the clock, without that counting as an edit."""
        for box in (self.live_bpm, self.perf_bpm):
            box.blockSignals(True)
            box.setValue(self.tempo.bpm)
            box.blockSignals(False)

    def tap_tempo(self):
        """T: one tap on the beat. The first tap of a series is the downbeat,
        the intervals set the tempo (shown in the spinbox)."""
        if self.live_auto.isChecked():
            self.live_auto.setChecked(False)
            self.log.appendPlainText("live: auto off, following your taps")
        n = self.tempo.tap()
        if n >= 2:
            self._show_live_bpm()
            self._link_push(self.tempo.bpm)

    def live_downbeat(self):
        """D: the bar starts now, tempo unchanged; the Erae's loop with it."""
        self.tempo.downbeat()
        self._erae_start(at_next_bar=False)

    # ------------------------------------------------------------ Ableton Link
    def _link_active(self):
        return self.link is not None and self.link_on.isChecked()

    def _link_press(self, *_):
        """The BPM row's play / stop button (and its MIDI row): the session's
        transport is flipped, and the poll then treats it exactly as a
        peer's press, so the section here follows the same way."""
        if not self._link_active():
            self.log.appendPlainText("link: off, switch it on first (the Link button)")
            return
        on = not self.link.playing
        self.link.playing = on
        self.link_play.setText("■" if on else "▶")
        self.log.appendPlainText(f"link: {'play' if on else 'stop'} sent to the session")

    def _link_toggled(self, on):
        """The Settings tab's Link button: join or leave the Link session. Alone
        our tempo is the session's; joining peers, theirs comes in (Link's
        rule: the session that is already there wins) and shows in the bpm
        box within a poll."""
        if self.link is None:
            return
        self.settings.setValue("clock/link", on)
        self.link_on.setText("Link on" if on else "Link off")
        if on:
            self.link.tempo = self.tempo.bpm
            self.link.enabled = True
            self._link_ticks = 0
            self._link_playing = self.link.playing    # take the session's transport as is
            self._link_timer.start(50)
            self.link_status.setText("joining...")
            self.log.appendPlainText(f"link: on, {self.tempo.bpm:.1f} bpm, looking for peers")
        else:
            self._link_timer.stop()
            self.link.enabled = False
            self.link_status.setText("off")
            self.link_play.setText("▶")
            self.log.appendPlainText("link: off")

    def _link_push(self, bpm):
        """Our tempo changed (a tap, the box, a section): the session follows."""
        if self._link_active() and abs(self.link.tempo - bpm) > 0.01:
            self.link.tempo = bpm

    def _link_transport(self, on):
        """A section started or stopped here: the session plays or stops
        with it (Live from its own bar). Remembered as seen, so the poll
        does not take our own change for a peer's."""
        if self._link_active() and on != self._link_playing:
            self._link_playing = on
            self.link.playing = on
            self.log.appendPlainText(f"link: {'play' if on else 'stop'} sent to the peers")

    def _poll_link(self):
        """Every 50 ms while Link is on: the session's tempo sets the live
        clock (the bar position is kept: tempo only), unless a section
        plays, whose loop is the clock's master then (its tempo is pushed
        out on every swap instead). A peer's play starts the Perform tab's
        current section again, its stop stops it on the bar, as Shift+N
        does; songs are not touched. The status shows the peers."""
        if not self._link_active():
            return
        bpm, _beat, _phase = self.link.snapshot()
        la = self.through
        pl = la.player if la is not None and la.running else None
        if abs(bpm - self.tempo.bpm) > 0.01:            # a playing section follows (its rate)
            self.tempo.set_bpm(bpm)
            self._show_live_bpm()
        playing = self.link.playing
        if playing != self._link_playing:               # a peer pressed play or stop
            self._link_playing = playing
            if playing:
                self.perform_start("link")
            elif pl is not None and (pl.playing or pl.pending is not None):
                self.log.appendPlainText("link: stop, the section stops on the bar")
                self.perform_stop()
            elif self._clock_run:
                self._clock_stop("link")
        self._link_ticks += 1
        if self._link_ticks % 4 == 0:
            peers = self.link.peers
            if peers != self._link_peers:
                self._link_peers = peers
                self.log.appendPlainText(f"link: {peers} peer{'s' if peers != 1 else ''}, {bpm:.1f} bpm")
        peers = max(0, self._link_peers)
        who = "no peers" if peers == 0 else f"{peers} peer{'s' if peers != 1 else ''}"
        # the session's bar, every poll: the beat 1..4 and a 4-cell meter (a
        # label's text, 20 times a second: nothing the machine notices)
        b = min(4, int(_phase) + 1)
        self.link_on.setText(f"Link {b}")               # the session's beat, on the button
        self.link_status.setText(f"{who} · {bpm:.1f} bpm · {'▶' if playing else '■'}")
        self.link_status.setToolTip(f"{who} in the Link session · {bpm:.1f} bpm · "
                                    f"{'playing' if playing else 'stopped'} · beat {b}")
        self.link_play.setText("■" if playing else "▶")   # what a press would send

    def _on_live_section(self, idx, pos):
        """The live clock crossed into pseudo-section idx: swap the clip
        now and then (as a song does on quiet section boundaries) or jump."""
        if idx == 0:
            return                      # the clip was just picked
        now = time.monotonic()
        bars_since = (now - self._live_switch_t) / (4 * self.tempo.beat_ms / 1000)
        if self.video_switch.isChecked() and len(self._song_videos()) > 1 \
                and bars_since >= 16 and random.random() < 0.35:
            self.backdrop.pick_random()
            self._live_switch_t = now
        elif self.video_jump.isChecked():
            self.backdrop.jump()

    def _pick_song_video(self):
        """A new song starts: one ticked video plays as is, several pick a
        random one (a different one than now when possible)."""
        pool = self._song_videos()
        if not pool or self._loop_pic is not None:      # a looped video keeps the picture
            return
        if len(pool) == 1:
            if self.backdrop.current != pool[0]:
                self.backdrop.set_video(pool[0], random_start=True)
        else:
            self.backdrop.pick_random()
        self._last_switch_ms = 0.0

    def _on_section_change(self, idx, pos):
        """The playhead crossed into section idx (1-based count of bounds
        passed). With several videos ticked the clip may change here: always
        on a drop (a groove after an intro or break, or a section with a
        transition effect) once 4 bars have passed since the last switch,
        and now and then on an ordinary section boundary after 16 quiet
        bars. Otherwise the current clip jumps to a random spot."""
        if self._following():
            return                  # the sample timeline picks clip and spot
        switch = False
        if self.video_switch.isChecked() and len(self._song_videos()) > 1 \
                and self._sections and 0 < idx <= len(self._sections):
            sec = self._sections[idx - 1]
            prev = self._sections[idx - 2] if idx >= 2 else None
            drop = bool(sec.get("transition")) or (
                sec.get("kind") == "groove" and prev is not None
                and prev.get("kind") in ("intro", "break"))
            bars_since = (pos - self._last_switch_ms) / (4 * self._beat_ms)
            if drop and bars_since >= 4:
                switch = True
            elif not drop and bars_since >= 16 and random.random() < 0.35:
                switch = True
        if switch:
            self.backdrop.pick_random()          # lands on a random spot itself
            self._last_switch_ms = pos
        elif self.video_jump.isChecked():
            self.backdrop.jump()

    # ---------- browsing / playback ----------
    def refresh_lists(self):
        self.outputs_list.clear()
        OUT_DIR.mkdir(exist_ok=True)
        files = sorted(OUT_DIR.glob("*.wav"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        for f in files:
            item = QListWidgetItem(f.name)
            item.setData(Qt.UserRole, str(f))
            self.outputs_list.addItem(item)

        self.samples_tree.refresh()
        self.videos_tree.refresh()
        self._recs_refresh()                         # (read on a thread, once its tab was shown)

        current = self.mixer_renders.currentItem()
        current_path = current.data(Qt.UserRole) if current else None
        self.mixer_renders.clear()
        for f in files:
            if not f.with_suffix(".json").exists():
                continue
            item = QListWidgetItem(f.name)
            item.setData(Qt.UserRole, str(f))
            self.mixer_renders.addItem(item)
            if str(f) == current_path:
                self.mixer_renders.setCurrentItem(item)

    def _playhead_ms(self):
        """The song position for this frame. QMediaPlayer reports it only
        about ten times a second, so between reports it is carried forward
        on the wall clock (up to a quarter second), which keeps hits, cuts
        and the sample timeline within a frame of the sound."""
        pos = self.player.position()
        now = time.monotonic()
        if pos != self._pos_last:
            self._pos_last, self._pos_t = pos, now
            return pos
        return pos + min(250.0, (now - self._pos_t) * 1000.0)

    def _following(self):
        """True while the playing song's picture is driven by its sample
        timeline (a song built from video audio, follow mode not off)."""
        return self._follow is not None \
            and bool(FOLLOW_GROUPS.get(self.video_follow.currentText()))

    def _follow_groups(self, phrase_key):
        """The priority order of event groups for this frame. Fixed for the
        plain modes; in "varies" a lead group is rolled once per (section,
        4-bar phrase), among the groups the song actually has events in,
        weighted towards the layers, the other groups behind it as fallback
        so something is always on screen."""
        mode = self.video_follow.currentText()
        if mode != "varies":
            return FOLLOW_GROUPS[mode]
        if phrase_key != self._follow_key:
            # a new section (or song) always re-rolls; a new phrase half the time
            new_sec = self._follow_key is None or phrase_key[0] != self._follow_key[0]
            self._follow_key = phrase_key
            if new_sec or random.random() < 0.5:
                have = [g for g in FOLLOW_GROUPS["everything"]
                        if self._follow.lists[g][1]]
                if have:
                    lead = random.choices(
                        have, [FOLLOW_LEAD_WEIGHTS[g] for g in have])[0]
                    rest = [g for g in FOLLOW_GROUPS["everything"] if g != lead]
                    self._follow_order = (lead, *rest)
        return self._follow_order

    def _follow_video(self, pos, st, phrase_key=(0, 0)):
        """Put the frames the sounding sample was cut from on screen: on a
        new event, switch clip if needed and seek to its source offset (as
        of now); every frame, hand its rate to the backdrop as st['speed'].
        Nothing sounding from a video = the backdrop free-runs as usual."""
        source = getattr(self.backdrop, "source", None)
        if source is None or self.backdrop.live_source() is not None \
                or not self._following():
            self._follow_cur = None
            return
        groups = self._follow_groups(phrase_key)
        # the drums' hold: in drums mode, and in varies while the drums lead;
        # everything keeps a hit as long as its sound, the layers between
        hold = FOLLOW_DRUM_HOLD_MS if groups and groups[0] == "drums"             and self.video_follow.currentText() != "everything" else 0.0
        ev = self._follow.pick(pos, groups, hold)
        source.catch_up = ev is None       # a deliberate slow-down is not a rewind
        if ev is None:
            self._follow_cur = None
            return
        t_ms, video, off, _dur_ms, rate = ev
        want = off + (pos - t_ms) / 1000.0 * rate
        now = time.monotonic()
        if ev is not self._follow_cur:
            self._follow_cur = ev
            if self.backdrop.current != video:
                self.backdrop.set_video(video)
            source.seek(want)
            self._follow_seek_t = now
        elif now - self._follow_seek_t > 0.15 and source.duration:
            # drift check: a seek in the song, or a stalled decode, and the
            # picture is somewhere else; the wrap-around is a short distance
            d = abs(source.position() - want % source.duration)
            if min(d, source.duration - d) > 0.15:
                source.seek(want)
                self._follow_seek_t = now
        st["speed"] = rate

    def _load_sections(self, wav):
        """Called whenever a new file starts: pick a fresh backdrop video,
        then load the section map and loudness envelope for the video
        jumps and effects. Everything degrades to nothing."""
        self._sec_idx = -1
        self._sections, self._sec_bounds, self._env = [], [], None
        self._follow = self._follow_cur = self._follow_key = None
        self._song_visuals_pending = True    # clip pick + shader: when the sound starts
        self._outro = None
        if self.through is not None:
            self.through.song.set_events([])
        try:
            meta = json.loads(Path(wav).with_suffix(".json").read_text())
            if self.through is not None:     # its drum hits, for the MIDI out
                self.through.song.set_events(
                    meta.get("events") or [], meta.get("style"), meta.get("bpm"),
                    [(s["start_sec"], s["end_sec"], s.get("root"), s.get("mode"))
                     for s in meta.get("sections") or [] if "start_sec" in s],
                    {int(b): str(name) for b, name in meta.get("sub_notes") or []})
            if self.through is not None and self.through.running:   # through the racks
                self._auto_fx_apply(self._auto_fx_styles(None, meta.get("feel"), meta.get("style")),
                                    meta.get("seed"))
            self._sections = meta["sections"]
            self._sec_bounds = [int(s["start_sec"] * 1000)
                                for s in self._sections]
            self._beat_ms = 60000.0 / meta["bpm"]
            self.tempo.set_bpm(meta["bpm"])            # the BPM box shows what plays
            self._show_live_bpm()
            self._link_push(self.tempo.bpm)
            plan = FollowPlan(meta.get("events") or [],
                              meta.get("video_sources") or {})
            self._follow = plan if plan.n else None
            o = meta.get("outro") or {}
            if o.get("style") in (None, "none") or "tail_sec" not in o:
                raise KeyError            # no ending effect: no fade
            end_ms = self._sections[-1]["end_sec"] * 1000
            body_end = end_ms - o["tail_sec"] * 1000
            start_ms = body_end - o.get("onset_bars", 2.0) * 4 * self._beat_ms
            self._outro = (start_ms, end_ms)   # video fades to black over it
        except Exception:
            pass
        try:
            audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            hop = int(0.05 * sr)
            m = audio.mean(axis=1)
            n = len(m) // hop
            env = np.sqrt((m[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
            ref = np.percentile(env, 95) or 1.0
            self._env = np.clip(env / ref, 0, 1)
        except Exception:
            pass

    def _roll_look(self, idx, phrase, shuffle=True):
        """Random look: which stylistic effects are on and how hard. Re-rolled
        every 4-bar phrase so long sections keep moving; section-level
        choices (kaleidoscope, mono tones, shader) change per section.
        shuffle=False (idle) keeps every effect at its knob's strength."""
        key = (idx, phrase)
        if key == self._look_idx:
            return
        section_changed = self._look_idx is None or self._look_idx[0] != idx
        self._look_idx = key
        if shuffle and self.shuffle_look.isChecked():
            self._look = {k: (0.0 if random.random() < 0.5
                              else random.uniform(0.4, 1.3))
                          for k, *_ in VIDEO_EFFECTS if k not in LOOK_EXEMPT}
        else:
            self._look = {}
        if not section_changed:
            return
        # kaleidoscope: strength is the chance a section gets it
        kal = self.vfx["kaleido"].value() if self.vfx_on["kaleido"].isChecked() else 0.0
        self._kaleido = random.choice([4, 6, 8]) if random.random() < kal else 0
        # slit-scan: the ramp per section, down the picture most often
        # (the classic), else across it, out from the centre, or by
        # brightness; reversed now and then
        self._slit = (random.choice([0, 0, 0, 1, 2, 3]), random.random() < 0.3)
        if self.shader.currentText() == "random":
            self._pick_section_shader()
        # mono: hard tones with probability = strength, else smooth gray
        hard = random.random() < self.vfx["mono"].value()
        self._mono = (random.choice([2, 2, 3, 4, 6, 8]) if hard else 0,
                      random.uniform(0.3, 0.7))
        self._pix_seed = random.random()
        # glitch bands per section: thin sharp lines (0.4-1% of the frame),
        # medium bands (4-14%), or anything from 4% up to 38% slabs
        self._glitch_mode = random.choice([0, 0, 1, 1, 2])

    REPEAT_DIVS = {"accelerate": (2, 4, 8, 16), "halving": (1, 2, 4, 8),
                   "stutter": (4, 4, 4, 4)}

    def _drop_fx(self, st, pos, boundary, transitions):
        """Visuals for the run-up to a drop, timed exactly like the audio
        transitions written in the render's JSON."""
        beat, bar = self._beat_ms, 4 * self._beat_ms
        left = boundary - pos                        # ms until the drop
        for t in transitions:
            name, _, arg = t.partition(":")
            if name == "cymbal":                     # reverse cymbal swell
                length = float(arg.rstrip("bar")) * bar
                if 0 <= left < length:
                    prog = 1 - left / length
                    st["swell"] = prog
                    st["zoom"] = st.get("zoom", 0.0) + 0.25 * prog
            elif name == "repeat" and 0 <= left < bar:   # beat-repeat roll
                divs = self.REPEAT_DIVS.get(arg, (4, 4, 4, 4))
                t_in = bar - left                    # ms into the roll bar
                beat_i = min(3, int(t_in // beat))
                div = divs[beat_i]
                slice_ms = beat / div
                sub = int((t_in - beat_i * beat) // slice_ms)
                frac = ((t_in - beat_i * beat) % slice_ms) / slice_ms
                k = sum(divs[:beat_i]) + sub         # retrigger count so far
                st["repeat"] = (k, frac)
            elif name == "gap":                      # silence = frozen frame
                beats = float(arg.rstrip("beat"))
                if 0 <= left < beats * beat:
                    st["freeze"] = True
        if st.get("freeze"):
            st.pop("repeat", None)                   # the gap cuts the roll

    def _outro_fade(self, pos):
        """1.0 normally; falls to 0.0 across the ending effect so the video
        fades to black together with the song."""
        if not self._outro:
            return 1.0
        start, end = self._outro
        if pos <= start:
            return 1.0
        return max(0.0, 1.0 - (pos - start) / max(1.0, end - start))

    def _video_look(self):
        """Effect state for the frame being drawn, from the playhead: the
        song's, or in live mode the tap-tempo clock with the input's loudness.
        With nothing playing (idle) the ticked effects of the VideoFX tab
        still run, on the tap-tempo clock at a steady mid loudness: no random
        look, so what is ticked is what shows, and the clip is left alone.
        A perform section sounding without the live input counts like live
        for the clip: it swaps on the 8-bar pseudo sections the way a song
        does on quiet boundaries."""
        live = self._live_active()
        idle = not live and not self._song_playing()
        section = idle and self._perf_sounding
        if idle and not section and not self._freeze_sources                 and not any(cb.isChecked() for cb in self.vfx_on.values()):
            return None                         # the clip as it is (a freeze holds it)
        head_speed = None                       # a file tape's speed under the section's head
        if live or idle:
            now = time.monotonic()
            if live and self.live_auto.isChecked():
                self._follow_analyzer(now)
            pos = self.tempo.pos_ms(now)
            fade = 1.0
            beat_ms = self.tempo.beat_ms
            if live:
                env = self.live.loud
            else:                               # idle: a pulse on every beat
                env = 0.35 + 0.65 * (1.0 - (pos % beat_ms) / beat_ms) ** 2
            # the section's head (a gear, a tape stop) takes the picture
            # with it: a file on the tape side runs at its speed (the live
            # input cannot), the effects' clock slows and stops with it
            pl = self._player()
            hr = 1.0
            if pl is not None and pl.playing and pl.head_state()["mode"] is not None:
                hr = float(pl.head_state()["rate"])
            self.backdrop.time_rate = hr
            src = getattr(self.backdrop, "source", None)
            if src is not None and isinstance(getattr(src, "current", None), Path):
                head_on = hr != 1.0 or self._head_phase() is not None
                if head_on != self._head_tape:
                    self._head_tape = head_on
                    src.catch_up = not head_on      # slowed on purpose: no rewind after
                if head_on:
                    head_speed = hr
        else:
            pos = self._playhead_ms()
            fade = self._outro_fade(pos)
            beat_ms = self._beat_ms
            env = 0.5
            if self._env is not None and len(self._env):
                env = float(self._env[min(len(self._env) - 1, int(pos // 50))])
        v = {k: (sp.value() if self.vfx_on[k].isChecked() else 0.0)
             for k, sp in self.vfx.items()}
        idx, sec, kind = 0, None, "groove"
        if self._perf_playing is not None and getattr(self._perf_playing, "kind", "") \
                in EXTRA_KINDS:
            kind = self._perf_playing.kind              # the shaders' iSection: intro, outro
        sec_start_ms = 0
        if live or idle:
            # no section map: every 8 bars count as a section, so the look,
            # the shader and the clip keep changing the way they do in a song
            sec_len = self.LIVE_SECTION_BARS * 4 * beat_ms
            idx = int(pos // sec_len)
            sec_start_ms = idx * sec_len
            if idx != self._sec_idx:
                self._sec_idx = idx
                if live or section:             # idle: the clip is yours
                    self._on_live_section(idx, pos)
        elif self._sections and self._sec_bounds:
            idx = max(0, bisect.bisect_right(self._sec_bounds, pos) - 1)
            sec = self._sections[idx]
            kind = sec["kind"]
            sec_start_ms = self._sec_bounds[idx]
        # bars counted from the section's own first bar, so phrases line up
        bar_i = int(max(0, pos - sec_start_ms) // (4 * beat_ms))
        self._roll_look(idx, bar_i // 4, shuffle=not idle)
        lk = lambda k: v[k] * self._look.get(k, 1.0)     # strength x look

        # music data for generative shaders (iLoud, iBeat, ...)
        sec_id = {"intro": 0, "groove": 1, "break": 2, "outro": 3}.get(kind, 1)
        root = sec.get("root") if sec is not None else None
        total_ms = self._sections[-1]["end_sec"] * 1000 if self._sections else 0
        drop = 0.0
        drop_age = None                       # ms since a live drop
        if live:
            an = self.live.analyzer
            if self.live_auto.isChecked() and an is not None and an.root >= 0:
                root = NOTE_NAMES[an.root]
            if self._live_drop_t is not None:
                drop_age = (now - self._live_drop_t) * 1000.0
                drop = max(0.0, 1 - drop_age / 400.0)
        elif idle:
            root = NOTE_NAMES[(idx * 7) % 12]   # no music: round the circle of fifths
        elif sec is not None and sec.get("transition"):
            drop = max(0.0, 1 - (pos - self._sec_bounds[idx]) / 400.0)
        # a section playing with the pedal on its side: its root (the sub
        # sits on it) rather than the tape's
        ps = self._perf_playing
        if ps is not None and getattr(ps, "root", None) and self.through is not None                 and self.through.ab >= 0.5:
            root = ps.root
        st = {"music": {
            "loud": env, "beat": (pos % beat_ms) / beat_ms,
            "bar": (pos % (4 * beat_ms)) / (4 * beat_ms),
            "bpm": 60000.0 / beat_ms, "section": sec_id,
            "root": int(round(NOTE_HUES[root] * 12)) if root in NOTE_HUES else -1,
            "drop": drop,
            # live: no song to be a fraction of; a slow 5-minute loop keeps
            # the shaders that age with it (vhs) moving
            "song_pos": (pos / 300000.0) % 1.0 if live or idle
            else pos / total_ms if total_ms else 0.0}}
        ph = self._head_phase()                 # a gear or a tape stop: the beat is the head's
        if ph is not None:
            st["music"]["beat"], st["music"]["bar"] = ph
        if head_speed is not None:
            st["speed"] = head_speed
        # clean video: rolled once per bar, on its downbeat, with probability
        # = strength; the first 1/16 note of the bar then flashes the video as
        # it is (no effects, no shader layer), only the outro fade
        # still applies
        bar_key = (idx, bar_i)
        if bar_key != self._clean_bar:
            self._clean_bar = bar_key
            self._clean_on = random.random() < v["clean"]
        in_bar = (pos - sec_start_ms) - bar_i * 4 * beat_ms
        if not (live or idle):
            self._follow_video(pos, st, (idx, bar_i // 4))
        if v["reverse"]:
            # rolled once per bar on its downbeat, with probability =
            # strength; the bar then opens with a rewind of the chosen length
            if bar_key != self._reverse_bar:
                self._reverse_bar = bar_key
                self._reverse_on = random.random() < v["reverse"]
                bars = REVERSE_LENGTHS[self.reverse_len.currentText()]
                if bars is None:
                    bars = random.choice([b for b in REVERSE_LENGTHS.values() if b])
                self._reverse_ms = bars * 4 * beat_ms
                self._reverse_speed = random.choice([1.0, 1.0, 1.5, 2.0, 3.0])
            # a clean flash jogs too: the bare video runs back, then on
            if (self._reverse_on or self._clean_on) and in_bar < self._reverse_ms \
                    and "speed" not in st:          # not while following a sample
                st["reverse"] = self._reverse_speed  # backwards, at that speed
            nxt = idx + 1
            if nxt < len(self._sections):           # cymbal swell: rewind into
                for t in self._sections[nxt].get("transition", []):   # the drop
                    if t.startswith("cymbal:"):
                        length = float(t[7:].rstrip("bar")) * 4 * beat_ms
                        left = self._sec_bounds[nxt] - pos
                        if 0 <= left < length:
                            st["reverse"] = 1.0 + 2.0 * (1 - left / length)
                            st.pop("speed", None)   # the swell wins over the timeline
        if self._freeze_sources:                     # the freeze: the picture on its frame
            st["freeze"] = True
        if self.video_plain.isChecked() or (self._clean_on and in_bar < beat_ms / 4):
            st["clean"] = True
            if fade < 1.0:
                st["brightness"] = fade
            st["music"]["swell"] = 0.0
            return st
        if v["pump"]:
            st["brightness"] = 0.7 + 0.7 * v["pump"] * env
        if live or idle:
            # the song-side colour moves, on the live clock's pseudo-sections
            if v["color"]:
                st["hue"] = v["color"] * ((idx * 0.37) % 1.0) * 0.5
                st["saturation"] = 1 + 0.5 * v["color"]
            if lk("tint") and root in NOTE_HUES:
                st["tint"] = (NOTE_HUES[root], 0.6 * lk("tint"))
            if v["flash"] and drop_age is not None and drop_age < 120 * v["flash"]:
                st["invert"] = True            # the drop hits
            if v["pixel"]:                     # no breaks here: the break's rhythm
                r = random.Random(hash((idx, bar_i // 2, self._pix_seed)))   # on every section
                if r.random() < 0.66:
                    size = (2 + 10 * v["pixel"]) * r.uniform(0.5, 1.5)
                    st["pixelate"] = max(2, int(size * (0.7 + 0.6 * env)))
        if (live or idle) and v["flash"]:
            # a live break: the song's drop visuals, timed by the section
            # player itself (beat-repeat stutter, frozen gap, swell to white,
            # inverted on the drop)
            pl = self.through.player if (self.through is not None
                                         and self.through.running) else None
            fs = pl.fill_state() if pl is not None else None
            if fs is not None:
                if fs["gap"]:
                    st["freeze"] = True
                elif fs.get("hold", True):          # a rewind, an echo out, a riser: it runs
                    st["repeat"] = (fs["k"], fs["frac"])
                if fs["swell"] > 0.0:
                    st["swell"] = fs["swell"]
                    st["zoom"] = st.get("zoom", 0.0) + 0.25 * fs["swell"]
            else:
                rs = pl.repeat_state() if pl is not None else None
                if rs is not None:                  # a held repeat: the same stutter
                    st["repeat"] = (rs["k"], rs["frac"])
            if self._perf_drop_t is not None \
                    and (now - self._perf_drop_t) * 1000.0 < 120 * v["flash"]:
                st["invert"] = True                 # the drop hits
        if sec is not None:
            if v["color"]:
                st["hue"] = v["color"] * ((idx * 0.37) % 1.0) * 0.5
                if kind == "intro":
                    span = max(1.0, sec["end_sec"] * 1000 - self._sec_bounds[idx])
                    t = (pos - self._sec_bounds[idx]) / span
                    st["saturation"] = 1 - v["color"] * (1 - t) * 0.8
                elif kind == "break":
                    st["saturation"] = 1 - 0.7 * v["color"]
                else:
                    st["saturation"] = 1 + 0.5 * v["color"]
            if v["pixel"] and kind == "break":
                # a rhythm inside the break: per 2-bar phrase, on ~2/3 of the
                # time with a fresh block size, breathing with the loudness
                r = random.Random(hash((idx, bar_i // 2, self._pix_seed)))
                if r.random() < 0.66:
                    size = (2 + 10 * v["pixel"]) * r.uniform(0.5, 1.5)
                    st["pixelate"] = max(2, int(size * (0.7 + 0.6 * env)))
            if lk("tint") and sec.get("root") in NOTE_HUES:
                st["tint"] = (NOTE_HUES[sec["root"]], 0.6 * lk("tint"))
            if v["flash"]:
                start = self._sec_bounds[idx]
                if sec.get("transition") and pos - start < 120 * v["flash"]:
                    st["invert"] = True            # the drop hits
                nxt = idx + 1
                if nxt < len(self._sections):
                    self._drop_fx(st, pos, self._sec_bounds[nxt],
                                  self._sections[nxt].get("transition", []))
        if lk("bits"):
            st["bits"] = max(1, round(5 - 4 * min(1.0, lk("bits"))))
        if lk("dither"):
            st["dither"] = min(1.0, lk("dither"))
        if lk("mono"):
            st["mono"] = self._mono
        if lk("solar"):
            st["solarize"] = min(1.0, lk("solar"))
        if lk("edges"):
            st["edges"] = min(1.0, lk("edges"))
        if lk("lines"):
            st["scanlines"] = min(1.0, lk("lines"))
        if lk("grain"):
            st["grain"] = min(1.0, lk("grain"))
        if lk("zoom"):
            st["zoom"] = 0.3 * lk("zoom") * env
        if lk("trails"):
            st["trails"] = min(1.0, lk("trails"))
        if lk("slit"):
            # how deep in time, breathing with the loudness (idle: the
            # per-beat pulse), all the way on a drop
            depth = min(1.0, lk("slit")) * (0.55 + 0.45 * env)
            st["slit"] = (min(1.0, depth + drop), self._slit[0], self._slit[1])
        if lk("glitch"):
            st["glitch"] = min(1.0, lk("glitch")) * (0.3 + 0.7 * env)
            st["glitch_mode"] = self._glitch_mode
        if lk("rgb"):
            st["rgbshift"] = int(14 * lk("rgb") * (0.3 + 0.7 * env))
        if lk("vign"):
            st["vignette"] = min(1.0, lk("vign"))
        if self._kaleido:
            st["kaleido"] = (self._kaleido, 0.0)      # upright, no rotation
        if fade < 1.0:                                 # outro: fade to black
            st["brightness"] = st.get("brightness", 1.0) * fade
        st["music"]["swell"] = st.get("swell", 0.0)
        return st

    def _shader_on_for_song(self):
        """A song is starting: the shader layer comes on, unless you switched
        it off yourself (S, 0 or the combo)."""
        if self._sections and self.shader.currentText() == "off" \
                and not self._shader_user_off:
            self.shader.setCurrentText(self._prev_shader_choice)

    def _song_playing(self):
        """A render or a file is playing on the player: a song, for the
        picture and the racks' clock. Not a recording of the performance
        listened to again, which plays round the mix and moves neither."""
        return not self.player.replaying \
            and self.player.playbackState() == QMediaPlayer.PlayingState

    def _song_let_go(self):
        """What the last song left for the picture and the MIDI out (its
        sections, its loudness, its follow plan), forgotten: the player is
        about to hold something that is not a song."""
        self._segment = None
        self._sec_idx = -1
        self._sections, self._sec_bounds, self._env = [], [], None
        self._follow = self._follow_cur = self._follow_key = None
        self._song_visuals_pending = False
        self._outro = None
        if self.through is not None:
            self.through.song.set_events([])

    def _play_item(self, item):
        self._play_path(item.data(Qt.UserRole))

    def _play_path(self, path):
        if self.live_on.isChecked():
            self.live_on.setChecked(False)          # a song takes over
        self._segment = None
        self._load_sections(path)
        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(path))
        self.player.play()
        self.now_playing.setText(Path(path).name)

    def toggle_play(self):
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            if self.player.replaying and self._rec_blocked():
                return
            if self.player.source().isEmpty():
                item = (self.outputs_list.currentItem()
                        or (self.outputs_list.count()
                            and self.outputs_list.item(0)))
                if item:
                    self._play_item(item)
                    return
                cur = self.samples_tree.currentItem()
                if cur and cur.data(0, Qt.UserRole):
                    self._play_path(cur.data(0, Qt.UserRole))
                    return
            self.player.play()

    def _on_state(self, state):
        self.play_btn.setText(
            "Pause" if state == QMediaPlayer.PlayingState else "Play")
        if self.player.replaying or getattr(self, "_rec_bold", None) is not None:
            self._rec_faces()                       # the Recordings tab's row in bold, or no more
        if self.player.replaying:                   # a recording listened to: no picture of its
            return                                  # own, and the racks do not come into it
        if state == QMediaPlayer.PlayingState and getattr(self, "_song_visuals_pending", False):
            # the sound has started: now the picture changes with it (the
            # stream reports playing only once its stems are loaded)
            self._song_visuals_pending = False
            self._pick_song_video()
            self._shader_on_for_song()
        if hasattr(self, "afx_status"):
            self._update_afx_status()
        if state == QMediaPlayer.PlayingState and not self.player.streaming \
                and any(sp.value() != AFX_REST[k] for (_c, k), sp in self.afx.items()):
            self.log.appendPlainText("audio fx: the song plays through Qt, the racks do not "
                                     "apply; the audio output is not open (Settings tab)")

    # ---------- the interface out of the picture's way ----------
    # Two rules, and nothing else moves it by itself (not a song starting or
    # ending, not live mode):
    #   fullscreen, the picture in this window: no interface and no pointer,
    #     whatever happens, until fullscreen is left
    #   in a window: with the Video tab's tick on, the interface and the
    #     pointer go once the mouse has stayed still for the seconds next to
    #     it, and moving the mouse brings them back
    # and one hand over both, the interface key (I, toggle_ui): hidden or
    # shown at once, and it stays so until the key again
    def _picture_alone(self):
        """Fullscreen with the picture in this window (in a window of its
        own the picture has the fullscreen, and the interface stays)."""
        return self._fullscreen and self.picture_win is None

    def _ui_held_out(self):
        """Nothing brings the interface back but its key (or fullscreen
        left): fullscreen, or hidden by the key in a window."""
        return self._picture_alone() or self._ui_key is False

    def toggle_ui(self):
        """The interface key: hidden or shown now, in a window and in
        fullscreen alike, and the key's word stands over the rules. Shown
        in fullscreen, the interface and the pointer stay (nothing is
        counted there); hidden in a window, they stay out whatever the
        mouse does. The key again takes it back; so does fullscreen
        entered or left, which starts from its own rule. Shown again in a
        window, the mouse's stillness is counted as ever."""
        if self.picture_win is not None:        # the picture is elsewhere: nothing to uncover
            return
        if self.ui.isVisible():
            self._ui_key = None if self._picture_alone() else False
            self.hide_timer.stop()
            self._hide_ui(force=True)
        else:
            self._ui_key = True if self._picture_alone() else None
            self._show_ui(force=True)
            self._arm_hide()

    def _arm_hide(self, *_):
        """The count of the mouse's stillness, from zero again. With the
        tick off there is none and the interface is there; nor is there one
        in fullscreen, after the key hid it, or with the picture in its own
        window: there the interface does not change by itself."""
        if self._ui_held_out() or self.picture_win is not None:
            self.hide_timer.stop()
        elif self.auto_hide.isChecked():
            self.hide_timer.start(int(self.hide_after.value() * 1000))
        else:
            self.hide_timer.stop()
            self._show_ui()

    def _idle_hide(self):
        """The count ran out. Under an open menu, list or dialog the
        interface stays, and the count starts again."""
        if QApplication.activePopupWidget() is not None \
                or QApplication.activeModalWidget() is not None:
            self._arm_hide()
        else:
            self._hide_ui()

    def _hide_ui(self, force=False):
        if self.picture_win is not None:        # the picture is elsewhere: nothing to uncover
            return
        if force or self.auto_hide.isChecked():
            self._travel = 0
            self._last_mouse = None
            self.ui.hide()
            if not self._cursor_hidden:         # the pointer goes too
                QApplication.setOverrideCursor(Qt.BlankCursor)
                self._cursor_hidden = True
            self.backdrop.update()

    def _show_ui(self, force=False):
        if self._ui_held_out() and not force and not getattr(self, "_closing", False):
            return                              # fullscreen, or hidden by its key: only the key
        if self._cursor_hidden:
            QApplication.restoreOverrideCursor()
            self._cursor_hidden = False
        if not self.ui.isVisible():
            self.ui.show()
            self.backdrop.update()

    def _pointer_used(self):
        """A click, the wheel, a finger on the screen: the mouse in use as
        much as when it moves. A hidden interface comes back, the count
        starts again."""
        if not self._ui_held_out():
            self._show_ui()
            self._arm_hide()

    def eventFilter(self, obj, event):
        t = event.type()
        if t == QEvent.MouseMove:
            if self.ui.isVisible():
                self._arm_hide()            # the mouse moves: the count starts again
            elif not self._ui_held_out():       # hidden for stillness: not for fullscreen,
                                                # not by its key
                pos = event.globalPosition().toPoint()
                if self._last_mouse is not None:
                    d = pos - self._last_mouse
                    self._travel += abs(d.x()) + abs(d.y())
                self._last_mouse = pos
                if self._travel >= SHOW_AFTER_PX:
                    self._show_ui()
                    self._arm_hide()
        elif t in (QEvent.KeyPress, QEvent.MouseButtonPress) \
                and isinstance(obj, QWidget):
            # only the widget-level copy: the same press also arrives on the
            # native QWindow object, which would count it twice
            if t == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                mods = event.modifiers()
                if (mods == Qt.ControlModifier and self._learn_click(obj)) \
                        or (mods == Qt.AltModifier and self._learn_clear_click(obj)):
                    return True             # the control keeps its value
            if t == QEvent.KeyPress and event.key() == Qt.Key_Escape \
                    and self._fullscreen and not event.isAutoRepeat():
                self.toggle_fullscreen()
            if t == QEvent.MouseButtonPress:
                self._pointer_used()
            else:
                # a key plays the show: it neither brings a hidden interface
                # back nor keeps a shown one, unless it is typed into a text
                # field, which must not go from under the typing
                self._hold_key(event, True)
                if self.ui.isVisible() and (isinstance(obj, QLineEdit) or (
                        isinstance(obj, QPlainTextEdit) and not obj.isReadOnly())):
                    self._arm_hide()
        elif t == QEvent.KeyRelease and isinstance(obj, QWidget):
            self._hold_key(event, False)
        elif t in (QEvent.Wheel, QEvent.TouchBegin, QEvent.TouchUpdate):
            self._pointer_used()
        return super().eventFilter(obj, event)

    def _hold_key(self, event, down):
        """A held action's key (HOLD) going down or up: the press and the
        release both reach its handler, auto-repeats and typing in a text
        field (where the shortcuts do not fire either) do not."""
        if event.isAutoRepeat() or not self._hold_keys:
            return
        ident = self._hold_keys.get(QKeySequence(event.keyCombination().toCombined()).toString())
        if ident is None:
            return
        if down and isinstance(QApplication.focusWidget(),
                               (QLineEdit, QAbstractSpinBox, QPlainTextEdit)):
            return
        self.holds[ident]("key", down)

    def _on_media_status(self, status):
        if self.player.replaying:                   # a recording listened to
            if status == QMediaPlayer.InvalidMedia:
                self.log.appendPlainText("recordings: " + (self.player.replay.error
                                                           or "it could not be played"))
            return
        # seek to the slice start once the file is actually loaded
        if self._segment and status in (QMediaPlayer.LoadedMedia,
                                        QMediaPlayer.BufferedMedia):
            if self.player.position() < self._segment[0]:
                self.player.setPosition(self._segment[0])
    def _on_position(self, pos):
        if self.player.replaying:                   # a recording listened to: the bar, and the
            if not self.pos_slider.isSliderDown():  # section it is in (no picture to move)
                self.pos_slider.setValue(pos)
            self.time_lbl.setText(f"{self._fmt(pos)} / {self._fmt(self.player.duration())}")
            self._rec_at(pos)
            late = self.player.replay.starved
            if late > self._rec_starved:            # said once a run of them, not per block
                self.log.appendPlainText(
                    f"recordings: the disk was late {late - self._rec_starved} time"
                    f"{'s' if late - self._rec_starved > 1 else ''}, a short silence in what "
                    "you hear (not in the recording)")
            self._rec_starved = late
            return
        if self._segment and pos >= self._segment[1]:
            self._segment = None
            self.player.stop()
            return
        # section index of the playhead; a change (incl. song start and
        # manual seeks) throws the backdrop somewhere new or swaps the clip
        idx = bisect.bisect_right(self._sec_bounds, pos) if self._sec_bounds else 0
        if idx != self._sec_idx:
            self._sec_idx = idx
            self._on_section_change(idx, pos)
        if not self.pos_slider.isSliderDown():
            self.pos_slider.setValue(pos)
        self.time_lbl.setText(
            f"{self._fmt(pos)} / {self._fmt(self.player.duration())}")

    def _on_duration(self, dur):
        self.pos_slider.setRange(0, dur)

    @staticmethod
    def _fmt(ms):
        s = int(ms / 1000)
        return f"{s // 60}:{s % 60:02d}"

    def closeEvent(self, event):
        self._closing = True
        if self.picture_win is not None:
            self.settings.setValue("video/window_geometry", self.picture_win.saveGeometry())
            self.picture_win.close()
        self._lfo_timer.stop()
        step = self._close_step                 # (the engine's process may be gone: see there)
        step(self.lfo.restore_all)              # the knobs as you set them, into the settings
        step(self._live_save, force=True)
        step(self.inserts.close_editor)         # a plugin editor still open goes too
        self._show_ui()                         # never leave the cursor hidden
        step(self.player.stop)
        step(self.live.stop)
        if self.takes.recording:
            step(self.takes.stop)
        if self._show_rec is not None:
            step(self._show_record_stop)        # the performance's files closed and complete
        step(self._flush_takes)                 # the takes reach the disk now, not during the show
        self._perf_timer.stop()                 # the engine goes: its polls first (one more, due
        self._through_timer.stop()              # before the app's loop ends, would take a section
                                                # that played for stopped and call an engine gone)
        if getattr(self, "_midi_timer", None) is not None:
            self._midi_timer.stop()             # ...and the MIDI ports' look: a tick after the out
                                                # port is closed below would open it again ("plugged
                                                # in since") and write to the engine gone
        if self.through is not None:
            try:                                # a last look: a glitch of the final moments counts
                if self.through.running:
                    self.glitch_log.poll(self.through.stats())
            except Exception:                   # noqa: BLE001 - the engine may be gone already
                pass
            step(self.through.stop)
        step(self._vst_save)                    # (an engine gone has no chain to tell: the one
        self._vst_watch_stop.set()              # saved before stays)
        audio_host().shutdown()                 # the engine process, once the chain is saved
        self._unpark_timer.stop()               # the stream is closed: the power plans get their
        gave = self._unpark_release()           # core parking back (and no look after this one)
        self._cap_timer.stop()                  # ...and their clock limit
        gave = gave + self._cap_release()
        try:
            if gave:
                print("\n".join(gave), flush=True)
        except (OSError, ValueError, AttributeError):
            pass                                # no console (pythonw)
        if getattr(self, "midi", None) is not None:
            self.midi.close_all()
        if getattr(self, "midi_out", None) is not None:
            self.midi_out.close()
        if getattr(self, "erae", None) is not None:
            self.erae.close()
        if self.link is not None:
            self.link.close()
        for src in (getattr(self.backdrop, "source", None),
                    getattr(self.backdrop, "source2", None),
                    getattr(self.backdrop, "source_bg", None)):
            if src is not None:
                src.stop()
        if self.worker and self.worker.isRunning():
            self.worker.wait(2000)
        if getattr(self, "fetch_worker", None) is not None:
            self.fetch_worker.stop()
        if getattr(self, "split_worker", None) is not None:
            self.split_worker.stop()
        self._session_report()                  # the console's last words: the glitches heard
        event.accept()
        if getattr(self, "_wipe_settings", False):
            # once the event loop is done: the timers that write settings
            # (the port scans, the audio status) have fired their last by then
            QApplication.instance().aboutToQuit.connect(self._wipe_and_restart)

    def _close_step(self, step, *args, **kwargs):
        """One step of the close that may have a word for the audio engine.
        With the engine's process gone already (it died: audio_host().error
        says how), the step fails on that word and the close goes on with
        the next one: the ports, the power plan and the session's line in
        the glitch log are not the engine's to hold back. 2026-12-08: an
        engine that had crashed ended the close at its first word to it,
        and the plan stayed capped and unparked with Gacha closed (the next
        launch and close gave it back). Whatever else a step raises is
        raised."""
        try:
            return step(*args, **kwargs)
        except RuntimeError as e:
            gone = audio_host().error
            if not gone or str(e) != str(gone):
                raise
            return None

    def _session_report(self):
        """At the close, once: the session's glitches into the log file and
        onto the console the app was launched from, the count its last
        line. Nothing when there is no console (pythonw)."""
        if getattr(self, "_reported", False):
            return
        self._reported = True
        try:
            print("\n".join(self.glitch_log.close()), flush=True)
        except (OSError, ValueError, AttributeError):
            pass

    def _wipe_and_restart(self):
        self.settings.clear()
        self.settings.sync()
        subprocess.Popen([sys.executable, *sys.argv], cwd=str(Path.cwd()),
                         close_fds=True)                  # a fresh Gacha with the defaults


# the console's greeting: plain ASCII, so any terminal shows it
BANNER = r"""
     .---------------------------------------.
     |                                       |
     |    ____    _    ____ _   _    _       |
     |   / ___|  / \  / ___| | | |  / \      |
     |  | |  _  / _ \| |   | |_| | / _ \     |
     |  | |_| |/ ___ \ |___|  _  |/ ___ \    |
     |   \____/_/   \_\____|_| |_/_/   \_\   |
     |                                       |
     |        a slot machine for songs       |
     |                                       |
     |          [ 7 ]  [ * ]  [ 7 ]          |
     |      every pull a brand-new track     |
     |                                       |
     '---------------------------------------'
"""


def app_icon():
    """The window's and the taskbar's icon: gacha.ico (every size in it)
    or gacha.png next to the program, drop your own there to change it;
    Qt's default when both are missing."""
    for name in ("gacha.ico", "gacha.png"):
        path = BASE / name
        if path.exists():
            return QIcon(str(path))
    return QIcon()


QT_ARROW_LINE = "QFont::setPointSize: Point size <= 0 (-1), must be greater than 0"
_arrow_measured = False


def measure_menu_arrow():
    """Qt's Windows 11 style sizes the arrow of a push button that has a
    menu from the button's font size in points, and a font sized in pixels
    (every one of ours, by the sheet) has none: at the first such button
    it prints QT_ARROW_LINE on the console, draws the arrow at the size it
    has all the same, and keeps that width for every button after. No
    rule of a sheet keeps it from measuring (Qt 6.11: it measures even
    under a ::menu-indicator rule with a width and a height), so it is
    made to measure here, once, before the window is built, with that one
    line not printed; anything else Qt says meanwhile is. The width it
    keeps is the one it would have found: nothing moves on the screen.
    Its other places that say the same line say it at every paint (a
    submenu's arrow in a menu with no sheet, a tool button's menu half, a
    push button with a menu and the style's own border): none is in the
    window, and this does not hide them."""
    global _arrow_measured
    app = QApplication.instance()
    if _arrow_measured or app is None or sys.platform != "win32":
        return
    _arrow_measured = True
    probe = QWidget()                           # never shown, gone with this call
    font = probe.font()
    font.setPixelSize(15)
    probe.setFont(font)
    heard = []
    before = qInstallMessageHandler(lambda mode, context, text: heard.append(text))
    try:
        app.style().pixelMetric(QStyle.PM_MenuButtonIndicator, None, probe)
    finally:
        qInstallMessageHandler(before)
    for text in heard:
        if text != QT_ARROW_LINE:
            try:
                print(text, file=sys.stderr, flush=True)
            except (OSError, ValueError, AttributeError):
                pass


def greet():
    """The logo on the console at launch; nothing when there is none
    (pythonw) or it cannot take the text."""
    try:
        print(BANNER, flush=True)
    except (OSError, ValueError, AttributeError):
        pass


if __name__ == "__main__":
    greet()
    if sys.platform == "win32":
        # the taskbar groups the window under this id and shows its icon,
        # not python.exe's, as with any app of its own
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("workinprogress.gacha")
        except (AttributeError, OSError):
            pass
    # Qt's line about the FFmpeg it plays with ("Using Qt multimedia with FFmpeg
    # version ...") stays off the console; its warnings and errors still show
    QLoggingCategory.setFilterRules("qt.multimedia.ffmpeg.info=false")
    app = QApplication(sys.argv)
    app.setWindowIcon(app_icon())
    win = Main()
    win.showMaximized()                         # the whole screen from the start
    sys.exit(app.exec())
