# Author: Jaidev B - https://github.com/jaidevxb - https://linkedin.com/in/jaidevb
#
# love_heart.py - a spinning 3D heart made of "I love you" in 28 languages.
#
# What it renders
#   A portrait (1080x1920 design size) neon animation. Translations of "I love you"
#   are packed row by row inside a heart outline, placed on a puffy 3D "pillow"
#   (front face, mirrored back face and a rim of words along the edge) and turned
#   around the vertical axis. Twinkling sparkles, a light sweep, a pink bloom glow
#   and a small HUD (username, rotation, word count) are layered on top.
#
# Pipeline
#   1. Scene construction, once (Heart, Stars): smooth a parametric heart curve,
#      lay phrases out along horizontal scanlines, give every word a 3D anchor,
#      a surface normal and a random scattered start point; place the sparkles.
#   2. Per frame (Painter.draw): during the INTRO_SECONDS intro the words spiral
#      in from their scatter points to their anchors; afterwards the heart just
#      turns. Every point is rotated by the current yaw, perspective-projected and
#      shaded (depth, key light, back-facing fade, edge softening).
#   3. Drawing: each word is a cached text sprite (quantized size, squash and
#      color) blitted back to front, followed by the sheen sweep, additive
#      sparkles, a two-scale bloom and the HUD.
#   4. Optional export (Exporter): intro + one loop is rendered on a fixed 1/FPS
#      timestep and written as MP4 through imageio/ffmpeg into ../video/.
#
# How to run (from the repo root; needs numpy and pygame 2.2+ or pygame-ce,
# plus imageio[ffmpeg] for video export). User-facing messages are in Turkish.
#   py python/love_heart.py                    interactive window
#   py python/love_heart.py --export social    render an H.264 (yuv420p) MP4 and exit
#   py python/love_heart.py --export lossless  render a lossless RGB MP4 and exit
#   --scale N   canvas size relative to 1080x1920 (default 4/3, 2 = 4K, 0.2-4)
#   Keys: Space pause, R restart, S record lossless, Shift+S record social,
#         Esc cancel recording / quit.

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pygame


# Canvas, timing and randomness. WIDTH x HEIGHT is the design size that all pixel
# constants below refer to; the real canvas is this times --scale.
WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 3.0  # words fly in and assemble the heart
LOOP_SECONDS = 12.0  # one seamless rotation cycle (half a turn, see Painter.draw)
START_ANGLE = 0.0  # degrees
FRONT_LINGER = 0.25  # > 0 slows the spin while the heart faces the camera
BACKGROUND = (0, 0, 0)
SEED = 14  # fixed RNG seed: the same layout every run

# Intro choreography; times are fractions of the intro (t = 0..1). Each word
# launches at a random time, flies for FLIGHT and has landed by GATHER_END,
# spiraling in from radius SCATTER_RADIUS through SWIRL radians around the axis.
GATHER_END = 0.66
FLIGHT = 0.40
SCATTER_RADIUS = (1.9, 2.7)
SWIRL = 1.7
GATHER_STARS = 120  # sparkles that fly in together with the words
SPARKLE_ARRIVAL = (0.45, 0.92)  # window in which ambient/glitter sparkles fade in
SPARKLE_FADE_IN = 0.08
SHEEN_TIME = (0.7, 0.9)  # a slanted light band sweeps across the text in this window
SHEEN_WIDTH = 0.07  # band width as a fraction of the canvas width
SHEEN_SLANT = 0.45  # horizontal shift of the band per pixel of height
SHEEN_PASSES = 2  # how many times the highlight is added (strength)
AMBIENT_STARS = 70  # twinkles floating just outside the outline
GLITTER_STARS = 180  # glints sitting on the heart's surface
GLITTER_SHARPNESS = 10  # exponent on the twinkle sine: higher = shorter flashes

# Heart geometry, camera and lighting. Model units: the heart spans x = -1..1,
# +y is up and +z points toward the camera.
HEART_WIDTH = 0.98  # heart width as a fraction of the canvas width
CENTER_Y = 0.46  # vertical position of the heart's center (fraction of height)
THICKNESS = 0.24  # maximum bulge of each face
SOFTNESS = 0.16  # outline smoothing; rounds the top cusp and the bottom tip
EDGE_SOFT = 0.26  # words closer than this to the outline are dimmed...
EDGE_DIM = 0.75  # ...down to this factor right at the edge
CAMERA_DISTANCE = 4.5
DEPTH_DIM = 0.8  # brightness of the far side relative to the near side
BACK_DIM = 0.06  # brightness of words whose surface faces away from the camera
BACK_FADE = (-0.35, 0.2)  # "facing" range over which that fade happens
MIN_SQUASH = 0.55  # narrowest horizontal squash of edge-on words (fake foreshortening)
TOP_LIGHT = 0.0  # top-to-bottom darkening gradient (0 = off)
KEY_LIGHT = (-0.45, 0.55, 0.70)  # light direction in camera space: upper left, frontal

# Text layout. PHRASE_SIZE is the font size in design pixels; LINE_SPACING and
# PHRASE_GAP are relative to the font size, ROW_MARGIN is in model units.
PHRASE_SIZE = 30
LINE_SPACING = 0.72
PHRASE_GAP = -0.18  # negative: neighboring phrases may overlap slightly
ROW_MARGIN = -0.02  # inset at row ends (negative: overhang the outline a bit)
TEXT_LAYERS = 2  # stacked shells of words; deeper shells sink in and get dimmer
LAYER_SINK = 0.05
LAYER_LIGHT = 0.42
# Words along the heart's side edge ("rim"): spacing along the outline and inset
# from it (model units), relative font size and brightness.
RIM_SPACING = 0.075
RIM_INSET = 0.02
RIM_SIZE = 0.8
RIM_LIGHT = 0.9
# (text, font group). Arabic and Hebrew are stored pre-shaped in visual order
# (Arabic presentation forms, letters reversed) so they read correctly when drawn
# left to right without bidi support.
PHRASES = (
    ("I love you", "latin"),
    ("Te amo", "latin"),
    ("Je t'aime", "latin"),
    ("Ti amo", "latin"),
    ("Ich liebe dich", "latin"),
    ("Eu te amo", "latin"),
    ("Amo te", "latin"),
    ("Σ' αγαπώ", "latin"),
    ("Я тебя люблю", "latin"),
    ("愛してる", "japanese"),
    ("사랑해요", "korean"),
    ("我爱你", "chinese"),
    ("ﻚﺒﺣﺃ", "latin"),
    ("ךתוא בהוא ינא", "latin"),
    ("मैं तुमसे प्यार करता हूँ", "devanagari"),
    ("ฉันรักคุณ", "thai"),
    ("Ik hou van jou", "latin"),
    ("Jag älskar dig", "latin"),
    ("Kocham cię", "latin"),
    ("Səni sevirəm", "latin"),
    ("Nakupenda", "latin"),
    ("Rakastan sinua", "latin"),
    ("Te iubesc", "latin"),
    ("Szeretlek", "latin"),
    ("Ég elska þig", "latin"),
    ("Is breá liom thú", "latin"),
    ("Я тебе кохаю", "latin"),
    ("Anh yêu em", "latin"),
)
# Font group -> (font file tried first in %WINDIR%\Fonts, fallback family names
# for pygame.font.match_font on other systems).
FONTS = {
    "latin": ("segoeui.ttf", "segoeui,arial,dejavusans,helvetica"),
    "japanese": ("YuGothM.ttc", "yugothicmedium,meiryo,msgothic,notosanscjkjp,hiraginosans"),
    "korean": ("malgun.ttf", "malgungothic,applegothic,notosanscjkkr"),
    "chinese": ("msyh.ttc", "microsoftyahei,simhei,notosanscjksc,pingfangsc"),
    "devanagari": ("Nirmala.ttf", "nirmalaui,mangal,notosansdevanagari,kohinoordevanagari"),
    "thai": ("leelawui.ttf", "leelawadeeui,tahoma,notosansthai,thonburi"),
}
# ISO 15924 script codes for HarfBuzz text shaping (Font.set_script).
SHAPING = {"devanagari": "Deva", "thai": "Thai", "japanese": "Jpan", "korean": "Kore", "chinese": "Hans"}
# Sparkle sprites: largest size in design pixels, brightness gain, thickness of
# the four rays, and the number of discrete size steps.
SPARKLE_SIZE = 84
SPARKLE_BRIGHTNESS = 1.7
SPARKLE_RAY = 0.085
SPARKLE_LEVELS = 6

# Colors. PALETTE maps word brightness 0..1 to RGB through linear stops
# (black -> pink); NEON_GLOW tints the bloom and STAR_COLOR the sparkles.
PALETTE = ((0.00, (0, 0, 0)), (1.00, (255, 170, 225)))
NEON_GLOW = (255, 120, 200)
STAR_COLOR = (255, 236, 248)
COLOR_JITTER = 0.0  # random per-word brightness offset (0 = off)
BRIGHTNESS = 1.25
GLOW = 0.8  # strength of the tight bloom
GLOW_WIDE = 0.35  # strength of the wide halo, relative to GLOW

# HUD text in the bottom-left corner.
USERNAME = "Jaidev B"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
HUD_FONT = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"

# Internals. Font sizes snap to MIN_FONT_PX * SIZE_STEP ** n and squash/brightness
# snap to a few levels, so only a bounded set of text sprites is ever rendered;
# the tinted-sprite cache is flushed when it grows past CACHE_LIMIT.
TAU = math.tau
MIN_FONT_PX = 6
SIZE_STEP = 1.06
SQUASH_LEVELS = 8
COLOR_LEVELS = 48
CACHE_LIMIT = 20000


# Hermite smoothstep: 0 below lo, 1 above hi, S-curve in between (array-friendly).
def smoothstep(lo, hi, x):
    x = np.clip((np.asarray(x, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# Cubic ease-out: fast start, gentle landing.
def ease_out(x):
    return 1.0 - (1.0 - np.clip(x, 0.0, 1.0)) ** 3


# Brightness 0..1 -> RGB by linear interpolation between the PALETTE stops.
def palette_color(light: float) -> tuple[int, int, int]:
    stops = [s for s, _ in PALETTE]
    colors = np.array([c for _, c in PALETTE], np.float64)
    rgb = [np.interp(light, stops, colors[:, k]) for k in range(3)]
    return tuple(int(round(v)) for v in rgb)


# Closed heart outline as a (samples, 2) array: evenly spaced, smoothed, x spanning
# -1..1 and centered vertically.
def heart_outline(samples: int = 2400) -> np.ndarray:
    t = np.linspace(0, TAU, samples, endpoint=False)
    # Classic parametric heart curve.
    x = np.sin(t) ** 3
    y = (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 16
    # Resample at equal arc-length steps so the points are evenly distributed.
    step = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    length = np.concatenate([[0.0], np.cumsum(step)])
    even = np.linspace(0, length[-1], samples, endpoint=False)
    x = np.interp(even, length, np.append(x, x[0]))
    y = np.interp(even, length, np.append(y, y[0]))
    # Gaussian blur along the closed curve, done in the frequency domain: SOFTNESS is
    # converted to a sigma in samples and multiplied in as exp(-(sigma * omega)^2 / 2),
    # where omega is the angular frequency per sample.
    width = SOFTNESS / length[-1] * samples
    blur = np.exp(-0.5 * (np.fft.fftfreq(samples) * samples * TAU / samples * width) ** 2)
    x = np.real(np.fft.ifft(np.fft.fft(x) * blur))
    y = np.real(np.fft.ifft(np.fft.fft(y) * blur))
    scale = 1.0 / np.abs(x).max()
    y = (y - 0.5 * (y.max() + y.min())) * scale
    return np.stack([x * scale, y], axis=1)


# Scanline fill: the x-spans where the horizontal line at height y lies inside the
# outline, each shrunk by `margin` at both ends (two spans across the top lobes).
def row_segments(outline: np.ndarray, y: float, margin: float) -> list[tuple[float, float]]:
    a, b = outline, np.roll(outline, -1, axis=0)
    cross = (a[:, 1] - y) * (b[:, 1] - y) < 0  # edges a->b with endpoints on both sides of y
    share = (y - a[cross, 1]) / (b[cross, 1] - a[cross, 1])
    xs = np.sort(a[cross, 0] + share * (b[cross, 0] - a[cross, 0]))
    # Sorted crossings alternate enter/exit, so consecutive pairs are inside spans.
    pairs = [(xs[k] + margin, xs[k + 1] - margin) for k in range(0, len(xs) - 1, 2)]
    return [(lo, hi) for lo, hi in pairs if hi > lo]


# Distance from each (x, y) to the nearest outline point (brute force, every 4th vertex).
def edge_distance(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    points = np.stack([np.ravel(x), np.ravel(y)], axis=1)
    return np.min(np.linalg.norm(points[:, None, :] - outline[None, ::4, :], axis=2), axis=1).reshape(np.shape(x))


# Puffy "pillow" profile: 0 on the outline, rising like a square root of the distance
# inside it and flat at THICKNESS once more than 0.55 units in.
def heart_depth(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return THICKNESS * np.sqrt(np.clip(edge_distance(outline, x, y) / 0.55, 0.0, 1.0))


# Unit normals of the bulge from central differences of heart_depth. side = +1 gives
# the front-face normal (-dz/dx, -dz/dy, 1); side = -1 flips the whole vector.
def surface_normal(outline: np.ndarray, x: np.ndarray, y: np.ndarray, side: float) -> np.ndarray:
    step = 0.02
    dx = (heart_depth(outline, x + step, y) - heart_depth(outline, x - step, y)) / (2 * step)
    dy = (heart_depth(outline, x, y + step) - heart_depth(outline, x, y - step)) / (2 * step)
    normal = np.stack([-side * dx, -side * dy, np.full_like(dx, side)], axis=1)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


# Greedy, randomized packing of phrases into horizontal spans. `widths` holds each
# phrase's width per unit of font size; `items` collects (center x, y, phrase, size).
class Layout:
    def __init__(self, widths: np.ndarray, rng):
        self.widths = widths
        self.rng = rng
        self.items: list[tuple[float, float, int, float]] = []

    # Random phrase that fits in `room` and differs from its left neighbor; -1 if none fits.
    def pick(self, room: float, size: float, previous: int) -> int:
        fits = np.flatnonzero((self.widths * size <= room) & (np.arange(len(self.widths)) != previous))
        if len(fits) == 0:
            return -1
        return int(self.rng.choice(fits))

    # Fill the span lo..hi on row y, then spread the leftover space evenly (justify).
    # Space is reserved at the perspective-magnified size (size * swell) because rows
    # that bulge toward the camera appear larger on screen.
    def fill(self, lo: float, hi: float, y: float, size: float, swell: float) -> None:
        room_size = size * swell
        gap = PHRASE_GAP * room_size
        chosen, used, previous = [], 0.0, -1
        while True:
            phrase = self.pick(hi - lo - used - gap * (len(chosen) + 1), room_size, previous)
            if phrase < 0:
                break
            chosen.append(phrase)
            used += self.widths[phrase] * room_size
            previous = phrase
        if not chosen:
            return
        spare = (hi - lo - used) / (len(chosen) + 1)
        x = lo + spare
        for phrase in chosen:
            width = self.widths[phrase] * room_size
            self.items.append((x + width / 2, y, phrase, size))
            x += width + spare


# Walk rows from the top of the outline down, filling every span of each row.
# `offset` (fraction of a line) staggers the rows of successive text layers.
def layout_rows(outline: np.ndarray, widths: np.ndarray, rng, size: float, offset: float):
    layout = Layout(widths, rng)
    top, bottom = outline[:, 1].max(), outline[:, 1].min()
    y = top - size * LINE_SPACING * (0.75 + offset)
    while y > bottom + size * LINE_SPACING * 0.5:
        # Perspective magnification of this row at the heart's center: D / (D - depth).
        swell = CAMERA_DISTANCE / (CAMERA_DISTANCE - float(heart_depth(outline, np.array([0.0]), np.array([y]))[0]))
        for lo, hi in row_segments(outline, y, ROW_MARGIN):
            layout.fill(lo, hi, y, size, swell)
        y -= size * LINE_SPACING * swell
    return layout.items


# The 3D word cloud. Every word is a point with a phrase id, font size, base light,
# final anchor position, surface normal and intro flight path. Points are stored as
# [front face | back face | right rim | left rim]; the back face and left rim are the
# front face and right rim turned 180 degrees about the vertical axis, so the whole
# set looks the same after a half turn.
class Heart:
    def __init__(self, unit_px: float, measure):
        rng = np.random.default_rng(SEED)
        self.outline = heart_outline()
        widths = np.array([measure(text, group) for text, group in PHRASES]) / 100.0
        # Rows of (x, y, phrase, depth factor, light) for every text layer; PHRASE_SIZE
        # is converted from pixels to model units. Deeper layers sink in and are dimmer.
        face = np.array([(x, y, phrase, 0.98 - LAYER_SINK * layer, LAYER_LIGHT ** layer)
                         for layer in range(TEXT_LAYERS)
                         for x, y, phrase, size in
                         layout_rows(self.outline, widths, rng, PHRASE_SIZE / unit_px, layer / TEXT_LAYERS)], np.float64)
        rim_x, rim_y, rim_nx, rim_ny = self.rim()
        self.front = len(face)
        rims = len(rim_x)
        # Front and back share phrase ids; rim words get random phrases.
        phrase = np.concatenate([face[:, 2], rng.integers(0, len(PHRASES), rims)]).astype(int)
        jitter = rng.uniform(-COLOR_JITTER, COLOR_JITTER, self.front + rims)
        x = np.concatenate([face[:, 0], -face[:, 0], rim_x, -rim_x])
        y = np.concatenate([face[:, 1], face[:, 1], rim_y, rim_y])
        count = len(x)
        self.phrase = np.concatenate([phrase[:self.front], phrase[:self.front], phrase[self.front:], phrase[self.front:]])
        on_rim = np.arange(count) >= 2 * self.front
        self.size = np.where(on_rim, RIM_SIZE, 1.0) * PHRASE_SIZE
        self.light = np.concatenate([face[:, 4], face[:, 4], np.full(2 * rims, RIM_LIGHT)])
        top, bottom = self.outline[:, 1].max(), self.outline[:, 1].min()
        self.bias = np.concatenate([jitter[:self.front], jitter[:self.front], jitter[self.front:], jitter[self.front:]])
        self.bias = self.bias - TOP_LIGHT * (top - y) / (top - bottom)
        depth = heart_depth(self.outline, face[:, 0], face[:, 1]) * face[:, 3]
        # Final positions: front face at +depth, back face at -depth, rim at z = 0.
        self.anchor = np.stack([x, y, np.concatenate([depth, -depth, np.zeros(2 * rims)])], axis=1)
        self.normal = np.concatenate([surface_normal(self.outline, face[:, 0], face[:, 1], 1.0),
                                      surface_normal(self.outline, -face[:, 0], face[:, 1], -1.0),
                                      np.stack([rim_nx, rim_ny, np.zeros(rims)], axis=1),
                                      np.stack([-rim_nx, rim_ny, np.zeros(rims)], axis=1)])
        self.soft = EDGE_DIM + (1.0 - EDGE_DIM) * smoothstep(0.0, EDGE_SOFT, edge_distance(self.outline, x, y))
        self.start = rng.uniform(0.0, GATHER_END - FLIGHT, count)  # launch times; all land by GATHER_END
        # Flights are interpolated in cylindrical coordinates (radius, angle, height)
        # around the spin axis, so words spiral in instead of flying in straight lines.
        angle = np.arctan2(self.anchor[:, 2], self.anchor[:, 0])
        self.cylinder = np.stack([np.hypot(self.anchor[:, 0], self.anchor[:, 2]), angle, self.anchor[:, 1]], axis=1)
        # Start points: a wider radius, SWIRL radians further around, heights spread out.
        self.scatter = np.stack([rng.uniform(*SCATTER_RADIUS, count),
                                 angle + SWIRL + rng.uniform(-0.6, 0.6, count),
                                 self.anchor[:, 1] * 1.5 + rng.uniform(-1.1, 1.1, count)], axis=1)
        self.stars = Stars(self, rng)

    # Points along the right half of the outline (the left half is mirrored in
    # __init__), every RIM_SPACING of arc length, nudged inward by RIM_INSET,
    # together with their outward-pointing 2D normals.
    def rim(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        outline = self.outline
        tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)  # tangent rotated 90 degrees
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        if np.sum(normal * outline) < 0:  # make the normals point outward
            normal = -normal
        length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))])
        picks = np.searchsorted(length, np.arange(0.0, length[-1], RIM_SPACING))
        picks = picks[outline[picks, 0] > RIM_SPACING / 2]
        spot = outline[picks] - normal[picks] * RIM_INSET
        return spot[:, 0], spot[:, 1], normal[picks, 0], normal[picks, 1]

    # Word positions at intro progress t (0..1) and each word's eased arrival
    # progress `grow` (0 = still at its scatter point, 1 = landed).
    def positions(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if t >= 1.0:
            return self.anchor, np.ones(len(self.anchor))
        grow = ease_out((t - self.start) / FLIGHT)
        r, a, y = (self.scatter[:, k] + (self.cylinder[:, k] - self.scatter[:, k]) * grow for k in range(3))
        return np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1), grow


# Sparkles: ambient twinkles around the heart, glitter on its surface, and "gather"
# sparkles that fly in with the words during the intro. Twinkle rates are whole
# cycles per loop and the points are mirrored, so the rotation loop stays seamless.
class Stars:
    def __init__(self, heart: Heart, rng):
        outline = heart.outline
        half = AMBIENT_STARS // 2
        pick = rng.integers(0, len(outline), half)
        spread = rng.uniform(1.06, 1.32, half)  # just outside the outline
        self.ambient = mirrored(np.stack([outline[pick, 0] * spread, outline[pick, 1] * spread,
                                          rng.uniform(-0.7, 0.7, half)], axis=1))
        self.ambient_rate = np.tile(rng.integers(1, 5, half), 2)  # tiled: mirrored twins twinkle together
        self.ambient_phase = np.tile(rng.uniform(0, 1, half), 2)
        # Gather sparkles use the same cylindrical swirl-in as the words, aimed at random word anchors.
        target = heart.anchor[rng.integers(0, len(heart.anchor), GATHER_STARS)]
        self.gather_to = np.stack([np.hypot(target[:, 0], target[:, 2]), np.arctan2(target[:, 2], target[:, 0]),
                                   target[:, 1]], axis=1)
        self.gather_from = np.stack([rng.uniform(*SCATTER_RADIUS, GATHER_STARS),
                                     self.gather_to[:, 1] + SWIRL + rng.uniform(-1, 1, GATHER_STARS),
                                     rng.uniform(-1.6, 1.6, GATHER_STARS)], axis=1)
        self.gather_start = rng.uniform(0.0, GATHER_END - FLIGHT, GATHER_STARS)
        self.twinkle = rng.uniform(0, TAU, GATHER_STARS)
        # Glitter: random front-face words, lifted slightly off the surface along the normal.
        half = GLITTER_STARS // 2
        chosen = rng.integers(0, heart.front, half)
        glitter = heart.anchor[chosen] + heart.normal[chosen] * 0.03
        glitter[:, 0] += rng.uniform(-0.07, 0.07, half)
        self.glitter = mirrored(glitter)
        self.glitter_rate = np.tile(rng.integers(2, 7, half), 2)
        self.glitter_phase = np.tile(rng.uniform(0, 1, half), 2)
        # Intro time (t) at which each ambient/glitter sparkle starts fading in.
        self.ambient_arrival = rng.uniform(*SPARKLE_ARRIVAL, len(self.ambient))
        self.glitter_arrival = rng.uniform(*SPARKLE_ARRIVAL, len(self.glitter))

    # (points, brightness) of every sparkle at this moment; t is the intro progress.
    def points(self, seconds: float, t: float):
        parts = []
        loop = (seconds - INTRO_SECONDS) / LOOP_SECONDS  # loops elapsed
        if t > SPARKLE_ARRIVAL[0]:
            calm = smoothstep(self.ambient_arrival, self.ambient_arrival + SPARKLE_FADE_IN, t) if t < 1 else 1.0
            # Raising a 0..1 sine to a power turns it into short, sharp twinkles.
            light = (0.5 + 0.5 * np.sin(TAU * (self.ambient_rate * loop + self.ambient_phase))) ** 4 * calm
            parts.append((self.ambient, 0.8 * light))
            calm = smoothstep(self.glitter_arrival, self.glitter_arrival + SPARKLE_FADE_IN, t) if t < 1 else 1.0
            flash = (0.5 + 0.5 * np.sin(TAU * (self.glitter_rate * loop + self.glitter_phase))) ** GLITTER_SHARPNESS
            parts.append((self.glitter, flash * calm))
        if t < 1.0:
            progress = (t - self.gather_start) / FLIGHT
            live = (progress > 0) & (progress < 1)  # sparkles currently in flight
            if live.any():
                grow = ease_out(progress[live])
                r, a, y = (self.gather_from[live, k] + (self.gather_to[live, k] - self.gather_from[live, k]) * grow
                           for k in range(3))
                # Fade in and out over the flight (sin of pi * progress) with a fast flicker.
                light = np.sin(np.pi * progress[live]) * (0.6 + 0.4 * np.sin(18 * seconds + self.twinkle[live]))
                parts.append((np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1), light))
        if not parts:
            return np.zeros((0, 3)), np.zeros(0)
        return tuple(np.concatenate(p) for p in zip(*parts))  # all points, all brightnesses


# Append copies turned 180 degrees about the vertical axis (x and z negated).
def mirrored(points: np.ndarray) -> np.ndarray:
    return np.concatenate([points, points * np.array([-1.0, 1.0, -1.0])])


# size x size intensity mask of a four-pointed star: two crossing rays that taper
# along their length and fall off as a Gaussian across it, plus a small round core.
def sparkle_shape(size: int) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    ray = lambda along, across: np.clip(1.0 - np.abs(along), 0.0, 1.0) ** 2.2 * np.exp(-(across / SPARKLE_RAY) ** 2)
    core = np.exp(-(x * x + y * y) / 0.012)
    return np.clip(np.maximum(ray(x, y), ray(y, x)) + core, 0.0, 1.0)


# Load the font for a script group: the exact Windows font file if present, else the
# best system match by family name. Complex scripts also get a HarfBuzz script code.
def find_font(group: str, size: int) -> pygame.font.Font:
    file, names = FONTS[group]
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / file
    font = pygame.font.Font(str(path) if path.is_file() else pygame.font.match_font(names), size)
    if group in SHAPING:
        font.set_script(SHAPING[group])
    return font


# Caches for everything blitted each frame: fonts, white text renders (plain and
# squashed), tinted copies of those, and sparkle sprites. Keys use quantized
# size/squash/brightness levels so the number of distinct sprites stays small.
class Sprites:
    def __init__(self):
        self.fonts: dict[tuple[str, int], pygame.font.Font] = {}
        self.white: dict[tuple, pygame.Surface] = {}  # (text_id, size, squash) -> white text
        self.tinted: dict[tuple, pygame.Surface] = {}  # (text_id, size, squash, light) -> colored text
        self.colors = [palette_color(k / (COLOR_LEVELS - 1)) for k in range(COLOR_LEVELS)]
        self.texts = list(PHRASES)
        self.sparkles: dict[tuple[int, int], pygame.Surface] = {}

    def font(self, group: str, size: int) -> pygame.font.Font:
        key = (group, size)
        if key not in self.fonts:
            self.fonts[key] = find_font(group, size)
        return self.fonts[key]

    # Text width in pixels at a 100 px font (used by the layout).
    def measure(self, text: str, group: str) -> float:
        return self.font(group, 100).size(text)[0]

    # Sparkle sprite with its color and brightness baked in; it is drawn with
    # additive blending, so its black background is effectively transparent.
    def sparkle(self, size: int, light: int) -> pygame.Surface:
        key = (size, light)
        sprite = self.sparkles.get(key)
        if sprite is None:
            color = np.array(STAR_COLOR, np.float64) * light / (COLOR_LEVELS - 1)
            pixels = sparkle_shape(size)[:, :, None] * color
            sprite = pygame.surfarray.make_surface(np.round(pixels).astype(np.uint8))
            self.sparkles[key] = sprite
        return sprite

    # Text sprite for one word: rendered white once per size, squashed horizontally
    # to fake foreshortening (squash == SQUASH_LEVELS means unsquashed), then tinted.
    def get(self, text_id: int, size: int, squash: int, light: int) -> pygame.Surface:
        key = (text_id, size, squash, light)
        sprite = self.tinted.get(key)
        if sprite is not None:
            return sprite
        base = self.white.get((text_id, size, squash))
        if base is None:
            plain = self.white.get((text_id, size, SQUASH_LEVELS))
            if plain is None:
                text, group = self.texts[text_id]
                plain = self.font(group, size).render(text, True, (255, 255, 255))
                self.white[(text_id, size, SQUASH_LEVELS)] = plain
            if squash == SQUASH_LEVELS:
                base = plain
            else:
                fold = MIN_SQUASH + (1.0 - MIN_SQUASH) * squash / SQUASH_LEVELS
                base = pygame.transform.smoothscale(plain, (max(1, round(plain.get_width() * fold)), plain.get_height()))
                self.white[(text_id, size, squash)] = base
        if len(self.tinted) > CACHE_LIMIT:
            self.tinted.clear()  # crude memory cap
        sprite = base.copy()
        # White * color = color; the anti-aliased alpha edges are kept.
        sprite.fill((*self.colors[light], 255), special_flags=pygame.BLEND_RGBA_MULT)
        self.tinted[key] = sprite
        return sprite


# Renders complete frames onto `canvas` (width x height pixels) for a given time.
class Painter:
    def __init__(self, width: int, height: int):
        self.k = width / WIDTH  # scale for design-pixel constants
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.hud_font = pygame.font.Font(pygame.font.match_font(HUD_FONT), max(11, round(HUD_SIZE * self.k)))
        self.sprites = Sprites()
        self.unit = HEART_WIDTH * width / 2  # pixels per model unit at z = 0
        self.focal = self.unit * CAMERA_DISTANCE  # pinhole focal length, so focal / distance == unit at z = 0
        self.center = (width / 2, CENTER_Y * height)
        # The layout is always built at design resolution, so the word arrangement is
        # identical at every window size and export scale.
        self.heart = Heart(HEART_WIDTH * WIDTH / 2, self.sprites.measure)
        key = np.array(KEY_LIGHT)
        self.key = key / np.linalg.norm(key)
        self.sheen_band = self._sheen_band()
        self.sheen_mask = pygame.Surface(self.size, 0, 32)

    # Draw the frame at `seconds` since start and return the canvas.
    def draw(self, seconds: float) -> pygame.Surface:
        t = seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0  # intro progress, > 1 afterwards
        # Loop phase 0..2*pi. Python's % stays positive during the intro, so the heart
        # is already turning while it assembles and hits phase 0 as the intro ends.
        phase = TAU * ((seconds - INTRO_SECONDS) / LOOP_SECONDS % 1.0)
        # Half a turn per loop (the scene looks identical after 180 degrees, so the wrap
        # is invisible). Subtracting FRONT_LINGER * sin(phase) slows the spin near the
        # face-on views (yaw 0 and 180) and speeds it up edge-on.
        yaw = math.radians(START_ANGLE) + (phase - FRONT_LINGER * math.sin(phase)) / 2
        light, glow = self._mood(t)
        # Layers: background, words, sheen, sparkles, bloom, HUD.
        self.canvas.fill(BACKGROUND)
        words = self._draw_words(yaw, seconds, t, light)
        self._sheen(t)
        self._draw_sparkles(yaw, seconds, t)
        self._glow(glow)
        self._draw_hud(math.degrees(yaw) % 360.0, glow, words)
        return self.canvas

    # Overall brightness and glow ramp up while the heart assembles.
    def _mood(self, t: float) -> tuple[float, float]:
        done = float(smoothstep(0.0, GATHER_END, t))
        light = BRIGHTNESS * (0.55 + 0.45 * done)
        glow = GLOW * (0.35 + 0.65 * done)
        return light, glow

    # Rotate points about the vertical axis by yaw, then perspective-project them.
    # Returns screen x, screen y, rotated z (+ toward the camera) and the scale
    # relative to z = 0.
    def _project(self, points: np.ndarray, yaw: float):
        c, s = math.cos(yaw), math.sin(yaw)
        x = points[:, 0] * c + points[:, 2] * s
        z = -points[:, 0] * s + points[:, 2] * c
        y = points[:, 1]
        depth = np.maximum(CAMERA_DISTANCE - z, 0.6)  # distance to camera, clamped for points flying close
        zoom = self.focal / depth
        return self.center[0] + x * zoom, self.center[1] - y * zoom, z, CAMERA_DISTANCE / depth

    # Shade, size and draw every word back to front; returns how many were drawn.
    def _draw_words(self, yaw: float, seconds: float, t: float, light: float) -> int:
        heart = self.heart
        points, grow = heart.positions(t)
        sx, sy, z, zoom = self._project(points, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        n = heart.normal
        facing = -n[:, 0] * s + n[:, 2] * c  # rotated normal's z: 1 faces the camera, -1 faces away
        turned = np.stack([n[:, 0] * c + n[:, 2] * s, n[:, 1], facing], axis=1)
        front = np.clip((z + 1.0) / 2.0, 0.0, 1.0)  # depth cue: 0 at the back, 1 at the front
        # Depth dimming times (ambient + Lambert diffuse from the key light).
        shade = (DEPTH_DIM + (1.0 - DEPTH_DIM) * front ** 1.3) * (0.72 + 0.28 * np.maximum(turned @ self.key, 0.0))
        # Fade words that face away down to BACK_DIM, blended in only as they land.
        shade *= 1.0 + (BACK_DIM + (1.0 - BACK_DIM) * smoothstep(*BACK_FADE, facing) - 1.0) * grow
        seen = smoothstep(heart.start - 0.12, heart.start, t) if t < 1 else 1.0  # fade in just before launch
        soft = 1.0 + (heart.soft - 1.0) * c * c  # edge dimming, full face-on, none edge-on
        value = np.clip((shade * heart.light * light + heart.bias) * soft * (0.3 + 0.7 * grow) * seen, 0.0, 1.0)
        squash = 1.0 + (MIN_SQUASH + (1.0 - MIN_SQUASH) * np.abs(facing) - 1.0) * grow
        px = heart.size * self.k * zoom * (0.6 + 0.4 * grow)
        # Quantize size (geometric steps), squash and brightness so cached sprites get reused.
        size_level = np.round(np.log(np.maximum(px, MIN_FONT_PX) / MIN_FONT_PX) / math.log(SIZE_STEP))
        sizes = np.round(MIN_FONT_PX * SIZE_STEP ** size_level).astype(int)
        folds = np.round((squash - MIN_SQUASH) / (1.0 - MIN_SQUASH) * SQUASH_LEVELS).clip(0, SQUASH_LEVELS).astype(int)
        levels = np.round(value * (COLOR_LEVELS - 1)).astype(int)
        shown = np.flatnonzero(levels > 1)  # skip words that are practically black
        order = shown[np.argsort(z[shown])]  # painter's algorithm: farthest first
        blits = []
        for i in order:
            sprite = self.sprites.get(heart.phrase[i], sizes[i], folds[i], levels[i])
            w, h = sprite.get_size()
            blits.append((sprite, (round(sx[i] - w / 2), round(sy[i] - h / 2))))
        self.canvas.blits(blits, doreturn=False)
        return len(order)

    # Additive star sprites; brighter sparkles are also drawn larger.
    def _draw_sparkles(self, yaw: float, seconds: float, t: float) -> None:
        points, light = self.heart.stars.points(seconds, t)
        if len(points) == 0:
            return
        sx, sy, z, zoom = self._project(points, yaw)
        front = np.clip((z + 1.3) / 2.6, 0.0, 1.0)
        value = np.clip(SPARKLE_BRIGHTNESS * light * (0.35 + 0.65 * front), 0, 1)
        levels = np.round(value * (COLOR_LEVELS - 1)).astype(int)
        # Size follows brightness in SPARKLE_LEVELS steps; odd pixel sizes keep a center pixel.
        grow = np.ceil(value * SPARKLE_LEVELS) / SPARKLE_LEVELS
        size = (np.round(SPARKLE_SIZE * self.k * zoom * grow / 2) * 2 + 1).astype(int).clip(5, None)
        blits = []
        for i in np.flatnonzero(levels > 1):
            sprite = self.sprites.sparkle(size[i], levels[i])
            w, h = sprite.get_size()
            blits.append((sprite, (round(sx[i] - w / 2), round(sy[i] - h / 2)), None, pygame.BLEND_RGB_ADD))
        self.canvas.blits(blits, doreturn=False)

    # Pre-rendered slanted Gaussian stripe on a surface three canvases wide, so the
    # sweep only has to blit it at a moving offset.
    def _sheen_band(self) -> pygame.Surface:
        w, h = self.size
        x = np.arange(3 * w, dtype=np.float32)[:, None] - 1.5 * w
        y = np.arange(h, dtype=np.float32)[None, :] - self.center[1]
        across = (x + y * SHEEN_SLANT) / (SHEEN_WIDTH * w)  # distance from the tilted center line
        band = np.exp(-across * across) * 255.0
        return pygame.surfarray.make_surface(np.repeat(band[:, :, None], 3, axis=2).astype(np.uint8))

    # Light sweep during SHEEN_TIME: multiply a copy of the canvas by the band and add
    # it back, so only already-lit text brightens while the black background stays black.
    def _sheen(self, t: float) -> None:
        start, end = SHEEN_TIME
        if not start < t < end:
            return
        w, h = self.size
        travel = float(smoothstep(start, end, t))
        reach = w * (1.0 + SHEEN_SLANT * h / w)  # horizontal room the tilted band needs to cross
        offset = round(-1.5 * w + (travel - 0.5) * (reach + 4 * SHEEN_WIDTH * w))  # moves left to right
        self.sheen_mask.fill((0, 0, 0))
        self.sheen_mask.blit(self.sheen_band, (offset, 0))
        shine = self.canvas.copy()
        shine.blit(self.sheen_mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        for _ in range(SHEEN_PASSES):
            self.canvas.blit(shine, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    # Cheap two-radius bloom: shrinking the canvas blurs it; each pixel's brightest
    # channel is tinted NEON_GLOW, scaled back up and merged with BLEND_RGB_MAX
    # (lighten), once for a tight glow (1/6 size) and once for a wide halo (1/20).
    def _glow(self, strength: float) -> None:
        w, h = self.size
        for shrink, gain in ((6, strength), (20, strength * GLOW_WIDE)):
            small = pygame.transform.smoothscale(self.canvas, (max(1, w // shrink), max(1, h // shrink)))
            pixels = pygame.surfarray.array3d(small).astype(np.float32).max(axis=2, keepdims=True)
            neon = pixels * (1.3 * gain / 255.0) * np.array(NEON_GLOW, np.float32)
            pygame.surfarray.blit_array(small, np.clip(neon, 0, 255).astype(np.uint8))
            halo = pygame.transform.smoothscale(small, self.size)
            self.canvas.blit(halo, (0, 0), special_flags=pygame.BLEND_RGB_MAX)

    # Three caption lines in the bottom-left corner.
    def _draw_hud(self, angle: float, glow: float, words: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"rotation {angle:06.2f}°   glow {glow:4.0%}", HUD_DIM),
                 (f"languages {len(PHRASES)}   words {words:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


# Records the intro plus one loop to MP4 through imageio/ffmpeg, one frame per step().
class Exporter:
    # mode -> (codec, pixel format, extra ffmpeg args). "lossless" is exact RGB (qp 0,
    # large files); "social" is widely playable yuv420p with faststart for uploads.
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "14", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio  # optional dependency, only needed for export
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.index = 0
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER  # "video" folder next to python/
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")  # renamed to self.path once complete
        # macro_block_size=2 stops imageio from resizing frames to multiples of 16.
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    # Render and write the next frame on a fixed 1/FPS timestep (independent of real
    # time); returns True once the last frame is written and the file is in place.
    def step(self, painter: Painter) -> bool:
        canvas = painter.draw(self.index / FPS)
        # surfarray is indexed (x, y); video frames are (row, column, rgb).
        self.writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
        self.index += 1
        if self.index < self.total:
            return False
        self.writer.close()
        self.temp.replace(self.path)
        return True

    # Abort and delete the partial file.
    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


# Create an Exporter, or print why that failed (in Turkish) and return None.
def start_export(mode: str) -> Exporter | None:
    try:
        return Exporter(mode)
    except ImportError:
        print('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        print(f"Kayıt başlatılamadı: {err}")
    return None


# Resizable window shrunk to fit the desktop if needed (never enlarged).
def open_window(width: int, height: int) -> pygame.Surface:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


# Largest canvas size with the design aspect ratio that fits inside the window.
def fit_size(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(160, round(width * fit)), max(284, round(height * fit))


# Show the canvas centered (letterboxed) in the window, rescaling it if needed.
def present(window: pygame.Surface, canvas: pygame.Surface, size: tuple[int, int]) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(BACKGROUND)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


# Live preview window. Space pauses, R restarts, S records a lossless video and
# Shift+S a "social" one; Esc cancels a running recording, otherwise quits (as does
# closing the window). The preview renders at window size; recordings use a
# separate full-resolution Painter.
def run_interactive(width: int, height: int) -> None:
    window = open_window(width, height)
    title = Path(__file__).name
    pygame.display.set_caption(title)
    painter = Painter(*fit_size(window, width, height))
    export_painter: Painter | None = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    exporter: Exporter | None = None
    clock.tick()

    while True:
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:  # Esc during a recording only cancels it
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - kayıt iptal edildi")
            elif exporter is None:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    exporter = start_export("social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                    if exporter is None:
                        pygame.display.set_caption(f"{title} - kayıt başlatılamadı (terminale bakın)")

        size = fit_size(window, width, height)
        if exporter:
            # Recording: one full-resolution frame per iteration, as fast as possible
            # rather than in real time, while previewing the frame just written.
            export_painter = export_painter or Painter(width, height)
            done = exporter.step(export_painter)
            pygame.display.set_caption(f"{title} - kayıt {exporter.index}/{exporter.total}")
            if done:
                print(f"Kaydedildi: {exporter.path}")
                pygame.display.set_caption(f"{title} - kaydedildi: {exporter.path.name}")
                exporter = None
            present(window, export_painter.canvas, size)
            clock.tick()  # keep the clock current so no large dt builds up while recording
            continue

        dt = min(clock.tick(FPS) / 1000.0, 0.1)  # cap at FPS; clamp stalls to 0.1 s
        if not paused:
            seconds += dt
        if painter.size != size:
            painter = Painter(*size)  # window was resized: rebuild at the new size
        present(window, painter.draw(seconds), size)


# Headless render for --export: a hidden 1x1 window stands in for the display.
# Any error or Ctrl+C deletes the partial file before re-raising.
def run_export(width: int, height: int, mode: str) -> None:
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    exporter = start_export(mode)
    if exporter is None:
        raise SystemExit(1)
    try:
        painter = Painter(width, height)
        while not exporter.step(painter):
            print(f"\rkare {exporter.index}/{exporter.total}", end="", flush=True)
    except BaseException:
        exporter.cancel()
        raise
    print(f"\nKaydedildi: {exporter.path}")


# Parse the CLI flags, size the canvas and start interactive or export mode.
def main() -> None:
    parser = argparse.ArgumentParser(description="Dünya dillerinde 'Seni seviyorum' yazılarından oluşan dönen 3D kalp")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    # Scale the design size and round to even numbers, as H.264/yuv420p requires.
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    # Crisp (not bitmap-stretched) window on high-DPI Windows; must be set before init.
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        if args.export:
            run_export(width, height, args.export)
        else:
            run_interactive(width, height)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
