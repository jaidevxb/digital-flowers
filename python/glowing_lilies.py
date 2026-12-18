# Author: Jaidev B - https://github.com/jaidevxb - https://linkedin.com/in/jaidevb
#
# glowing_lilies.py - pink lilies glowing like glass inside drifting smoke.
#
# What it renders: a looping, portrait (9:16) animation of two lilies, a closed
# bud, stems, leaves and fine fibres, surrounded by copper/rose smoke and
# twinkling sparkles. Everything is procedural (NumPy, no image assets) and is
# drawn as a grid of coloured ASCII characters with a soft neon glow (pygame).
#
# Pipeline:
#   1. Scene construction (once per canvas size): Lily, Bud and Greenery sample
#      their 3D surfaces into point clouds; each point carries a colour, the
#      surface area it stands for and timing data. Smoke precomputes noise
#      fields for every character cell.
#   2. Per-frame animation (Scene.render): time becomes a loop phase; flowers
#      grow in, open, breathe and nod, and the whole bouquet sways around a
#      pivot below the frame.
#   3. Projection and shading: points are projected orthographically (z is
#      dropped) onto the character grid and their light is summed per cell, so
#      the petals glow like translucent glass. Smoke light is added, the grid is
#      softened and tone-mapped, then opaque anthers, sparkles and glitter are
#      composited on top. Each cell also records its dominant material.
#   4. Drawing (Painter.draw): a cell's brightness picks a character from its
#      material's ramp, the glyph is tinted with the cell colour and drawn over a
#      blurred neon glow layer, plus a small HUD.
#   5. Optional video export (Exporter): renders the intro plus one full loop at
#      a fixed frame rate and writes an MP4 through imageio/ffmpeg.
#
# The first INTRO_SECONDS grow everything in; after that all motion depends only
# on a phase that wraps every LOOP_SECONDS, so the loop is seamless.
#
# Run from the repo root:
#   py python/glowing_lilies.py                    live preview window
#   py python/glowing_lilies.py --export social    save video/glowing_lilies.mp4 (H.264, share-ready)
#   py python/glowing_lilies.py --export lossless  save video/glowing_lilies_lossless.mp4
#   py python/glowing_lilies.py --scale 2          canvas scale, 0.2..4 (default 4/3 = 1440x2560, 2 = 4K)
# Export needs: py -m pip install "imageio[ffmpeg]"
# Preview keys: Space pause, R restart, S record lossless, Shift+S record social,
# Esc cancel recording / quit. User-facing messages are Turkish
# (kayıt = recording, kare = frame, kaydedildi = saved).

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pygame


# Canvas and timing. Positions below are in "screen units": x runs 0..1 across
# the canvas width and y runs 0..HEIGHT/WIDTH downwards (see world()).
WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3  # default --scale (1440x2560 canvas)
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 4.0  # grow-in intro before the loop
LOOP_SECONDS = 11.0  # period of the seamless loop
BACKGROUND = (4, 2, 3)
SEED = 11  # fixed seed: the same bouquet every run
VIEW_WIDTH = 1.0  # world units visible across the canvas (zoom; >1 zooms out)

# Intro timeline in seconds, mostly (start, end). FIBER_TIMES holds the random
# ranges for each fibre's (start, duration); SMOKE_TIMES is (start, extra delay
# at the top, fade-in length) so the smoke rises from the bottom.
STEM_TIMES = (0.0, 1.4)
LEAF_TIMES = (0.9, 1.9)
FIBER_TIMES = ((0.0, 1.2), (0.9, 1.6))
BUD_TIMES = (1.3, 2.8)
SMOKE_TIMES = (0.3, 1.2, 1.0)
SPARKLE_TIMES = (3.0, 3.7)  # range of random sparkle start times
FILL_HEAD = 1.4  # brightness of the glowing front that sweeps along growing parts

# Lilies, one row each: (x, y, z) in screen units, the direction the flower
# faces, size, spin around that axis (degrees), (start, fully open) times,
# ANTHER_COLORS index, and the world direction its stamens point.
LILIES = (
    (0.53, 0.59, 0.00, (0.03, 0.62, 0.78), 0.52, 8.0, (1.6, 3.5), 0, (0.03, 0.74, 0.67)),
    (0.29, 1.13, 0.06, (-0.50, 0.42, 0.75), 0.49, 22.0, (1.0, 3.0), 1, (-0.40, 0.55, 0.73)),
)
# Tepal shape. Petals and narrower sepals alternate; widths are half-widths.
# PETAL_STEPS = samples along x across each tepal. The profiles are bend angles
# in degrees (0 = along the flower axis, 90 = sideways, >90 = curling back) at
# six knots from base to tip, one row per kind for the open flower; the negative
# closed angles curl inwards so the bud's tips meet.
PETAL_WIDTH, SEPAL_WIDTH = 0.31, 0.23
PETAL_STEPS = (132, 40)
OPEN_PROFILE = ((24, 44, 64, 84, 106, 132), (28, 50, 70, 92, 116, 142))
CLOSED_PROFILE = (24, 14, 4, -4, -10, -15)
PETAL_CUP, PETAL_RUFFLE = 0.17, 0.05  # cupping across the width, wavy edges
FILAMENT_REACH, FILAMENT_SPREAD, PISTIL_REACH = 0.70, 0.24, 0.84  # in flower sizes
ANTHER_LENGTH, ANTHER_RADIUS = 0.13, 0.016
ANTHER_BLEND = 0.9  # max opacity of anthers/stigma over the glow
ANTHER_LIFT = 0.6  # anthers are lifted to at least this share of the glow behind them

# Closed bud: base point (top of the third stem), growth direction, length,
# max radius and spiral twist of its seams (degrees).
BUD_BASE, BUD_AXIS = (0.69, 1.31, 0.03), (0.36, 0.90, 0.25)
BUD_LENGTH, BUD_RADIUS, BUD_TWIST = 0.56, 0.098, 50.0

# Stems: cubic Bezier control points (flower end first) and tube radius.
STEMS = (
    (((0.54, 0.66), (0.56, 0.98), (0.60, 1.38), (0.61, 1.84)), 0.010),
    (((0.33, 1.17), (0.44, 1.36), (0.56, 1.58), (0.59, 1.84)), 0.009),
    (((0.69, 1.31), (0.68, 1.47), (0.65, 1.64), (0.62, 1.84)), 0.008),
)
STEM_DEPTH = -0.04  # z, slightly behind the flowers
# Leaves: Bezier midrib (from the stem outwards), half-width, twist along the
# leaf (degrees) and z depth.
LEAVES = (
    (((0.55, 0.84), (0.68, 0.76), (0.82, 0.71), (0.95, 0.62)), 0.034, 60.0, -0.02),
    (((0.58, 1.34), (0.72, 1.24), (0.85, 1.16), (0.97, 1.03)), 0.030, -50.0, 0.02),
    (((0.56, 1.50), (0.43, 1.43), (0.30, 1.37), (0.17, 1.24)), 0.030, 40.0, 0.03),
    (((0.60, 1.64), (0.68, 1.50), (0.78, 1.42), (0.90, 1.36)), 0.024, -30.0, 0.04),
)
LEAF_FOLD = 0.25  # V-fold along the midrib
# Fine glowing fibres fanning out from FIBER_ROOT (where the stems meet, also
# the sway pivot) towards jittered FIBER_TARGETS.
FIBERS = 120
FIBER_ROOT = (0.60, 1.84)
FIBER_TARGETS = ((0.53, 0.64), (0.33, 1.17), (0.69, 1.31), (0.93, 0.63), (0.96, 1.04), (0.12, 1.30),
                 (0.10, 0.92), (0.88, 0.90), (0.42, 0.82), (0.82, 1.38), (0.58, 0.75), (0.45, 1.05),
                 (0.25, 1.42), (0.75, 1.02))
FIBER_WIDTH = 0.0045

# Motion: whole-bouquet sway/roll and per-flower nod (degrees), bloom breathing
# and glow pulse amplitudes, and caustic highlights sweeping over the petals.
SWAY, ROLL, NOD = 5.0, 1.2, 2.0
BREATH = 0.04
GLOW_BREATH = 0.08
CAUSTIC, CAUSTIC_SHARPNESS = 1.3, 10
SPARKLES = 300  # twinkling stars riding on petal points
GLITTER = 140  # free-floating glitter around the flowers
GLITTER_SPREAD = 0.22
SPARK_ARM = 0.7  # brightness falloff along a star's arms
DETAIL_CELL = 3.5e-5  # cell area (world units^2) at which meshes use their nominal sample counts

# Smoke: brightness, contour-band counts for the broad veils / thin wisps, wisp
# sharpness, layer weights, the noise range that counts as covered, and how far
# (world units) / how strongly the smoke hugs the flowers, plus haze at the top.
SMOKE_LIGHT = 430.0
SMOKE_LINES = (4, 12)
SMOKE_SHARPNESS = 10
SMOKE_VEIL, SMOKE_EDGE, SMOKE_WISP, SMOKE_HAZE = 0.45, 0.9, 0.8, 0.03
SMOKE_COVER = (0.18, 0.58)
SMOKE_REACH, SMOKE_AURA, SMOKE_TOP = 0.13, 1.8, 0.40

# ASCII rendering: glyph size in px at 1080 wide, line spacing, the dim base fill
# behind every glyph, how much the light grid is softened, brightness/exposure,
# and the (pre-tone-map) luma range where hot spots burn to white. NEON_SHARE
# tints the glow towards NEON_GLOW; GLOW_RADII/GAINS are its blur passes (cells).
CHAR_SIZE = 8
MIN_CHAR_SIZE = 7
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.45
SMOOTHING = 0.6
BRIGHTNESS = 1.1
CHAR_GAIN = 1.0
EXPOSURE = 1.0
WHITE_POINT = (520.0, 1800.0)
NEON_SHARE = 0.45
GLOW_RADII = (2, 7, 22)
GLOW_GAINS = (0.40, 0.36, 0.24)

# Palette. *_LIGHT values are emission multipliers (how strongly each part glows).
PETAL_PINK, PETAL_DEEP = (242, 98, 162), (208, 46, 124)
PETAL_RIM, PETAL_MIDRIB, PETAL_THROAT = (255, 228, 242), (255, 196, 218), (255, 232, 224)
PETAL_LIGHT, RIM_LIGHT, MIDRIB_LIGHT, THROAT_LIGHT = 0.53, 1.0, 0.5, 0.30
VEINS, VEIN_LIGHT = 7, 0.45
BUD_PINK, BUD_DEEP, BUD_LIGHT, SEAM_LIGHT = (238, 120, 164), (214, 74, 136), 0.65, 1.4
STEM_COLOR, STEM_LIGHT = (186, 228, 160), 0.45
LEAF_COLOR, LEAF_RIM, LEAF_LIGHT = (160, 214, 146), (236, 255, 224), 0.60
FIBER_COLORS = ((214, 240, 180), (255, 238, 204), (255, 214, 168), (255, 192, 212))
FIBER_CHANCE = (0.35, 0.30, 0.20, 0.15)  # probability of each FIBER_COLORS entry
FIBER_LIGHT = 1.1
FILAMENT_COLOR, PISTIL_COLOR, FILAMENT_LIGHT = (255, 230, 222), (252, 238, 220), 2.4
STIGMA_COLOR = (246, 214, 206)
ANTHER_COLORS = (((104, 20, 50), (178, 52, 88)), ((150, 78, 34), (232, 150, 72)))  # (dark, bright) pairs, one picked per lily
SMOKE_COPPER, SMOKE_ROSE, SMOKE_CREST = (218, 110, 132), (240, 136, 182), (255, 214, 232)
SPARK_COLOR = (255, 250, 255)
NEON_GLOW = (255, 105, 170)
KIND_GLOW = (0.22, 0.65, 0.50, 0.55, 0.45, 0.20, 2.2, 0.5)  # glow strength per material id (SMOKE_M..PISTIL_M)

# HUD text drawn in the bottom-left corner.
USERNAME = "Jaidev B"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


# Material ids. Each cell is tagged with the material that dominates it, which
# picks its character ramp in RAMPS (dim -> bright) and its glow in KIND_GLOW.
SMOKE_M, PETAL_M, GREEN_M, FILAMENT_M, ANTHER_M, STIGMA_M, SPARK_M, PISTIL_M = range(8)
RAMPS = (" .,:;~", ".,:;+*#", ".,:;+*", ".:+*", ".:;+*", ".:+*", ".+*", "=+*")
LUMA = np.array([0.30, 0.59, 0.11], np.float32)  # perceived-brightness weights for R, G, B
TAU = math.tau
HALF = HEIGHT / WIDTH / 2  # half the canvas height in world units
# Key light direction for shading the opaque anthers and stigma.
LIGHT_DIR = np.array([-0.30, 0.60, 0.74], np.float32) / np.linalg.norm([-0.30, 0.60, 0.74])


# Colour tuple -> float32 array.
def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


# Unit vectors along the last axis (guarded against zero length).
def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# Smooth 0..1 ease between lo and hi; lo > hi gives a falling edge (used often).
def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# x ** power for an integer power via exponentiation by squaring (cheap on
# arrays). Turns a smooth 0..1 wave into narrow bright peaks.
def spike(x, power: int):
    result = None
    while power:
        if power & 1:
            result = x if result is None else result * x
        power >>= 1
        if power:
            x = x * x
    return result


# Linear blend a -> b; t gets a trailing axis so it applies to whole colours/vectors.
def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


# Screen units -> centred 3D world coordinates: x right, y up, z towards the
# viewer; the canvas spans x -0.5..0.5 and y -HALF..HALF.
def world(x: float, y: float, z: float = 0.0) -> np.ndarray:
    return np.array([x - 0.5, HALF - y, z], np.float32)


# Axis-angle rotation matrix (Rodrigues' formula). Points are stored as rows,
# so the code applies it as `points @ R.T`.
def rotation(axis, angle: float) -> np.ndarray:
    x, y, z = normalize(np.asarray(axis, np.float64))
    c, s, k = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                     [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]], np.float32)


# Orthonormal basis whose rows are a flower's local x, y (= its axis) and z,
# spun by `spin` around the axis. Local -> world direction is `p @ frame`.
def flower_frame(axis, spin: float) -> np.ndarray:
    axis = normalize(np.asarray(axis, np.float32))
    side = normalize(np.cross(axis, (0.0, 0.0, 1.0)))
    front = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * front, axis, c * front - s * side]).astype(np.float32)


# 2D value noise: pseudo-random values on the integer lattice, smoothly
# interpolated between the four surrounding corners.
def value_noise(x, y, seed: int):
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = smoothstep(0.0, 1.0, x - xi), smoothstep(0.0, 1.0, y - yi)

    # Classic shader hash: fract(sin(dot(cell, k)) * 43758.5453).
    def corner(i, j):
        h = np.sin((xi + i) * 127.1 + (yi + j) * 311.7 + seed * 74.7) * 43758.5453
        return h - np.floor(h)

    top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * fx
    bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * fx
    return top + (bottom - top) * fy


# Fractal noise: octaves of value noise at ~double frequency and half amplitude,
# normalised to 0..1. The 2.03 factor and offsets stop the octaves lining up.
def fbm(x, y, octaves: int, seed: int):
    total, amp, norm = 0.0, 0.5, 0.0
    for k in range(octaves):
        total = total + amp * value_noise(x, y, seed + k)
        norm += amp
        x, y, amp = x * 2.03 + 1.7, y * 2.03 + 9.2, amp * 0.5
    return total / norm


# n evenly spaced (in t) points on a cubic Bezier curve with 4 control points.
def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, np.float32)
    t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]


# Surface area each vertex of a (u, v, 3) grid stands for: |dP/du x dP/dv|.
def sheet_area(grid: np.ndarray) -> np.ndarray:
    du, dv = np.gradient(grid, axis=0), np.gradient(grid, axis=1)
    return np.linalg.norm(np.cross(du, dv), axis=-1)


# Sweep a ring of `around` points along a path (radius may vary per step).
# Returns positions, outward normals and the surface area each point covers.
def tube(path: np.ndarray, radius, around: int):
    tangent = normalize(np.gradient(path, axis=0))
    # Helper vector for the ring's frame: z, or x where the path runs along z
    # (a cross product with a parallel vector would be zero).
    ref = np.where(np.abs(tangent[:, 2:3]) > 0.9, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]).astype(np.float32)
    side = normalize(np.cross(tangent, ref))
    up = np.cross(tangent, side)
    angle = np.linspace(0, TAU, around, endpoint=False, dtype=np.float32)
    ring = np.cos(angle)[None, :, None] * side[:, None] + np.sin(angle)[None, :, None] * up[:, None]
    radius = np.broadcast_to(np.asarray(radius, np.float32), (len(path),))
    pos = path[:, None] + radius[:, None, None] * ring
    seg = np.linalg.norm(np.gradient(path, axis=0), axis=1)
    area = np.broadcast_to((seg * radius * TAU / around)[:, None], ring.shape[:2])
    return pos.reshape(-1, 3), ring.reshape(-1, 3), area.ravel()


# Box blur of width 2 * radius + 1 along one axis in O(n): difference of a
# running sum (cumsum) over a zero-padded copy.
def box_blur(light: np.ndarray, radius: int, axis: int) -> np.ndarray:
    light = np.moveaxis(light, axis, 0)
    edge = np.zeros((radius + 1,) + light.shape[1:], light.dtype)
    total = np.cumsum(np.concatenate([edge, light, edge[:radius]]), axis=0)
    return np.moveaxis((total[2 * radius + 1:] - total[:-2 * radius - 1]) / (2 * radius + 1), 0, axis)


# Two box blurs per axis approximate a Gaussian blur over the first two axes.
def soft_glow(light: np.ndarray, radius: int) -> np.ndarray:
    for axis in (0, 1, 0, 1):
        light = box_blur(light, radius, axis)
    return light


# Tone mapping of unbounded (N, 3) light to 0..255: luma is compressed with
# 1 - exp(-x) and the colour rescaled to match (hue kept), then very bright
# cells fade towards white so hot spots burn out like overexposed light.
def tone(light: np.ndarray) -> np.ndarray:
    luma = light @ LUMA
    shown = 255.0 * (1.0 - np.exp(-luma * (EXPOSURE / 255.0)))
    color = light * (shown / np.maximum(luma, 1e-3))[:, None]
    color = mix(color, np.repeat(shown[:, None], 3, 1), 0.85 * smoothstep(*WHITE_POINT, luma))
    return np.clip(color, 0, 255)


# Petal colour pre-multiplied by its emission. s runs base -> tip (0..1), v
# across the petal (-1..1). Layers: deep pink bands either side of the centre,
# pale midrib and throat, bright rim and thin veins.
def petal_color(s, v):
    a = np.abs(v)
    deep = np.exp(-((a - 0.45) / 0.26) ** 2) * smoothstep(0.12, 0.45, s) * smoothstep(1.0, 0.65, s)
    color = mix(rgb(PETAL_PINK), rgb(PETAL_DEEP), 0.75 * deep)
    midrib = np.exp(-(v / 0.07) ** 2) * smoothstep(0.95, 0.30, s)
    throat = smoothstep(0.30, 0.04, s)
    rim = np.maximum(smoothstep(0.93, 1.0, a), smoothstep(0.96, 1.0, s))
    # Cosine stripes spaced across the width (VEINS per unit of v), running base
    # to tip with a slight slant, sharpened into thin lines by spike().
    vein = spike(0.5 + 0.5 * np.cos(math.pi * VEINS * v + 2.5 * s * np.sign(v)), 12) * smoothstep(0.08, 0.30, s) * smoothstep(0.98, 0.70, s)
    color = mix(color, rgb(PETAL_MIDRIB), np.maximum(0.6 * midrib, 0.7 * vein))
    color = mix(color, rgb(PETAL_THROAT), throat)
    color = mix(color, rgb(PETAL_RIM), rim)
    light = PETAL_LIGHT * (0.75 + 0.5 * smoothstep(0.2, 0.9, a)) + RIM_LIGHT * rim + MIDRIB_LIGHT * midrib + THROAT_LIGHT * throat + VEIN_LIGHT * vein
    return color * light[..., None]


# A lily: six tepals (alternating petals and sepals) stored as one flat point
# cloud, plus stamens and a pistil. Each petal point keeps its parameters
# (kind, s, v, azimuth, offsets), so local() can rebuild the shape for any bloom
# amount every frame.
class Lily:
    STEPS = 240  # resolution of the integrated petal centre-line curves

    def __init__(self, spec, rng, detail: float):
        x, y, z, axis, size, spin, times, anther, stamen_axis = spec
        self.steps = tuple(max(16, round(n * detail)) for n in PETAL_STEPS)
        self.center, self.size, self.times = world(x, y, z), size, times
        self.frame = flower_frame(axis, math.radians(spin))
        self.anther_colors = tuple(rgb(c) for c in ANTHER_COLORS[anther])
        # Random phase so the flowers don't move in sync; it also picks a
        # horizontal axis for the nod.
        self.offset = rng.uniform(0, TAU)
        self.nod_axis = (math.cos(self.offset), 0.0, math.sin(self.offset))
        parts = [self._petal(k, rng) for k in range(6)]
        # zip(*parts) regroups the per-tepal tuples into one array per attribute.
        (self.kind, self.step, phi, self.across, self.lift, self.s, self.v,
         self.color, self.shimmer) = (np.concatenate(p) for p in zip(*parts))
        self.cos_phi, self.sin_phi = np.cos(phi), np.sin(phi)
        # Surface area per point, measured once on the fully open flower.
        grid = self.local(1.0).reshape(6, *self.steps, 3)
        self.area = np.concatenate([sheet_area(g).ravel() for g in grid]).astype(np.float32)
        # frame @ v expresses the world-space stamen direction in local coordinates.
        self._stamens(rng, normalize(self.frame @ np.asarray(stamen_axis, np.float32)))

    # Sample tepal k on an (s along, v across) grid and return per-point attributes.
    def _petal(self, k: int, rng):
        kind = k % 2
        width = SEPAL_WIDTH if kind else PETAL_WIDTH
        s, v = (g.ravel().astype(np.float32) for g in
                np.meshgrid(np.linspace(0, 1, self.steps[0]), np.linspace(-1, 1, self.steps[1]), indexing="ij"))
        wave = 17 * s + rng.uniform(0, TAU) + 1.2 * np.sign(v)
        # Width envelope: narrow base, widest mid-way, pointed tip.
        shape = np.maximum(np.sin(math.pi * (0.07 + 0.93 * s) ** 0.95), 0.0) ** 0.80
        # Offset off the centre line: edges cupped up, a groove along the midrib,
        # plus ruffles that grow towards the edges.
        lift = (PETAL_CUP * v ** 2 - 0.055 * np.exp(-(v / 0.16) ** 2)) * shape * width / 0.29
        lift = lift + PETAL_RUFFLE * np.sin(wave) * np.abs(v) ** 2.5 * shape
        # Static noise; its contours become the moving caustic highlights.
        shimmer = fbm(s * 5.0 + 3.1 * k, v * 2.2 + 7.0 * k, 3, 50 + k)
        n = len(s)
        # Azimuth around the flower axis: 60 degrees apart, slightly jittered.
        phi = TAU * k / 6 + rng.uniform(-0.06, 0.06)
        return (np.full(n, kind), np.rint(s * self.STEPS).astype(np.int64), np.full(n, phi, np.float32),
                (v * shape * width).astype(np.float32), lift.astype(np.float32), s, v,
                petal_color(s, v).astype(np.float32), shimmer.astype(np.float32))

    # Six arching filaments with anthers plus a central pistil with a three-lobed
    # stigma, built at unit size in local space. Filament/pistil tubes feed the
    # additive glow ("lines"); their centre lines, the anthers and the stigma are
    # opaque points composited on top later ("anthers").
    def _stamens(self, rng, up):
        side = normalize(np.cross(up, (0.0, 0.0, 1.0))).astype(np.float32)
        ahead = np.cross(up, side)
        lines, anthers = [], []
        for k in range(7):
            pistil = k == 6
            # Filaments sit between the tepals.
            angle = TAU * (k + 0.5) / 6 + rng.uniform(-0.15, 0.15)
            out = math.cos(angle) * side + math.sin(angle) * ahead
            reach = PISTIL_REACH if pistil else FILAMENT_REACH * rng.uniform(0.92, 1.05)
            spread = 0.10 if pistil else FILAMENT_SPREAD * rng.uniform(0.85, 1.1)
            # Rises along the stamen axis and bends outwards more towards the tip.
            path = bezier([up * 0.05, up * reach * 0.4 + out * 0.17 * spread,
                           up * reach * 0.8 + out * 0.38 * spread, up * reach + out * spread], 48)
            radius = np.linspace(0.016, 0.022, 48) if pistil else np.linspace(0.012, 0.008, 48)
            pos, _, area = tube(path, radius, 10)
            lines.append((pos, area, np.tile(rgb(PISTIL_COLOR if pistil else FILAMENT_COLOR), (len(pos), 1))))
            anthers.append((path[4:], np.zeros_like(path[4:]), np.full(len(path) - 4, PISTIL_M if pistil else FILAMENT_M)))
            if pistil:
                # Stigma: random points on a unit sphere (normalised Gaussian
                # samples), squashed and given three lobes around the axis.
                ball = normalize(rng.normal(0, 1, (700, 3)).astype(np.float32))
                lobes = 1.0 + 0.22 * np.cos(3 * np.arctan2(ball[:, 2], ball[:, 0]))
                anthers.append((path[-1] + ball * np.array([0.040, 0.026, 0.040]) * lobes[:, None], ball,
                                np.full(len(ball), STIGMA_M)))
            else:
                # Anther: a short, slightly bowed capsule centred on the filament
                # tip; the sqrt radius profile rounds its ends.
                along = np.linspace(-1, 1, 18, dtype=np.float32)[:, None]
                tangent = normalize(path[-1] - path[-6])
                bar = path[-1] + 0.5 * ANTHER_LENGTH * along * tangent + 0.015 * along ** 2 * out
                pos, nrm, _ = tube(bar, ANTHER_RADIUS * np.sqrt(np.clip(1.15 - along[:, 0] ** 2, 0, 1)), 12)
                anthers.append((pos, nrm, np.full(len(pos), ANTHER_M)))
        self.line_pos, line_area, line_color = (np.concatenate(p).astype(np.float32) for p in zip(*lines))
        # Pre-multiply by surface area (size ** 2: built at unit size) so the glow
        # doesn't depend on how densely the tubes are sampled.
        self.line_color = line_color * (FILAMENT_LIGHT * line_area * self.size ** 2)[:, None]
        self.anther_pos, self.anther_nrm, self.anther_kind = (np.concatenate(p) for p in zip(*anthers))
        self.anther_pos = self.anther_pos.astype(np.float32)

    # Centre lines of both tepal kinds for a bloom amount: blend the closed/open
    # bend-angle profiles, then integrate the angles into unit-length curves in
    # (radius, height). sin/cos of the angle are returned for the normal offset.
    def curves(self, bloom: float):
        s = np.linspace(0, 1, self.STEPS + 1)
        knots = np.linspace(0, 1, 6)
        closed = np.interp(s, knots, CLOSED_PROFILE)
        opened = np.stack([np.interp(s, knots, p) for p in OPEN_PROFILE])
        theta = np.radians(closed + (opened - closed) * bloom)
        step = 1.0 / self.STEPS
        # Tepals start on a small ring of radius 0.05 around the axis.
        r = 0.05 + np.cumsum(np.sin(theta), axis=1) * step
        h = np.cumsum(np.cos(theta), axis=1) * step
        return tuple(a.ravel().astype(np.float32) for a in (np.sin(theta), np.cos(theta), r, h))

    # Flower-local positions of all petal points for bloom 0 (closed) .. 1 (open).
    def local(self, bloom: float) -> np.ndarray:
        sin, cos, r, h = self.curves(bloom)
        # Index of each point on its kind's centre line in the flattened curves.
        key = self.kind * (self.STEPS + 1) + self.step
        # Push off the centre line along its normal (-cos, sin) by the cup/ruffle lift.
        radial = r[key] - self.lift * cos[key]
        height = h[key] + self.lift * sin[key]
        # Tepals are narrower while closed.
        across = self.across * (0.55 + 0.45 * bloom)
        # Rotate each tepal's (radial, across) around the axis (local y) by its azimuth.
        return np.stack([radial * self.cos_phi - across * self.sin_phi, height,
                         radial * self.sin_phi + across * self.cos_phi], 1) * self.size

    # Per-frame timing. fill sweeps a growth front from base (s = 0) to tip and
    # beyond; bloom opens the flower (shrunk slightly by breathing); glow pulses.
    def state(self, seconds: float, phase: float):
        t0, t1 = self.times
        span = t1 - t0
        fill = (seconds - t0) / span * 1.25
        bloom = float(smoothstep(t0 + 0.25 * span, t1, seconds)) * (1 - 0.5 * BREATH * (1 - math.cos(phase + self.offset)))
        glow = 1 + GLOW_BREATH * math.sin(phase + self.offset)
        return fill, bloom, glow

    # Rotation and origin for this frame (world = local @ matrix + origin): the
    # flower's frame, a gentle nod about its horizontal axis, then the
    # whole-bouquet turn around the pivot.
    def placement(self, phase: float, turn: np.ndarray, pivot: np.ndarray):
        nod = rotation(self.nod_axis, math.radians(NOD) * math.sin(phase + 2 * self.offset))
        matrix = self.frame @ nod.T @ turn.T
        return matrix, (self.center - pivot) @ turn.T + pivot


# Closed lily bud: a three-lobed surface of revolution along BUD_AXIS whose
# lobes twist into spiral seams, pink towards the tip and green at the base.
class Bud:
    def __init__(self, rng, detail: float):
        self.base = world(*BUD_BASE)
        frame = flower_frame(BUD_AXIS, 0.0)
        self.offset = rng.uniform(0, TAU)
        self.nod_axis = (math.cos(self.offset), 0.0, math.sin(self.offset))
        s, a = np.meshgrid(np.linspace(0, 1, round(130 * detail), dtype=np.float32),
                           np.linspace(0, TAU, round(110 * detail), endpoint=False, dtype=np.float32),
                           indexing="ij")
        twist = a + math.radians(BUD_TWIST) * s
        lobes = 1 + 0.08 * np.cos(3 * twist)
        # Radius along the bud: swells from a thin stalk (the 0.14 * (1 - s)
        # floor) and closes to a point at the tip.
        r = BUD_RADIUS * np.maximum(np.maximum(np.sin(math.pi * s ** 1.6), 0) ** 0.7 * lobes, 0.14 * (1 - s))
        grid = np.stack([r * np.cos(a), s * BUD_LENGTH, r * np.sin(a)], -1) @ frame
        self.pos = grid.reshape(-1, 3).astype(np.float32)
        self.s = s.ravel()
        # Sharp peaks where cos(3 * twist) = -1: three thin seams in the grooves.
        seam = np.exp(-(1 + np.cos(3 * twist)) / 0.05)
        color = mix(rgb(BUD_DEEP), rgb(BUD_PINK), smoothstep(0.25, 0.85, s))
        color = mix(color, rgb(PETAL_RIM), np.maximum(seam, smoothstep(0.88, 1.0, s)))
        color = mix(color, rgb(STEM_COLOR), smoothstep(0.14, 0.03, s))
        light = BUD_LIGHT * (1 + SEAM_LIGHT * seam + 0.8 * smoothstep(0.86, 1.0, s))
        self.color = (color * light[..., None]).reshape(-1, 3).astype(np.float32)
        self.area = sheet_area(grid).ravel().astype(np.float32)

    # Nod and sway only: the bud's frame is already baked into self.pos.
    def placement(self, phase: float, turn: np.ndarray, pivot: np.ndarray):
        nod = rotation(self.nod_axis, math.radians(NOD) * math.sin(phase + self.offset))
        return nod.T @ turn.T, (self.base - pivot) @ turn.T + pivot


# Stems, leaves and fibres as one point cloud. Besides colour and area, each
# point stores u (0 at the end that appears first), start and length, which
# drive the grow-in during the intro.
class Greenery:
    def __init__(self, rng, detail: float):
        self.detail = detail
        parts = [self._stem(path, radius) for path, radius in STEMS]
        parts += [self._leaf(*leaf) for leaf in LEAVES]
        parts += [self._fiber(i, rng) for i in range(FIBERS)]
        self.pos, self.color, self.area, self.u, self.start, self.length = (
            np.concatenate(p).astype(np.float32) for p in zip(*parts))

    # Per-point start time and duration arrays.
    @staticmethod
    def _timed(n, start, length):
        return np.full(n, start, np.float32), np.full(n, length, np.float32)

    # Stem tube along a Bezier. Its control points run from the flower down to
    # the root, so u goes 1 -> 0 and the stem grows upwards from the root.
    def _stem(self, points, radius):
        around = max(10, round(22 * self.detail))
        path = bezier([world(x, y, STEM_DEPTH) for x, y in points], round(220 * self.detail))
        pos, _, area = tube(path, radius, around)
        u = np.repeat(np.linspace(1, 0, len(path)), around)
        color = np.tile(rgb(STEM_COLOR) * STEM_LIGHT, (len(pos), 1))
        return (pos, color, area, u, *self._timed(len(pos), STEM_TIMES[0], STEM_TIMES[1] - STEM_TIMES[0]))

    # Leaf ribbon along a Bezier midrib: pointed at both ends, twisting along
    # its length and folded into a shallow V; grows outwards from the stem.
    def _leaf(self, points, width, twist, depth):
        n, m = round(140 * self.detail), max(8, round(16 * self.detail))
        path = bezier([world(x, y, depth) for x, y in points], n)
        s = np.linspace(0, 1, n, dtype=np.float32)
        v = np.linspace(-1, 1, m, dtype=np.float32)
        tangent = normalize(np.gradient(path, axis=0))
        # side0 lies in the screen plane and normal0 faces the viewer; the twist
        # rotates both progressively around the midrib.
        side0 = normalize(np.cross(tangent, (0.0, 0.0, 1.0)))
        normal0 = np.cross(tangent, side0)
        turn = np.radians(twist) * s[:, None]
        side = np.cos(turn) * side0 + np.sin(turn) * normal0
        normal = np.cos(turn) * normal0 - np.sin(turn) * side0
        half = width * np.maximum(np.sin(math.pi * s ** 0.8), 0) ** 0.7
        across = v[None, :, None] * half[:, None, None]
        # Moving |across| along the normal folds both halves up into a V.
        grid = path[:, None] + across * side[:, None] + LEAF_FOLD * np.abs(across) * normal[:, None]
        rim = smoothstep(0.70, 1.0, np.abs(v))[None].repeat(n, 0)
        mid = np.exp(-(v / 0.12) ** 2)[None].repeat(n, 0)
        color = mix(rgb(LEAF_COLOR), rgb(LEAF_RIM), rim) * (LEAF_LIGHT * (1 + 1.6 * rim + 0.6 * mid))[..., None]
        u = np.repeat(s, m)
        return (grid.reshape(-1, 3), color.reshape(-1, 3), sheet_area(grid).ravel(), u,
                *self._timed(n * m, LEAF_TIMES[0], LEAF_TIMES[1] - LEAF_TIMES[0]))

    # A thin glowing fibre from the root to a jittered target: it leaves the root
    # heading up, bends over towards the target and wiggles slightly sideways.
    def _fiber(self, i: int, rng):
        n = round(260 * self.detail)
        target = np.array(FIBER_TARGETS[i % len(FIBER_TARGETS)]) + rng.normal(0, 0.035, 2)
        root = np.array(FIBER_ROOT) + (rng.normal(0, 0.018), 0.0)
        lift = (rng.normal(0, 0.05), -rng.uniform(0.25, 0.5))  # negative y = up in screen units
        bend = (rng.normal(0, 0.10), rng.uniform(0.08, 0.3))
        depth = rng.uniform(-0.06, 0.06)
        path = bezier([world(*root, depth), world(*(root + lift), depth), world(*(target + bend), depth),
                       world(*target, depth)], n)
        u = np.linspace(0, 1, n, dtype=np.float32)
        tangent = normalize(np.gradient(path, axis=0))
        across = np.stack([-tangent[:, 1], tangent[:, 0], np.zeros(n, np.float32)], 1)
        # Sideways sine wiggle, pinned to zero at both ends by sin(pi * u).
        wave = rng.uniform(0.008, 0.035) * np.sin(TAU * rng.uniform(1.0, 2.6) * u + rng.uniform(0, TAU)) * np.sin(math.pi * u)
        path = path + across * wave[:, None]
        seg = np.linalg.norm(np.gradient(path, axis=0), axis=1)
        # Mostly dim fibres with a few bright ones (power 1.6), faded at both ends.
        strength = FIBER_LIGHT * rng.uniform(0.15, 1.0) ** 1.6 * smoothstep(1.0, 0.75, u) * smoothstep(0.0, 0.1, u)
        color = rgb(FIBER_COLORS[rng.choice(len(FIBER_COLORS), p=FIBER_CHANCE)])
        start = rng.uniform(*FIBER_TIMES[0])
        length = rng.uniform(*FIBER_TIMES[1])
        # Area = segment length x FIBER_WIDTH, i.e. a thin ribbon.
        return (path, color[None] * strength[:, None], seg * FIBER_WIDTH, u, *self._timed(n, start, length))


# Background smoke, evaluated once per character cell. All the expensive noise
# is precomputed here; light() only mixes it with cos/sin of the loop phase, so
# each frame is cheap and the smoke loops seamlessly.
class Smoke:
    def __init__(self, x, y, aura):
        # Domain warping: w1/w2 distort the coordinates of the other fields for
        # swirly shapes. y is scaled less than x, so features stretch vertically.
        w1, w2 = fbm(x * 1.6, y * 1.6, 4, 21), fbm(x * 1.6 + 5.2, y * 1.6 + 1.3, 4, 23)
        # n0/n1: fields whose contour lines become the veils and wisps.
        self.n0 = fbm(x * 1.8 + 1.4 * w1, y * 0.7 + 1.2 * w2, 5, 25)
        self.n1 = fbm(x * 2.4 + 1.6 * w2, y * 0.55 - 0.8 * w1, 4, 29)
        # q1/q2: displacement that rotates with the phase; r0/r1: gates that
        # fade the bands in and out.
        self.q1, self.q2 = fbm(x * 2.0, y * 2.0, 3, 31) - 0.5, fbm(x * 2.0 + 3.3, y * 2.0, 3, 37) - 0.5
        self.r0, self.r1 = fbm(x * 3.0 + 2.0 * w2, y * 2.4, 3, 45), fbm(x * 3.6, y * 3.0 + 2.0 * w1, 3, 47)
        # Where smoke exists: patchy noise coverage times the aura around the
        # flowers (fading out at the bottom edge), plus a faint haze at the top.
        density = smoothstep(*SMOKE_COVER, fbm(x * 1.1 + 0.6 * w1, y * 0.8, 4, 41))
        envelope = SMOKE_AURA * aura ** 0.8 * smoothstep(1.95, 1.40, y) + SMOKE_TOP * smoothstep(0.50, 0.0, y)
        self.strength = (SMOKE_LIGHT * density * envelope).astype(np.float32)
        tint = fbm(x * 2.0 + 9.0, y * 2.0, 3, 43)
        self.color = mix(rgb(SMOKE_COPPER), rgb(SMOKE_ROSE), smoothstep(0.35, 0.65, tint)) / 255.0
        self.crest = rgb(SMOKE_CREST) / 255.0 - self.color
        # Intro: smoke appears at the bottom first; the top waits SMOKE_TIMES[1] s.
        self.delay = SMOKE_TIMES[1] * np.clip((HALF * 2 - y) / (HALF * 2), 0, 1)

    # Smoke light per cell for this frame.
    def light(self, seconds: float, phase: float) -> np.ndarray:
        c, s = math.cos(phase), math.sin(phase)
        # Band phases: contours of n0/n1 that drift with the phase and wobble
        # with the rotating q displacement. Whole multiples of the phase keep
        # the pattern periodic over one loop.
        a = TAU * SMOKE_LINES[0] * self.n0 + 1.2 * (self.q1 * c + self.q2 * s) - phase
        b = TAU * SMOKE_LINES[1] * self.n1 + 0.8 * (self.q2 * c - self.q1 * s) - 2 * phase
        gate_a = smoothstep(0.25, 0.95, 0.5 + 0.5 * np.cos(TAU * 2 * self.r0 + phase))
        gate_b = smoothstep(0.25, 0.95, 0.5 + 0.5 * np.cos(TAU * 2 * self.r1 - phase))
        # veil: broad soft bands; edge: a thin bright line along each veil's edge;
        # wisp: very thin, sharp strands from the second band set.
        wave = 0.5 + 0.5 * np.cos(a)
        veil = (0.5 + 0.5 * gate_a) * smoothstep(0.50, 0.95, wave)
        edge = (0.3 + 0.7 * gate_a) * np.exp(-((wave - 0.55) / 0.07) ** 2)
        wisp = (0.2 + 0.8 * veil) * gate_b * spike(0.5 + 0.5 * np.cos(b), SMOKE_SHARPNESS)
        strength = self.strength * (SMOKE_VEIL * veil + SMOKE_EDGE * edge + SMOKE_WISP * wisp + SMOKE_HAZE)
        wisp = edge + wisp
        # Intro fade-in, delayed per cell so it rises from the bottom.
        if seconds < SMOKE_TIMES[0] + SMOKE_TIMES[1] + SMOKE_TIMES[2]:
            strength = strength * smoothstep(0.0, SMOKE_TIMES[2], seconds - SMOKE_TIMES[0] - self.delay)
        # Edges and wisps are tinted towards the pale crest colour.
        return (self.color + self.crest * np.minimum(0.8 * wisp, 0.6)[:, None]) * strength[:, None]


# Owns all geometry and renders a frame into per-cell data for a cols x rows
# character grid: colour, dominant material and glow emission.
class Scene:
    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        self.cols, self.rows = width // cell_w, height // cell_h
        self.count = self.cols * self.rows
        # Cell size in world units (the canvas width is one unit).
        self.unit = (cell_w / width, cell_h / width)
        self.cell_area = self.unit[0] * self.unit[1] * VIEW_WIDTH ** 2
        rng = np.random.default_rng(SEED)
        # Mesh density follows the cell size so small cells still get enough points.
        detail = float(np.clip(math.sqrt(DETAIL_CELL / self.cell_area), 0.45, 1.5))
        self.lilies = [Lily(spec, rng, detail) for spec in LILIES]
        self.bud = Bud(rng, detail)
        self.green = Greenery(rng, detail)
        # The bouquet sways around the root where the stems meet, below the frame.
        self.pivot = world(*FIBER_ROOT)
        # "Paint" = colour x (area / cell area): each point adds the fraction of a
        # cell its surface covers. Brightness is thus independent of sampling
        # density, and folds, overlaps and edge-on surfaces glow brighter, which
        # gives the glassy look.
        for lily in self.lilies:
            lily.paint = lily.color * (lily.area / self.cell_area)[:, None]
            lily.line_paint = lily.line_color / self.cell_area
        self.bud_paint = self.bud.color * (self.bud.area / self.cell_area)[:, None]
        self.green_paint = self.green.color * (self.green.area / self.cell_area)[:, None]
        # Smoke is sampled at the cell centres (in screen units, zoom applied).
        sx = (np.arange(self.cols) + 0.5) * self.unit[0]
        sy = (np.arange(self.rows) + 0.5) * self.unit[1]
        x, y = np.meshgrid(0.5 + (sx - 0.5) * VIEW_WIDTH, HALF + (sy - HALF) * VIEW_WIDTH)
        self.smoke = Smoke(x.ravel(), y.ravel(), self._aura())
        # Sparkles ride on random petal points: every sparkle on the first lily,
        # about half of them on the others. Whole-number rates keep them looping.
        picks = (rng.random((SPARKLES, len(self.lilies))) * [len(l.s) for l in self.lilies]).astype(np.int64)
        self.sparkles = [(np.flatnonzero(rng.random(SPARKLES) < 0.5 + 0.5 * (i == 0)), picks[:, i]) for i in range(len(self.lilies))]
        self.spark_rate = rng.integers(1, 4, SPARKLES)
        self.spark_offset = rng.uniform(0, TAU, SPARKLES)
        self.spark_start = rng.uniform(*SPARKLE_TIMES, SPARKLES)
        # Glitter has its own RNG stream and floats in a flattened cloud around
        # the flower and bud centres.
        dust = np.random.default_rng(SEED + 7)
        home = np.array([lily.center for lily in self.lilies] + [self.bud.base], np.float32)
        self.glitter_pos = home[dust.integers(0, len(home), GLITTER)] + dust.normal(0, GLITTER_SPREAD, (GLITTER, 3)).astype(np.float32) * [1.0, 1.2, 0.3]
        self.glitter_rate = dust.integers(1, 4, GLITTER)
        self.glitter_offset = dust.uniform(0, TAU, GLITTER)
        self.glitter_start = dust.uniform(*SPARKLE_TIMES, GLITTER)

    # Where the open flowers and the bud sit on screen (rest pose), blurred by
    # SMOKE_REACH and normalised to 0..1; the smoke gathers around them.
    def _aura(self) -> np.ndarray:
        light = np.zeros(self.count, np.float32)
        for lily in self.lilies:
            cell, ok = self._cells(lily.local(1.0) @ lily.frame + lily.center)
            light += np.bincount(cell[ok], lily.area[ok], self.count)
        cell, ok = self._cells(self.bud.pos + self.bud.base)
        light += np.bincount(cell[ok], self.bud.area[ok], self.count)
        aura = soft_glow(light.reshape(self.rows, self.cols), max(2, round(SMOKE_REACH / self.unit[0])))
        # Normalise by a high percentile (ignores outliers); sqrt widens the falloff.
        return np.sqrt(np.clip(aura / np.percentile(aura, 99.5), 0, 1)).ravel()

    # Orthographic projection: world x/y -> flat cell index (z is ignored), plus
    # a mask of the points that land on screen.
    def _cells(self, pos: np.ndarray):
        col = np.floor((0.5 + pos[:, 0] / VIEW_WIDTH) / self.unit[0]).astype(np.int64)
        row = np.floor((HALF - pos[:, 1] / VIEW_WIDTH) / self.unit[1]).astype(np.int64)
        ok = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        return row * self.cols + col, ok

    # Queue points for this frame's additive pass; group * count offsets their
    # cell index into the block of their material.
    def _splat(self, pos: np.ndarray, paint: np.ndarray, group: int) -> None:
        self.batch.append((pos, paint, np.full(len(pos), group * self.count, np.int64)))

    # Sum all queued points into the grid at once (np.bincount is a fast
    # scatter-add), add the smoke, soften and tone-map. Also returns the
    # material with the most light in each cell.
    def _flush(self, smoke: np.ndarray):
        pos, paint, group = (np.concatenate(p) for p in zip(*self.batch))
        cell, ok = self._cells(pos)
        # Off-screen points go into one spare bin that is dropped ([:-1]).
        cell[~ok] = self.count
        light = smoke.T.copy()
        for c in range(3):
            light[c] += np.bincount(cell, paint[:, c], self.count + 1)[:-1]
        cell[~ok] = -1
        # Luma per (material, cell) for the four additive materials.
        groups = np.bincount(np.where(ok, cell + group, 4 * self.count), paint @ LUMA, 4 * self.count + 1)[:-1].reshape(4, self.count)
        groups[SMOKE_M] += smoke @ LUMA
        grid = light.reshape(3, self.rows, self.cols)
        # Blend towards a 3x3 blur to calm the speckle of splatted points.
        soft = box_blur(box_blur(grid, 1, 1), 1, 2)
        light = (grid + SMOOTHING * (soft - grid)).reshape(3, -1)
        return tone(light.T), np.argmax(groups, axis=0).astype(np.int64)

    # Render one frame: per-cell colour, material and glow emission (all rows x
    # cols), plus the mean bloom and glow shown in the HUD.
    def render(self, seconds: float):
        # Loop phase: after the intro everything is periodic in it, so the
        # animation repeats exactly every LOOP_SECONDS.
        phase = TAU * (seconds - INTRO_SECONDS) / LOOP_SECONDS
        # Whole-bouquet sway around the vertical axis and roll around the view axis.
        turn = rotation((0, 0, 1), math.radians(ROLL) * math.sin(phase + 0.9)) @ rotation((0, 1, 0), math.radians(SWAY) * math.sin(phase))
        self.batch = []
        self._greenery(seconds, turn)
        self._bud(seconds, phase, turn)
        opaque, sparks, blooms, glows = [], [], [], []
        for i, lily in enumerate(self.lilies):
            fill, bloom, glow = lily.state(seconds, phase)
            blooms.append(bloom)
            glows.append(glow * min(1.0, max(fill, 0.0)))
            if fill <= 0:
                continue
            matrix, origin = lily.placement(phase, turn, self.pivot)
            pos = lily.local(bloom) @ matrix + origin
            # Brighter as it opens, plus caustics: sharp bands along contours of
            # the shimmer noise that sweep across the petals with the phase.
            light = glow * (0.30 + 0.70 * bloom ** 2) * (1 + CAUSTIC * spike(0.5 + 0.5 * np.cos(TAU * 4 * lily.shimmer - phase), CAUSTIC_SHARPNESS))
            # Grow-in: reveal base -> tip with a bright band at the growth front.
            if fill < 1.6:
                light = light * (smoothstep(lily.s, lily.s + 0.15, fill) + FILL_HEAD * np.exp(-((fill - lily.s - 0.08) / 0.07) ** 2))
            self._splat(pos, lily.paint * light[:, None], PETAL_M)
            # Stamens grow with the bloom and fade in a little after the petals.
            grow = 0.35 + 0.65 * bloom
            scale = np.float32(grow * lily.size)
            self._splat((lily.line_pos * scale) @ matrix + origin, lily.line_paint * min(1.0, max(fill - 0.2, 0.0)) * glow, FILAMENT_M)
            if bloom > 0.55:
                opaque.append(self._anthers(lily, scale, matrix, origin, float(smoothstep(0.55, 0.9, bloom))))
            # Sparkles follow their petal points.
            chosen, index = self.sparkles[i]
            sparks.append((pos[index[chosen]], chosen))
        color, kind = self._flush(self.smoke.light(seconds, phase))
        # Alpha-blend the opaque anthers/stigma over the glow. Anthers are
        # brightened relative to the light beneath them so they stay readable.
        for cell, shade, part, alpha in opaque:
            under = color[cell] @ LUMA
            lift = np.clip(ANTHER_LIFT * under / np.maximum(shade @ LUMA, 1.0), 1.0, 2.2)
            target = np.minimum(shade * np.where(part == ANTHER_M, lift, 1.0)[:, None], 255)
            color[cell] = color[cell] + alpha[:, None] * (target - color[cell])
            kind[cell] = np.where(alpha > 0.35, part, kind[cell])
        self._sparkle(color, kind, sparks, seconds, phase)
        self._glitter(color, kind, seconds, phase)
        # Glow emission: colour pulled towards neon pink (keeping its brightness),
        # scaled by the cell material's KIND_GLOW.
        neon = mix(color, rgb(NEON_GLOW) * (color @ LUMA / 255.0)[:, None], NEON_SHARE)
        emit = neon * np.array(KIND_GLOW, np.float32)[kind][:, None]
        return (color.reshape(self.rows, self.cols, 3), kind.reshape(self.rows, self.cols), emit.reshape(self.rows, self.cols, 3),
                float(np.mean(blooms)), float(np.mean(glows)))

    # Stems, leaves and fibres only sway; during the intro each part is revealed
    # from u = 0 with a bright growth front.
    def _greenery(self, seconds: float, turn: np.ndarray) -> None:
        g = self.green
        pos = (g.pos - self.pivot) @ turn.T + self.pivot
        paint = self.green_paint
        if seconds < INTRO_SECONDS:
            front = (seconds - g.start) / g.length * 1.15
            paint = paint * (smoothstep(g.u, g.u + 0.08, front) + 2.0 * FILL_HEAD * np.exp(-((front - g.u - 0.05) / 0.04) ** 2))[:, None]
        self._splat(pos, paint, GREEN_M)

    # The bud fills in base -> tip after BUD_TIMES[0], then pulses gently.
    def _bud(self, seconds: float, phase: float, turn: np.ndarray) -> None:
        t0, t1 = BUD_TIMES
        fill = (seconds - t0) / (t1 - t0) * 1.2
        if fill <= 0:
            return
        matrix, origin = self.bud.placement(phase, turn, self.pivot)
        light = 1 + GLOW_BREATH * math.sin(phase + self.bud.offset)
        paint = self.bud_paint * light
        if fill < 1.5:
            paint = paint * (smoothstep(self.bud.s, self.bud.s + 0.12, fill) + FILL_HEAD * np.exp(-((fill - self.bud.s - 0.06) / 0.06) ** 2))[:, None]
        self._splat(self.bud.pos @ matrix + origin, paint, PETAL_M)

    # Opaque parts of a lily: project the points, shade them, and keep only the
    # front-most point per cell. Returns cells, colours, materials and alphas.
    def _anthers(self, lily: Lily, scale, matrix, origin, fade: float):
        pos = (lily.anther_pos * scale) @ matrix + origin
        normal = lily.anther_nrm @ matrix
        cell, ok = self._cells(pos)
        # Simple diffuse (Lambert) shading with some ambient light.
        shade = 0.25 + 0.75 * np.clip(normal @ LIGHT_DIR, 0, 1)
        dark, bright = lily.anther_colors
        kind = lily.anther_kind
        # Stigma: pale and shaded; filament/pistil centre lines: flat colour;
        # anthers (the default): dark -> bright by shading.
        color = np.select([(kind == STIGMA_M)[:, None], (kind == FILAMENT_M)[:, None], (kind == PISTIL_M)[:, None]],
                          [rgb(STIGMA_COLOR) * (0.55 + 0.45 * shade)[:, None], rgb(FILAMENT_COLOR), rgb(PISTIL_COLOR)],
                          mix(dark, bright, shade))
        # Sort by cell, then depth: the last point of each cell's run has the
        # largest z, i.e. is nearest the viewer (a per-cell z-buffer).
        order = np.lexsort((pos[ok, 2], cell[ok]))
        cell, color, part = cell[ok][order], color[ok][order], lily.anther_kind[ok][order]
        last = np.flatnonzero(np.append(cell[1:] != cell[:-1], True))
        # Points per cell -> coverage, so sparsely hit cells (edges) blend softer.
        count = np.diff(np.append(-1, last))
        cover = np.clip(count / max(1.0, float(np.percentile(count, 70))), 0.3, 1.0)
        soft = (part[last] == ANTHER_M) | (part[last] == STIGMA_M)
        alpha = fade * np.where(soft, ANTHER_BLEND * cover, 1.0)
        return cell[last], color[last], part[last], alpha.astype(np.float32)

    # Twinkling stars on petal points. Twinkle rates are whole multiples of the
    # loop phase, so they stay in the loop; each fades in at its start time.
    def _sparkle(self, color, kind, sparks, seconds: float, phase: float) -> None:
        for pos, chosen in sparks:
            twinkle = smoothstep(0.6, 1.0, 0.5 + 0.5 * np.sin(self.spark_rate[chosen] * phase + self.spark_offset[chosen]))
            twinkle = twinkle * smoothstep(self.spark_start[chosen], self.spark_start[chosen] + 0.3, seconds)
            self._star(color, kind, pos, twinkle)

    # Free-floating glitter: twinkles like the sparkles and drifts in a small loop.
    def _glitter(self, color, kind, seconds: float, phase: float) -> None:
        twinkle = smoothstep(0.55, 1.0, 0.5 + 0.5 * np.sin(self.glitter_rate * phase + self.glitter_offset))
        twinkle = twinkle * smoothstep(self.glitter_start, self.glitter_start + 0.3, seconds)
        # x/y drift only; 0 * offset is just zeros of the right shape for z.
        drift = 0.012 * np.stack([np.sin(phase + self.glitter_offset), np.cos(phase + 2 * self.glitter_offset), 0 * self.glitter_offset], 1)
        self._star(color, kind, self.glitter_pos + drift.astype(np.float32), twinkle)

    # Draw small plus-shaped stars: a centre cell plus arms 1 and 2 cells long
    # that dim by SPARK_ARM per step. A star only brightens cells (per-channel
    # max) and tags them SPARK_M so they get the sparkle ramp and strong glow.
    def _star(self, color, kind, pos, twinkle) -> None:
        cell, ok = self._cells(pos)
        ok &= twinkle > 0.05
        cell, twinkle = cell[ok], twinkle[ok]
        col = cell % self.cols
        row = cell // self.cols
        arms = [(0, 0, 1.0)] + [(dx * reach, dy * reach, SPARK_ARM ** reach) for reach in (1, 2) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        for dx, dy, weight in arms:
            # Skip arm cells off the grid (they would wrap into another row).
            inside = (col + dx >= 0) & (col + dx < self.cols) & (row + dy >= 0) & (row + dy < self.rows)
            target = cell[inside] + dy * self.cols + dx
            spark = rgb(SPARK_COLOR) * (weight * twinkle[inside])[:, None]
            brighter = spark @ LUMA > color[target] @ LUMA
            color[target[brighter]] = np.maximum(color[target[brighter]], spark[brighter])
            kind[target[brighter]] = SPARK_M


# First installed font from the FONT_NAMES list (None -> pygame's default font).
def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


# Turns the scene's cell grid into pixels: one tinted ASCII glyph per cell over
# a blurred neon glow, plus the HUD. Rebuilt whenever the canvas size changes.
class Painter:
    def __init__(self, width: int, height: int):
        self.k = width / WIDTH  # scale relative to the 1080 px base canvas
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(MIN_CHAR_SIZE, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        # A cell is one monospace glyph wide and one line tall; the scene grid
        # is sized from it.
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.scene = Scene(width, height, self.cell_w, self.cell_h)
        # Pixel size of the whole character grid (can be a few px under the canvas).
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self.mask = pygame.Surface(self.grid_size, 0, 32)
        self._build_atlas(font)

    # Pre-render every glyph as a grey cell bitmap. Non-space glyphs get a
    # CELL_FILL base, so the grid reads as tinted tiles with brighter strokes.
    # Stored as packed 0xRRGGBB grey (value * 0x010101) for surfarray.
    def _build_atlas(self, font: pygame.font.Font) -> None:
        chars = sorted(set(" " + "".join(RAMPS)))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(ch, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
            fill = 0.0 if ch == " " else CELL_FILL
            self.atlas[i] = np.rint(255 * (fill + (1 - fill) * ink)).astype(np.uint32) * 0x010101
        # ramps[material] = atlas indices of that material's characters (zero-padded).
        self.ramp_len = np.array([len(r) for r in RAMPS])
        self.ramps = np.zeros((len(RAMPS), self.ramp_len.max()), np.int64)
        for i, ramp in enumerate(RAMPS):
            self.ramps[i, :len(ramp)] = [chars.index(c) for c in ramp]

    # Render the scene at `seconds` and draw it onto the canvas.
    def draw(self, seconds: float) -> pygame.Surface:
        color, kind, emit, bloom, glow = self.scene.render(seconds)
        color = np.clip(color * BRIGHTNESS, 0, 255)
        light = color @ LUMA
        # Brightness picks a character from the cell material's own ramp;
        # near-black cells stay empty.
        level = np.clip(light / 255.0 * CHAR_GAIN, 0, 0.999)
        char = self.ramps[kind, (level * self.ramp_len[kind]).astype(np.int64)]
        char[light < 7] = self.blank
        # Tile the glyph bitmaps into one image. surfarray is indexed [x, y],
        # hence the transposes: (cols, rows, w, h) -> (cols * w, rows * h).
        pixels = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        # Colour the grey glyphs: one pixel per cell, scaled up without
        # smoothing to a flat tile per cell, then multiplied in.
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        # Background, then the glow, then the glyphs with "lighten" (max) blending.
        self.canvas.fill(BACKGROUND)
        self.canvas.blit(self._glow(emit), (0, 0))
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_hud(bloom, min(glow, 1.0), int((char != self.blank).sum()))
        return self.canvas

    # Neon bloom from the per-cell emission: a tight blur at cell resolution plus
    # wider blurs done at half resolution (cheaper), then smooth-scaled to pixels.
    def _glow(self, emit: np.ndarray) -> pygame.Surface:
        emit = emit.astype(np.float32)
        # 2x2 average down-sample (cropped to even size).
        rows, cols = emit.shape[0] // 2 * 2, emit.shape[1] // 2 * 2
        half = emit[:rows, :cols].reshape(rows // 2, 2, cols // 2, 2, 3).mean(axis=(1, 3))
        wide = sum(gain * soft_glow(half, max(1, radius // 2)) for radius, gain in zip(GLOW_RADII[1:], GLOW_GAINS[1:]))
        light = GLOW_GAINS[0] * soft_glow(emit, GLOW_RADII[0])
        # Up-sample the wide glow back to cell resolution by repeating pixels.
        light[:rows, :cols] += np.repeat(np.repeat(wide, 2, axis=0), 2, axis=1)
        image = np.clip(rgb(BACKGROUND) + light, 0, 255).astype(np.uint8).transpose(1, 0, 2)
        return pygame.transform.smoothscale(pygame.surfarray.make_surface(image), self.grid_size)

    # HUD in the bottom-left corner: username, bloom/glow percentages and the
    # number of visible characters, each with a small drop shadow.
    def _draw_hud(self, bloom: float, glow: float, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"bloom {bloom:4.0%}   glow {glow:4.0%}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        shadow = max(1, round(2 * self.k))
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, BACKGROUND), (margin + shadow, top + i * line + shadow))
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


# Writes the intro plus one full loop to an MP4 via imageio/ffmpeg. Frames are
# rendered at a fixed time step, independent of real time.
class Exporter:
    # mode -> (codec, pixel format, extra ffmpeg args). "lossless": RGB with
    # qp 0 (exact, large files); "social": standard H.264/yuv420p at CRF 20 with
    # faststart so it can start playing while it downloads.
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "20", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        # Imported here so imageio is only needed for exporting.
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.index = 0
        # <repo>/video/<script>.mp4 (or <script>_lossless.mp4). Frames go to a
        # .part.mp4 file that is renamed only once the video is complete.
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        # quality=None leaves quality to ffmpeg_params; macro_block_size=2 stops
        # imageio from resizing frames to multiples of 16 (sizes are already even).
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    # Render and write the next frame; returns True once the last frame is
    # written and the file has been finalised.
    def step(self, painter: Painter) -> bool:
        canvas = painter.draw(self.index / FPS)
        # surfarray gives (x, y, rgb); video frames are (y, x, rgb).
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


# Create an Exporter, or print a hint (in Turkish: how to install imageio /
# "could not start recording") and return None if that fails.
def start_export(mode: str) -> Exporter | None:
    try:
        return Exporter(mode)
    except ImportError:
        print('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        print(f"Kayıt başlatılamadı: {err}")
    return None


# Resizable window that fits within ~95% x 88% of the desktop.
def open_window(width: int, height: int) -> pygame.Surface:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


# Largest canvas size with the original aspect ratio that fits in the window.
def fit_size(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(160, round(width * fit)), max(284, round(height * fit))


# Show the canvas centred (letterboxed) in the window.
def present(window: pygame.Surface, canvas: pygame.Surface, size: tuple[int, int]) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(BACKGROUND)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


# Live preview loop. Preview is rendered at window size; recording (S /
# Shift+S) renders full-size frames one at a time, so it runs slower than
# real time but every frame is exact. Caption texts are Turkish: "kayıt" =
# recording, "kaydedildi" = saved, "iptal edildi" = cancelled.
def run_interactive(width: int, height: int) -> None:
    window = open_window(width, height)
    title = Path(__file__).name
    pygame.display.set_caption(title)
    painter = Painter(*fit_size(window, width, height))
    export_painter: Painter | None = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    exporter: Exporter | None = None
    clock.tick()  # so the setup time above is not counted as the first frame's dt

    while True:
        for event in pygame.event.get():
            # Esc cancels a running recording; otherwise it (or closing the window) quits.
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - kayıt iptal edildi")
            # Other keys are ignored while recording.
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
        # Recording: one full-size frame per loop iteration, shown scaled down.
        if exporter:
            export_painter = export_painter or Painter(width, height)
            done = exporter.step(export_painter)
            pygame.display.set_caption(f"{title} - kayıt {exporter.index}/{exporter.total}")
            if done:
                print(f"Kaydedildi: {exporter.path}")
                pygame.display.set_caption(f"{title} - kaydedildi: {exporter.path.name}")
                exporter = None
            present(window, export_painter.canvas, size)
            clock.tick()
            continue

        # Cap dt so a stall (e.g. dragging the window) doesn't jump the animation.
        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        if not paused:
            seconds += dt
        # The window was resized: rebuild the painter (font, grid, scene) at the new size.
        if painter.size != size:
            painter = Painter(*size)
        present(window, painter.draw(seconds), size)


# Headless export (--export): a hidden 1x1 window gives pygame a display
# without showing anything. Prints "kare i/n" (frame i/n) progress; on any
# error or Ctrl+C the partial file is deleted.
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


# Command line. Turkish texts: description = "Pink lilies glowing like glass in
# smoke"; --scale = "canvas scale (2 = 4K)"; --export = "record the full loop
# and exit"; error = "--scale must be between 0.2 and 4".
def main() -> None:
    parser = argparse.ArgumentParser(description="Duman içinde camdan ışıyan pembe lilyumlar")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    # Round to even dimensions (required by H.264 / yuv420p).
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    # Avoid Windows display scaling blurring the window on high-DPI screens.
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
