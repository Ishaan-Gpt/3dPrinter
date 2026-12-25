#!/usr/bin/env python3
"""Saath: an original wedding-couple figurine under a marigold arch.

Units are millimetres, Z is up and the couple face -Y.

    pip install -r requirements.txt
    python build.py                                    # the default couple
    python build.py --names "Asha & Rohan"             # your names on the plaque
    python build.py --headwear cap --no-beard          # turban, cap or hair
"""
import argparse
import base64
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import CrossSection, Manifold, OpType
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage import measure

from sculpt import ball, both, chain, either, ell, limb, skin, smax, smin, solid, stroke, turn

# In priority order: where two colours overlap, the earlier one keeps the volume.
COLOURS = {
    "white": "#fbf8f2", "iris": "#4a2714", "lips": "#b8364a", "gold": "#d9a441", "hair": "#1f1512",
    "blossom": "#f3a3bd", "orange": "#f08a1c", "yellow": "#f7c531", "leaf": "#3f8a4a",
    "dress": "#b5175c", "veil": "#0e7a62", "ivory": "#f1e6cf", "skin": "#c98a5e", "wood": "#5b2f22",
}
jobs = []  # (colour, option, function, placement)


def add(colour, f, lo, hi, h=0.4, option=None, place=None):
    jobs.append((colour, option, lambda: solid(f, lo, hi, h), place))


def add_solid(colour, make, option=None):
    jobs.append((colour, option, make, None))


def profile(zs, rs):
    table = np.linspace(zs[0], zs[-1], 200)
    vals = PchipInterpolator(zs, rs)(table)
    return lambda z: np.interp(z, table, vals)


def loft(p, cx, a, b, ripple=0.0, cy=0.0):
    A, B = a(p[2]) + ripple, b(p[2]) + ripple
    return (np.sqrt(((p[0] - cx) / A) ** 2 + ((p[1] - cy) / B) ** 2) - 1) * np.minimum(A, B)


# --------------------------------------------------------------------- heads
def head(p, her):
    """Head in its own frame: origin mid-face, looking down -Y."""
    x, y, z = p
    m = (np.abs(x), y, z)
    d = ell(p, (0, 1.6, 3.2), (12.5, 13.2, 12.4))
    if her:
        d = smin(d, ell(p, (0, -1.4, -5.2), (9.6, 10.4, 9.0)), 5)
        d = smin(d, ball(p, (0, -7.6, -11.6), 2.7), 4)
        d = smin(d, ball(m, (5.6, -7.6, -3.8), 4.2), 3)
    else:
        d = smin(d, ell(p, (0, -1.0, -5.8), (10.5, 10.6, 9.6)), 5)
        d = smin(d, ell(p, (0, -7.2, -12.0), (4.6, 3.6, 3.4)), 3.5)
        d = smin(d, ball(m, (6.0, -7.4, -4.0), 4.2), 3)
    d = smax(d, -ell(m, (4.9, -15.0, 0.9), (4.0, 3.3, 2.7)), 2.2)
    big = 0.84 if her else 1.0
    d = smin(d, limb(p, (0, -11.6, 1.6), (0, -13.6, -2.9), 0.9 * big, 1.75 * big), 1.6)
    d = smin(d, ball(m, (1.55 * big, -12.7, -3.3), 1.05 * big), 0.9)
    ear = smax(ell(m, (12.4, 1.2, -1.4), (1.9, 2.9, 4.0)), -ell(m, (14.4, 0.4, -1.2), (1.3, 1.7, 2.5)), 0.6)
    return smin(d, ear, 1.0)


def face(place, her):
    """Paint the features on as thin inlays that follow the head's surface."""
    box = ((-9, -17, -13), (9, -5, 9))
    H = lambda p: head(p, her)

    def inlay(colour, region, proud, option=None):
        add(colour, lambda p: skin(H(p), -1.1, proud, region(np.abs(p[0]), p[2], p[0]), p[1] + 5), *box, 0.26, option, place)

    cx, cz, w, h = (4.9, 0.8, 3.15, 2.35) if her else (4.9, 0.8, 2.95, 1.95)
    R = (w * w + h * h) / (2 * h)
    almond = lambda x, z: np.maximum(np.hypot(x - cx, z - cz + (R - h)), np.hypot(x - cx, z - cz - (R - h) * 0.82)) - R
    inlay("white", lambda x, z, s: both(almond(x, z), 1.72 - np.hypot(x - cx + 0.15, z - cz)), 0.12)
    inlay("iris", lambda x, z, s: both(almond(x, z), np.hypot(x - cx + 0.15, z - cz) - 1.75, 0.5 - np.hypot(s - np.sign(s) * (cx - 0.15) + 0.55, z - cz - 0.65)), 0.2)
    inlay("white", lambda x, z, s: np.hypot(s - np.sign(s) * (cx - 0.15) + 0.55, z - cz - 0.65) - 0.5, 0.24)
    lid = [(cx - w - 0.1, cz - 0.1), (cx - 1.7, cz + h * 0.74), (cx, cz + h + 0.08), (cx + 1.7, cz + h * 0.76), (cx + w + (0.95 if her else 0.2), cz + (0.55 if her else 0.1))]
    inlay("hair", lambda x, z, s: stroke(x, z, lid, 0.24, 0.48 if her else 0.3), 0.36)
    brow = ([(2.2, 5.0), (4.4, 5.75), (6.6, 5.4), (8.4, 4.1)], 0.36, 0.18) if her else ([(2.1, 4.9), (4.4, 5.45), (6.8, 5.1), (8.6, 3.9)], 0.62, 0.32)
    inlay("hair", lambda x, z, s: stroke(x, z, *brow), 0.42)

    # An open smile: a crescent of teeth inside a rim of lip.
    mz, mw = (-6.8, 3.4) if her else (-7.0, 3.6)
    up, low = 0.75 / mw ** 2, 2.35 / mw ** 2
    smile = lambda x, z: 0.8 * np.maximum(z - (mz + 0.35 + up * x * x), (mz - 1.25 + low * x * x) - z)
    bow = lambda x: 0.28 * np.exp(-((x - 0.9) / 0.8) ** 2) if her else 0
    inlay("white", lambda x, z, s: smile(x, z) + 0.05, 0.08)
    inlay("lips", lambda x, z, s: both(smile(x, z) - (0.58 if her else 0.4) - bow(x), -smile(x, z) - 0.05, x - mw - 0.3), 0.42 if her else 0.28)


def his_head(place):
    H = lambda p: head(p, False)
    add("skin", H, (-15, -16, -17), (15, 16, 17), 0.32, None, place)
    face(place, False)

    round_ = lambda p: np.degrees(np.arctan2(np.abs(p[0]), -p[1]))
    strands = lambda p: 0.14 * np.sin(2.6 * p[0] + 1.1 * np.sin(p[2])) * np.cos(0.7 * p[2])

    def beard(p):
        a, x = round_(p), np.abs(p[0])
        line = np.interp(a, [0, 20, 30, 40, 55, 68, 76, 84], [-9.9, -9.7, -8.0, -6.6, -5.4, -2.8, 2.5, 7.0])
        jaw = both((p[2] - line) * 0.75, (a - np.interp(p[2], [-13, -9, -5, -1], [106, 96, 84, 80])) * 0.2)
        tache = stroke(x, p[2], [(0, -4.95), (2.6, -5.0), (5.0, -6.3), (5.9, -9.2)], 0.62, 0.95)
        return skin(H(p) + strands(p), -1.0, 0.85, either(jaw, both(tache, p[1] + 3)))
    add("hair", beard, (-14, -16, -18), (14, 4, 7), 0.3, "beard", place)

    def nape(p):
        side = both(5.0 - p[1] - 0.12 * np.maximum(p[2], 0), -8.5 - p[2])
        burn = both(np.abs(p[1] + 3.0) - 1.4, 0.5 - p[2], 8 - np.abs(p[0]))
        over = both(3.4 - p[2], -3.5 - p[1], 8 - np.abs(p[0]))
        return skin(H(p) + strands(p), -1.0, 0.65, either(side, burn, over), p[2] - 10)
    add("hair", nape, (-15, -6, -10), (15, 17, 12), 0.32, None, place)

    # Turban: diagonal wraps crossing over the brow.
    def turban(p):
        x, y, z = p
        d = ell(p, (0, 2.0, 12.6), (15.4, 16.2, 9.4))
        d = smin(d, ell(p, (0, 3.0, 17.0), (11.6, 12.4, 7.0)), 4)
        u = z + 0.62 * np.abs(x) - 0.25 * y
        return d - 0.85 * np.abs(np.sin(u * 0.72)) ** 0.7 + 0.4
    add("dress", turban, (-18, -18, 1), (18, 21, 27), 0.36, "turban", place)
    tail = lambda p: both(limb(p, (4, 16.5, 12), (6.5, 14.5, -20), 4.6, 5.6), np.abs(p[1] - 15.6 + 0.05 * (12 - p[2])) - 1.0 - 0.45 * np.cos(1.7 * p[0]))
    add("dress", tail, (-3, 10, -27), (14, 21, 15), 0.4, "turban", place)
    add("gold", lambda p: both(tail(p) - 0.25, np.abs(p[2] + 21.5) - 1.1), (-3, 10, -27), (14, 21, -18), 0.36, "turban", place)
    edge = lambda p: skin(turban(p), -0.8, 0.45, np.abs(p[2] + 0.62 * np.abs(p[0]) - 0.25 * p[1] - 13.4) - 0.65, p[1] + 1)
    add("gold", edge, (-18, -18, 1), (18, 0, 27), 0.32, "turban", place)

    def kalgi(p):
        q = turn(p, (0, -14.4, 15.8), 14, 0)
        plume = None
        for lean, size in ((-24, 4.4), (0, 6.0), (24, 4.4)):
            e = turn(q, (0, 0, 0), lean, 1)
            leaf = ell(e, (0, 0, size + 0.6), (1.75 * size / 6 + 0.35, 1.0, size))
            plume = leaf if plume is None else np.minimum(plume, leaf)
        return either(plume, ell(q, (0, -0.4, 0), (2.9, 1.5, 3.3)))
    add("gold", kalgi, (-7, -20, 10), (7, -8, 30), 0.3, "turban", place)
    add("veil", lambda p: ell(p, (0, -16.0, 15.6), (1.6, 1.1, 2.0)), (-3, -18, 12), (3, -14, 19), 0.26, "turban", place)

    # A short embroidered cap, as an alternative.
    def cap(p):
        r = np.hypot(p[0] / 13.6, (p[1] - 1.8) / 14.2)
        return smax((r - 1 + 0.010 * (p[2] - 6)) * 13.6, smax(p[2] - 16.4 + 0.012 * (p[0] ** 2 + p[1] ** 2) * 0.5, 6.4 + 0.05 * p[1] - p[2], 0.6), 1.6)
    add("ivory", cap, (-16, -15, 3), (16, 18, 19), 0.34, "cap", place)

    def capwork(p):
        a = np.arctan2(p[0], -(p[1] - 1.8))
        k = (a * 26 / (2 * np.pi) + 0.5) % 1 - 0.5
        dots = np.hypot(k * 3.3, p[2] - 9.6 - 0.05 * -p[1]) - 0.85
        return skin(cap(p), -0.8, 0.35, either(dots, np.abs(p[2] - 7.5 + 0.05 * p[1]) - 0.35, np.abs(p[2] - 11.7 + 0.05 * p[1]) - 0.3))
    add("gold", capwork, (-16, -15, 5), (16, 18, 14), 0.3, "cap", place)

    # Or a side-parted head of hair.
    def crop(p):
        x, y, z = p
        d = ell(p, (0, 2.6, 5.6), (13.7, 14.3, 11.8))
        d = smin(d, ell(p, (1.5, -5.5, 13.2), (9.6, 7.2, 4.8)), 4)
        comb = 0.32 * np.sin(1.9 * (x + 0.35 * y + 0.12 * (x - 4) ** 2 * 0.25)) * np.clip(z / 6, 0, 1)
        hairline = 8.3 - 0.028 * x * x + 0.35 * (y + 12)
        return smax(d - comb, hairline - z, 1.2)
    add("hair", crop, (-16, -15, -2), (16, 19, 20), 0.34, "hair", place)


def her_head(place):
    H = lambda p: head(p, True)
    add("skin", H, (-15, -16, -17), (15, 16, 17), 0.32, None, place)
    face(place, True)

    def hair(p):
        x, y, z = p
        ax = np.abs(x)
        d = ell(p, (0, 2.4, 3.4), (13.4, 14.0, 13.2))
        d = d - 0.26 * np.sin(1.5 * (z + 0.055 * ax * ax + 0.5 * y)) * np.clip(ax / 2, 0, 1)
        d = smax(d, 0.9 - ax - 0.35 * (z - 12.5), 0.9) if False else d
        line = 9.4 - 0.030 * ax ** 2 - 0.42 * np.maximum(ax - 8, 0) ** 1.6
        opening = both(line - z, -8.5 - z)
        part = 0.55 - ax
        return smax(smax(d, opening, 1.0), both(part, y + 2) - 0.0, 0.8)
    add("hair", hair, (-15.5, -14, -10), (15.5, 18, 18), 0.32, None, place)

    def veil(p):
        x, y, z = p
        d = ell(p, (0, 3.4, 4.0), (15.2, 15.6, 14.6))
        front = -3.6 - 0.30 * (z - 2) - y
        d = smax(d - 0.3 * np.cos(0.9 * (y + 0.5 * z)) * np.clip(np.abs(x) / 8, 0, 1), front, 1.0)
        return both(d, -13 - z)
    add("veil", veil, (-18, -14, -13), (18, 21, 21), 0.38, None, place)
    rim = lambda p: both(veil(p) - 0.45, np.abs(-3.6 - 0.30 * (p[2] - 2) - p[1] + 1.0) - 1.15)
    add("gold", rim, (-18, -14, -13), (18, 6, 21), 0.32, None, place)

    # Jewellery: a jewel in the parting, bell earrings, nose stud and bindi.
    add("gold", lambda p: either(skin(ell(p, (0, 2.4, 3.4), (13.4, 14.0, 13.2)), -1.2, 0.4, stroke(p[0], p[2], [(0, 8.6), (0, 17)], 0.5), p[1] + 1),
                                 both(np.hypot(p[0], p[2] - 7.4) - 1.7, np.abs(p[1] + 11.6) - 1.3)), (-3, -15, 5), (3, 0, 18), 0.28, None, place)
    add("lips", lambda p: ball(p, (0, -12.7, 7.4), 0.85), (-2, -15, 6), (2, -11, 9), 0.22, None, place)
    add("lips", lambda p: skin(H(p), -1, 0.35, np.hypot(p[0], p[2] - 3.6) - 0.72, p[1] + 5), (-2, -15, 2), (2, -9, 6), 0.22, None, place)
    add("gold", lambda p: ball(p, (1.75, -13.35, -2.9), 0.5), (0, -15, -5), (3, -12, -1), 0.2, None, place)

    def drops(p):
        m = (np.abs(p[0]), p[1], p[2])
        r = np.hypot(m[0] - 13.0, m[1] + 1.6)
        bell = both(r - np.interp(m[2], [-11.4, -10.6, -8.6, -7.4], [2.5, 2.4, 1.5, 0.4]), -11.4 - m[2], m[2] + 7.4)
        return either(ball(m, (12.9, -1.6, -5.6), 1.35), limb(m, (12.9, -1.6, -5.6), (13, -1.6, -8), 0.7), limb(m, (11.6, -0.4, -4.2), (12.9, -1.6, -5.6), 0.9), bell, ball(m, (13, -1.6, -11.9), 0.9))
    add("gold", drops, (-17, -5, -14), (17, 2, -3), 0.3, None, place)


# -------------------------------------------------------------------- bodies
HIM, HER = -17.0, 17.0
COAT = (profile([27, 36, 46, 54, 62, 69, 74, 78, 81], [15.2, 13.8, 12.0, 11.4, 12.6, 13.6, 12.8, 9.2, 5.8]),
        profile([27, 36, 46, 54, 62, 69, 74, 78, 81], [11.8, 10.6, 9.2, 8.7, 9.3, 9.5, 8.8, 7.0, 5.4]))
TORSO = (profile([44, 50, 54, 60, 66, 70, 73, 76], [9.6, 8.9, 8.7, 9.9, 10.7, 10.0, 7.4, 4.4]),
         profile([44, 50, 54, 60, 66, 70, 73, 76], [8.4, 7.6, 7.3, 8.3, 8.4, 7.4, 5.7, 4.2]))
SKIRT = profile([7, 9, 14, 24, 34, 42, 48, 52], [22.0, 21.8, 20.2, 17.0, 13.8, 11.2, 9.5, 9.0])

HIS_OUT = [(-28.4, 0.8, 72.0), (-34.2, -2.0, 58.5), (-25.2, -11.6, 60.2)]
HIS_IN = [(-5.8, 0.8, 72.0), (-2.6, -1.4, 59.0), (-2.4, -7.0, 48.6)]
HER_IN = [(8.0, 0.4, 67.2), (4.6, -2.6, 55.8), (2.0, -7.8, 47.6)]
HER_OUT = [(26.0, 0.4, 67.2), (32.0, -2.4, 55.4), (25.2, -11.6, 55.4)]


def fingers(p, start, end, drop, r, n=4):
    s, e, k = np.array(start, float), np.array(end, float), np.array(drop, float)
    return either(*(limb(p, s + i * k, e + i * k, r, r * 0.86) for i in range(n)))


def him():
    x0 = HIM
    angle = lambda p: np.arctan2(p[0] - x0, -p[1])

    def coat(p):
        flare = np.clip((46 - p[2]) / 19, 0, 1)
        d = loft(p, x0, *COAT, 0.8 * flare * np.cos(10 * angle(p)))
        d = both(d, 27 - p[2], p[2] - 80.5)
        slit = both(np.abs(p[0] - x0) - 0.25 - 0.085 * np.maximum(45 - p[2], 0), p[1] + 3, p[2] - 45)
        return smax(d, -slit, 0.6)

    def sleeves(p):
        crease = 0.10 * np.sin(1.25 * p[2] + 0.9 * p[0]) - 0.05
        return either(chain(p, HIS_OUT, (5.3, 4.5, 3.5), 2.5), chain(p, HIS_IN, (5.3, 4.4, 3.4), 2.5)) - crease

    add("ivory", lambda p: smin(coat(p), sleeves(p), 2.2), (-41, -17, 26), (3, 13, 82), 0.42)

    def trim(p):
        x, z = p[0] - x0, p[2]
        front = p[1] + 2
        placket = both(np.abs(np.abs(x) - 1.9) - 0.32, front, 44 - z, z - 79)
        slit = both(np.abs(np.abs(x) - 1.6 - 0.085 * np.maximum(45 - z, 0)) - 0.4, front, z - 45)
        rows, col = np.round(z / 6.2), angle(p) * 12.0
        col = col + 2.9 * (rows % 2)
        k = (col / 5.8 + 0.5) % 1 - 0.5
        sprig = np.abs(k * 5.8) + np.abs(z - rows * 6.2) * 0.72 - 0.95
        sprig = both(sprig, 3.0 - np.abs(x) - 3 * (p[1] > 0), 33 - z, z - 73)
        return skin(coat(p), -0.8, 0.3, either(placket, slit, z - 29.2, sprig))
    add("gold", trim, (-36, -14, 26), (2, 14, 80), 0.3)
    add("gold", lambda p: either(*(ball(p, (x0, -float(COAT[1](z)) - 0.1, z), 1.05) for z in np.arange(49, 78, 4.7))), (-19, -12, 47), (-15, -4, 79), 0.26)

    def cuff(p):
        d = sleeves(p)
        u = [np.subtract(a[2], a[1]) / np.linalg.norm(np.subtract(a[2], a[1])) for a in (HIS_OUT, HIS_IN)]
        near = [np.abs(sum((q - c) * k for q, c, k in zip(p, a[2], v)) - 0.6) - 1.5 for a, v in zip((HIS_OUT, HIS_IN), u)]
        lump = [ball(p, a[2], 6) for a in (HIS_OUT, HIS_IN)]
        return skin(d, -0.9, 0.45, either(both(near[0], lump[0]), both(near[1], lump[1])))
    add("gold", cuff, (-32, -18, 42), (4, 0, 67), 0.32)

    collar = lambda p: both(np.hypot(p[0] - x0, p[1]) - 6.5, 5.1 - np.hypot(p[0] - x0, p[1]), 78 - p[2], p[2] - 84.2)
    notch = lambda p: both(np.abs(p[0] - x0) - 0.5 - 0.35 * np.maximum(p[2] - 80, 0), p[1])
    add("ivory", lambda p: both(collar(p), -notch(p)), (-25, -8, 77), (-9, 8, 86), 0.34)
    add("gold", lambda p: both(collar(p) - 0.3, 83.0 - p[2], -notch(p) - 0.2), (-25, -8, 82), (-9, 8, 86), 0.3)
    add("skin", lambda p: limb(p, (x0, 0, 76), (x0 + 0.8, -0.8, 92), 5.3), (-24, -8, 70), (-9, 8, 95), 0.4)

    # Stole over one shoulder, held at the chest.
    xs = lambda z: x0 - 6.4 - 0.5 * np.clip((z - 50) / 20, 0, 1)
    drape = lambda p: loft(p, x0, *COAT) - 0.3 * np.cos(2.6 * (p[0] - xs(p[2])))
    shoulder = lambda p: smin(drape(p), limb(p, HIS_OUT[0], (x0 - 5, 0.8, 74.5), 5.4), 2)
    strip = lambda p, w: both(np.abs(p[0] - xs(p[2])) - w, 32.5 - p[2])
    add("dress", lambda p: skin(shoulder(p), -0.7, 1.5, strip(p, 4.5)), (-32, -16, 31), (-15, 16, 84), 0.38)
    add("gold", lambda p: skin(shoulder(p), -0.5, 1.8, strip(p, 4.75), either(4.0 - np.abs(p[0] - xs(p[2])), p[2] - 35.4, np.abs(p[2] - 37.6) - 0.5)), (-32, -16, 31), (-15, 16, 84), 0.32)

    # Trousers gathered at the ankle, and curled shoes.
    def legs(p):
        m = (np.abs(p[0] - x0), p[1], p[2])
        ruche = 0.32 * np.sin(2.1 * p[2] + 0.6 * p[1]) * np.clip((27 - p[2]) / 8, 0, 1)
        return chain(m, [(5.4, 0.6, 38), (5.8, 0, 23), (5.6, 0.8, 12)], (5.6, 4.6, 3.6), 3) - ruche
    add("dress", legs, (-29, -7, 8), (-5, 8, 40), 0.38)

    def shoes(p):
        m = turn((np.abs(p[0] - x0), p[1], p[2]), (5.8, 0, 0), 10, 2)
        d = smin(ell(m, (0, -3.2, 10.4), (3.9, 7.6, 3.4)), ell(m, (0, 1.8, 11), (3.8, 4.2, 4)), 2)
        d = smin(d, chain(m, [(0, -8.6, 10), (0, -12.2, 11.2), (0, -12.6, 13.6)], (2.2, 1.2, 0.75), 1), 1.5)
        return both(d, 7.4 - p[2])
    add("gold", shoes, (-31, -16, 7), (-3, 8, 16), 0.34)


def her():
    x0 = HER
    angle = lambda p: np.arctan2(p[0] - x0, -p[1])

    def skirt(p):
        deep = np.clip((50 - p[2]) / 42, 0, 1) ** 0.8
        pleat = 1.7 * deep * (np.abs(np.cos(9.5 * angle(p) + 0.25 * np.sin(p[2] * 0.12))) ** 0.8 - 0.6)
        d = loft(p, x0, SKIRT, lambda z: SKIRT(z) * 0.93, pleat)
        return both(d, 7.4 - p[2], p[2] - 51)
    add("dress", skirt, (-8, -24, 7), (42, 24, 52), 0.42)

    def border(p):
        z = p[2]
        a = angle(p) * 20 / 6.0
        k = (a + 0.5) % 1 - 0.5
        leafy = np.hypot(k * 6.0, (z - 17.4) * 0.8) - 1.5
        rows = np.round((z - 26) / 6.5)
        g = SKIRT(z) * angle(p)
        j = (g / 6.4 + 0.5 * (rows % 2) + 0.5) % 1 - 0.5
        dots = both(np.hypot(j * 6.4, z - 26 - rows * 6.5) - 0.85, 23 - z, z - 45)
        return skin(skirt(p), -0.8, 0.4, either(np.abs(z - 9.6) - 1.5, np.abs(z - 13.2) - 0.5, leafy, np.abs(z - 21.4) - 0.45, dots))
    add("gold", border, (-8, -24, 7), (42, 24, 47), 0.32)
    add("gold", lambda p: both(loft(p, x0, *TORSO) - 1.1, np.abs(p[2] - 49.6) - 1.7), (5, -12, 46), (29, 12, 53), 0.34)
    add("veil", lambda p: ell(p, (x0, -8.9, 49.6), (1.8, 1.0, 1.4)), (14, -11, 47), (20, -7, 52), 0.26)

    def torso(p):
        d = both(loft(p, x0, *TORSO), 45 - p[2], p[2] - 75.5)
        m = (np.abs(p[0] - x0), p[1], p[2])
        return smin(d, ell(m, (4.2, -5.4, 62.2), (4.4, 4.4, 4.6)), 3)
    arms = lambda p: either(chain(p, HER_IN, (4.0, 3.2, 2.45), 2), chain(p, HER_OUT, (4.0, 3.2, 2.45), 2))
    add("skin", lambda p: smin(smin(torso(p), arms(p), 1.8), limb(p, (x0, 0.2, 70), (x0 - 0.6, -0.6, 84), 3.9), 2.2), (-3, -16, 44), (37, 11, 88), 0.38)

    def blouse(p):
        d = smin(torso(p), arms(p), 1.8)
        neck = p[2] - np.where(p[1] < 0, 67.2 + 0.10 * (p[0] - x0) ** 2, 72.0)
        body = both(neck * 0.8, 53.6 - p[2], np.abs(p[0] - x0) - 12)
        arm = both(60.6 - p[2], p[2] - 73, 8.5 - np.abs(p[0] - x0))
        return d, either(body, arm)

    def cloth(p):
        d, region = blouse(p)
        return skin(d, -0.9, 0.6, region)
    add("dress", cloth, (2, -13, 52), (33, 11, 75), 0.34)

    def piping(p):
        d, region = blouse(p)
        return skin(d, -0.7, 0.85, region, either(-region - 0.9, np.abs(p[2] - 61.3) - 0.8 + 20 * (np.abs(p[0] - x0) < 9.4)))
    add("gold", piping, (2, -13, 52), (33, 11, 75), 0.3)

    # Necklaces, bangles.
    def necklace(p):
        x, z = p[0] - x0, p[2]
        base = smin(torso(p), limb(p, (x0, 0.2, 70), (x0 - 0.6, -0.6, 84), 3.9), 2.2)
        loop = lambda rx, rz: np.abs(np.hypot(x / rx, (z - 73) / rz) - 1) * min(rx, rz)
        a = np.arctan2(x / 6.2, -(z - 73) / 8.4)
        beads = 0.35 * np.cos(a * 16)
        return skin(base, -0.6, 0.75, p[1], z - 74.5, either(loop(6.2, 8.4) - 0.75 - beads, np.hypot(x, z - 63.8) - 1.6))
    add("gold", necklace, (7, -14, 60), (27, 0, 76), 0.28)
    add("gold", lambda p: both(np.hypot(p[0] - x0 + 0.2, p[1] + 0.05) - 4.75, np.abs(p[2] - 76.6) - 1.0 - 0.3 * np.cos(9 * angle(p))), (10, -6, 74), (23, 6, 79), 0.28)
    add("lips", lambda p: ball(p, (x0, -9.35, 63.8), 0.8), (15, -11, 62), (19, -8, 66), 0.22)

    def bangles(p):
        out = []
        for a in (HER_IN, HER_OUT):
            v = np.subtract(a[2], a[1]) / np.linalg.norm(np.subtract(a[2], a[1]))
            t = sum((q - c) * k for q, c, k in zip(p, a[2], v))
            r = np.sqrt(np.maximum(sum((q - c) ** 2 for q, c in zip(p, a[2])) - t * t, 0))
            out.append((t, r))
        return out
    ring = lambda p, at, w: either(*(both(np.abs(t - at) - w, r - 3.35, r - 6 + 0 * t) for t, r in bangles(p)))
    add("gold", lambda p: either(ring(p, -4.6, 0.55), ring(p, -0.4, 0.55)), (-4, -18, 40), (34, 0, 62), 0.28)
    add("dress", lambda p: either(ring(p, -3.2, 0.5), ring(p, -1.8, 0.5)), (-4, -18, 40), (34, 0, 62), 0.28)

    # The veil falls down her back, and one end comes forward over the shoulder.
    def fall(p):
        x, y, z = p[0] - x0, p[1], p[2]
        t = np.clip((92 - z) / 72, 0, 1)
        half = 12.6 + 4.5 * t
        mid = 12.5 - 4.2 * np.exp(-((z - 66) / 13) ** 2) + 9.0 * np.clip((52 - z) / 34, 0, 1) - 0.022 * x * x
        d = np.abs(y - mid + 0.6 * np.cos(1.15 * x)) - 1.5
        return smax(smax(d, np.abs(x) - half, 1.2), both(20 - z, z - 92) if False else np.maximum(20 - z, z - 92), 0.8)
    backing = lambda p: both(limb(p, (x0, 5.0, 86), (x0, 6.0, 64), 7.5, 6.0), 3 - p[1])
    add("veil", lambda p: either(smin(fall(p), backing(p), 2.5)), (-2, -1, 19), (36, 27, 94), 0.42)
    add("gold", lambda p: both(fall(p) - 0.35, either(p[2] - 23.2, 11.4 + 4.5 * np.clip((92 - p[2]) / 72, 0, 1) - np.abs(p[0] - x0)), p[2] - 80), (-2, -1, 19), (36, 27, 82), 0.36)
    xs = x0 + 6.4
    over = lambda p: smin(loft(p, x0, *TORSO) - 0.6, limb(p, HER_OUT[0], (x0 + 5, 0.4, 69), 4.3), 2) - 0.28 * np.cos(2.7 * (p[0] - xs))
    m_over = lambda p: smin(over(p), ell(p, (x0 + 4.2, -5.4, 62.2), (4.9, 5.0, 5.1)), 2)
    band = lambda p, w: both(np.abs(p[0] - xs) - w, 40 - p[2])
    add("veil", lambda p: skin(either(m_over(p), both(loft(p, x0, SKIRT, SKIRT) - 1.0, p[2] - 52)), -0.8, 1.2, band(p, 3.5)), (18, -17, 39), (29, 14, 78), 0.34)
    add("gold", lambda p: skin(either(m_over(p), both(loft(p, x0, SKIRT, SKIRT) - 1.0, p[2] - 52)), -0.6, 1.5, band(p, 3.75), either(3.0 - np.abs(p[0] - xs), p[2] - 42.4)), (18, -17, 39), (29, 14, 78), 0.3)

    # A braid over the near shoulder, tied with marigolds.
    path = np.array([(9.6, 3.0, 78), (8.4, -4.4, 74), (9.6, -9.6, 68), (10.6, -11.6, 61), (10.8, -11.4, 54)], float)
    s = np.linspace(0, 1, 15)
    line = np.c_[tuple(PchipInterpolator(np.linspace(0, 1, 5), path[:, i])(s) for i in range(3))]
    def braid(p):
        d = [ell(turn(p, c, 28 if i % 2 else -28, 1), (0, 0, 0), (2.6 - 0.05 * i, 1.9, 2.0)) for i, c in enumerate(line)]
        out = d[0]
        for e in d[1:]:
            out = smin(out, e, 0.5)
        return either(out, limb(p, line[-1], (10.6, -11.2, 48.5), 1.7, 0.7))
    add("hair", braid, (3, -15, 46), (15, 8, 83), 0.3)
    add("gold", lambda p: ell(p, line[-1] - [0, 0, 1.4], (2.3, 2.1, 1.1)), (7, -15, 50), (14, -8, 55), 0.26)
    add("gold", lambda p: both(ell((np.abs(p[0] - x0), p[1], p[2]), (4.6, -20.6, 8.6), (2.9, 4.0, 2.6)), 7.4 - p[2]), (8, -26, 7), (26, -15, 13), 0.32)


def hands():
    """Clasped hands in the middle, his on the stole, hers round a lotus."""
    def clasp(p):
        his = smin(ell(p, (-2.2, -8.6, 45.0), (2.5, 2.3, 3.3)), limb(p, HIS_IN[2], (-2.2, -8.4, 45.5), 2.3), 1.2)
        hers = smin(ell(p, (0.7, -8.9, 44.6), (2.2, 2.1, 3.0)), limb(p, HER_IN[2], (0.8, -8.8, 45), 2.0), 1.2)
        d = smin(his, hers, 0.35)
        d = smin(d, fingers(p, (-1.9, -10.8, 46.9), (2.3, -10.7, 46.0), (0.05, 0.05, -1.45), 0.92), 0.35)
        return smin(d, limb(p, (0.9, -10.9, 48.2), (-1.8, -11.6, 47.9), 0.85), 0.4)
    add("skin", clasp, (-7, -15, 39), (6, -4, 52), 0.28)

    def his(p):
        d = smin(ell(p, (-21.6, -12.7, 61.0), (3.3, 2.0, 2.9)), limb(p, HIS_OUT[2], (-22.4, -12.5, 60.8), 2.4), 1.2)
        d = smin(d, fingers(p, (-20.2, -13.7, 63.0), (-17.4, -12.6, 62.8), (0.0, 0.0, -1.5), 0.98), 0.4)
        return smin(d, limb(p, (-21.8, -13.6, 63.4), (-20.0, -13.3, 65.4), 1.05, 0.9), 0.5)
    add("skin", his, (-30, -18, 55), (-14, -7, 69), 0.28)

    def hers(p):
        d = smin(ell(p, (21.6, -12.8, 56.2), (2.9, 1.9, 2.6)), limb(p, HER_OUT[2], (22.4, -12.5, 56), 2.0), 1.2)
        d = smin(d, fingers(p, (20.6, -14.4, 57.8), (18.2, -14.6, 57.6), (0.0, 0.0, -1.3), 0.85), 0.4)
        return smin(d, limb(p, (21.6, -13.2, 58.2), (19.4, -12.4, 59.6), 0.9, 0.8), 0.5)
    add("skin", hers, (15, -18, 51), (29, -7, 62), 0.28)

    c = np.array([18.9, -13.6, 60.4])
    add("leaf", lambda p: either(limb(p, c - [0, 0, 9.5], c + [0, 0, 1], 0.95), ell(p, c, (2.3, 2.3, 1.2))), (15, -18, 48), (23, -9, 63), 0.28)
    def lotus(p):
        out = []
        for n, tilt, size, off in ((8, 50, 4.6, 0), (7, 28, 5.0, 0.4), (4, 9, 4.8, 0.2)):
            for k in range(n):
                q = turn(p, tuple(c), np.degrees(2 * np.pi * k / n + off), 2)
                q = turn(q, (0, 0, 0), tilt, 1)
                out.append(ell(q, (0, 0, size), (0.85, 1.75, size)))
        return either(*out)
    add("blossom", lotus, (10, -23, 58), (28, -4, 72), 0.3)
    add("yellow", lambda p: ell(p, c + [0, 0, 5.4], (1.5, 1.5, 2.4)), (16, -17, 61), (22, -10, 70), 0.3)


# ------------------------------------------------------------ arch and plinth
def union(solids):
    return Manifold.batch_boolean(list(solids), OpType.Add)


def turned(x, y, prof, seg=48):
    pts = [(0, prof[0][1])] + list(prof) + [(0, prof[-1][1])]
    return Manifold.revolve(CrossSection([pts]), seg).translate((x, y, 0))


def text_shape(text, height):
    font = ImageFont.load_default(120)
    x0, y0, x1, y1 = font.getbbox(text)
    img = Image.new("L", (int(x1 - x0) + 40, int(y1 - y0) + 40))
    ImageDraw.Draw(img).text((20 - x0, 20 - y0), text, 255, font=font)
    k = height / 86.0
    loops = [np.c_[c[:, 1] - img.width / 2, img.height / 2 - c[:, 0]] * k for c in measure.find_contours(np.asarray(img) / 255.0, 0.5)]
    # Outlines must run anticlockwise and holes clockwise.
    ahead, back = CrossSection([q[:-1] for q in loops]), CrossSection([q[-2::-1] for q in loops])
    return max(ahead, back, key=lambda c: c.area()).simplify(0.02)


def plinth(names):
    a = np.linspace(0, 2 * np.pi, 480, endpoint=False)
    petal = lambda r, d: np.c_[np.cos(a), np.sin(a)] * (r + d * np.abs(np.cos(9 * a)) ** 0.6)[:, None]
    slab = lambda r, d, z0, z1, k=1.0: Manifold.extrude(CrossSection([petal(r, d)]), z1 - z0, 0, 0, (k, k)).translate((0, 2, z0))
    add_solid("wood", lambda: union([slab(56, 4, 0, 4.6), slab(53, 3.6, 4, 8)]))
    add_solid("gold", lambda: slab(54.6, 3.9, 4.6, 5.6) - slab(52, 3.4, 4, 6))

    def rangoli():
        flat = []
        for n, r0, r1, w in ((18, 41, 50, 3.4), (18, 33, 39.5, 2.6)):
            for k in range(n):
                t = np.linspace(0, 1, 14)
                half = w * np.sin(np.pi * t ** 0.8)
                leaf = np.vstack([np.c_[r0 + (r1 - r0) * t, -half], np.c_[r0 + (r1 - r0) * t, half][::-1][1:-1]])
                flat.append((n, CrossSection([leaf]).rotate(360 * (k + 0.5 * (r0 < 40)) / n)))
        return flat
    ring = lambda r, w: CrossSection.circle(r, 160) - CrossSection.circle(r - w, 160)
    up = lambda cs, z=8.45: Manifold.extrude(cs, z - 7.4).translate((0, 2, 7.4))
    add_solid("blossom", lambda: union(up(c) for i, (_, c) in enumerate(rangoli()) if i < 18))
    add_solid("yellow", lambda: union(up(c) for i, (_, c) in enumerate(rangoli()) if i >= 18))
    add_solid("gold", lambda: up(ring(52.2, 0.9)) + up(ring(40.6, 0.8)))

    # The plaque leans on the front of the plinth.
    lean = lambda m: m.rotate((68, 0, 0)).translate((0, -57.6, 4.3))
    words = text_shape(names, 5.0)
    b = words.bounds()
    half = max(17.0, (b[2] - b[0]) / 2 + 5)
    plate = CrossSection.square((2 * half - 5, 9.0), True).offset(0).translate((0, 0)) + CrossSection.circle(4.5, 40).translate((half - 2.5, 0)) + CrossSection.circle(4.5, 40).translate((2.5 - half, 0))
    back = Manifold.batch_hull([lean(Manifold.extrude(plate, 0.2)), Manifold.cube((2 * half - 8, 10, 0.2), True).translate((0, -51, 0.1))])
    add_solid("wood", lambda: back.trim_by_plane((0, 0, 1), 0))
    add_solid("wood", lambda: lean(Manifold.extrude(plate, 1.0)).trim_by_plane((0, 0, 1), 0))
    add_solid("gold", lambda: lean(Manifold.extrude(words, 1.5).translate((0, 0, 0.3)) + Manifold.extrude(plate - plate.offset(-0.7), 1.3).translate((0, 0, 0.2))).trim_by_plane((0, 0, 1), 0))


def marigold(r):
    """A pompom flower: tiers of scalloped petals on a ball."""
    def f(p):
        R = np.sqrt(sum(a * a for a in p)) + 1e-6
        lat, lon = np.arcsin(np.clip(p[2] / R, -1, 1)), np.arctan2(p[1], p[0])
        tier = np.round(lat / 0.42)
        bump = np.cos(lat * np.pi / 0.21) * 0.5 + np.cos(lon * np.maximum(3, np.round(10 * np.cos(tier * 0.42))) + tier * 1.6) * 0.5
        return R - r * (0.93 + 0.12 * bump)
    return solid(f, (-r * 1.15,) * 3, (r * 1.15,) * 3, r * 0.12, 0.07)


def arch():
    X, Y, TOP = 45.0, 27.0, 105.0
    posts = [(5.6, 7.5), (5.6, 11), (4.4, 12.5), (4.4, 14.5), (5.2, 16), (3.4, 19), (2.9, 24), (2.9, 60), (4.0, 61.5), (4.0, 63.5), (2.9, 65), (2.9, TOP - 10), (3.6, TOP - 8), (5.0, TOP - 4.5), (5.0, TOP - 2), (3.8, TOP - 0.5), (3.8, TOP + 2)]
    t = np.linspace(0, 1, 40)
    # An ogee: the sides bow out, then sweep to a point.
    curve = np.c_[X * (1 - t) ** 0.62 * (1 + 0.05 * np.sin(np.pi * t)), np.full(40, Y), TOP + 44 * t ** 0.78 + 7 * np.clip((t - 0.72) / 0.28, 0, 1) ** 2]
    curve = np.vstack([curve[:-1], (curve[-1] * [-1, 1, 1])[None], (curve[-2::-1] * [-1, 1, 1])])

    def frame():
        out = [turned(s * X, Y, posts) for s in (-1, 1)]
        dots = [Manifold.sphere(2.7, 20).translate(tuple(p)) for p in curve]
        out += [Manifold.batch_hull([a, b]) for a, b in zip(dots[:-1], dots[1:])]
        return union(out)
    add_solid("wood", frame)
    apex = curve[:, 2].max()
    add_solid("gold", lambda: union(
        [turned(s * X, Y, [(3.3, z), (4.3, z + 1), (4.3, z + 2), (3.3, z + 3)]) for s in (-1, 1) for z in (26, TOP - 18)]
        + [turned(0, Y, [(2.2, apex), (3.6, apex + 3), (1.6, apex + 5.4), (2.4, apex + 7.4), (0.7, apex + 12)])]
        # A little temple bell on a rod below the point.
        + [turned(0, Y, [(1.0, apex - 16), (1.0, apex)], 20), turned(0, Y, [(5.0, apex - 25), (5.2, apex - 24), (3.7, apex - 21), (3.0, apex - 17), (1.0, apex - 15)]), turned(0, Y, [(1.3, apex - 27.4), (1.6, apex - 26), (0.9, apex - 23)], 20)]))

    # Marigolds strung along the arch and wound down the posts.
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    n = int(seg[-1] // 6.6)
    spots = np.c_[tuple(np.interp((np.arange(n) + 0.5) * seg[-1] / n, seg, curve[:, i]) for i in range(3))] - [0, 2.6, 0]
    flowers = [(p, 4.1, i % 2) for i, p in enumerate(spots) if abs(p[0]) > 2.5]
    for s in (-1, 1):
        for k in range(19):
            a = -np.pi / 2 + s * k * 0.62
            flowers.append((np.array([s * X + 4.0 * np.cos(a), Y + 4.0 * np.sin(a), TOP - 21 - k * 3.15]), 2.9, k % 2))
    kinds = {4.1: marigold(4.1), 2.9: marigold(2.9)}
    rng = np.random.default_rng(3)
    spin = rng.uniform(-50, 50, (len(flowers), 3))
    pick = lambda c: union(kinds[r].rotate(tuple(a)).translate(tuple(p)) for (p, r, k), a in zip(flowers, spin) if k == c)
    add_solid("orange", lambda: pick(0))
    add_solid("yellow", lambda: pick(1))

    def leaves():
        out = []
        for i, p in enumerate(spots):
            for s in (-1, 1):
                pts = [(0, 0, 0), (1.9, 0.5, 4), (-1.9, 0.5, 4), (0, -0.6, 4), (0, 0.4, 8)]
                out.append(Manifold.hull_points(np.array(pts)).rotate((0, s * 62 + 14 * np.sin(i), 0)).translate((p[0], p[1] + 1.2, p[2])))
        return union(out)
    add_solid("leaf", leaves)


# -------------------------------------------------------------------- export
def place(at, scale, yaw, roll):
    return lambda m: m.scale((scale,) * 3).rotate((0, roll, 0)).rotate((0, 0, yaw)).translate(at)


def creased(m, angle=42):
    """Per-corner normals that smooth curves but keep hard edges."""
    mesh = m.to_mesh()
    v, f = np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    f, fn, area = f[area > 1e-9], fn[area > 1e-9], area[area > 1e-9]
    unit = fn / area[:, None]
    corner, owner = f.ravel(), np.repeat(np.arange(len(f)), 3)
    order = np.argsort(corner, kind="stable")
    normals, limit = np.zeros((len(corner), 3)), np.cos(np.radians(angle))
    for group in np.split(order, np.flatnonzero(np.diff(corner[order])) + 1):
        fs = owner[group]
        n = ((unit[fs] @ unit[fs].T > limit) * area[fs]) @ unit[fs]
        normals[group] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    uniq, idx = np.unique(np.round(np.hstack([v[corner], normals]), 3), axis=0, return_inverse=True)
    return uniq[:, :3], uniq[:, 3:], idx.ravel()


def occlusion(m, cell=0.6):
    """Blurred voxel copies of a solid, for soft shading in the viewer."""
    b = np.array(m.bounding_box())
    lo = b[:3] - 6
    nx, ny, nz = ((b[3:] - b[:3] + 12) / cell).astype(int)
    vox = np.zeros((nz, ny, nx), np.float32)
    for k in range(nz):
        img = np.zeros((ny, nx), bool)
        for poly in m.slice(lo[2] + (k + 0.5) * cell).to_polygons():
            layer = Image.new("1", (nx, ny))
            ImageDraw.Draw(layer).polygon([tuple(q) for q in (np.asarray(poly) - lo[:2]) / cell], fill=1)
            img ^= np.asarray(layer)
        vox[k] = img
    fields = [(s, gaussian_filter(vox, s / cell)) for s in (1.1, 4.0)]

    def shade(p, n):
        total = sum(0.5 * map_coordinates(g, ((p + n * s * 1.1 - lo) / cell - 0.5)[:, ::-1].T, order=1) for s, g in fields)
        return np.clip(1.25 - 1.5 * total, 0.2, 1)
    return shade


def write_viewer(static, options, whole, path):
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    rows, tris, fine = [], 0, ("white", "iris", "lips", "skin")
    core = union(static.values())
    shades = {None: occlusion(whole)}
    for option in {o for _, o in options}:
        shades[option] = shades[None] if option in ("turban", "beard") else occlusion(core + union(m for (c, o), m in options.items() if o == option))
    for (colour, option), m in [((c, None), m) for c, m in static.items()] + list(options.items()):
        p, n, idx = creased(m.simplify(0.03 if colour in fine else 0.2 if colour in ("orange", "yellow") else 0.1))
        tris += len(idx) // 3
        rows.append(json.dumps({
            "colour": colour, "option": option,
            "position": b64(np.round(p * 100).astype("<i2")), "normal": b64(np.round(n * 127).astype("i1")),
            "shade": b64(np.round(shades[option](p, n) * 255).astype("u1")), "index": b64(idx.astype("<u4"))}))
    path.write_text("[\n" + ",\n".join(rows) + "\n]\n")
    print(f"viewer {tris} triangles, {path.stat().st_size / 1e6:.1f} MB")


def write_3mf(bodies, path):
    """One object made of coloured, aligned parts."""
    names = list(bodies)
    mats = "".join(f'<base name="{c}" displaycolor="{COLOURS[c].upper()}FF"/>' for c in names)
    objs = []
    for i, c in enumerate(names):
        mesh = bodies[c].to_mesh()
        v = "".join(f'<vertex x="{a:.6f}" y="{b:.6f}" z="{d:.6f}"/>' for a, b, d in np.asarray(mesh.vert_properties)[:, :3].tolist())
        t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{d}"/>' for a, b, d in np.asarray(mesh.tri_verts).tolist())
        objs.append(f'<object id="{i + 2}" name="{c}" type="model" pid="1" pindex="{i}"><mesh><vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>')
    top = len(names) + 2
    parts = "".join(f'<component objectid="{i + 2}"/>' for i in range(len(names)))
    model = ('<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources><basematerials id="1">{mats}</basematerials>{"".join(objs)}<object id="{top}" name="Saath" type="model"><components>{parts}</components></object></resources>'
             f'<build><item objectid="{top}"/></build></model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="r0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", default="Saath", help="text on the plaque")
    ap.add_argument("--headwear", choices=("turban", "cap", "hair"), default="turban")
    ap.add_argument("--beard", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    ap.add_argument("--viewer", type=Path, help="also write the web viewer's model file here")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    his_head(place((HIM + 1.2, -1.6, 98.6), 1.0, 11, 4))
    her_head(place((HER - 1.2, -1.6, 90.4), 0.95, -11, -5))
    him()
    her()
    hands()
    plinth(args.names)
    arch()

    with ThreadPoolExecutor(4) as pool:
        made = list(pool.map(lambda j: j[2](), jobs))
    groups = {}
    for (colour, option, _, put), m in zip(jobs, made):
        groups.setdefault((colour, option), []).append(put(m) if put else m)
    groups = {k: union(v) for k, v in groups.items()}

    chosen = {None, args.headwear} | ({"beard"} if args.beard else set())
    def tile(wanted):
        out, taken = {}, Manifold()
        for c in COLOURS:
            ms = [m for (k, o), m in groups.items() if k == c and o in wanted]
            if ms:
                m = union(ms)
                out[c], taken = m - taken, taken + m
        return out, taken
    bodies, whole = tile(chosen)
    bodies = {c: m.simplify(0.025) for c, m in bodies.items()}
    pieces = sorted(whole.decompose(), key=lambda b: -b.volume())
    for b in pieces[1:]:
        print("  loose body", round(b.volume(), 2), "mm3 at", np.round(b.bounding_box(), 1))
    mesh = pieces[0].simplify(0.025).to_mesh()
    t = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    t.export(args.out / "saath.stl")
    print(f"size {np.round(t.extents, 1)} mm, {len(t.faces)} triangles, watertight={t.is_watertight}, {t.volume / 1000:.0f} cm3, {len(bodies)} colours")
    write_3mf(bodies, args.out / "saath.3mf")
    if args.viewer:
        write_viewer(tile({None})[0], {k: m for k, m in groups.items() if k[1]}, whole, args.viewer)


if __name__ == "__main__":
    main()
