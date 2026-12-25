"""A small signed-distance sculpting kit: soft shapes in numpy, meshed to solids.

A shape is a function of p = (X, Y, Z) returning distance, negative inside.
"""
import numpy as np
from manifold3d import Manifold, Mesh
from skimage import measure


def ell(p, c, r):
    q = [(a - b) / s for a, b, s in zip(p, c, r)]
    k0 = np.sqrt(sum(a * a for a in q))
    k1 = np.sqrt(sum((a / s) ** 2 for a, s in zip(q, r))) + 1e-6
    return k0 * (k0 - 1) / k1


def ball(p, c, r):
    return np.sqrt(sum((a - b) ** 2 for a, b in zip(p, c))) - r


def limb(p, a, b, ra, rb=None):
    """A capsule whose radius runs from ra to rb."""
    rb = ra if rb is None else rb
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(sum((q - o) * e for q, o, e in zip(p, a, d)) / (d @ d), 0, 1)
    return np.sqrt(sum((q - o - t * e) ** 2 for q, o, e in zip(p, a, d))) - (ra + (rb - ra) * t)


def chain(p, pts, radii, k=1.5):
    """Limbs joined end to end with soft bends."""
    out = None
    for a, b, ra, rb in zip(pts[:-1], pts[1:], radii[:-1], radii[1:]):
        d = limb(p, a, b, ra, rb)
        out = d if out is None else smin(out, d, k)
    return out


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def both(*ds):
    return np.maximum.reduce(np.broadcast_arrays(*ds))


def either(*ds):
    return np.minimum.reduce(np.broadcast_arrays(*ds))


def stroke(x, z, pts, w0, w1=None):
    """2D distance to a polyline whose half-width runs from w0 to w1."""
    w1 = w0 if w1 is None else w1
    out, n = None, len(pts) - 1
    for i, ((ax, az), (bx, bz)) in enumerate(zip(pts[:-1], pts[1:])):
        dx, dz = bx - ax, bz - az
        t = np.clip(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0, 1)
        d = np.hypot(x - ax - t * dx, z - az - t * dz) - (w0 + (w1 - w0) * (i + t) / n)
        out = d if out is None else np.minimum(out, d)
    return out


def skin(surface, lo, hi, *region):
    """The layer between two offsets of a surface, limited to a region."""
    return both(lo - surface, surface - hi, *region)


def turn(p, c, deg, axis):
    """Coordinates of p in a frame rotated about c (0 = x, 1 = y, 2 = z)."""
    q = [a - b for a, b in zip(p, c)]
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    s, k = np.sin(np.radians(deg)), np.cos(np.radians(deg))
    q[i], q[j] = k * q[i] + s * q[j], -s * q[i] + k * q[j]
    return tuple(q)


def solid(f, lo, hi, h=0.4, tol=0.012):
    """Mesh a shape inside a box into a watertight solid."""
    axes = [np.arange(a - 2 * h, b + 2.5 * h, h, dtype=np.float32) for a, b in zip(lo, hi)]
    d = np.array(f(np.meshgrid(*axes, indexing="ij")), np.float32) + 1.3e-4
    for ax in range(3):  # close anything that reaches the box
        for end in (0, -1):
            idx = [slice(None)] * 3
            idx[ax] = end
            d[tuple(idx)] = np.maximum(d[tuple(idx)], h * 0.5)
    v, t, _, _ = measure.marching_cubes(d, 0, spacing=(h,) * 3)
    v = (v + [a[0] for a in axes]).astype(np.float32)
    m = Manifold(Mesh(v, t.astype(np.uint32)))
    if m.volume() < 0:
        m = Manifold(Mesh(v, t[:, ::-1].astype(np.uint32)))
    if m.is_empty():
        raise ValueError(f"empty solid: {m.status()}")
    return m.simplify(tol)
