"""Deterministic grain cloud, drifting dust, and 230-neuron synapse web geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

TAU = math.tau


def mulberry32(seed: int) -> Callable[[], float]:
    """Deterministic 32-bit PRNG matching OpenUltron's reference seed layout."""
    state = seed & 0xFFFFFFFF

    def _next() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return _next


def _gauss(rnd: Callable[[], float]) -> float:
    u = max(1e-9, rnd())
    return math.sqrt(-2.0 * math.log(u)) * math.cos(TAU * rnd())


def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


@dataclass(frozen=True, slots=True)
class SynapseWeb:
    """Precomputed 230-neuron nearest-neighbor graph and per-edge pulse metadata."""

    nn: int
    ne: int
    pos: np.ndarray       # (nn, 3) float32
    edges: np.ndarray     # (ne, 2) int32
    off: np.ndarray       # (ne,) float32
    spd: np.ndarray       # (ne,) float32
    rank: np.ndarray      # (ne,) float32
    bend: np.ndarray      # (ne,) float32
    edge_dir: np.ndarray  # (ne,) bool
    seed: np.ndarray      # (nn,) float32
    jit: np.ndarray       # (nn, 3) float32


def make_grains(n_grains: int = 48000) -> np.ndarray:
    """Generate ``(n_grains, 12)`` float32 attribute buffer for the dust cloud."""
    rnd = mulberry32(11)
    out = np.empty((n_grains, 12), dtype=np.float32)
    for i in range(n_grains):
        x, y, z = _gauss(rnd), _gauss(rnd), _gauss(rnd)
        length = math.hypot(x, y, z) or 1.0
        out[i] = (
            x / length,
            y / length,
            z / length,
            (rnd() ** 3) * 0.1,
            (rnd() ** 2) * 0.9 + 0.1,
            rnd() ** 3,
            rnd(),
            rnd(),
            1.0 if i % 2 == 0 else 0.0,
            rnd(),
            _gauss(rnd),
            _gauss(rnd),
        )
    return out


def make_dust(n_dust: int = 2000) -> np.ndarray:
    """Generate ``(n_dust, 12)`` float32 attribute buffer for drifting dust & embers."""
    rnd = mulberry32(13)
    out = np.zeros((n_dust, 12), dtype=np.float32)
    for i in range(n_dust):
        out[i, 0] = math.sqrt(rnd())
        out[i, 1] = math.acos(rnd() * 2.0 - 1.0)
        out[i, 2] = rnd() * TAU
        out[i, 3] = -1.0 if rnd() < 0.5 else 1.0
        out[i, 4] = rnd()
        out[i, 5] = 0.6 + rnd() * 1.1
    return out


def make_web(seed: int = 7) -> SynapseWeb:
    """Build the 230-neuron nearest-neighbor synapse web."""
    rnd = mulberry32(seed)
    nn = 230
    pos = np.empty((nn, 3), dtype=np.float32)
    for i in range(nn):
        r = 0.25 + 0.72 * (rnd() ** 0.6)
        th = math.acos(rnd() * 2.0 - 1.0)
        ph = rnd() * TAU
        pos[i] = (
            r * math.sin(th) * math.cos(ph),
            r * math.cos(th),
            r * math.sin(th) * math.sin(ph),
        )

    seen: set[int] = set()
    edges: list[tuple[int, int]] = []
    for i in range(nn):
        diffs = pos - pos[i]
        dists = np.linalg.norm(diffs, axis=1)
        order = np.argsort(dists)
        added = 0
        for j in order[1:]:
            j_idx = int(j)
            if dists[j_idx] >= 0.45:
                break
            a, b = (i, j_idx) if i < j_idx else (j_idx, i)
            key = a * nn + b
            if key not in seen:
                seen.add(key)
                edges.append((a, b))
            added += 1
            if added >= 3:
                break

    ne = len(edges)
    return SynapseWeb(
        nn=nn,
        ne=ne,
        pos=pos,
        edges=np.array(edges, dtype=np.int32),
        off=np.array([rnd() for _ in range(ne)], dtype=np.float32),
        spd=np.array([1 + int(rnd() * 3) for _ in range(ne)], dtype=np.float32),
        rank=np.array([rnd() for _ in range(ne)], dtype=np.float32),
        bend=np.array([_gauss(rnd) * 0.18 for _ in range(ne)], dtype=np.float32),
        edge_dir=np.array([rnd() >= 0.5 for _ in range(ne)], dtype=bool),
        seed=np.array([rnd() * TAU for _ in range(nn)], dtype=np.float32),
        jit=np.array([[_gauss(rnd), _gauss(rnd), _gauss(rnd)] for _ in range(nn)], dtype=np.float32),
    )


def build_web_points(
    web: SynapseWeb,
    out: np.ndarray,
    *,
    th: float,
    phi: float,
    yaw: float,
    pitch: float,
    pulse: float,
    radius: float,
    center: float,
    size: int,
    amp: float,
    flash: float,
    morph: float,
    ring: float,
    heat: float,
    fire: float,
    scatter: float,
    state_age: float,
) -> int:
    """Compute CPU-projected synapse strands, pulses, and neurons into ``out``."""
    settle = 0.07 * math.exp(-state_age / 0.55) * math.sin(state_age * 7.5)
    k = (
        0.72
        + 0.1 * max(morph, ring)
        + 0.04 * np.sin(12.0 * th + web.seed)
        + 0.05 * amp * np.sin(66.0 * th + web.seed * 2.0)
    )
    x = web.pos[:, 0] * k + 0.035 * np.sin(th * 2.0 + web.seed) + 0.02 * np.sin(th * 5.0 + web.seed * 3.0) + settle * web.jit[:, 0]
    y = web.pos[:, 1] * k + 0.035 * np.sin(th * 3.0 + web.seed * 2.0) + 0.02 * np.cos(th * 4.0 + web.seed) + settle * web.jit[:, 1]
    z = web.pos[:, 2] * k + 0.035 * np.cos(th * 2.0 + web.seed * 1.7) + settle * web.jit[:, 2]

    if morph >= 1e-4:
        ax = math.cos(th * 2.0 + 0.6)
        az = math.sin(th * 2.0 + 0.6)
        d = x * ax + z * az
        fac = 0.5 * morph
        x = x - d * ax * fac
        z = z - d * az * fac
        a = morph * (2.6 * y + 1.1 * np.sin(phi + 1.8 * x))
        ca, sa = np.cos(a), np.sin(a)
        x, z = x * ca + z * sa, -x * sa + z * ca
        b = morph * (1.5 * np.sin(phi + 1.4 * y) + 0.9 * x)
        cb, sb = np.cos(b), np.sin(b)
        x, y = x * cb - y * sb, x * sb + y * cb
        x = x + morph * 0.42 * np.sin(1.3 * y + phi + 0.7 * z)
        y = y + morph * 0.22 * np.sin(1.1 * z - phi + x)
        z = z + morph * 0.42 * np.sin(1.2 * x + phi * 2.0 + 0.5)

    if scatter > 0.001:
        sc = scatter * 0.8 * 0.22
        dx = np.sin(3.1 * y + 1.7 * z + phi) + 0.5 * np.sin(7.3 * z - 5.1 * x + 2.0 * phi)
        dy = np.sin(2.7 * z + 2.3 * x - phi) + 0.5 * np.sin(6.7 * x + 4.3 * y - phi)
        dz = np.sin(3.3 * x + 1.9 * y + 0.5 * phi) + 0.5 * np.sin(5.9 * y - 6.1 * z + phi)
        x, y, z = x + sc * dx, y + sc * dy, z + sc * dz

    cy, sy_ = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x1 = x * cy + z * sy_
    z1 = -x * sy_ + z * cy
    y2 = y * cp - z1 * sp
    z2 = y * sp + z1 * cp
    pp = 3.4 / (3.4 - z2)
    sx = center + x1 * radius * pp
    sy = center + y2 * radius * pp
    dep = np.clip((z2 + 1.2) / 2.4, 0.0, 1.0)

    vis = 0.35 + 0.65 * max(morph, ring)
    fire_level = fire + 0.3 * amp + 0.8 * flash
    flash_n = np.zeros(web.nn, dtype=np.float32)
    cap = out.shape[0]
    n = 0

    for e in range(web.ne):
        a_i = int(web.edges[e, 0])
        b_i = int(web.edges[e, 1])
        if web.edge_dir[e]:
            a_i, b_i = b_i, a_i
        sxa, sya = float(sx[a_i]), float(sy[a_i])
        sxb, syb = float(sx[b_i]), float(sy[b_i])
        bend_e = float(web.bend[e]) * (1.0 + 0.35 * math.sin(th * 3.0 + e)) + settle * 0.6 * math.sin(e * 1.7)
        mx = (sxa + sxb) * 0.5 - (syb - sya) * bend_e
        my = (sya + syb) * 0.5 + (sxb - sxa) * bend_e
        seg_len = math.hypot(sxb - sxa, syb - sya)
        m = max(8, int(seg_len * 2.0))
        d_avg = (float(dep[a_i]) + float(dep[b_i])) * 0.5
        ws = (0.05 + 0.16 * d_avg * d_avg) * (vis + 0.4 * amp + 0.3 * heat) * 2.0
        u = np.linspace(0.0, 1.0, m, dtype=np.float32)
        omu = 1.0 - u
        px = omu * omu * sxa + 2.0 * omu * u * mx + u * u * sxb
        py = omu * omu * sya + 2.0 * omu * u * my + u * u * syb
        valid = (px >= 0.0) & (py >= 0.0) & (px < size) & (py < size)
        cnt = min(int(np.sum(valid)), cap - n)
        if cnt > 0:
            out[n : n + cnt, 0] = px[valid][:cnt]
            out[n : n + cnt, 1] = py[valid][:cnt]
            out[n : n + cnt, 2] = ws
            out[n : n + cnt, 3] = 0.0
            n += cnt

        gate = _smooth((fire_level - float(web.rank[e])) * 3.0)
        if gate > 0.0:
            head = (float(web.off[e]) + float(web.spd[e]) * pulse) % 1.0
            fade_head = math.sin(math.pi * head) ** 0.6
            hw = gate * (0.6 + 1.4 * d_avg) * 0.55 * (0.45 + 0.55 * vis) * (120.0 / m) * 0.5
            tl = np.clip(head - u * (0.18 + 0.1 * heat), 0.0, 1.0)
            omtl = 1.0 - tl
            qx = omtl * omtl * sxa + 2.0 * omtl * tl * mx + tl * tl * sxb
            qy = omtl * omtl * sya + 2.0 * omtl * tl * my + tl * tl * syb
            qvalid = (qx >= 0.0) & (qy >= 0.0) & (qx < size) & (qy < size)
            qcnt = min(int(np.sum(qvalid)), cap - n)
            if qcnt > 0:
                fade = (omu * omu * fade_head * hw)[qvalid][:qcnt]
                out[n : n + qcnt, 0] = qx[qvalid][:qcnt]
                out[n : n + qcnt, 1] = qy[qvalid][:qcnt]
                out[n : n + qcnt, 2] = 0.0
                out[n : n + qcnt, 3] = fade
                n += qcnt
            flash_n[b_i] += gate * math.exp(-(((1.0 - head) / 0.12) ** 2))
            flash_n[a_i] += gate * 0.5 * math.exp(-((head / 0.12) ** 2))

    ncnt = min(web.nn, cap - n)
    if ncnt > 0:
        vx = sx[:ncnt]
        vy = sy[:ncnt]
        nvalid = (vx >= 0.0) & (vy >= 0.0) & (vx < size) & (vy < size)
        kcnt = int(np.sum(nvalid))
        out[n : n + kcnt, 0] = vx[nvalid]
        out[n : n + kcnt, 1] = vy[nvalid]
        out[n : n + kcnt, 2] = 0.0
        out[n : n + kcnt, 3] = (
            0.3 * (0.6 + 1.6 * (dep[:ncnt] ** 2)) * (1.0 + 2.5 * np.minimum(1.5, flash_n[:ncnt])) * vis
        )[nvalid]
        n += kcnt

    return n
