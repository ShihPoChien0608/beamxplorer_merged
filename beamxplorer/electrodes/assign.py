"""Electrode-to-pad assignment — port of ``assignElectrodes.m``.

Picks one triangle edge for the parallel pair and a different edge for the
perpendicular electrode, minimising total midpoint→pad distance across three
distinct pads. Brute-forces ``(parEdge, perpEdge, p1, p2, p3)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Edge:
    mid: np.ndarray
    normal: np.ndarray       # outward unit normal (points away from centroid)
    dir: np.ndarray          # unit v1->v2
    length: float
    v1: np.ndarray
    v2: np.ndarray


@dataclass
class Assignment:
    edges: List[Edge]
    pads: list               # list of Pad
    par_edge: int            # index into edges
    perp_edge: int
    par_pads: tuple          # (i, j) indices into pads
    perp_pad: int
    centroid: np.ndarray


def assign_electrodes(v, pads) -> Optional[Assignment]:
    """Return an :class:`Assignment` or ``None`` if it cannot be paired with
    three pads. ``v`` is a ``3x2`` ``[x,y]`` triangle; ``pads`` a list of Pad."""
    if len(pads) < 3:
        return None
    v = np.asarray(v, float)
    centroid = v.mean(0)

    edges: List[Edge] = []
    for i in range(3):
        p1 = v[i]
        p2 = v[(i + 1) % 3]
        e_vec = p2 - p1
        L = float(np.hypot(*e_vec))
        n = np.array([-e_vec[1], e_vec[0]], float)
        n = n / np.hypot(*n)
        mid = (p1 + p2) / 2.0
        if np.dot(n, mid - centroid) < 0:
            n = -n
        edges.append(Edge(mid=mid, normal=n, dir=e_vec / L, length=L, v1=p1, v2=p2))

    n_pads = len(pads)
    cost = np.full((3, n_pads), np.inf)
    for i in range(3):
        for j in range(n_pads):
            d = np.asarray(pads[j].center, float) - edges[i].mid
            prj = float(np.dot(d, edges[i].normal))
            if prj <= 0:                      # pad behind the edge
                continue
            cost[i, j] = float(np.hypot(*d))

    best = np.inf
    best_a = None
    for e_par in range(3):
        for e_perp in range(3):
            if e_perp == e_par:
                continue
            for i in range(n_pads):
                if not np.isfinite(cost[e_par, i]):
                    continue
                for j in range(n_pads):
                    if j == i or not np.isfinite(cost[e_par, j]):
                        continue
                    for k in range(n_pads):
                        if k == i or k == j:
                            continue
                        if not np.isfinite(cost[e_perp, k]):
                            continue
                        tot = cost[e_par, i] + cost[e_par, j] + cost[e_perp, k]
                        if tot < best:
                            best = tot
                            best_a = Assignment(
                                edges=edges, pads=pads, par_edge=e_par,
                                perp_edge=e_perp, par_pads=(i, j), perp_pad=k,
                                centroid=centroid)
    return best_a
