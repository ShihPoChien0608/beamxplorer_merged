"""Contact-pad detection: lattice recovery, the Pad contract, and the cv2 fallback.

The synthetic chip here is built to defeat a global brightness threshold the same
way a real frame does -- a strong illumination gradient across the substrate, so
no single cut-off separates every pad from its background -- and then to ask the
question the lattice is supposed to answer: is a pad that no threshold can see
still found, and is a node where there is genuinely NO pad left alone?
"""
from __future__ import annotations

import numpy as np
import pytest

from beamxplorer.electrodes import pads as P
from beamxplorer.electrodes.coordmap import fit_grid

PITCH = 220
PAD = 90
COLS, ROWS = 5, 4
X0, Y0 = 150, 130
H, W = 1000, 1250


def _node(col, row):
    return X0 + col * PITCH, Y0 + row * PITCH


def build_chip(dim_nodes=(), empty_nodes=(), dim_value=0.62):
    """A lattice of bright square pads over a steep illumination gradient.

    ``dim_nodes`` are pads present but too faint for the global cut; ``empty_nodes``
    have no pad at all. Returns ``(img_d, present_nodes)``.
    """
    yy, xx = np.mgrid[0:H, 0:W]
    img = 0.30 + 0.30 * (xx / W) + 0.10 * (yy / H)       # substrate gradient
    present = []
    for col in range(COLS):
        for row in range(ROWS):
            if (col, row) in empty_nodes:
                continue
            cx, cy = _node(col, row)
            v = dim_value if (col, row) in dim_nodes else 0.97
            img[cy - PAD // 2:cy + PAD // 2, cx - PAD // 2:cx + PAD // 2] = v
            present.append((col, row))
    return np.clip(img, 0, 1), present


def _found_nodes(pads, tol=PAD * 0.5):
    """Map detected pads back to lattice nodes they land on."""
    out = set()
    for p in pads:
        for col in range(COLS):
            for row in range(ROWS):
                cx, cy = _node(col, row)
                if np.hypot(p.center[0] - cx, p.center[1] - cy) <= tol:
                    out.add((col, row))
    return out


# ------------------------------------------------------------------ the claim

def test_dim_pad_is_missed_by_the_global_threshold():
    """The premise: the legacy detector really does lose a faint pad."""
    img, _ = build_chip(dim_nodes={(1, 2)})
    legacy = P._detect_threshold(img, 0.70, 0.004 * H * W)
    assert (1, 2) not in _found_nodes(legacy)


def test_dim_pad_is_recovered():
    """...and the new detector finds it anyway."""
    img, present = build_chip(dim_nodes={(1, 2)})
    pads = P.detect_contact_pads(img, 0.70, 0.004)
    assert (1, 2) in _found_nodes(pads)


def test_no_pad_is_invented_at_an_empty_node():
    """A chip legitimately has gaps: an unoccupied node with no pad under it must
    stay unoccupied, or the lattice would fabricate routing targets."""
    img, present = build_chip(empty_nodes={(3, 1)})
    pads = P.detect_contact_pads(img, 0.70, 0.004)
    assert (3, 1) not in _found_nodes(pads)


# ------------------------------------------- the recovery stage in isolation

def test_predict_recovers_exactly_the_withheld_node():
    """Feed the lattice every pad but one and it must reconstruct the missing one."""
    img, present = build_chip()
    pads = P.detect_contact_pads(img, 0.70, 0.004, predict_grid=False)
    assert len(pads) >= 8, "need a solid measured set to fit a lattice"
    withheld = min(_found_nodes(pads))              # deterministic pick
    keep = [p for p in pads if withheld not in _found_nodes([p])]
    got = P._predict_from_grid(img, keep)
    assert len(got) >= 1
    assert all(p.source == "grid" for p in got)
    assert withheld in _found_nodes(got)


def test_predict_declines_a_node_with_no_pad_under_it():
    img, present = build_chip(empty_nodes={(2, 2)})
    pads = P.detect_contact_pads(img, 0.70, 0.004, predict_grid=False)
    got = P._predict_from_grid(img, pads)
    assert (2, 2) not in _found_nodes(got)


def test_predict_is_a_no_op_without_a_lattice():
    """Too few pads to fit a lattice must degrade quietly, not raise."""
    img, _ = build_chip()
    pads = P.detect_contact_pads(img, 0.70, 0.004, predict_grid=False)[:3]
    assert P._predict_from_grid(img, pads) == []


# ----------------------------------------------------------- the Pad contract

def test_pad_contract_is_preserved():
    """Callers index bbox as [x, y, w, h], translate corners, and do arithmetic on
    center -- every field must hold for recovered pads too, not just measured ones."""
    img, _ = build_chip(dim_nodes={(1, 2)})
    pads = P.detect_contact_pads(img, 0.70, 0.004)
    assert pads
    for p in pads:
        assert np.asarray(p.center).shape == (2,)
        assert np.asarray(p.bbox).shape == (4,)
        assert np.asarray(p.corners).shape == (4, 2)
        x, y, w, h = [float(v) for v in p.bbox]
        assert w > 0 and h > 0
        assert float(p.area) > 0
        assert 0.0 <= float(p.score) <= 1.0
        # the centre lies inside its own bbox
        assert x - 1 <= p.center[0] <= x + w + 1
        assert y - 1 <= p.center[1] <= y + h + 1
        # corners are that same bbox, so `corners + offset` stays meaningful
        assert np.allclose(np.asarray(p.corners).min(axis=0), [x, y], atol=1e-6)
        assert np.allclose(np.asarray(p.corners).max(axis=0), [x + w, y + h], atol=1e-6)


def test_recovered_pads_are_labelled_and_measured_pads_are_not():
    img, _ = build_chip(dim_nodes={(1, 2)})
    pads = P.detect_contact_pads(img, 0.70, 0.004)
    assert {p.source for p in pads} <= {"threshold", "adaptive", "grid"}
    assert any(p.source != "grid" for p in pads), "some pads must be measured"


def test_detected_pads_fit_a_lattice():
    """The whole premise of the recovery: these pads ARE periodic."""
    img, _ = build_chip()
    pads = P.detect_contact_pads(img, 0.70, 0.004)
    g = fit_grid(np.array([p.center for p in pads if not p.clipped], float))
    assert g is not None
    assert g.residual_px < 5.0


# ------------------------------------------------------------- cv2 fallback

def test_fallback_runs_without_cv2(monkeypatch):
    """cv2 is optional: with it gone, detection must still return valid Pads via
    the original global-threshold path rather than raising."""
    monkeypatch.setattr(P, "_cv2", None)
    img, _ = build_chip()
    pads = P.detect_contact_pads(img, 0.70, 0.004)
    assert pads
    assert all(p.source == "threshold" for p in pads)
    for p in pads:
        assert np.asarray(p.bbox).shape == (4,)


def test_cv2_path_error_falls_back_rather_than_raising(monkeypatch):
    """If a cv2 call blows up mid-detection the caller must still get pads."""
    def boom(*a, **kw):
        raise RuntimeError("simulated cv2 failure")
    monkeypatch.setattr(P, "_detect_cv2", boom)
    img, _ = build_chip()
    pads = P.detect_contact_pads(img, 0.70, 0.004)
    assert pads
    assert all(p.source in ("threshold", "grid") for p in pads)
