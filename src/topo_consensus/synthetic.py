"""Synthetic mechanism experiment.

Each annotation consists of thin, non-intersecting curves drawn as momentum
random walks. Every sample of an image carries the same number of gaps, each of
which splits a curve once. With probability rho a gap lies at one of two
positions shared by all samples of the image, and otherwise at an independent
position. Jitter displaces the curves of each sample along their normals by a
smooth random offset, so that the samples are no longer aligned. The cells of
the design share their annotations and random draws and are therefore paired.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters
from skimage.draw import line

from .config import SyntheticConfig
from .consensus import LOSSES, loss_matrices, stored_losses
from .metrics import betti_matching_errors, cldice, dice
from .postprocess import CANDIDATE_THRESHOLDS, HYSTERESIS, apply_operation
from .selection import select_first_min, select_min_risk
from .topology import betti_numbers

LINE_STRUCTURE = np.ones((2, 2), bool)
TOLERANCE = 0.005
METRICS = ("bm", "bm0", "bm1", "dice", "cldice")


def random_walk(rng, cfg: SyntheticConfig) -> np.ndarray:
    """Momentum random walk of (row, column) coordinates that reflects at the border."""
    lo, hi = cfg.border, cfg.size - 1 - cfg.border
    p = rng.uniform(lo + 10, hi - 10, size=2)
    a = rng.uniform(0, 2 * np.pi)
    points = [p]
    for _ in range(cfg.walk_steps - 1):
        a += rng.normal(0, cfg.turn_sd)
        q = p + (np.sin(a), np.cos(a))
        if not lo <= q[0] <= hi:
            a = -a
        if not lo <= q[1] <= hi:
            a = np.pi - a
        p = np.clip(p + (np.sin(a), np.cos(a)), lo, hi)
        points.append(p)
    return np.array(points)


def _self_close(curve: np.ndarray, cfg: SyntheticConfig) -> bool:
    d = np.linalg.norm(curve[:, None] - curve[None], axis=2)
    t = np.arange(len(curve))
    return bool((d[np.abs(t[:, None] - t[None]) > cfg.local_steps] < cfg.min_separation).any())


def random_curves(rng, cfg: SyntheticConfig) -> list[np.ndarray]:
    """Curves kept at least `min_separation` apart from each other and from their own distant parts."""
    while True:
        curves = []
        for _ in range(cfg.curves):
            for _ in range(200):
                c = random_walk(rng, cfg)
                if _self_close(c, cfg):
                    continue
                if curves and (min(np.linalg.norm(f[:, None] - c[None], axis=2).min() for f in curves)
                               < cfg.min_separation):
                    continue
                curves.append(c)
                break
            else:
                break
        if len(curves) == cfg.curves:
            return curves


def draw(curves, cfg: SyntheticConfig, gaps=()) -> np.ndarray:
    """Rasterise the curves with width 2 and delete the pixels within `gap_radius` of each gap centre."""
    m = np.zeros((cfg.size, cfg.size), bool)
    for c in curves:
        n = np.rint(c).astype(int)
        for (r0, c0), (r1, c1) in zip(n[:-1], n[1:]):
            rr, cc = line(r0, c0, r1, c1)
            m[rr, cc] = True
    m = ndi.binary_dilation(m, structure=LINE_STRUCTURE)
    if len(gaps):
        yy, xx = np.mgrid[:cfg.size, :cfg.size]
        for r, c in gaps:
            m &= (yy - r) ** 2 + (xx - c) ** 2 > cfg.gap_radius ** 2
    return m


def euler_characteristic(mask) -> int:
    b0, b1 = betti_numbers(mask)
    return b0 - b1


def valid_positions(curves, cfg: SyntheticConfig) -> list[tuple[int, int]]:
    """Positions (curve, step) away from the curve ends where a single gap adds exactly one component."""
    b0, b1 = betti_numbers(draw(curves, cfg))
    out = []
    for c, curve in enumerate(curves):
        for t in range(cfg.end_margin, len(curve) - cfg.end_margin):
            if betti_numbers(draw(curves, cfg, [curve[t]])) == (b0 + 1, b1):
                out.append((c, t))
    return out


def _distance(curves, p, q) -> float:
    return float(np.linalg.norm(curves[p[0]][p[1]] - curves[q[0]][q[1]]))


def make_image(i: int, cfg: SyntheticConfig) -> dict:
    """Annotation, shared positions and the per-sample draws of image i, independent of the cell."""
    rng = np.random.default_rng([cfg.seed, i])
    while True:
        curves = random_curves(rng, cfg)
        positions = valid_positions(curves, cfg)
        if len(positions) < 40:
            continue
        for _ in range(200):
            a, b = rng.choice(len(positions), 2, replace=False)
            shared = (positions[a], positions[b])
            if _distance(curves, *shared) < cfg.gap_separation:
                continue
            free = [y for y in positions if all(_distance(curves, y, s) >= cfg.gap_separation for s in shared)]
            free = [y for y in free if sum(_distance(curves, y, z) >= cfg.gap_separation for z in free) >= 5]
            if len(free) >= 20:
                break
        else:
            continue
        break
    samples = []
    for k in range(cfg.samples):
        r_jit = np.random.default_rng([cfg.seed, i, 1, k])
        r_share = np.random.default_rng([cfg.seed, i, 2, k])
        r_pos = np.random.default_rng([cfg.seed, i, 3, k])
        noise = [ndi.gaussian_filter1d(r_jit.standard_normal(len(c)), cfg.smoothing, mode="reflect") for c in curves]
        u = r_share.random(cfg.gaps)
        p0 = free[r_pos.integers(len(free))]
        far = [y for y in free if _distance(curves, y, p0) >= cfg.gap_separation]
        p1 = far[r_pos.integers(len(far))]
        samples.append({"noise": noise, "u": u, "free": (p0, p1)})
    return {"curves": curves, "shared": shared, "samples": samples, "label": draw(curves, cfg)}


def displace(curves, noise, jitter: float, cfg: SyntheticConfig) -> list[np.ndarray]:
    """Shift each curve along its normal by the noise scaled to standard deviation `jitter`."""
    out = []
    for c, w in zip(curves, noise):
        w = w / w.std() * jitter
        tangent = np.gradient(c, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
        out.append(np.clip(c + w[:, None] * normal, 1, cfg.size - 2))
    return out


def sample_mask(image: dict, s: dict, rho: float, jitter: float, cfg: SyntheticConfig) -> tuple[np.ndarray, int]:
    """Binary sample and the number of its gaps at the shared positions."""
    curves = displace(image["curves"], s["noise"], jitter, cfg) if jitter > 0 else image["curves"]
    chosen = [image["shared"][j] if s["u"][j] < rho else s["free"][j] for j in range(cfg.gaps)]
    return draw(curves, cfg, [curves[c][t] for c, t in chosen]), int(sum(s["u"] < rho))


def uncleaned_candidates(mean: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """The threshold and hysteresis grid of the candidate set without a dataset-specific operation."""
    out = []
    for t in CANDIDATE_THRESHOLDS:
        b = mean >= t
        out += [(f"thr{t:.1f}_none", b), (f"thr{t:.1f}_remove100", apply_operation(b, "remove100"))]
    for low, high in HYSTERESIS:
        out.append((f"hyst{low:.1f}-{high:.1f}_none", filters.apply_hysteresis_threshold(mean, low, high)))
    return out


def run_image(i: int, rho: float, jitter: float, cfg: SyntheticConfig) -> dict:
    """Choices, metrics and image-level quantities of one image in one cell."""
    image = make_image(i, cfg)
    y = image["label"]
    Z, shared = zip(*[sample_mask(image, s, rho, jitter, cfg) for s in image["samples"]])
    Z = list(Z)
    K = len(Z)
    named = uncleaned_candidates(np.mean(Z, axis=0))
    names, A = [n for n, _ in named], [m for _, m in named]
    C = len(A)
    ii, jj = np.triu_indices(K, 1)
    preds = [a for a in A for _ in range(K)] + [Z[p] for p in ii] + A + Z
    targets = Z * C + [Z[q] for q in jj] + [y] * (C + K)
    bm = betti_matching_errors(preds, targets, chunk=64).astype(np.int16)
    n_a, n_s = C * K, len(ii)
    cand_ref = bm[:n_a].sum(1).reshape(C, K)
    pair = np.zeros((K, K, 2), np.int16)
    pair[ii, jj] = bm[n_a:n_a + n_s]
    pair = pair + pair.transpose(1, 0, 2)
    gt = bm[n_a + n_s:]
    cand = {"bm": gt[:C].sum(1), "bm0": gt[:C, 0], "bm1": gt[:C, 1],
            "dice": np.array([dice(a, y) for a in A]), "cldice": np.array([cldice(a, y) for a in A])}
    samp = {"bm": gt[C:].sum(1), "bm0": gt[C:, 0], "bm1": gt[C:, 1],
            "dice": np.array([dice(z, y) for z in Z]), "cldice": np.array([cldice(z, y) for z in Z])}
    losses = stored_losses(loss_matrices(A, Z))
    baseline = names.index("thr0.5_none")
    choice = {"baseline": ("candidate", baseline), "mbr_bm": ("candidate", select_min_risk(cand_ref.mean(1), baseline))}
    for loss in LOSSES:
        choice[f"mbr_{loss}"] = ("candidate", select_min_risk(losses[loss].mean(1), baseline))
    choice["sample_mbr_bm"] = ("sample", select_first_min(pair.sum(-1).sum(1)))
    choice["candidate_oracle"] = ("candidate", int(np.argmin(cand["bm"])))
    ok = np.flatnonzero((cand["dice"] >= cand["dice"][baseline] - TOLERANCE)
                        & (cand["cldice"] >= cand["cldice"][baseline] - TOLERANCE))
    choice["constrained_candidate_oracle"] = ("candidate", int(ok[np.argmin(cand["bm"][ok])]))
    rows = []
    for rule, (kind, j) in choice.items():
        source = cand if kind == "candidate" else samp
        rows.append({"rule": rule, "selected": names[j] if kind == "candidate" else f"sample{j}",
                     **{m: float(source[m][j]) for m in METRICS}})
    rows.append({"rule": "random_sample", "selected": "expected", **{m: float(samp[m].mean()) for m in METRICS}})
    iu = np.triu_indices(K, 1)
    mbr = choice["mbr_bm"][1]
    chi_label = euler_characteristic(y)
    chi_diff = np.array([euler_characteristic(z) - chi_label for z in Z])
    variables = {"disagreement_bm": float(pair.sum(-1)[iu].mean()), "disagreement_bm0": float(pair[..., 0][iu].mean()),
                 "disagreement_bm1": float(pair[..., 1][iu].mean()), "sample_bm": float(samp["bm"].mean()),
                 "available_gain": float(cand["bm"][baseline] - cand["bm"].min()),
                 "realized_gain": float(cand["bm"][baseline] - cand["bm"][mbr]), "mbr_changed": int(mbr != baseline),
                 "mbr_selected": names[mbr], "shared_fraction": float(np.mean(shared) / cfg.gaps),
                 "euler_difference": float(chi_diff.mean())}
    variables["selection_loss"] = variables["available_gain"] - variables["realized_gain"]
    return {"image": i, "rho": rho, "jitter": jitter, "rows": rows, "variables": variables}


def jitter_check(cfg: SyntheticConfig) -> list[dict]:
    """Gap-free samples at each candidate jitter: share of samples with the Euler characteristic of the
    annotation, and extra components and holes of the thresholded mean."""
    images = []
    for i in range(cfg.check_images):
        curves = random_curves(np.random.default_rng([cfg.check_seeds[0], i]), cfg)
        r = np.random.default_rng([cfg.check_seeds[1], i])
        noise = [[ndi.gaussian_filter1d(r.standard_normal(len(c)), cfg.smoothing, mode="reflect") for c in curves]
                 for _ in range(cfg.check_samples)]
        images.append((curves, noise))
    rows = []
    for jitter in cfg.check_jitters:
        same, extra = [], {0.3: [], 0.4: [], 0.5: []}
        for curves, noise in images:
            label_b = np.array(betti_numbers(draw(curves, cfg)))
            Z = [draw(displace(curves, w, jitter, cfg), cfg) for w in noise]
            same += [euler_characteristic(z) == label_b[0] - label_b[1] for z in Z]
            mean = np.mean(Z, 0)
            for t in extra:
                b = np.array(betti_numbers(mean >= t))
                extra[t].append((b[0] - label_b[0], b[1] - label_b[1]))
        row = {"jitter": jitter, "same_euler_fraction": float(np.mean(same))}
        for t, values in extra.items():
            row[f"extra_components_{t}"] = float(np.mean([v[0] for v in values]))
            row[f"extra_holes_{t}"] = float(np.mean([v[1] for v in values]))
        rows.append(row)
    return rows
