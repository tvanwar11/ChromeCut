"""ChromeCut Cell Annotator (Part 1) — interactive freehand ROI tool.

Load a single-channel uint16 fluorescence TIFF, adjust DISPLAY levels
(black / white / gamma) with a live histogram, Accept the levels, then
freehand-trace cell outlines. ROIs are stored in full-resolution RAW pixel
coordinates, independent of the display levels and zoom.

FIREWALL: the stretched/leveled 8-bit array exists only to feed the canvas.
It is never written to the sidecar and never used for measurement. The accepted
levels are saved purely as an audit record of what was on screen while tracing.
All future puncta scoring (Part 2) reads the raw 16-bit pixels inside a polygon.

Run:
    python cell_annotator.py [optional_tiff_path]
    python cell_annotator.py --selftest        # headless logic check
"""
import os
import sys
import json
import hashlib
import datetime

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.draw import polygon as sk_polygon, circle_perimeter
from skimage.morphology import disk, convex_hull_image
from skimage.measure import regionprops, find_contours
from skimage.feature import peak_local_max

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_base_dir():
    """Where ChromeCut writes results and looks for experiment folders.

    Run from a clone this is the source folder, which is what every stored
    analysis path already assumes, so the default behaviour is unchanged. Once
    the package is `pip install`ed, SCRIPT_DIR is inside site-packages, which is
    the wrong place to write a results tree and is often read-only. Order:

      1. $CHROMECUT_HOME, if set.
      2. SCRIPT_DIR, if it is writable (the run-from-a-clone case).
      3. The current working directory.
    """
    env = os.environ.get("CHROMECUT_HOME")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if os.access(SCRIPT_DIR, os.W_OK):
        return SCRIPT_DIR
    return os.path.abspath(os.getcwd())


BASE_DIR = _resolve_base_dir()
OUT_DIR = os.path.join(BASE_DIR, "results", "annotations")
TOOL_VERSION = "1.0"
SAT_LEVEL = 4095

# Per-cell CSV schema identity. Bump SCHEMA_VERSION whenever the column set or a
# column's meaning changes so downstream analyze_plates.py can gate on it. The
# "sha" is a content hash of this source file rather than the git commit, so a
# row stays traceable to the exact source that wrote it even when the measurement
# was made from a working tree with uncommitted edits. It still uniquely pins the
# acquisition code that produced a row.
# v4: `detectable` is now the OPERATOR's fluorescence-positive call, not
# `median(cell) > display_black`. The two are not comparable, so v3 and earlier
# rows must not be pooled with v4 rows on that column.
# v5: adds the operator-drawn background twin (bg_manual, net_local_manual,
# net_local_manual_rate). The automatic surface is unchanged and still drives
# net_local, so v4 and v5 stay poolable on every pre-existing column.
SCHEMA_VERSION = "chromecut-percell-5"

# Camera pedestal (bias/offset) in DN, subtracted to form the ABSOLUTE, dose-
# retaining metric. NOT YET MEASURED: no dark frame exists for this scope. The
# only two-exposure data on hand (eGFP-500nM-1 at 425 and 670 ms) puts it at
# +73 DN with a 95% CI of [-127, +273], and the global minimum pixel over all
# 57 FITC frames (482 DN) caps it, so 0 <= P < 482 and 0 is the best point
# estimate available. SHOOT A DARK FRAME and set this; every row records the
# value used (pedestal_dn) so old data stays auditable.
PEDESTAL_DN = 0.0

# Cellpose diameter used ONLY for the whole-frame background mask (see
# _field_bg_surface). Not the diameter used for the curated per-cell masks.
BG_SEG_DIAMETER = 48.0

# Schema-v3 per-cell columns, emitted ALONGSIDE the v2 ones so the two bases stay
# distinguishable. `net_local` is the specificity axis (cell minus its own local
# background); `net_absolute` is the titration axis (cell minus the camera
# pedestal). Local subtraction cancels any dose term common to cell and medium,
# so it cannot see a concentration series -- hence both, never one.
# `medium_absolute` records the medium's own dose response explicitly.
METRIC_COLUMNS = ["net_local", "net_absolute", "bg_surface_value",
                  "medium_absolute", "pedestal_dn",
                  "net_local_rate", "net_absolute_rate", "medium_rate"]


def metric_cells(row):
    """The METRIC_COLUMNS values of one per-cell dict, CSV-formatted (blank for
    non-finite) and in header order."""
    out = []
    for k in METRIC_COLUMNS:
        v = float(row.get(k, float("nan")))
        out.append("" if not np.isfinite(v) else
                   (f"{v:.6f}" if k.endswith("_rate") else f"{v:.3f}"))
    return out


def tool_git_sha():
    """Short identity of the acquisition code. Uses git HEAD if this ever lives
    in a repo; otherwise a sha1 of this source file so every CSV row can be
    traced back to the exact tool version that wrote it."""
    import hashlib
    try:
        with open(os.path.abspath(__file__), "rb") as fh:
            return "src:" + hashlib.sha1(fh.read()).hexdigest()[:12]
    except Exception:
        return "unknown"


def file_sha256(path):
    """Content hash of a raw image file so a persisted ROI bundle can prove which
    exact acquisition file it was measured from, even after files move/rename."""
    import hashlib
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


# --------------------------- pure core logic ------------------------------- #
# These functions carry NO Qt dependency so --selftest can exercise them
# headless and so the display path stays cleanly separable from the data path.

def load_raw(path):
    """Load a single-page TIFF as uint16 (matches chromecut_counter.load)."""
    arr = tifffile.imread(path)
    if arr.ndim != 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D single-channel image, got shape {arr.shape}")
    return arr.astype(np.uint16)


def auto_levels(raw, plow=1.0, phigh=99.5):
    lo, hi = np.percentile(raw, [plow, phigh])
    lo = int(round(float(lo)))
    hi = int(round(float(hi)))
    if hi <= lo:
        hi = lo + 1
    return lo, hi


def compute_display(raw, black, white, gamma):
    """DISPLAY-ONLY 8-bit array. Never saved, never measured on.

    disp = clip((raw-black)/(white-black), 0, 1) ** gamma  ->  uint8
    """
    span = max(1.0, float(white) - float(black))
    d = (raw.astype(np.float32) - float(black)) / span
    np.clip(d, 0.0, 1.0, out=d)
    if gamma != 1.0:
        d = np.power(d, float(gamma))
    return (d * 255.0 + 0.5).astype(np.uint8)


def sha1_of_file(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def polygon_area(vertices):
    """Shoelace area (px^2) for [[x,y],...]."""
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) < 3:
        return 0.0
    x, y = v[:, 0], v[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_centroid(vertices):
    """Area-weighted centroid [cx, cy]; falls back to vertex mean if degenerate."""
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) < 3:
        return [float(v[:, 0].mean()), float(v[:, 1].mean())]
    x, y = v[:, 0], v[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = cross.sum() / 2.0
    if abs(a) < 1e-9:
        return [float(x.mean()), float(y.mean())]
    cx = ((x + np.roll(x, -1)) * cross).sum() / (6.0 * a)
    cy = ((y + np.roll(y, -1)) * cross).sum() / (6.0 * a)
    return [float(cx), float(cy)]


def rasterize_labels(rois, shape):
    """uint16 label image: 0 bg, ROI id per pixel. Later ids win on overlap."""
    lab = np.zeros(shape, dtype=np.uint16)
    for roi in rois:
        v = np.asarray(roi["vertices"], dtype=np.float64)
        if len(v) < 3:
            continue
        rr, cc = sk_polygon(v[:, 1], v[:, 0], shape=shape)  # rows=y, cols=x
        lab[rr, cc] = int(roi["id"])
    return lab


def tile_of_centroid(centroid, boxes):
    """Return 'tile_<i>' if centroid falls in box i, else 'free'."""
    cx, cy = centroid
    for i, (x, y, w, h) in enumerate(boxes):
        if x <= cx < x + w and y <= cy < y + h:
            return f"tile_{i}"
    return "free"


def _roi_mask_bbox(vertices, shape):
    """Boolean mask + (y0,y1,x0,x1) bbox for a polygon, cropped to the bbox."""
    v = np.asarray(vertices, dtype=np.float64)
    H, W = shape
    x0 = max(0, int(np.floor(v[:, 0].min())))
    y0 = max(0, int(np.floor(v[:, 1].min())))
    x1 = min(W, int(np.ceil(v[:, 0].max())) + 1)
    y1 = min(H, int(np.ceil(v[:, 1].max())) + 1)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    rr, cc = sk_polygon(v[:, 1] - y0, v[:, 0] - x0, shape=mask.shape)
    mask[rr, cc] = True
    return mask, (y0, y1, x0, x1)


def detect_puncta(raw, vertices, shape, seed_intensity, grow_frac=0.5,
                  min_area=2, erode_px=2, max_radius=0):
    """Seeded region-growing punctum segmenter on RAW 16-bit pixels in a polygon.

    FIREWALL: reads `raw` directly (never the display array).

    Method: (1) find SEED pixels = local maxima inside the ROI whose raw value is
    >= `seed_intensity` (one seed per 3x3 neighbourhood). (2) Grow each seed into
    a punctum by flood-filling to 8-connected neighbours whose raw value is
    >= `grow_frac` * (that seed's own peak) — so every punctum is bounded at a
    fraction of ITS OWN peak, giving a dim punctum and a bright punctum each their
    true boundary instead of one global cut. Brighter seeds claim shared pixels
    first (processed peak-descending); a seed already inside a brighter punctum is
    skipped (merged). If `max_radius` > 0, growth from a seed is confined to a
    circle of that radius (px) around the seed pixel, so overlapping puncta that
    share an intensity ridge stay separate discs instead of fusing into one
    multi-lobed blob. (3) Discard puncta smaller than `min_area`. `erode_px`
    shrinks the ROI mask first so puncta hugging the hand-traced boundary
    (possibly a neighbour's signal) are excluded — robust to trace tightness.

    Per-patch stats (on RAW): area, peak, integrated intensity, distance from the
    patch centroid to the (eroded) ROI edge.

    NOTE: interiors are continuous texture, so `n_patches` still depends on the
    seed/grow knobs; treat the overlay as the readout. `patch_area_frac` and the
    raw `interior_cv` are the parameter-light continuous measures.
    """
    mask, (y0, y1, x0, x1) = _roi_mask_bbox(vertices, shape)
    if int(erode_px) > 0 and mask.any():
        mask = ndi.binary_erosion(mask, disk(int(erode_px)))
    cell_area = int(mask.sum())
    lbl_empty = np.zeros((y1 - y0, x1 - x0), dtype=np.int32)
    empty = dict(n_patches=0, patches=[], patch_area=0, cell_area=cell_area,
                 patch_area_frac=0.0, n_seeds=0, grow_frac=float(grow_frac),
                 seed_intensity=float(seed_intensity), interior_cv=float("nan"),
                 bbox=(y0, y1, x0, x1), lbl=lbl_empty)
    if cell_area == 0:
        return empty
    crop = raw[y0:y1, x0:x1].astype(np.float32)

    # (1) seeds: local maxima in the ROI at/above the specified intensity
    coords = peak_local_max(
        crop, min_distance=1, threshold_abs=float(seed_intensity),
        labels=mask.astype(np.int32), num_peaks_per_label=np.inf,
        exclude_border=False)
    n_seeds = int(len(coords))

    # (2) grow each seed (brightest first) to >= grow_frac * own peak
    struct = np.ones((3, 3), dtype=bool)   # 8-connectivity
    claimed = np.zeros_like(mask, dtype=np.int32)
    rad = int(max_radius)
    if rad > 0:
        yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    if n_seeds:
        peaks = crop[coords[:, 0], coords[:, 1]]
        order = np.argsort(peaks)[::-1]
        next_id = 1
        for oi in order:
            r, c = int(coords[oi, 0]), int(coords[oi, 1])
            if claimed[r, c] != 0:
                continue   # already merged into a brighter punctum
            floor = float(grow_frac) * float(crop[r, c])
            binary = (crop >= floor) & mask & (claimed == 0)
            if rad > 0:   # confine growth to a disc around the seed
                binary = binary & ((yy - r) ** 2 + (xx - c) ** 2 <= rad * rad)
            cc_lbl, _ = ndi.label(binary, structure=struct)
            comp = cc_lbl[r, c]
            if comp == 0:
                continue
            claimed[cc_lbl == comp] = next_id
            next_id += 1

    # (3) filter by min area, relabel to a clean sequential map
    dist = ndi.distance_transform_edt(mask)
    lbl = np.zeros_like(claimed)
    patches, patch_area, new_id = [], 0, 1
    for rp in regionprops(claimed):
        if rp.area < int(min_area):
            continue
        rr = rp.coords[:, 0]
        cc = rp.coords[:, 1]
        lbl[rr, cc] = new_id
        raw_vals = crop[rr, cc]
        cy, cx = rp.centroid
        cnts = find_contours((claimed == rp.label).astype(np.float32), 0.5)
        contour = max(cnts, key=len) if cnts else []
        contour = [[float(c + x0), float(r + y0)] for r, c in contour]
        patches.append(dict(
            label=new_id, cx=float(cx + x0), cy=float(cy + y0),
            area=int(rp.area), peak=float(raw_vals.max()),
            integrated=float(raw_vals.sum()),
            dist_edge=float(dist[int(round(cy)), int(round(cx))]),
            contour=contour))
        patch_area += int(rp.area)
        new_id += 1

    interior = crop[mask]
    imean = float(interior.mean())
    interior_cv = float(interior.std() / imean) if imean > 0 else float("nan")
    return dict(n_patches=len(patches), patches=patches, patch_area=patch_area,
                cell_area=cell_area,
                patch_area_frac=(patch_area / cell_area) if cell_area else 0.0,
                n_seeds=n_seeds, grow_frac=float(grow_frac),
                seed_intensity=float(seed_intensity), interior_cv=interior_cv,
                bbox=(y0, y1, x0, x1), lbl=lbl)


def _resample_closed(contour, n):
    """Resample a closed contour (array of [row, col]) to n evenly spaced points
    by cumulative arc length. Keeps the outline smooth and lightweight."""
    c = np.asarray(contour, dtype=np.float64)
    if len(c) < 3:
        return c
    if not np.allclose(c[0], c[-1]):
        c = np.vstack([c, c[0]])
    seg = np.sqrt((np.diff(c, axis=0) ** 2).sum(axis=1))
    d = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(d[-1])
    if total <= 0:
        return c[:1]
    targets = np.linspace(0.0, total, int(n), endpoint=False)
    rr = np.interp(targets, d, c[:, 0])
    cc = np.interp(targets, d, c[:, 1])
    return np.column_stack([rr, cc])


def auto_outline(raw, x, y, max_radius=60, sensitivity=0.5, close_px=5,
                 smooth=1.5, convex=False, n_points=64):
    """Segment the cell under a single click and return a closed outline as
    [[x, y], ...] full-resolution vertices (or None if no cell is found).

    FIREWALL: reads `raw` only to LOCATE a boundary — the output is ROI geometry,
    never a measurement. All scoring still re-reads raw inside the returned poly.

    Method (radial edge fit — cells are usually round). Crop a +/- max_radius
    window, Gaussian-smooth to suppress interior texture, then cast rays outward
    from the click. Along each ray the border is the first sub-pixel crossing of
    a level set between the local background (20th pct) and the clicked pixel's
    intensity — `sensitivity` in (0,1) sets that level (higher = tighter to the
    peak). This tracks the true intensity edge per direction, so the outline
    hugs the cell instead of a coarse threshold blob. Rays with no crossing
    (occluded by an overlapping cell or an image anomaly) or outlier radii are
    dropped and filled by circular interpolation from their neighbours, which
    completes breaks in the border. `close_px` sets the angular-smoothing window
    (larger = rounder, bridges bigger gaps). `convex=True` snaps to the median-
    radius circle — the tightest fit for a clean round cell.
    """
    H, W = raw.shape
    x = int(round(x))
    y = int(round(y))
    if not (0 <= x < W and 0 <= y < H):
        return None
    R = max(4, int(max_radius))
    pad = 3
    y0 = max(0, y - R - pad)
    y1 = min(H, y + R + pad + 1)
    x0 = max(0, x - R - pad)
    x1 = min(W, x + R + pad + 1)
    crop = raw[y0:y1, x0:x1].astype(np.float32)
    sy, sx = float(y - y0), float(x - x0)
    sm = ndi.gaussian_filter(crop, sigma=max(0.5, float(smooth)))
    seed_val = float(sm[int(round(sy)), int(round(sx))])
    bg = float(np.percentile(sm, 20))
    if seed_val <= bg:
        return None
    s = float(np.clip(sensitivity, 0.02, 0.98))
    level = bg + (seed_val - bg) * s

    n_ang = 180
    angles = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
    rs = np.arange(1.0, float(R), 0.5)
    ca, sa = np.cos(angles), np.sin(angles)
    # sample every ray at every radius in one map_coordinates call
    ry = sy + np.outer(sa, rs)          # (n_ang, n_r)
    rx = sx + np.outer(ca, rs)
    prof = ndi.map_coordinates(sm, [ry.ravel(), rx.ravel()],
                               order=1, mode="nearest").reshape(n_ang, len(rs))
    radii = np.full(n_ang, np.nan)
    for i in range(n_ang):
        p = prof[i]
        below = np.where(p < level)[0]
        if not len(below):
            continue                     # edge beyond window / occluded -> fill later
        j = int(below[0])
        if j == 0:
            continue                     # already below at the seed edge
        p0, p1 = p[j - 1], p[j]
        t = 0.0 if p0 == p1 else (p0 - level) / (p0 - p1)
        radii[i] = rs[j - 1] + t * (rs[j] - rs[j - 1])

    valid = np.isfinite(radii)
    if int(valid.sum()) < int(n_ang * 0.30):
        return None
    med = float(np.median(radii[valid]))
    mad = float(np.median(np.abs(radii[valid] - med))) + 1e-6
    good = valid & (np.abs(radii - med) <= 3.5 * mad)
    if int(good.sum()) < int(n_ang * 0.30):
        good = valid

    idx = np.arange(n_ang)
    gi, gr = idx[good], radii[good]
    ext_i = np.concatenate([gi - n_ang, gi, gi + n_ang])   # wrap for circular interp
    ext_r = np.concatenate([gr, gr, gr])
    filled = np.interp(idx, ext_i, ext_r)

    if convex:
        filled[:] = med
    else:
        k = max(1, int(close_px))
        if k > 1:
            ker = np.ones(2 * k + 1) / (2 * k + 1)
            wrapped = np.concatenate([filled[-2 * k:], filled, filled[:2 * k]])
            filled = np.convolve(wrapped, ker, mode="same")[2 * k:-2 * k]

    vx = x + filled * ca
    vy = y + filled * sa
    pts = _resample_closed(np.column_stack([vx, vy]), int(n_points))
    verts = [[float(px), float(py)] for px, py in pts]
    if len(verts) < 3:
        return None
    return verts


def expand_outline(verts, cx, cy, tx, ty, spread=2.0, close_px=5,
                   max_radius=None, allow_shrink=True):
    """Reshape a radial outline so the side facing a target point (tx, ty)
    tracks the cursor, used by the auto-select drag: after the click outlines a
    cell, dragging moves the border on the side you drag toward. Vertices are
    [[x, y], ...] arranged radially about the centre (cx, cy).

    The facing border is pulled to the cursor's radius — OUTWARD when the cursor
    is beyond the current edge (expand) and INWARD when it is inside it (shrink,
    when ``allow_shrink``) — so dragging back the other way relaxes a side you
    over-expanded instead of only ever growing. The effect tapers around the
    ring by a cosine lobe (``spread`` = how localised); ``max_radius`` (Max-
    radius slider) caps growth and ``close_px`` (Smoothing slider) angularly
    smooths the result, so the same parameters that govern the initial outline
    govern the reshape. Pure geometry: reads no pixels (firewall — the interior
    is re-scored from raw after commit)."""
    P = np.asarray(verts, dtype=float)
    if P.shape[0] < 3:
        return [list(map(float, p)) for p in verts]
    dx = P[:, 0] - cx
    dy = P[:, 1] - cy
    ang = np.arctan2(dy, dx)
    rad = np.hypot(dx, dy)
    phi = float(np.arctan2(ty - cy, tx - cx))
    r_target = float(np.hypot(tx - cx, ty - cy))
    lobe = np.clip(np.cos(ang - phi), 0.0, 1.0) ** max(0.2, float(spread))
    r_new = rad + (r_target - rad) * lobe    # signed: expand or contract facing side
    if max_radius:
        r_new = np.minimum(r_new, float(max_radius))
    floor = 1.0 if allow_shrink else rad
    r_new = np.maximum(r_new, floor)
    k = max(1, int(close_px))
    if k > 1:                                # circular smoothing (matches auto_outline)
        ker = np.ones(2 * k + 1) / (2 * k + 1)
        wr = np.concatenate([r_new[-2 * k:], r_new, r_new[:2 * k]])
        r_new = np.convolve(wr, ker, mode="same")[2 * k:-2 * k]
        r_new = np.maximum(r_new, floor if allow_shrink else rad)
    nx = cx + r_new * np.cos(ang)
    ny = cy + r_new * np.sin(ang)
    return [[float(a), float(b)] for a, b in zip(nx, ny)]


# --------------------- brightfield pairing + cell count -------------------- #
# A fluorescence (_fitc) capture and its transmitted-light brightfield (_trans)
# partner are the SAME field on the SAME camera, so they are already pixel-
# registered — the overlay is a visual match check, not a registration problem.

def bf_partner_name(name):
    """Given a fluorescence/brightfield filename, return the partner's basename
    by swapping the channel token (_fitc <-> _trans), or None if neither token
    is present. Pure string logic — existence is checked by the caller."""
    stem, ext = os.path.splitext(name)
    if "_fitc" in stem:
        return stem.replace("_fitc", "_trans") + ext
    if "_trans" in stem:
        return stem.replace("_trans", "_fitc") + ext
    return None


def bf_partner_path(path, exists=os.path.exists):
    """Absolute path of the brightfield partner for `path`, or None if the
    filename has no channel token or the partner file is absent."""
    d, name = os.path.split(path)
    partner = bf_partner_name(name)
    if partner is None:
        return None
    cand = os.path.join(d, partner)
    return cand if exists(cand) else None


def load_image_any(path):
    """Load a TIFF for DISPLAY/COUNTING. Returns (arr, is_rgb):
      - grayscale -> 2-D array (native dtype)
      - colour    -> (H, W, 3) uint array (RGB / RGBA -> RGB)
    Unlike load_raw this keeps colour, because a brightfield capture may be a
    full-colour image. It is still never measured on for fluorescence scoring."""
    arr = np.squeeze(tifffile.imread(path))
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        return arr[..., :3], True
    if arr.ndim != 2:
        arr = np.atleast_2d(arr)
        if arr.ndim != 2:
            raise ValueError(f"unsupported brightfield shape {arr.shape}")
    return arr, False


def bf_to_gray(arr):
    """Collapse a brightfield array to a 2-D float32 intensity image.
    RGB -> Rec.601 luma; grayscale passes through."""
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[-1] >= 3:
        a = a.astype(np.float32)
        return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return a.astype(np.float32)


def composite_overlay(bf8, fl8, alpha=0.6, tint=(80, 255, 90)):
    """RGB8 composite: grayscale brightfield base + additive tinted fluorescence.
    `bf8`/`fl8` are 2-D uint8 (display-leveled) of equal shape; `alpha` scales
    how strongly the fluorescence (in `tint`) is laid over the brightfield.
    Display-only — never measured on."""
    base = np.stack([bf8] * 3, axis=-1).astype(np.float32)
    t = np.asarray(tint, dtype=np.float32) / 255.0
    glow = (fl8.astype(np.float32) / 255.0)[..., None] * t[None, None, :] * 255.0
    out = base + float(alpha) * glow
    np.clip(out, 0.0, 255.0, out=out)
    return out.astype(np.uint8)


def detect_cells_bf(bf, min_distance=18, sensitivity=0.5, smooth=2.0,
                    bg_sigma=25.0):
    """Count cells in a brightfield image and return their centres as
    [[x, y], ...]. Band-pass magnitude (|smoothed - large-scale background|)
    lights up both darker cell bodies and their bright halos; local maxima at
    least `min_distance` px apart are counted as cells. `sensitivity` in (0,1)
    raises the peak threshold (fewer, more confident calls). This is a counting
    heuristic, not a shape/area measurement — every call is an editable dot."""
    g = bf_to_gray(bf)
    g = ndi.gaussian_filter(g, max(0.3, float(smooth)))
    bgd = ndi.gaussian_filter(g, max(1.0, float(bg_sigma)))
    contrast = np.abs(g - bgd)
    m = float(contrast.max())
    if m <= 0:
        return []
    norm = contrast / m
    thr = float(np.clip(sensitivity, 0.02, 0.98)) * 0.6 + 0.03
    coords = peak_local_max(norm, min_distance=max(1, int(min_distance)),
                            threshold_rel=thr, exclude_border=False)
    return [[int(c), int(r)] for r, c in coords]  # (row, col) -> (x, y)


# --- Cellpose (pretrained cell segmentation) --------------------------------- #
# Optional heavy dependency. Imported lazily so the tool runs without it; when
# present it replaces the blob-count heuristic with a learned segmentation that
# handles confluent brightfield fields where thresholding fails.

_CP_MODEL = None          # cached model instance (loading is slow)
_CP_KIND = None           # "cyto" (Cellpose wrapper) or "model" (CellposeModel)
_CP_MODEL_TYPE = None     # the pretrained weights actually loaded (e.g. "cyto3")


def cellpose_version():
    """Installed cellpose version string, or '' if unavailable. Recorded with
    every segmentation so a run is reproducible against the exact model code."""
    try:
        import cellpose
        return str(getattr(cellpose, "version", getattr(cellpose, "__version__", "")))
    except Exception:
        return ""


def cellpose_available():
    """True if the cellpose package can be imported."""
    try:
        import cellpose  # noqa: F401
        return True
    except Exception:
        return False


def _load_cellpose_model():
    """Load and cache a pretrained CPU Cellpose model, tolerating the API
    differences between cellpose v2/v3 (Cellpose+model_type) and v4/SAM
    (CellposeModel). Returns (model, kind)."""
    global _CP_MODEL, _CP_KIND, _CP_MODEL_TYPE
    if _CP_MODEL is not None:
        return _CP_MODEL, _CP_KIND
    # Cellpose's CPU dynamics step builds a sparse COO tensor and can SEGFAULT
    # under multi-threaded MKL/OpenMP on Windows — the process dies with no Python
    # traceback (the GUI just vanishes). Pinning torch to a single thread is the
    # documented stabiliser and costs little on the small sub-field crops we run.
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    from cellpose import models
    model, kind, mtype = None, None, None
    # v2/v3: the Cellpose wrapper bundles a size model and takes model_type.
    if hasattr(models, "Cellpose"):
        for mt in ("cyto3", "cyto2", "cyto"):
            try:
                model = models.Cellpose(gpu=False, model_type=mt)
                kind, mtype = "cyto", mt
                break
            except Exception:
                continue
    # v4 (cellpose-SAM) or fallback: the unified CellposeModel with no size head.
    if model is None and hasattr(models, "CellposeModel"):
        try:
            model = models.CellposeModel(gpu=False)
            mtype = "default"
        except TypeError:
            model = models.CellposeModel(gpu=False, model_type="cyto3")
            mtype = "cyto3"
        kind = "model"
    if model is None:
        raise RuntimeError("cellpose is installed but no usable model class was found")
    _CP_MODEL, _CP_KIND, _CP_MODEL_TYPE = model, kind, mtype
    return model, kind


def masks_to_centroids(masks):
    """One [x, y] centroid per non-zero label in a Cellpose mask image."""
    masks = np.asarray(masks)
    ids = np.unique(masks)
    ids = ids[ids != 0]
    if ids.size == 0:
        return []
    centers = ndi.center_of_mass(np.ones(masks.shape, np.float32),
                                 labels=masks, index=list(ids))
    return [[int(round(c)), int(round(r))] for r, c in centers]


def detect_cells_cellpose(bf, diameter=0.0, flow_threshold=0.4,
                          cellprob_threshold=0.0):
    """Segment cells in a brightfield image with a pretrained Cellpose model and
    return one centroid [x, y] per cell mask. Runs on CPU. `diameter` <= 0 lets
    Cellpose estimate cell size automatically. The count is len(returned list)."""
    return masks_to_centroids(_cellpose_masks(
        bf, diameter, flow_threshold, cellprob_threshold))


def _cellpose_masks(bf, diameter=0.0, flow_threshold=0.4,
                    cellprob_threshold=0.0, meta_out=None):
    """Run Cellpose and return its integer label image (0 = background, each
    cell a distinct id). Centralised so both the centroid count and the
    per-cell fluorescence delineation read the SAME segmentation.

    If `meta_out` is a dict it is filled with the RESOLVED run parameters —
    crucially the diameter Cellpose actually used (auto-estimate when the input
    is 0), plus model_type, thresholds and the cellpose version — so the record
    reproduces the segmentation instead of just logging the 0 that was typed."""
    g = bf_to_gray(bf).astype(np.float32)
    model, kind = _load_cellpose_model()
    dia = float(diameter) if diameter and float(diameter) > 0 else None
    kw = dict(flow_threshold=float(flow_threshold),
              cellprob_threshold=float(cellprob_threshold))
    # Try the richest signature first, then progressively drop kwargs that the
    # installed cellpose version does not accept (channels/diameter changed in v4).
    for attempt in (
        lambda: model.eval(g, diameter=dia, channels=[0, 0], **kw),
        lambda: model.eval(g, diameter=dia, **kw),
        lambda: model.eval(g, **kw),
        lambda: model.eval(g),
    ):
        try:
            out = attempt()
            break
        except TypeError:
            continue
    else:
        out = model.eval(g)
    masks = out[0] if isinstance(out, (tuple, list)) else out
    if meta_out is not None:
        # The cyto wrapper returns (masks, flows, styles, diams); diams is the
        # auto-estimated diameter. CellposeModel omits it, so fall back to the
        # input, then the model's learned label diameter.
        resolved = None
        if isinstance(out, (tuple, list)) and len(out) >= 4:
            d = out[3]
            try:
                resolved = float(np.mean(d))
            except Exception:
                resolved = float(d) if d is not None else None
        if resolved is None:
            resolved = dia if dia is not None else (
                float(getattr(model, "diam_labels", 0)) or None)
        meta_out.update({
            "method": "cellpose",
            "cellpose_version": cellpose_version(),
            "model_type": _CP_MODEL_TYPE, "model_kind": kind,
            "diameter_input": float(diameter),
            "resolved_diameter": (round(float(resolved), 2)
                                  if resolved is not None else None),
            "flow_threshold": float(flow_threshold),
            "cellprob_threshold": float(cellprob_threshold)})
    return np.asarray(masks, dtype=np.int32)


def detect_cells_cellpose_labeled(bf, diameter=0.0, flow_threshold=0.4,
                                  cellprob_threshold=0.0, meta_out=None):
    """Like detect_cells_cellpose but also return the label image so the caller
    can integrate fluorescence inside each cell's true brightfield boundary.
    Returns (centroids, masks_label)."""
    masks = _cellpose_masks(bf, diameter, flow_threshold, cellprob_threshold,
                            meta_out=meta_out)
    return masks_to_centroids(masks), masks


# --- random sub-field sampling (keeps full resolution, shrinks the work) ----- #
# Cellpose on a full 5-MP field is minutes on CPU; a random crop at native
# resolution runs in seconds and preserves the texture the model needs. Each
# crop is an independent density sample of the same slide.

def random_field_origin(shape, size, rng):
    """Pick a size x size crop fully inside an (H, W) image. Returns
    (x0, y0, side) with side clamped to the image if the request is too big."""
    H, W = shape[:2]
    side = max(1, min(int(size), int(H), int(W)))
    x0 = int(rng.integers(0, W - side + 1))
    y0 = int(rng.integers(0, H - side + 1))
    return x0, y0, side


def crop_field(arr, x0, y0, side):
    """Crop [y0:y0+side, x0:x0+side] preserving any trailing channel axis."""
    return arr[int(y0):int(y0) + int(side), int(x0):int(x0) + int(side)]


def render_field_record(bf_crop, points_local, radius=6, tint=(255, 40, 40)):
    """8-bit RGB snapshot of an analysed crop with a ring drawn on every counted
    cell — the visual record saved alongside the number so the call is auditable."""
    g = bf_to_gray(bf_crop)
    lo, hi = auto_levels(g)
    g8 = compute_display(g, lo, hi, 1.0)
    rgb = np.ascontiguousarray(np.stack([g8, g8, g8], axis=-1))
    Hc, Wc = g8.shape
    for x, y in points_local:
        for rr in (int(radius), int(radius) - 1):
            if rr < 1:
                continue
            yy, xx = circle_perimeter(int(round(y)), int(round(x)), rr,
                                      shape=(Hc, Wc))
            rgb[yy, xx] = tint
    return rgb


def measure_cell_fluorescence(fl_raw, points, radius=12, n_bg=300, seed=11):
    """Per-cell fluorescence on the RAW (unscaled) fluorescence image.

    For each cell centre, take the mean raw intensity inside a disc of `radius`
    px. The field background is the median of `n_bg` equal-area random discs that
    avoid every cell disc; each cell's net score is (cell mean - background
    median). Measuring on raw data (never the display-scaled copy) keeps the
    firewall intact; the matched random background makes the score a specificity
    test, not just brightness. Returns (per_cell, bg_median, bg_means) where
    per_cell is a list of dicts {x, y, mean, net}."""
    from skimage.draw import disk as _disk
    H, W = fl_raw.shape[:2]
    fl = fl_raw
    if fl.ndim == 3:
        fl = fl[..., :3].mean(axis=2)
    fl = fl.astype(np.float64)
    r = int(radius)
    cellmask = np.zeros((H, W), dtype=bool)
    means = []
    for x, y in points:
        rr, cc = _disk((float(y), float(x)), r, shape=(H, W))
        if rr.size == 0:
            means.append(float("nan"))
            continue
        cellmask[rr, cc] = True
        means.append(float(fl[rr, cc].mean()))
    rng = np.random.default_rng(seed)
    bg = []
    tries = 0
    while len(bg) < n_bg and tries < n_bg * 40:
        tries += 1
        cx = int(rng.integers(r, max(r + 1, W - r)))
        cy = int(rng.integers(r, max(r + 1, H - r)))
        rr, cc = _disk((cy, cx), r, shape=(H, W))
        if cellmask[rr, cc].any():
            continue
        bg.append(float(fl[rr, cc].mean()))
    bg_med = float(np.median(bg)) if bg else 0.0
    per_cell = [{"x": int(px), "y": int(py), "mean": m, "net": m - bg_med}
                for (px, py), m in zip(points, means)]
    return per_cell, bg_med, np.asarray(bg, dtype=float)


def _bilinear_sample(g, xs, ys):
    """Bilinear-interpolate image `g` at float coords (xs, ys), edge-clamped."""
    H, W = g.shape[:2]
    x0 = np.clip(np.floor(xs).astype(int), 0, W - 1)
    y0 = np.clip(np.floor(ys).astype(int), 0, H - 1)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    fx = np.clip(xs - x0, 0, 1)
    fy = np.clip(ys - y0, 0, 1)
    top = g[y0, x0] * (1 - fx) + g[y0, x1] * fx
    bot = g[y1, x0] * (1 - fx) + g[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def _circular_smooth(v, win=5):
    """Wrap-around median filter for a closed radial profile (removes spikes)."""
    n = len(v)
    if n == 0 or win <= 1:
        return v
    half = win // 2
    ext = np.concatenate([v[-half:], v, v[:half]])
    return np.array([np.median(ext[i:i + win]) for i in range(n)])


def radial_edge_mask(gray, cx, cy, r_typ, r_min_frac=0.35, r_max_frac=1.7,
                     n_angles=120, n_harmonics=4):
    """Delineate one cell centred at (cx, cy) by following its brightfield
    border. Rays are cast outward from the centre; along each ray the radius of
    STEEPEST intensity change between r_min and r_max marks the cell edge (the
    high-contrast border the operator sees). r_min/r_max are scaled from the
    typical auto-detected cell radius `r_typ`, so hand-added cells are sized
    consistently with Cellpose's calls.

    Cells are smooth round/oblong bodies, so the raw per-ray edge picks (which
    weave in and out wherever a neighbour or noise gives a stronger local
    gradient) are regularised into a smooth closed curve: rays with no clear
    edge are dropped and refilled by circular interpolation from their
    neighbours, then the radial profile is low-passed to its first
    `n_harmonics` Fourier components. Keeping only harmonics 0-4 admits an
    offset (h1) and a single elongation (h2) plus gentle bending, which is
    exactly a round/oblong outline — no star-burst spikes. Returns a bool mask."""
    from skimage.draw import polygon as _poly, disk as _disk
    H, W = gray.shape[:2]
    g = gray.astype(np.float64)
    if g.ndim == 3:
        g = g[..., :3].mean(axis=2)
    r_typ = max(3.0, float(r_typ))
    r_min = max(1.0, r_min_frac * r_typ)
    r_max = max(r_min + 2.0, r_max_frac * r_typ)
    nr = max(8, int(np.ceil(r_max - r_min)) + 1)
    radii = np.linspace(r_min, r_max, nr)
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    # sample every ray at every radius -> (n_angles, nr) intensity grid
    xs = cx + np.outer(ca, radii)
    ys = cy + np.outer(sa, radii)
    prof = _bilinear_sample(g, xs, ys)
    # smooth each ray along the radius (3-tap) so single-pixel noise does not
    # masquerade as an edge before we take the gradient.
    prof[:, 1:-1] = 0.25 * (prof[:, :-2] + 2.0 * prof[:, 1:-1] + prof[:, 2:])
    grad = np.abs(np.diff(prof, axis=1))                 # (n_angles, nr-1)
    thr = float(np.median(grad) + 0.5 * np.std(grad))    # weak-edge floor
    k = np.argmax(grad, axis=1)
    peak = grad[np.arange(n_angles), k]
    mid = 0.5 * (radii[:-1] + radii[1:])
    edge_r = np.where(peak >= thr, mid[k], np.nan)       # weak rays -> unknown
    valid = ~np.isnan(edge_r)
    if valid.sum() < max(6, int(0.15 * n_angles)):
        edge_r = np.full(n_angles, r_typ)                # too little to trust
    else:
        idx = np.where(valid)[0]                         # circular interpolation
        xp = np.concatenate([angles[idx] - 2 * np.pi, angles[idx],
                             angles[idx] + 2 * np.pi])
        fp = np.tile(edge_r[idx], 3)
        edge_r = np.interp(angles, xp, fp)
    edge_r = _circular_smooth(edge_r, win=7)
    coef = np.fft.rfft(edge_r)                           # low-pass -> smooth body
    coef[n_harmonics + 1:] = 0
    edge_r = np.fft.irfft(coef, n=n_angles)
    edge_r = np.clip(edge_r, r_min, r_max)
    px = cx + edge_r * ca
    py = cy + edge_r * sa
    rr, cc = _poly(py, px, shape=(H, W))
    mask = np.zeros((H, W), dtype=bool)
    if rr.size:
        mask[rr, cc] = True
    if not mask.any():                                   # degenerate polygon
        rr, cc = _disk((int(round(cy)), int(round(cx))),
                       max(1, int(round(r_typ))), shape=(H, W))
        mask[rr, cc] = True
    return mask


def build_cell_label_map(shape, masks_label, points, is_manual, synth_radius,
                         edge_gray=None, edge_r_typ=None):
    """Assign every marked cell a pixel territory, id = point index + 1.

    Cells the brightfield Cellpose found keep their true mask outline. Cells the
    user hand-added (Cellpose missed them) are delineated from the brightfield
    by a radial edge search (`radial_edge_mask`) when `edge_gray` is supplied,
    sized to the typical auto-cell radius `edge_r_typ`; without a brightfield
    they fall back to a synthetic disc of `synth_radius`. Auto points that land
    on background take the same edge/disc path. First claim wins, so a later
    cell never overwrites pixels already assigned. Returns an int32 label."""
    from skimage.draw import disk as _disk
    H, W = int(shape[0]), int(shape[1])
    out = np.zeros((H, W), dtype=np.int32)
    r = max(1, int(round(synth_radius)))
    r_typ = float(edge_r_typ) if edge_r_typ else float(synth_radius)
    claimed_src = set()
    for i, ((x, y), man) in enumerate(zip(points, is_manual), start=1):
        xi, yi = int(round(x)), int(round(y))
        placed = False
        if masks_label is not None and not man and 0 <= yi < H and 0 <= xi < W:
            src = int(masks_label[yi, xi])
            if src > 0 and src not in claimed_src:
                out[(masks_label == src) & (out == 0)] = i
                claimed_src.add(src)
                placed = True
        if not placed and edge_gray is not None:
            m = radial_edge_mask(edge_gray, xi, yi, r_typ)
            free = m & (out == 0)
            if free.any():
                out[free] = i
                placed = True
        if not placed:
            rr, cc = _disk((yi, xi), r, shape=(H, W))
            free = out[rr, cc] == 0
            out[rr[free], cc[free]] = i
    return out


def empty_label_ids(label_map, n_cells):
    """Ids in 1..n_cells that own ZERO pixels. First-claim-wins means a marker
    dropped on top of an already-claimed cell can end up with no territory at
    all; such an ROI measures as area 0 / raw_mean NaN and poisons any pooled
    mean it reaches. Reject these before measuring, not downstream."""
    n = int(n_cells)
    if n <= 0:
        return []
    counts = np.bincount(np.asarray(label_map).ravel(), minlength=n + 1)
    return [i for i in range(1, n + 1) if counts[i] == 0]


def label_at_or_near(label_map, cx, cy, search_r):
    """Cell id under (cx, cy); if that pixel is background, the id of the
    nearest non-background pixel within `search_r`, else 0. Used to decide which
    cell a click is editing when the operator clicks just outside its border."""
    H, W = label_map.shape[:2]
    xi, yi = int(round(cx)), int(round(cy))
    if 0 <= yi < H and 0 <= xi < W and label_map[yi, xi] > 0:
        return int(label_map[yi, xi])
    from skimage.draw import disk as _disk
    rr, cc = _disk((yi, xi), max(1, int(round(search_r))), shape=(H, W))
    vals = label_map[rr, cc]
    nz = vals > 0
    if not nz.any():
        return 0
    ys, xs = rr[nz], cc[nz]
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    return int(vals[nz][int(np.argmin(d2))])


def paint_expand(label_map, cid, cx, cy, brush_r):
    """Grow cell `cid` outward: claim BACKGROUND pixels (only) inside a brush
    disc at (cx, cy). Never steals from a neighbouring cell, so overlaps stay
    where the two borders already met. Edits `label_map` in place; returns it."""
    from skimage.draw import disk as _disk
    rr, cc = _disk((int(round(cy)), int(round(cx))),
                   max(1, int(round(brush_r))), shape=label_map.shape[:2])
    sel = label_map[rr, cc] == 0
    label_map[rr[sel], cc[sel]] = int(cid)
    return label_map


def paint_remove(label_map, cid, cx, cy, brush_r):
    """Trim cell `cid`: clear its pixels (only) inside a brush disc at (cx, cy)
    back to background. Restricting to `cid` means a brush straddling two cells
    only carves the intended one. Edits `label_map` in place; returns it."""
    from skimage.draw import disk as _disk
    rr, cc = _disk((int(round(cy)), int(round(cx))),
                   max(1, int(round(brush_r))), shape=label_map.shape[:2])
    sel = label_map[rr, cc] == int(cid)
    label_map[rr[sel], cc[sel]] = 0
    return label_map


def _annulus_bg(fl, mask_i, occ8, outer_iter):
    """Raw values in the local background annulus of one cell: a ring `outer_iter`
    px out from the cell edge, minus any pixel within the shared moat `occ8` (so
    a neighbour's halo never contaminates the estimate). Computed on the cell's
    padded bbox so a full-field 399-cell measure stays cheap. Returns the raw
    values in the ring (may be empty)."""
    ys, xs = np.where(mask_i)
    if ys.size == 0:
        return np.empty(0, np.float64)
    H, W = mask_i.shape
    m = int(outer_iter) + 2
    y0 = max(0, int(ys.min()) - m); y1 = min(H, int(ys.max()) + m + 1)
    x0 = max(0, int(xs.min()) - m); x1 = min(W, int(xs.max()) + m + 1)
    sub = mask_i[y0:y1, x0:x1]
    grown = ndi.binary_dilation(sub, iterations=int(outer_iter))
    ring = grown & ~sub & ~occ8[y0:y1, x0:x1]
    return fl[y0:y1, x0:x1][ring]


def _focus_score(bf_gray, mask):
    """Variance of the Laplacian of the brightfield inside a cell — a standard
    sharpness proxy. Low = out of focus / debris; lets analysis flag cells whose
    membership (and thus intensity) is untrustworthy. NaN if no brightfield."""
    if bf_gray is None:
        return float("nan")
    g = bf_gray
    if g.ndim == 3:
        g = g[..., :3].mean(axis=2)
    lap = ndi.laplace(g.astype(np.float64))
    v = lap[mask]
    return float(v.var()) if v.size else float("nan")


def label_map_to_polygons(label_map, n_cells, x0=0, y0=0):
    """Each cell's ROI as a closed polygon in FULL-image coordinates.

    The label mask (saved alongside as an npz) is the authoritative ROI; these
    polygons are the portable, human-readable form so the territory can be
    re-rasterised by any tool without this codebase. Returns {cell_id:
    [[x_full, y_full], ...]}; a cell with no pixels maps to an empty list. When a
    mask has holes/islands the largest contour is kept."""
    polys = {}
    for i in range(1, int(n_cells) + 1):
        mask = label_map == i
        if not mask.any():
            polys[i] = []
            continue
        padded = np.pad(mask.astype(np.float32), 1)
        cs = find_contours(padded, 0.5)
        if not cs:
            polys[i] = []
            continue
        c = max(cs, key=len)                      # (row, col), +1 from the pad
        polys[i] = [[float(cc - 1 + x0), float(rr - 1 + y0)] for rr, cc in c]
    return polys


def shift_label_map(label_map, dy, dx):
    """Integer-shift a label map by (dy, dx) without wrapping.

    Exposed edges are filled with 0 (background). Label ids are preserved
    exactly (no interpolation). Positive dy shifts down, positive dx shifts
    right — i.e. a label at (r, c) moves to (r+dy, c+dx).
    """
    dy = int(round(dy)); dx = int(round(dx))
    if dy == 0 and dx == 0:
        return label_map
    out = np.zeros_like(label_map)
    H, W = label_map.shape[:2]
    # source rows [sy0, sy1) map to dest rows [dy0, dy1)
    sy0 = max(0, -dy); sy1 = min(H, H - dy)
    dy0 = max(0, dy);  dy1 = min(H, H + dy)
    sx0 = max(0, -dx); sx1 = min(W, W - dx)
    dx0 = max(0, dx);  dx1 = min(W, W + dx)
    if sy1 > sy0 and sx1 > sx0:
        out[dy0:dy1, dx0:dx1] = label_map[sy0:sy1, sx0:sx1]
    return out


def estimate_channel_shift(fitc, trans, max_shift=40, upsample=8):
    """Estimate the (dy, dx) that aligns TRANS-derived masks onto FITC.

    The ECHO scope saves FITC and TRANS as separate captures with a small,
    fixed optical offset, so a brightfield-segmented label map lands a few px
    off the fluorescent cells. Returns integer (dy, dx, response) where
    (dy, dx) is the shift to APPLY to the TRANS label map to register it onto
    FITC. Rejects shifts beyond `max_shift` or non-finite results (returns
    (0, 0, response)); returns (0, 0, 0.0) if registration is unavailable.
    """
    try:
        from skimage.registration import phase_cross_correlation
    except Exception:
        return 0, 0, 0.0
    try:
        f = np.asarray(fitc, dtype=np.float64)
        t = np.asarray(trans, dtype=np.float64)
        if f.shape != t.shape or f.size == 0:
            return 0, 0, 0.0
        fs = f.std(); ts = t.std()
        if fs <= 0 or ts <= 0:
            return 0, 0, 0.0
        fz = (f - f.mean()) / fs
        tz = (t - t.mean()) / ts
        shift, error, _phase = phase_cross_correlation(
            fz, tz, upsample_factor=upsample)
        dy, dx = float(shift[0]), float(shift[1])
        resp = float(1.0 - error) if error == error else 0.0
        if not (np.isfinite(dy) and np.isfinite(dx)):
            return 0, 0, resp
        if abs(dy) > max_shift or abs(dx) > max_shift:
            return 0, 0, resp
        return int(round(dy)), int(round(dx)), resp
    except Exception:
        return 0, 0, 0.0


def integrate_cells(fl_raw, label_map, n_cells, black, exposure_ms,
                    bf_gray=None, sat_level=SAT_LEVEL, bg_surface=None,
                    crop_origin=(0, 0), pedestal_dn=PEDESTAL_DN,
                    positive_ids=None, manual_bg=None):
    """Integrated per-cell fluorescence inside each delineated territory.

    Firewall: pixel membership comes from the (display-independent) label map;
    every intensity below is summed on the RAW 16-bit data.

    Background is the order-2 polynomial illumination surface
    (`poly2_background_full_frame`) fit to block-wise low percentiles outside a
    shared moat and evaluated at each cell's centroid — the SAME primary
    estimator as `measure_subfield`, so the two measurement paths produce
    comparable numbers from identical pixels. Pass `bg_surface` (coefficients
    fit on the WHOLE field) plus `crop_origin` to evaluate a full-frame surface
    at each cell's absolute position; a surface fit inside a small window has
    too few cell-free pixels to constrain 6 coefficients and diverges badly on
    confluent fields. A local
    annulus median is retained as a CROSS-CHECK only (never subtracted): when it
    disagrees with the surface by more than 2x its MAD, `annulus_disagreement` is
    flagged for review. The surface removes vignetting/stray-light gradients that
    a single global background cannot.

    `positive_ids` is the set of label ids the OPERATOR scored as
    fluorescence-positive. Positivity is not computed here and is not inferred
    from intensity: it used to be `median(cell) > black`, which made a
    scientific call depend on where the display slider happened to sit, and it
    could not distinguish a genuinely bright cell from a bright field. Pass
    `None` to leave every cell unscored (`positive_call="unscored"`), which is
    honest about the absence of a call rather than silently reporting zero.

    `black` is retained only for `n_sig_px`, a display-dependent diagnostic.

    `manual_bg` is the operator's own background constant, from regions they
    drew as cell-free. It is recorded ALONGSIDE the automatic surface and never
    replaces it: `net_local` stays the surface-subtracted number so existing
    results remain comparable, while `net_local_manual` gives the back-to-back
    read on the same cells. None leaves the manual columns blank.

    Per cell we report both an area-normalised mean (`net_mean`, comparable
    across cell sizes) and the raw territory sum (`net_sum`).
    `net_mean_per_ms_provisional` divides by exposure. It is PROVISIONAL: dividing
    by exposure only linearises signal after a per-pixel dark-frame subtraction
    and flat-field correction, neither of which is applied here (dark_flat_applied
    is False in the CSV). Do cross-exposure comparisons only after that
    correction in analyze_plates.py.

    QC per cell: `touches_border` (clipped by the analysis window — unreliable
    area), `frac_saturated`/`cell_max` (pixels at `sat_level`). qc_pass_intensity
    fails on either; qc_pass_proportion tolerates saturation (a saturated cell is
    still unambiguously positive) but not clipping.

    Returns (per_cell, field_bg_median, field_total_net, field_total_net_per_ms,
    n_detectable, bg_meta)."""
    fl = fl_raw
    if fl.ndim == 3:
        fl = fl[..., :3].mean(axis=2)
    fl = fl.astype(np.float64)
    H, W = label_map.shape[:2]
    cells = label_map > 0
    occ8 = ndi.binary_dilation(cells, iterations=8)
    # Primary background: robust order-2 illumination surface outside an 18-px
    # moat. Prefer a surface fit on the WHOLE field (passed in) over one fit
    # inside this window; ox/oy shift centroids into that surface's frame.
    ox, oy = int(crop_origin[0]), int(crop_origin[1])
    if bg_surface is not None:
        coeffs = np.asarray(bg_surface, np.float64)
        bg_meta = {"bg_fit_scope": "full_frame_precomputed"}
    else:
        ox = oy = 0
        coeffs, bg_meta = poly2_background_full_frame(fl, cells, dilate_px=18)
    # Field-level background for reporting only (NOT subtracted): median outside
    # the shared moat so cell halos never inflate it. Guarded — widen the
    # exclusion back to ~cells, then the whole field, if the moat leaves too few
    # pixels (dense/confluent field) rather than dividing by an empty selection.
    field_bg = 0.0
    for _sel in (~occ8, ~cells):
        if int(_sel.sum()) >= 32:
            field_bg = float(np.median(fl[_sel])); break
    else:
        field_bg = float(np.median(fl))  # labeled guard: whole-field (confluent)
    exp = float(exposure_ms) if exposure_ms and float(exposure_ms) > 0 else None
    pos = set() if positive_ids is None else {int(i) for i in positive_ids}
    pos_src = "unscored" if positive_ids is None else "manual"
    per_cell = []
    tot_net = 0.0
    n_det = 0
    mbg = None if manual_bg is None else float(manual_bg)
    e_ms = float(exposure_ms) if exposure_ms else 0.0
    m_inv = (1.0 / e_ms) if e_ms > 0 else float("nan")

    def manual_cols(cell_mean):
        """The operator-background twin of net_local, for the same cell."""
        if mbg is None or not np.isfinite(cell_mean):
            return {"bg_manual": float("nan"),
                    "net_local_manual": float("nan"),
                    "net_local_manual_rate": float("nan")}
        nlm = float(cell_mean) - mbg
        return {"bg_manual": mbg, "net_local_manual": nlm,
                "net_local_manual_rate": nlm * m_inv}

    for i in range(1, int(n_cells) + 1):
        mask = label_map == i
        area = int(mask.sum())
        if area == 0:
            per_cell.append({
                "area": 0, "mean": float("nan"), "cell_median": float("nan"),
                "cell_max": 0.0, "n_sat_px": 0, "frac_saturated": 0.0,
                "bg_value_used": float("nan"), "bg_method": "",
                "bg_annulus_median": float("nan"), "bg_annulus_mad": float("nan"),
                "bg_annulus_area_px": 0, "annulus_disagreement": False,
                "integrated_raw": 0.0, "net_sum": 0.0, "integrated_net": 0.0,
                "net_mean": float("nan"),
                "net_mean_per_ms_provisional": float("nan"),
                "n_sig_px": 0, "detectable": False,
                "positive_call": pos_src, "touches_border": False,
                "focus_score": float("nan"),
                "qc_pass_intensity": False, "qc_pass_proportion": False,
                **cell_metric_set(float("nan"), float("nan"), exposure_ms,
                                  pedestal_dn),
                **manual_cols(float("nan"))})
            continue
        vals = fl[mask]
        ys, xs = np.where(mask)
        # Primary: evaluate the illumination surface at this cell's centroid.
        cx_l, cy_l = float(xs.mean()), float(ys.mean())
        bg = float(eval_poly2(coeffs, [cx_l + ox], [cy_l + oy])[0])
        bg_method = "poly2_surface"
        # Cross-check only: local annulus median (never subtracted). Flag when it
        # disagrees with the surface by more than 2x its MAD.
        ring = _annulus_bg(fl, mask, occ8, outer_iter=23)
        if ring.size:
            ann = float(np.median(ring))
            ann_mad = float(np.median(np.abs(ring - ann)))
            disagree = bool(ann_mad == ann_mad
                            and abs(bg - ann) > 2.0 * max(ann_mad, 1e-9))
        else:
            ann, ann_mad, disagree = float("nan"), float("nan"), False
        integ_raw = float(vals.sum())
        net_sum = float(integ_raw - bg * area)
        net_mean = net_sum / area
        cell_max = float(vals.max())
        n_sat = int((vals >= sat_level).sum())
        frac_sat = n_sat / area
        touches = bool(ys.min() == 0 or xs.min() == 0
                       or ys.max() == H - 1 or xs.max() == W - 1)
        n_sig = int((vals > black).sum())
        detectable = i in pos
        per_ms = (net_mean / exp) if exp else float("nan")
        qc_int = bool((not touches) and n_sat == 0)
        qc_prop = bool(not touches)
        row = {
            "area": area, "mean": float(vals.mean()),
            "cell_median": float(np.median(vals)), "cell_max": cell_max,
            "n_sat_px": n_sat, "frac_saturated": frac_sat,
            "bg_value_used": bg, "bg_method": bg_method,
            "bg_annulus_median": ann, "bg_annulus_mad": ann_mad,
            "bg_annulus_area_px": int(ring.size),
            "annulus_disagreement": disagree,
            "integrated_raw": integ_raw, "net_sum": net_sum,
            "integrated_net": net_sum, "net_mean": net_mean,
            "net_mean_per_ms_provisional": per_ms,
            "n_sig_px": n_sig, "detectable": detectable,
            "positive_call": pos_src, "touches_border": touches,
            "focus_score": _focus_score(bf_gray, mask),
            "qc_pass_intensity": qc_int, "qc_pass_proportion": qc_prop}
        row.update(cell_metric_set(float(vals.mean()), bg, exposure_ms,
                                   pedestal_dn))
        row.update(manual_cols(float(vals.mean())))
        per_cell.append(row)
        tot_net += net_sum
        if detectable:
            n_det += 1
    tot_per_ms = (tot_net / exp) if exp else float("nan")
    return per_cell, field_bg, tot_net, tot_per_ms, n_det, bg_meta


def summarize_field_integrated(per_cell, is_manual, bg_med, exposure_ms,
                               field_total_net, field_total_net_per_ms,
                               n_detectable):
    """One master-CSV row's worth of integrated-fluorescence stats for a field.

    Field aggregates here are THRESHOLD-FREE (mean_intensity_all) or come from
    the operator's own positive/negative scoring (n_detectable, pct_detectable,
    mean_intensity_detectable) — no intensity threshold is applied anywhere in
    this function. Those three are None, not 0, when the field was never scored,
    so an unmade call is never averaged in as a field of negatives.
    The frozen NEG-derived positivity call — and therefore
    pct_positive / mean_intensity_positive — is deliberately NOT computed at
    acquisition; it is applied later in analyze_plates.py against a versioned
    threshold config, and can then be checked against the operator's calls."""
    nets = np.array([c["integrated_net"] for c in per_cell], dtype=float)
    # Intensity aggregates use area-normalised means and exclude clipped /
    # saturated cells so a single bad cell cannot skew the field.
    good = [c for c in per_cell if c.get("qc_pass_intensity")]
    means = np.array([c["net_mean"] for c in good], dtype=float)
    det_means = np.array([c["net_mean"] for c in good if c["detectable"]],
                         dtype=float)
    n_auto = sum(1 for m in is_manual if not m)
    n_man = sum(1 for m in is_manual if m)
    n_qc = len(good)
    # An unscored field must not report zero positives: "nobody looked" and
    # "the operator looked and found none" are different results, and collapsing
    # them to 0 would quietly pull the condition mean down.
    scored = any(c.get("positive_call") == "manual" for c in per_cell)
    # Back-to-back read: the same cells summarised against each background. Both
    # medians are carried so a divergence is visible at the field level, without
    # either one being promoted -- net_local stays the surface-subtracted number.
    nl_a = np.array([c["net_local"] for c in per_cell
                     if np.isfinite(c.get("net_local", float("nan")))])
    nl_m = np.array([c["net_local_manual"] for c in per_cell
                     if np.isfinite(c.get("net_local_manual", float("nan")))])
    bgm = [c["bg_manual"] for c in per_cell
           if np.isfinite(c.get("bg_manual", float("nan")))]
    return {"n_total": len(per_cell), "n_auto": n_auto, "n_manual": n_man,
            "bg_manual": float(bgm[0]) if bgm else None,
            "net_local_median": float(np.median(nl_a)) if nl_a.size else None,
            "net_local_manual_median": (float(np.median(nl_m))
                                        if nl_m.size else None),
            # How much of this field was hand-drawn rather than segmented. A
            # field carried by manual ROIs is operator-dependent, so this has to
            # be visible next to the numbers it produced, not buried in counts.
            "manual_frac": (n_man / len(per_cell)) if per_cell else 0.0,
            "n_detectable": int(n_detectable) if scored else None,
            "positive_call": "manual" if scored else "unscored",
            "bg_median": float(bg_med),
            "exposure_ms": float(exposure_ms),
            "field_total_net": float(field_total_net),
            "field_total_net_per_ms": float(field_total_net_per_ms),
            "cell_net_median": float(np.median(nets)) if nets.size else 0.0,
            "cell_net_mean": float(np.mean(nets)) if nets.size else 0.0,
            "n_qc_intensity": n_qc,
            "mean_intensity_all": float(means.mean()) if means.size else float("nan"),
            "pct_detectable": (float(det_means.size) / n_qc * 100.0
                               if (scored and n_qc) else None),
            "mean_intensity_detectable": (float(det_means.mean())
                                          if det_means.size else None),
            # Frozen-threshold outputs — populated by analyze_plates.py, null here.
            "pct_positive": None, "mean_intensity_positive": None}


def bg_qc_lines(su):
    """QC text for the background(s), showing auto and operator side by side.

    Both are shown whenever both exist so the choice between them is made from
    the numbers rather than from whichever one the panel happened to print."""
    line = f"background median (auto): {su['bg_median']:.0f}"
    if su.get("bg_manual") is None:
        return line + "   [no operator regions drawn]"
    line += f"   (operator): {su['bg_manual']:.0f}"
    a, m = su.get("net_local_median"), su.get("net_local_manual_median")
    if a is not None and m is not None:
        line += (f"\nmedian net_local  auto: {a:.1f}   operator: {m:.1f}"
                 f"   (diff {m - a:+.1f})")
    return line


import re as _re


def condition_of_field(field_name):
    """'S1b-eGFP-500nM-1_0003' -> 'S1b-eGFP-500nM-1' (strip the trailing index)."""
    return _re.sub(r"_(\d+)$", "", field_name)


def parse_field_metadata(stem):
    """Best-effort parse of experimental factors out of a field filename stem.

    Filenames encode acquisition-time factors as free text; we lift the common
    ones into their own columns so downstream analysis never has to re-parse the
    string. Every field degrades to None/'' when the pattern is absent -- this is
    a convenience layer, not a schema contract, so a miss must never raise.

    'T=30min,S1b-eGFP-500nM-1_0002_fitc' ->
        condition='T=30min,S1b-eGFP-500nM-1', concentration_nM=500,
        replicate_id=1, timepoint='30min', field_index=2, channel='fitc'
    """
    s = str(stem)
    # Trailing channel token (fitc/trans/gfp/dapi/txred...), stripped for parsing.
    channel = None
    m = _re.search(r"_(fitc|trans|gfp|egfp|dapi|txred|cy5|bf|phase)$", s, _re.I)
    if m:
        channel = m.group(1).lower()
        s = s[: m.start()]
    # Trailing numeric field index (e.g. _0002).
    field_index = None
    m = _re.search(r"_(\d+)$", s)
    if m:
        field_index = int(m.group(1))
    condition = condition_of_field(s)
    # Concentration like 500nM / 50 nM / 1uM (normalised to nM where possible).
    concentration_nM = None
    m = _re.search(r"(\d+(?:\.\d+)?)\s*(nM|uM|\u00b5M|mM)", condition, _re.I)
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "um" or unit == "\u00b5m":
            val *= 1000.0
        elif unit == "mm":
            val *= 1_000_000.0
        concentration_nM = int(val) if val == int(val) else val
    # Replicate: trailing -<n> on the condition (S1b-eGFP-500nM-1 -> 1).
    replicate_id = None
    m = _re.search(r"-(\d+)$", condition)
    if m:
        replicate_id = int(m.group(1))
    # Timepoint: T=<value> up to the next comma.
    timepoint = None
    m = _re.search(r"T=([^,]+)", condition, _re.I)
    if m:
        timepoint = m.group(1).strip()
    # Well id: a plate-style token like A01 / H12 as its own dash/comma segment.
    well_id = None
    m = _re.search(r"(?:^|[,_\-])([A-H](?:0[1-9]|1[0-2]))(?:$|[,_\-])", condition)
    if m:
        well_id = m.group(1)
    return {
        "condition": condition,
        "concentration_nM": concentration_nM,
        "replicate_id": replicate_id,
        "well_id": well_id,
        "timepoint": timepoint,
        "field_index": field_index,
        "channel": channel,
    }


def discover_conditions(exp_dir, exists=os.path.isdir, lister=os.listdir):
    """Map condition -> ordered list of field-folder names under exp_dir.

    A field folder is any sub-directory named '<condition>_<index>'. Fields are
    sorted by their numeric index so the series runs in capture order."""
    out = {}
    for name in lister(exp_dir):
        if not exists(os.path.join(exp_dir, name)):
            continue
        m = _re.match(r"^(.*)_(\d+)$", name)
        if not m:
            continue
        out.setdefault(m.group(1), []).append((int(m.group(2)), name))
    return {c: [n for _, n in sorted(v)] for c, v in out.items()}


def field_channel_paths(exp_dir, field_name):
    """Return {'fitc': path, 'trans': path} for a field folder, or None each if
    that channel's TIFF is missing. Prefers .tiff over .jpg."""
    d = os.path.join(exp_dir, field_name)
    out = {}
    for ch in ("fitc", "trans"):
        p = None
        for ext in (".tiff", ".tif"):
            cand = os.path.join(d, f"{field_name}_{ch}{ext}")
            if os.path.exists(cand):
                p = cand
                break
        out[ch] = p
    return out


def series_field_origin(shape, size, seed, index):
    """Deterministic sub-field origin for field `index` in a series: a fixed
    (seed, index) pair always yields the same crop, so a run is reproducible and
    the same crop is applied to every light channel of that field."""
    rng = np.random.default_rng([int(seed), int(index)])
    return random_field_origin(shape, int(size), rng)


def parse_echo_usercomment(raw):
    """Lift acquisition settings out of the ECHO/Point-Grey EXIF UserComment.

    The camera writes a JSON blob into EXIF tag 37510 (UserComment), preceded by
    an 8-byte character-code prefix (e.g. b'ASCII\\x00\\x00\\x00') and sometimes
    trailing NULs. We recover exposure (ms), gain, LED intensity, the physical
    channel name and the effective pixel size (um). Best-effort: any miss yields
    None, never an exception, so a nonstandard file degrades quietly."""
    out = {"exposure_ms": None, "gain": None, "led_intensity": None,
           "channel": None, "pixel_size_um": None}
    try:
        if isinstance(raw, (bytes, bytearray)):
            b = bytes(raw)
            # Strip the 8-byte EXIF character-code prefix when present.
            if len(b) > 8 and b[:5] in (b"ASCII", b"UNICO", b"JIS\x00\x00"):
                b = b[8:]
            text = b.decode("utf-8", "replace")
        else:
            text = str(raw)
        text = text.split("\x00", 1)[0].strip()
        start = text.find("{")
        if start < 0:
            return out
        d = json.loads(text[start:])
    except Exception:
        return out
    ics = d.get("imageCreationSummary", {}) if isinstance(d, dict) else {}
    if isinstance(ics, dict):
        out["exposure_ms"] = ics.get("exposure")
        out["gain"] = ics.get("gain")
        out["led_intensity"] = ics.get("ledIntensity")
        out["channel"] = ics.get("physicalChannelName")
    if isinstance(d, dict):
        out["pixel_size_um"] = d.get("effectivePixelSize")
    return out


def extract_acquisition_metadata(path):
    """Read per-image acquisition settings (exposure/gain/pixel size) from the
    TIFF's EXIF UserComment via PIL. Returns the same dict as
    parse_echo_usercomment; all-None if EXIF/PIL is unavailable. I/O wrapper --
    never raises so a load path can call it unconditionally."""
    blank = {"exposure_ms": None, "gain": None, "led_intensity": None,
             "channel": None, "pixel_size_um": None}
    try:
        from PIL import Image
        im = Image.open(path)
        exif = im.getexif()
        uc = None
        try:
            uc = exif.get_ifd(0x8769).get(37510)   # EXIF IFD -> UserComment
        except Exception:
            uc = None
        if uc is None:
            return blank
        return parse_echo_usercomment(uc)
    except Exception:
        return blank


def flat_series_members(image_path, lister=os.listdir):
    """Ordered list of sibling FITC images that form one named series.

    A 'series' = every '<...>_fitc.(tif|tiff)' file in the SAME directory whose
    condition prefix (per parse_field_metadata) matches image_path's, sorted by
    numeric field index. Lets a flat folder of wells be looped without any
    sub-folder structure. `lister` is injectable for testing."""
    d = os.path.dirname(os.path.abspath(image_path))
    stem = os.path.splitext(os.path.basename(image_path))[0]
    cond = parse_field_metadata(stem)["condition"]
    members = []
    for name in lister(d):
        m = _re.search(r"_(fitc)\.(tiff?|jpg)$", name, _re.I)
        if not m or m.group(2).lower() == "jpg":
            continue
        s = os.path.splitext(name)[0]
        fm = parse_field_metadata(s)
        if fm["condition"] != cond:
            continue
        idx = fm["field_index"] if fm["field_index"] is not None else 0
        members.append((idx, name.lower(), os.path.join(d, name)))
    return [p for _, _, p in sorted(members)]


def next_series_member(members, current_path):
    """The member after current_path in an ordered series list, or None when
    current is last/absent. Path comparison is case-insensitive + normalised so
    a browsed path and a listed path match on Windows."""
    def norm(p):
        return os.path.normcase(os.path.abspath(p))
    cur = norm(current_path)
    normed = [norm(p) for p in members]
    if cur not in normed:
        return None
    i = normed.index(cur)
    return members[i + 1] if i + 1 < len(members) else None


def analysis_out_dir(image_path, rid):
    """Where analysis outputs for one replicate live: a clearly-labelled
    'ChromeCut_analysis/<rid>' folder in the SAME directory as the analysed
    images, so results travel with the data. Returns the path (not created)."""
    d = os.path.dirname(os.path.abspath(image_path))
    return os.path.join(d, "ChromeCut_analysis", str(rid))


# --------------------------------------------------------------------------- #
#  Pure canvas-interaction math (GUI-free so --selftest can exercise it)       #
# --------------------------------------------------------------------------- #
def zoom_target(cur_scale, notch_up, min_scale, max_scale,
                factor=1.15, snap_ratio=0.08):
    """Given the current view scale and a wheel notch direction, return
    (target_scale, snapped_to_100). Zoom is multiplicative (constant feel at
    both ends), clamped to [min_scale, max_scale], and snaps exactly to 1.0
    when a step would land within snap_ratio of it (so 1:1 pixel view is easy
    to hit — it is where the user judges true edges)."""
    cur_scale = float(cur_scale)
    raw = cur_scale * factor if notch_up else cur_scale / factor
    raw = max(float(min_scale), min(float(max_scale), raw))
    snapped = False
    # snap when a step strictly crosses 1.0, or lands within snap_ratio of it;
    # the strict crossing test lets an exact 1.0 view still zoom away freely.
    crosses = (cur_scale < 1.0 < raw) or (raw < 1.0 < cur_scale)
    near = abs(raw - 1.0) <= snap_ratio
    if (crosses or near) and (min_scale <= 1.0 <= max_scale):
        raw = 1.0
        snapped = True
    return raw, snapped


def edge_pan_delta(cx, cy, w, h, margin=40, max_speed=28):
    """Auto-pan velocity (dx, dy) in viewport px when the cursor sits inside the
    edge margin during a drag. Depth into the margin scales the speed linearly;
    dx>0 pans right (cursor near right edge), dy>0 pans down. Returns (0, 0)
    when the cursor is clear of every margin."""
    margin = max(1, int(margin))
    dx = dy = 0.0
    if cx < margin:
        dx = -(margin - cx) / margin * max_speed
    elif cx > w - margin:
        dx = (cx - (w - margin)) / margin * max_speed
    if cy < margin:
        dy = -(margin - cy) / margin * max_speed
    elif cy > h - margin:
        dy = (cy - (h - margin)) / margin * max_speed
    return float(dx), float(dy)


def roi_cycle(ids, current_id, forward=True):
    """Next ROI id when Tab-cycling through a list. Wraps around; if current_id
    is not in the list (or None) start at the first (forward) or last (back).
    Returns None only for an empty list."""
    ids = list(ids)
    if not ids:
        return None
    if current_id not in ids:
        return ids[0] if forward else ids[-1]
    i = ids.index(current_id)
    j = (i + 1) % len(ids) if forward else (i - 1) % len(ids)
    return ids[j]


# =========================================================================== #
#  Stratified multi-sub-field sampling per biological replicate                #
# =========================================================================== #
# One well image = one biological replicate. Rather than measure a single crop,
# we draw several dispersed sub-fields on a 3x3 stratified grid, segment each,
# and POOL the per-cell measurements (never average-and-discard). Every draw
# (accepted or rejected) is logged and the RNG seed pins the whole replicate.
# Outputs, all in one clearly-labelled folder:
#   cells_<rid>.csv      -- one row per cell across all accepted sub-fields
#   subfields_<rid>.csv  -- one row per accepted/rejected sub-field
#   summary_<rid>.json   -- replicate-level variance decomposition + QC
#   drawlog_<rid>.json   -- every placement attempt, accepted and rejected
# All measurement is on the RAW 16-bit FITC (display firewall preserved); the
# brightfield (trans) channel drives segmentation only.

# v2: n_detectable / positives_per_subfield are the OPERATOR's scored calls, not
# `median(cell) > display_black`, and are null when a field was never scored.
SUBFIELD_SCHEMA_VERSION = "chromecut-subfield-2"


def usable_region(shape, border_frac=0.12):
    """Bounding box (x0, y0, x1, y1) of the image with an outer border removed.
    The border is `border_frac` of the SHORTER dimension on every side, dropping
    the meniscus-curved rim where cell density and focus are unreliable."""
    H, W = shape[:2]
    b = int(round(float(border_frac) * min(int(H), int(W))))
    x0, y0, x1, y1 = b, b, W - b, H - b
    if x1 <= x0:
        x0, x1 = 0, W
    if y1 <= y0:
        y0, y1 = 0, H
    return int(x0), int(y0), int(x1), int(y1)


def grid_cells(region, nx=3, ny=3):
    """Partition (x0,y0,x1,y1) into an nx-by-ny grid of sub-rectangles, returned
    row-major as [(gx0, gy0, gx1, gy1), ...]. Strata for dispersed sampling."""
    x0, y0, x1, y1 = region
    xs = np.linspace(x0, x1, int(nx) + 1).round().astype(int)
    ys = np.linspace(y0, y1, int(ny) + 1).round().astype(int)
    return [(int(xs[i]), int(ys[j]), int(xs[i + 1]), int(ys[j + 1]))
            for j in range(int(ny)) for i in range(int(nx))]


def _squares_overlap(a, b):
    """True if two (x0, y0, side) squares share any pixel."""
    ax, ay, as_ = a
    bx, by, bs = b
    return not (ax + as_ <= bx or bx + bs <= ax
                or ay + as_ <= by or by + bs <= ay)


def draw_in_cell(cell, size, rng, placed, shape, max_tries=50):
    """Jittered origin for a `size`x`size` sub-field inside one grid cell that
    overlaps nothing in `placed`. Returns (x0, y0, side) or None if the cell
    cannot host a non-overlapping crop after `max_tries`. If the crop is larger
    than the grid cell it is allowed to spill past the cell but stays in-image."""
    gx0, gy0, gx1, gy1 = cell
    H, W = shape[:2]
    side = max(1, min(int(size), int(H), int(W)))
    lo_x, hi_x = gx0, min(max(gx0, gx1 - side), W - side)
    lo_y, hi_y = gy0, min(max(gy0, gy1 - side), H - side)
    lo_x, lo_y = min(lo_x, hi_x), min(lo_y, hi_y)
    for _ in range(int(max_tries)):
        x0 = int(rng.integers(lo_x, hi_x + 1)) if hi_x > lo_x else int(lo_x)
        y0 = int(rng.integers(lo_y, hi_y + 1)) if hi_y > lo_y else int(lo_y)
        cand = (x0, y0, side)
        if not any(_squares_overlap(cand, p) for p in placed):
            return cand
    return None


def place_origins(shape, size, n_sub, rng, border_frac=0.12):
    """Up to `n_sub` dispersed, non-overlapping (x0, y0, side) sub-field origins
    drawn one per stratum of the 3x3 grid, in random stratum order. May return
    FEWER than n_sub when the squares cannot be packed without overlap."""
    region = usable_region(shape, border_frac=border_frac)
    cells = grid_cells(region, 3, 3)
    order = [int(i) for i in rng.permutation(len(cells))]
    placed = []
    for gi in order:
        if len(placed) >= int(n_sub):
            break
        cand = draw_in_cell(cells[gi], size, rng, placed, shape)
        if cand is not None:
            placed.append(cand)
    return placed


def subfield_capacity(shape, size, n_sub=3, border_frac=0.12, trials=64):
    """Worst-case origin count `place_origins` seats for this shape/size. The
    draw is stochastic, so probe many seeds and take the MINIMUM: that is the
    number the operator is actually guaranteed, not a lucky best case."""
    return min(len(place_origins(shape, size, n_sub,
                                 np.random.default_rng([int(s), 0]), border_frac))
               for s in range(int(trials)))


def max_subfield_size(shape, n_sub=3, border_frac=0.12, trials=64, step=32):
    """Largest multiple of `step` whose capacity still reaches n_sub, or 0 when
    even the smallest probe fails. Binary search over the monotone-in-practice
    capacity curve, then walk down to guarantee the returned size passes."""
    hi = int(min(shape[:2]))
    lo, best = int(step), 0
    while lo <= hi:
        mid = ((lo + hi) // 2 // int(step)) * int(step)
        if mid < lo:
            mid = lo
        if subfield_capacity(shape, mid, n_sub, border_frac, trials) >= n_sub:
            best, lo = mid, mid + int(step)
        else:
            hi = mid - int(step)
    return int(best)


def poly2_design(xs, ys):
    """Design-matrix columns [1, x, y, x^2, x*y, y^2] for an order-2 surface."""
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    return np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys],
                    axis=1)


def eval_poly2(coeffs, xs, ys):
    """Evaluate the fitted order-2 background surface at coordinate arrays."""
    return poly2_design(xs, ys) @ np.asarray(coeffs, np.float64)


def poly2_background(fl_raw, cells_mask, dilate_px=18, max_fit_px=40000, seed=0):
    """Fit an order-2 2D polynomial to a crop's BACKGROUND pixels and return
    (coeffs, rmse, n_fit_px). Background = every pixel NOT within `dilate_px` of
    a detected cell, so cell halos never enter the fit. The surface models the
    smooth illumination/vignetting gradient; evaluate it at a cell centroid to
    get that cell's local background (display-independent, on RAW 16-bit)."""
    fl = fl_raw.astype(np.float64)
    if fl.ndim == 3:
        fl = fl[..., :3].mean(axis=2)
    grown = ndi.binary_dilation(cells_mask, iterations=int(dilate_px))
    bg = ~grown
    ys, xs = np.where(bg)
    if ys.size < 6:  # degenerate: flat plane at the background median
        # Labeled guard for confluent fields where the moat leaves too few
        # pixels: prefer the moat-excluded median, then any non-cell pixel, and
        # only as a last resort the whole field (which includes cell signal).
        if ys.size:
            med = float(np.median(fl[bg]))
        elif (~cells_mask).any():
            med = float(np.median(fl[~cells_mask]))
        else:
            med = float(np.median(fl))
        return np.array([med, 0., 0., 0., 0., 0.], np.float64), 0.0, int(ys.size)
    if ys.size > int(max_fit_px):
        sel = np.random.default_rng(int(seed)).choice(
            ys.size, size=int(max_fit_px), replace=False)
        ys, xs = ys[sel], xs[sel]
    z = fl[ys, xs]
    A = poly2_design(xs, ys)
    coeffs, *_ = np.linalg.lstsq(A, z, rcond=None)
    rmse = float(np.sqrt(np.mean((z - A @ coeffs) ** 2)))
    return coeffs.astype(np.float64), rmse, int(ys.size)


def block_percentile_anchors(fl_raw, cellfree, block=128, pct=10,
                             min_frac=0.25, min_px=8):
    """Anchor points for a background surface: the `pct`-th percentile of the
    cell-free pixels in each `block`-px tile, placed at the tile centre.
    Returns (xs, ys, zs, n_px_used, n_blocks).

    A low percentile is used rather than the tile mean/median because residual
    diffuse fluorophore and unmasked debris only ever push pixels UP; the 10th
    percentile tracks the true floor while least squares over every cell-free
    pixel is dragged upward by exactly the signal we are trying to measure.
    Tiles whose cell-free fraction is below `min_frac` are dropped -- in a
    confluent tile the few surviving pixels sit in cell shadows."""
    fl = fl_raw.astype(np.float64)
    if fl.ndim == 3:
        fl = fl[..., :3].mean(axis=2)
    H, W = fl.shape[:2]
    b = int(block)
    xs, ys, zs, npx = [], [], [], 0
    for yy in range(0, H, b):
        for xx in range(0, W, b):
            m = cellfree[yy:yy + b, xx:xx + b]
            n = int(m.sum())
            if n < max(int(min_px), int(min_frac * m.size)):
                continue
            zs.append(float(np.percentile(fl[yy:yy + b, xx:xx + b][m], pct)))
            ys.append(yy + m.shape[0] / 2.0)
            xs.append(xx + m.shape[1] / 2.0)
            npx += n
    return (np.array(xs, np.float64), np.array(ys, np.float64),
            np.array(zs, np.float64), int(npx), len(zs))


def _denormalize_poly2(c, ax, by, s):
    """Re-express coefficients fitted in u=(x-ax)/s, v=(y-by)/s back into the
    raw-pixel basis [1, x, y, x^2, xy, y^2] that `eval_poly2` expects. Fitting
    in normalised coordinates matters: over a 2048 px frame the x^2 column
    reaches 4e6 while the constant column is 1, and the normal equations lose
    most of their precision."""
    c0, c1, c2, c3, c4, c5 = [float(v) for v in c]
    s2 = s * s
    return np.array([
        c0 - c1 * ax / s - c2 * by / s
        + c3 * ax * ax / s2 + c4 * ax * by / s2 + c5 * by * by / s2,
        c1 / s - 2 * c3 * ax / s2 - c4 * by / s2,
        c2 / s - c4 * ax / s2 - 2 * c5 * by / s2,
        c3 / s2, c4 / s2, c5 / s2], np.float64)


def _fit_poly2_guarded(xs, ys, zs, shape, max_overshoot=3.0):
    """Least-squares background surface with a demotion cascade. Returns
    (coeffs_raw_basis, order_used, residual_rms).

    An order-2 surface pinned by unevenly spread anchors can swing far outside
    the data it was fitted to (observed: -12744 DN from anchors spanning ~30
    DN). So the fitted surface is evaluated over the whole frame and rejected
    if its range exceeds the anchor range by more than `max_overshoot`x; it
    then demotes to a plane, and finally to a flat offset. Extrapolation, not
    fit quality, is the failure mode being guarded."""
    H, W = shape[:2]
    ax, by = W / 2.0, H / 2.0
    s = max(W, H) / 2.0
    u, v = (xs - ax) / s, (ys - by) / s
    span = float(zs.max() - zs.min()) if zs.size else 0.0
    allow = max(span * max_overshoot, 1e-9)
    gy, gx = np.mgrid[0:H:32, 0:W:32]
    cols = {2: [0, 1, 2, 3, 4, 5], 1: [0, 1, 2], 0: [0]}
    for order in (2, 1, 0):
        k = cols[order]
        A = poly2_design(u, v)[:, k]
        if A.shape[0] < A.shape[1] + 3:
            continue
        c, *_ = np.linalg.lstsq(A, zs, rcond=None)
        full = np.zeros(6, np.float64)
        full[k] = c
        raw = _denormalize_poly2(full, ax, by, s)
        pred = eval_poly2(raw, gx.ravel().astype(float),
                          gy.ravel().astype(float))
        if float(pred.max() - pred.min()) <= allow + span:
            rms = float(np.sqrt(np.mean((zs - A @ c) ** 2)))
            return raw, order, rms
    flat = float(np.median(zs)) if zs.size else 0.0
    return (np.array([flat, 0., 0., 0., 0., 0.], np.float64), 0,
            float(np.std(zs)) if zs.size else 0.0)


def poly2_background_full_frame(fl_raw, cells_mask, dilate_px=18, block=128,
                                pct=10, min_frac=0.10, level_correct=True):
    """Order-2 background surface fit ONCE over a whole field. Returns
    (coeffs, meta) where coeffs are in FULL-FRAME pixel coordinates.

    Two deliberate differences from `poly2_background`:

    1. Scope. A 600 px crop holding 9-25% cells leaves too few cell-free pixels
       to pin 6 free parameters, so the surface flexes into broad genuine
       gradients and eats real signal (measured: fitted background ran up to
       ~90 DN above the frame-level medium in bright fields, and net fell in
       step, r = -0.59). Over a full 2048 px frame the same 6 parameters are
       strongly over-determined.
    2. Anchors. Tile low-percentiles instead of raw least squares (see
       `block_percentile_anchors`).

    Falls back to a flat plane at the cell-free low percentile when too few
    tiles survive, and records which happened in meta['scope']."""
    fl = fl_raw.astype(np.float64)
    if fl.ndim == 3:
        fl = fl[..., :3].mean(axis=2)
    grown = ndi.binary_dilation(cells_mask, iterations=int(dilate_px))
    cellfree = ~grown
    xs, ys, zs, npx, nblk = block_percentile_anchors(
        fl, cellfree, block=block, pct=pct, min_frac=min_frac)
    meta = {"bg_fit_scope": "full_frame", "n_cellfree_px_used": int(npx),
            "n_blocks_used": int(nblk), "bg_block_px": int(block),
            "bg_percentile": float(pct), "bg_dilate_px": int(dilate_px),
            "bg_order": 2, "bg_residual_rms": 0.0}
    if nblk < 9:
        src = fl[cellfree] if cellfree.any() else fl
        flat = float(np.percentile(src, pct))
        meta.update(bg_fit_scope="full_frame_flat_fallback", bg_order=0)
        return np.array([flat, 0., 0., 0., 0., 0.], np.float64), meta
    coeffs, order, rms = _fit_poly2_guarded(xs, ys, zs, fl.shape)
    meta["bg_order"] = int(order)
    meta["bg_residual_rms"] = float(rms)
    if order < 2:
        meta["bg_fit_scope"] = f"full_frame_order{order}_demoted"
    # The p10 anchors deliberately sit BELOW the background centre (by ~1.28
    # sigma of the noise, plus a term for the gradient across each tile), so
    # the fitted surface is a floor, not a level. Shape comes from the robust
    # anchors; the level is then set from the lower-80% trimmed median of the
    # cell-free residuals, which restores the true background centre without
    # readmitting the bright diffuse tail the percentile was there to reject.
    if level_correct and cellfree.any():
        cy, cx = np.nonzero(cellfree)
        if cy.size > 20000:
            sel = np.random.default_rng(0).choice(cy.size, 20000, replace=False)
            cy, cx = cy[sel], cx[sel]
        r = fl[cy, cx] - eval_poly2(coeffs, cx.astype(float), cy.astype(float))
        keep = r <= np.percentile(r, 80)
        off = float(np.median(r[keep])) if keep.any() else 0.0
        coeffs = coeffs.copy()
        coeffs[0] += off
        meta["bg_level_offset"] = off
    else:
        meta["bg_level_offset"] = 0.0
    return coeffs, meta


def cell_metric_set(raw_mean, bg_surface, exposure_ms, pedestal_dn=PEDESTAL_DN):
    """Both intensity bases for one cell, plus exposure-independent rates.

    Two metrics are required because they answer different questions:

    net_local    = cell - background surface at the centroid. Keeps SPECIFICITY
                   ("is it inside the cell") but is dose-invariant by
                   construction: raising fluorophore concentration lifts the
                   medium, the adsorbed protein and the scattered light along
                   with the cell, so the common-mode dose term cancels.
    net_absolute = cell - camera pedestal. Referenced to a FIXED floor, so it
                   retains the dose signal. This is the titration axis.

    medium_absolute is emitted too so the medium's own dose-dependence is on
    the record instead of being silently differenced away.

    The pedestal is exposure-independent, so it is subtracted BEFORE dividing
    by exposure; dividing first would leave a spurious P/exposure term in the
    rate. Rates are DN per ms per pixel (the inputs are already per-pixel
    means)."""
    e = float(exposure_ms) if exposure_ms is not None else 0.0
    p = float(pedestal_dn)
    nl = float(raw_mean) - float(bg_surface)
    na = float(raw_mean) - p
    ma = float(bg_surface) - p
    inv = (1.0 / e) if e > 0 else float("nan")
    return {"net_local": nl, "net_absolute": na,
            "bg_surface_value": float(bg_surface), "medium_absolute": ma,
            "pedestal_dn": p,
            "net_local_rate": nl * inv, "net_absolute_rate": na * inv,
            "medium_rate": ma * inv}


BG_REGIONS_TARGET = 3


def rasterize_polygon(vertices, shape):
    """Boolean mask of one closed polygon given [(x, y), ...] in image pixels."""
    if len(vertices) < 3:
        return np.zeros(shape, bool)
    xs = np.array([float(v[0]) for v in vertices])
    ys = np.array([float(v[1]) for v in vertices])
    rr, cc = sk_polygon(ys, xs, shape=shape)
    m = np.zeros(shape, bool)
    m[rr, cc] = True
    return m


def manual_background_stats(fl_raw, polygons):
    """Background from operator-drawn cell-free regions, read on RAW pixels.

    Deliberately a CONSTANT rather than a fitted surface: three regions cannot
    constrain the six coefficients the automatic path fits, and a plane through
    exactly three anchors is unconstrained. The between-region spread is
    reported instead of being smoothed away — a large spread is precisely the
    evidence that the field has structure a constant cannot carry, which is the
    thing this comparison exists to detect.

    Returns None when no region has any pixels, so an undrawn field stays
    distinguishable from one whose background genuinely measured zero."""
    fl = np.asarray(fl_raw, dtype=np.float64)
    shape = fl.shape[:2]
    per_region, pooled, areas = [], [], []
    for verts in polygons:
        m = rasterize_polygon(verts, shape)
        vals = fl[m]
        if vals.size == 0:
            continue
        per_region.append(float(np.median(vals)))
        areas.append(int(vals.size))
        pooled.append(vals)
    if not pooled:
        return None
    allv = np.concatenate(pooled)
    return {"bg_manual": float(np.median(allv)),
            "per_region_median": per_region,
            "region_spread": (float(max(per_region) - min(per_region))
                              if len(per_region) > 1 else 0.0),
            "region_area_px": areas,
            "n_regions": len(per_region), "n_px": int(allv.size)}


def measure_subfield(fl_crop, label_map, n_cells, x0, y0, exposure_ms,
                     sat_level=SAT_LEVEL, bg_dilate_px=18, seed=0,
                     inner=None, edge_boundary=(True, True, True, True),
                     bg_surface=None, pedestal_dn=PEDESTAL_DN):
    """Per-cell RAW-FITC measurements for one segmented sub-field crop.

    Background per cell = the order-2 polynomial surface evaluated at the cell
    centroid; a local-annulus median is kept as a cross-check and disagreement
    beyond 2x its MAD is flagged. Coordinates: centroids/polygons are returned
    in FULL-image space (offset by the crop origin x0,y0).

    Border recovery: the crop may be PADDED beyond the analysis window so cells
    near the window edge keep their full pixel support. `inner=(ix0,iy0,iside)`
    (crop-local) is the analysis window; only cells whose centroid falls inside
    it are returned. `edge_boundary=(left,top,right,bottom)` marks which crop
    edges are the true image boundary -- `touches_border` is flagged only when a
    cell reaches one of those real edges (padding on a side clears the flag).
    Returns (rows, bg_meta)."""
    fl = fl_crop.astype(np.float64)
    if fl.ndim == 3:
        fl = fl[..., :3].mean(axis=2)
    H, W = label_map.shape[:2]
    if inner is None:
        ix0, iy0, iside = 0, 0, max(H, W)
    else:
        ix0, iy0, iside = int(inner[0]), int(inner[1]), int(inner[2])
    e_left, e_top, e_right, e_bottom = edge_boundary
    cells_mask = label_map > 0
    # `bg_surface` is fit on the WHOLE field, so its coefficients live in
    # full-image coordinates and centroids must be offset by (x0, y0) before
    # evaluation. Without it, fall back to a robust fit on this crop alone --
    # correct only when the crop has enough cell-free pixels to constrain it.
    if bg_surface is not None:
        coeffs = np.asarray(bg_surface, np.float64)
        bgx, bgy = int(x0), int(y0)
        bgm = {"bg_fit_scope": "full_frame_precomputed"}
    else:
        coeffs, bgm = poly2_background_full_frame(
            fl, cells_mask, dilate_px=bg_dilate_px)
        bgx = bgy = 0
    occ8 = ndi.binary_dilation(cells_mask, iterations=8)
    polys = label_map_to_polygons(label_map, n_cells, x0=x0, y0=y0)
    rows = []
    for i in range(1, int(n_cells) + 1):
        mask = label_map == i
        area = int(mask.sum())
        if area == 0:
            continue
        vals = fl[mask]
        ys, xs = np.where(mask)
        cx_l, cy_l = float(xs.mean()), float(ys.mean())
        # Keep only cells centred inside the analysis window; padding cells that
        # spill in from the border are used for pixel support, not counted.
        if not (ix0 <= cx_l < ix0 + iside and iy0 <= cy_l < iy0 + iside):
            continue
        bg = float(eval_poly2(coeffs, [cx_l + bgx], [cy_l + bgy])[0])
        ring = _annulus_bg(fl, mask, occ8, outer_iter=23)
        if ring.size:
            ann = float(np.median(ring))
            ann_mad = float(np.median(np.abs(ring - ann)))
            disagree = bool(ann_mad == ann_mad
                            and abs(bg - ann) > 2.0 * max(ann_mad, 1e-9))
        else:
            ann, ann_mad, disagree = float("nan"), float("nan"), False
        raw_sum = float(vals.sum())
        net_sum = float(raw_sum - bg * area)
        n_sat = int((vals >= sat_level).sum())
        touches = bool((e_left and xs.min() == 0)
                       or (e_top and ys.min() == 0)
                       or (e_right and xs.max() == W - 1)
                       or (e_bottom and ys.max() == H - 1))
        row = {
            "cell_id": i,
            "roi_polygon": polys.get(i, []),
            "area_px": area,
            "centroid_x": cx_l + x0, "centroid_y": cy_l + y0,
            "raw_sum": raw_sum, "raw_mean": float(vals.mean()),
            "raw_median": float(np.median(vals)), "raw_max": float(vals.max()),
            "bg_value_used": bg, "bg_method": "poly2_surface",
            "bg_annulus_median": ann, "bg_annulus_mad": ann_mad,
            "annulus_disagreement": disagree,
            "net_sum": net_sum, "net_mean": net_sum / area,
            "n_sat_px": n_sat, "frac_saturated": n_sat / area,
            "touches_border": touches}
        row.update(cell_metric_set(float(vals.mean()), bg, exposure_ms,
                                   pedestal_dn))
        rows.append(row)
    bg_meta = {"bg_coeffs": [float(c) for c in coeffs],
               "bg_dilate_px": int(bg_dilate_px), **bgm}
    return rows, bg_meta


def _count_inner_cells(label_map, n_cells, ix0, iy0, iside):
    """How many segmented cells have their centroid inside the analysis window
    (crop-local coords). Used for the density check so padding cells that only
    supply border pixels do not inflate the count."""
    n = int(n_cells)
    if n <= 0:
        return 0
    cents = ndi.center_of_mass(np.ones(label_map.shape[:2]), label_map,
                               range(1, n + 1))
    c = 0
    for cy, cx in cents:
        if cy != cy:
            continue
        if ix0 <= cx < ix0 + iside and iy0 <= cy < iy0 + iside:
            c += 1
    return c


def _variance_ratio_between_within(rows):
    """One-way ANOVA F ratio (MS_between / MS_within) of per-cell net_mean across
    sub-fields -- a sampling-adequacy diagnostic. High => sub-fields disagree
    relative to cell-to-cell scatter, so more sub-fields would help; ~1 => the
    chosen count already captures the between-sub-field spread."""
    groups = {}
    for r in rows:
        groups.setdefault(r["subfield_id"], []).append(r["net_mean"])
    arrs = [np.asarray(v, float) for v in groups.values() if len(v)]
    k = len(arrs)
    N = int(sum(a.size for a in arrs))
    if k < 2 or N - k < 1:
        return float("nan")
    grand = float(np.concatenate(arrs).mean())
    ss_between = float(sum(a.size * (a.mean() - grand) ** 2 for a in arrs))
    ss_within = float(sum(((a - a.mean()) ** 2).sum() for a in arrs))
    ms_within = ss_within / (N - k)
    if ms_within <= 0:
        return float("inf")
    return float((ss_between / (k - 1)) / ms_within)


def sample_replicate(fitc_path, trans_path=None, out_dir=None, n_subfields=5,
                     min_cells=10, size=512, seed=None, cp_diameter=42.0,
                     cp_flow=0.4, cp_cellprob=0.0, border_frac=0.12,
                     bg_dilate_px=18, max_redraws=5, exposure_ms=None,
                     gain=None, bit_depth=12, pixel_size_um=None,
                     curator_id=None, date=None, pad=64, progress=print):
    """Sample one well image (= one biological replicate) with the stratified
    3x3 grid procedure, pool per-cell data, and write the four output files.
    Returns the summary dict. Segmentation uses a FIXED Cellpose diameter (never
    0/auto) so the run is reproducible; the resolved params are recorded."""
    stem = os.path.splitext(os.path.basename(fitc_path))[0]
    fmeta = parse_field_metadata(stem)
    base = _re.sub(r"_(fitc|trans|gfp|egfp|dapi|txred|cy5|bf|phase)$", "",
                   stem, flags=_re.I)
    rid = _re.sub(r"[^A-Za-z0-9._=,+-]+", "_", base)
    if seed is None:
        seed = int(hashlib.sha1(rid.encode("utf-8")).hexdigest()[:8], 16)
    seed = int(seed)
    rng = np.random.default_rng(seed)
    if date is None:
        date = datetime.date.today().isoformat()
    if out_dir is None:
        out_dir = os.path.join(BASE_DIR, "results", "replicate_samples", rid)
    os.makedirs(out_dir, exist_ok=True)

    fl_raw = load_raw(fitc_path)
    if trans_path and os.path.exists(trans_path):
        bf_raw, seg_channel = load_raw(trans_path), "trans"
    else:
        bf_raw, seg_channel = fl_raw, "fitc_fallback"
        progress(f"  WARNING: no trans channel; segmenting on FITC ({stem})")

    # Auto-fill acquisition params from the FITC EXIF when not supplied, so the
    # CLI/automated path matches the GUI (which reads exposure/gain on open).
    if exposure_ms is None or gain is None or pixel_size_um is None:
        _acq = extract_acquisition_metadata(fitc_path)
        if exposure_ms is None:
            exposure_ms = _acq.get("exposure_ms")
        if gain is None:
            gain = _acq.get("gain")
        if pixel_size_um is None:
            pixel_size_um = _acq.get("pixel_size_um")
        if exposure_ms is not None:
            progress(f"  EXIF: exposure={exposure_ms}ms gain={gain} "
                     f"pixel={pixel_size_um}um")

    # FITC<->TRANS registration: the ECHO scope stores the two channels with a
    # small fixed optical offset, so brightfield-segmented masks land a few px
    # off the fluorescent cells. Estimate the global shift once per field and
    # apply it to every sub-field label map before measuring. Skipped for the
    # FITC-fallback (no independent brightfield to register against).
    reg_dy = reg_dx = 0
    reg_resp = 0.0
    if seg_channel == "trans":
        try:
            reg_dy, reg_dx, reg_resp = estimate_channel_shift(
                fl_raw, bf_to_gray(bf_raw))
            if reg_dy or reg_dx:
                progress(f"  register trans->fitc shift=({reg_dx},{reg_dy})px "
                         f"resp={reg_resp:.3f}")
        except Exception:
            reg_dy = reg_dx = 0

    shape = fl_raw.shape
    Himg, Wimg = shape[:2]
    pad = int(pad)
    region = usable_region(shape, border_frac=border_frac)
    cells = grid_cells(region, 3, 3)
    order = [int(i) for i in rng.permutation(len(cells))]
    raw_sha = file_sha256(fitc_path) or ""

    # Background surface fit ONCE over the whole field, then evaluated at each
    # cell's absolute centroid. Fitting inside each sub-field instead leaves too
    # few cell-free pixels to constrain 6 coefficients and diverges by thousands
    # of DN on confluent frames.
    full_surface, full_bg_meta = None, {}
    if seg_channel == "trans":
        try:
            flab = _cellpose_masks(bf_raw, diameter=BG_SEG_DIAMETER)
            if reg_dy or reg_dx:
                flab = shift_label_map(flab, reg_dy, reg_dx)
            full_surface, full_bg_meta = poly2_background_full_frame(
                fl_raw, flab > 0, dilate_px=bg_dilate_px)
            progress(f"  full-frame background: order={full_bg_meta['bg_order']} "
                     f"blocks={full_bg_meta['n_blocks_used']} "
                     f"rms={full_bg_meta['bg_residual_rms']:.2f}")
        except Exception as e:
            progress(f"  full-frame background FAILED ({e}); "
                     f"falling back to per-sub-field fits")
            full_surface = None

    cp_meta, placed, draw_log, accepted, all_rows = {}, [], [], [], []
    sub_counter = 0
    for gi in order:
        if len(accepted) >= int(n_subfields):
            break
        cell = cells[gi]
        got = False
        for attempt in range(int(max_redraws) + 1):
            cand = draw_in_cell(cell, size, rng, placed, shape)
            if cand is None:
                draw_log.append({"grid_cell": gi, "attempt": attempt,
                                 "x": None, "y": None, "size": int(size),
                                 "n_cells": 0, "accepted": False,
                                 "rejection_reason": "no_nonoverlapping_placement"})
                break
            x0, y0, side = cand
            # Segment on a PADDED crop so cells straddling the analysis-window
            # edge keep their full pixel support; only inner-window cells are
            # measured (border recovery -- padding clamped at the image bounds).
            px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
            px1 = min(Wimg, x0 + side + pad)
            py1 = min(Himg, y0 + side + pad)
            ix0, iy0 = x0 - px0, y0 - py0
            inner = (ix0, iy0, side)
            edge_boundary = (px0 == 0, py0 == 0, px1 == Wimg, py1 == Himg)
            bf_crop = bf_raw[py0:py1, px0:px1]
            cpm = {}
            label_map = _cellpose_masks(bf_crop, diameter=cp_diameter,
                                        flow_threshold=cp_flow,
                                        cellprob_threshold=cp_cellprob,
                                        meta_out=cpm)
            if reg_dy or reg_dx:
                label_map = shift_label_map(label_map, reg_dy, reg_dx)
            n_seg = int(label_map.max())
            n_cells = _count_inner_cells(label_map, n_seg, ix0, iy0, side)
            if n_cells < int(min_cells):
                draw_log.append({"grid_cell": gi, "attempt": attempt,
                                 "x": x0, "y": y0, "size": side,
                                 "n_cells": n_cells, "accepted": False,
                                 "rejection_reason":
                                 f"low_density_lt_{int(min_cells)}"})
                progress(f"  reject grid={gi} @({x0},{y0}) cells={n_cells} "
                         f"(<{int(min_cells)})")
                continue
            if not cp_meta:
                cp_meta = dict(cpm)
            placed.append(cand)
            sub_counter += 1
            sid = f"{rid}_sf{sub_counter:02d}"
            fl_crop = fl_raw[py0:py1, px0:px1]
            rows, bg_meta = measure_subfield(
                fl_crop, label_map, n_seg, px0, py0, exposure_ms,
                bg_dilate_px=bg_dilate_px, seed=seed + gi,
                inner=inner, edge_boundary=edge_boundary,
                bg_surface=full_surface)
            for r in rows:
                r.update({"subfield_id": sid, "subfield_x": x0,
                          "subfield_y": y0, "subfield_size": side,
                          "grid_cell": gi, "source": "auto"})
            all_rows.extend(rows)
            nm = np.array([r["net_mean"] for r in rows], float)
            accepted.append({
                "subfield_id": sid, "grid_cell": gi, "x": x0, "y": y0,
                "size": side, "n_cells_auto": n_cells,
                "n_cells_manual_added": 0, "n_cells_manual_removed": 0,
                "n_cells_final": len(rows), "manual_frac": 0.0,
                "n_border_excluded": int(sum(r["touches_border"] for r in rows)),
                "n_saturated": int(sum(r["n_sat_px"] > 0 for r in rows)),
                "n_annulus_disagreements":
                    int(sum(r["annulus_disagreement"] for r in rows)),
                "median_net_mean": float(np.median(nm)) if nm.size else float("nan"),
                "mean_net_mean": float(np.mean(nm)) if nm.size else float("nan"),
                "bg_model_params": bg_meta, "accepted": True,
                "rejection_reason": ""})
            draw_log.append({"grid_cell": gi, "attempt": attempt, "x": x0,
                             "y": y0, "size": side, "n_cells": n_cells,
                             "accepted": True, "rejection_reason": "",
                             "subfield_id": sid})
            progress(f"  accept {sid} grid={gi} @({x0},{y0}) cells={n_cells}")
            got = True
            break
        if not got:
            draw_log.append({"grid_cell": gi, "attempt": "exhausted",
                             "x": None, "y": None, "size": int(size),
                             "n_cells": 0, "accepted": False,
                             "rejection_reason": "grid_cell_failed_all_redraws"})

    summary = _write_replicate_outputs(
        out_dir, rid, fmeta, accepted, all_rows, draw_log, cp_meta,
        raw_fitc_path=os.path.abspath(fitc_path), raw_sha=raw_sha,
        seed=seed, n_subfields=n_subfields, size=size, border_frac=border_frac,
        cp_diameter=cp_diameter, cp_flow=cp_flow, cp_cellprob=cp_cellprob,
        exposure_ms=exposure_ms, gain=gain, bit_depth=bit_depth,
        pixel_size_um=pixel_size_um, curator_id=curator_id, date=date,
        seg_channel=seg_channel, seg_pad=pad,
        reg_shift=(reg_dx, reg_dy, reg_resp))
    return summary


def _write_replicate_outputs(out_dir, rid, fmeta, accepted, all_rows, draw_log,
                             cp_meta, raw_fitc_path, raw_sha, seed, n_subfields,
                             size, border_frac, cp_diameter, cp_flow,
                             cp_cellprob, exposure_ms, gain, bit_depth,
                             pixel_size_um, curator_id, date, seg_channel,
                             seg_pad=64, reg_shift=(0, 0, 0.0)):
    """Write cells_/subfields_/summary_/drawlog_ files and return the summary."""
    import csv

    def _blank(v):
        return "" if v is None else v

    cp_ver = cp_meta.get("cellpose_version", cellpose_version())
    cp_res = cp_meta.get("resolved_diameter", cp_diameter)
    tsha = tool_git_sha()

    cell_cols = ["replicate_id", "condition", "concentration_nM", "well_id",
                 "subfield_id", "subfield_x", "subfield_y", "subfield_size",
                 "cell_id", "roi_polygon", "area_px", "centroid_x", "centroid_y",
                 "raw_sum", "raw_mean", "raw_median", "raw_max", "bg_value_used",
                 "bg_method", "net_sum", "net_mean", "net_sum_excl",
                 "net_mean_excl", "excluded_area_px", "excluded_integrated_signal",
                 "source", "touches_border", "frac_saturated", "is_positive",
                 "exposure_ms", "gain", "bit_depth", "pixel_size_um",
                 "raw_image_path", "raw_image_sha256", "cellpose_version",
                 "cellpose_diameter", "flow_threshold", "cellprob_threshold",
                 "schema_version", "tool_git_sha", "rng_seed"]
    cells_path = os.path.join(out_dir, f"cells_{rid}.csv")
    with open(cells_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cell_cols)
        w.writeheader()
        for r in all_rows:
            w.writerow({
                "replicate_id": rid, "condition": _blank(fmeta.get("condition")),
                "concentration_nM": _blank(fmeta.get("concentration_nM")),
                "well_id": _blank(fmeta.get("well_id")),
                "subfield_id": r["subfield_id"], "subfield_x": r["subfield_x"],
                "subfield_y": r["subfield_y"], "subfield_size": r["subfield_size"],
                "cell_id": r["cell_id"],
                "roi_polygon": json.dumps(r["roi_polygon"], separators=(",", ":")),
                "area_px": r["area_px"],
                "centroid_x": round(r["centroid_x"], 2),
                "centroid_y": round(r["centroid_y"], 2),
                "raw_sum": round(r["raw_sum"], 2), "raw_mean": round(r["raw_mean"], 3),
                "raw_median": round(r["raw_median"], 2), "raw_max": round(r["raw_max"], 1),
                "bg_value_used": round(r["bg_value_used"], 3), "bg_method": r["bg_method"],
                "net_sum": round(r["net_sum"], 2), "net_mean": round(r["net_mean"], 3),
                "net_sum_excl": round(r["net_sum"], 2),
                "net_mean_excl": round(r["net_mean"], 3),
                "excluded_area_px": 0, "excluded_integrated_signal": 0,
                "source": r["source"], "touches_border": int(r["touches_border"]),
                "frac_saturated": round(r["frac_saturated"], 5), "is_positive": "",
                "exposure_ms": _blank(exposure_ms), "gain": _blank(gain),
                "bit_depth": _blank(bit_depth), "pixel_size_um": _blank(pixel_size_um),
                "raw_image_path": raw_fitc_path, "raw_image_sha256": raw_sha,
                "cellpose_version": cp_ver, "cellpose_diameter": cp_res,
                "flow_threshold": cp_flow, "cellprob_threshold": cp_cellprob,
                "schema_version": SUBFIELD_SCHEMA_VERSION, "tool_git_sha": tsha,
                "rng_seed": seed})

    sub_cols = ["replicate_id", "subfield_id", "grid_cell", "x", "y", "size",
                "n_cells_auto", "n_cells_manual_added", "n_cells_manual_removed",
                "n_cells_final", "manual_frac",
                "n_border_excluded", "n_saturated",
                "median_net_mean", "mean_net_mean", "bg_model_params",
                "accepted", "rejection_reason"]
    subs_path = os.path.join(out_dir, f"subfields_{rid}.csv")
    with open(subs_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sub_cols)
        w.writeheader()
        for a in accepted:
            w.writerow({
                "replicate_id": rid, "subfield_id": a["subfield_id"],
                "grid_cell": a["grid_cell"], "x": a["x"], "y": a["y"],
                "size": a["size"], "n_cells_auto": a["n_cells_auto"],
                "n_cells_manual_added": a["n_cells_manual_added"],
                "n_cells_manual_removed": a["n_cells_manual_removed"],
                "n_cells_final": a["n_cells_final"],
                "manual_frac": round(a["manual_frac"], 4),
                "n_border_excluded": a["n_border_excluded"],
                "n_saturated": a["n_saturated"],
                "median_net_mean": round(a["median_net_mean"], 3),
                "mean_net_mean": round(a["mean_net_mean"], 3),
                "bg_model_params": json.dumps(a["bg_model_params"],
                                              separators=(",", ":")),
                "accepted": 1, "rejection_reason": ""})
        for d in draw_log:
            if d.get("accepted"):
                continue
            w.writerow({
                "replicate_id": rid, "subfield_id": "",
                "grid_cell": d.get("grid_cell", ""), "x": _blank(d.get("x")),
                "y": _blank(d.get("y")), "size": _blank(d.get("size")),
                "n_cells_auto": d.get("n_cells", 0), "n_cells_manual_added": 0,
                "n_cells_manual_removed": 0, "n_cells_final": 0,
                "manual_frac": "", "n_border_excluded": 0, "n_saturated": 0, "median_net_mean": "",
                "mean_net_mean": "", "bg_model_params": "", "accepted": 0,
                "rejection_reason": d.get("rejection_reason", "")})

    sub_means = np.array([a["mean_net_mean"] for a in accepted], float)
    pooled = np.array([r["net_mean"] for r in all_rows], float)
    k = len(accepted)
    rep_mean = float(np.mean(sub_means)) if k else float("nan")
    rep_sd = float(np.std(sub_means, ddof=1)) if k > 1 else float("nan")
    rep_cv = float(rep_sd / rep_mean) if (k > 1 and rep_mean) else float("nan")
    pooled_sd = float(np.std(pooled, ddof=1)) if pooled.size > 1 else float("nan")
    n_rejected = int(sum(1 for d in draw_log
                         if not d.get("accepted") and d.get("attempt") != "exhausted"))
    summary = {
        "replicate_id": rid, "condition": fmeta.get("condition"),
        "concentration_nM": fmeta.get("concentration_nM"),
        "well_id": fmeta.get("well_id"), "date": date, "curator_id": curator_id,
        "segmentation_channel": seg_channel,
        "n_subfields_requested": int(n_subfields),
        "n_subfields_accepted": k, "n_subfields_rejected": n_rejected,
        "total_cells": int(pooled.size),
        "cells_per_subfield": [a["n_cells_final"] for a in accepted],
        "mean_net_mean_per_subfield": [round(a["mean_net_mean"], 3)
                                       for a in accepted],
        "replicate_mean": rep_mean,
        "replicate_sd_between_subfields": rep_sd,
        "replicate_cv_between_subfields": rep_cv,
        "pooled_cell_level_sd": pooled_sd,
        "variance_ratio_between_subfield_to_within":
            _variance_ratio_between_within(all_rows),
        "qc_flags": {
            "n_saturated": int(sum(a["n_saturated"] for a in accepted)),
            "n_border": int(sum(a["n_border_excluded"] for a in accepted)),
            "n_low_density_redraws":
                int(sum(1 for d in draw_log
                        if str(d.get("rejection_reason", "")).startswith("low_density"))),
            "annulus_disagreements":
                int(sum(a["n_annulus_disagreements"] for a in accepted))},
        "cellpose": {"version": cp_ver, "model_type": cp_meta.get("model_type"),
                     "diameter_input": cp_diameter, "resolved_diameter": cp_res,
                     "flow_threshold": cp_flow, "cellprob_threshold": cp_cellprob},
        "rng_seed": seed, "sampling_grid": "3x3",
        "border_exclusion_frac": border_frac, "subfield_size": int(size),
        "segmentation_pad_px": int(seg_pad),
        "registration": {"shift_x": int(reg_shift[0]),
                         "shift_y": int(reg_shift[1]),
                         "response": round(float(reg_shift[2]), 4),
                         "applied_to": "trans_label_map"},
        "schema_version": SUBFIELD_SCHEMA_VERSION, "tool_git_sha": tsha,
        "outputs": {"cells_csv": os.path.basename(cells_path),
                    "subfields_csv": os.path.basename(subs_path)}}
    summ_path = os.path.join(out_dir, f"summary_{rid}.json")
    with open(summ_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(out_dir, f"drawlog_{rid}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(draw_log, fh, indent=2)
    return summary


def summarize_field_fluor(per_cell, is_manual, bg_med, bg):
    """One summary row's worth of stats for a QC'd field."""
    nets = np.array([c["net"] for c in per_cell], dtype=float)
    means = np.array([c["mean"] for c in per_cell], dtype=float)
    n = len(per_cell)
    n_man = int(sum(1 for m in is_manual if m))
    bg95 = float(np.percentile(bg, 95)) if len(bg) else float("nan")
    frac = float(np.mean(means > bg95)) if len(bg) and n else float("nan")
    return {
        "n_total": n,
        "n_auto": n - n_man,
        "n_manual": n_man,
        "bg_median": float(bg_med),
        "net_median": float(np.median(nets)) if n else float("nan"),
        "net_mean": float(np.mean(nets)) if n else float("nan"),
        "frac_above_bg95": frac,
    }


def generate_tiles(shape, k, seed, area_frac=1.0 / 50.0):
    """K randomly-placed square boxes (fixed seed). box side = sqrt(area/50)."""
    H, W = shape
    side = int(round((H * W * area_frac) ** 0.5))
    side = max(1, min(side, min(H, W)))
    rng = np.random.default_rng(seed)
    boxes = []
    for _ in range(int(k)):
        x = int(rng.integers(0, max(1, W - side + 1)))
        y = int(rng.integers(0, max(1, H - side + 1)))
        boxes.append([x, y, side, side])
    return boxes, side


def build_sidecar(source, levels, tiles, rois):
    now = datetime.datetime.now().isoformat(timespec="seconds")
    return {
        "tool_version": TOOL_VERSION,
        "created": now,
        "updated": now,
        "source": source,
        "levels": levels,
        "tiles": tiles,
        "rois": rois,
    }


def save_annotations(out_dir, stem, sidecar, shape):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{stem}.rois.json")
    label_path = os.path.join(out_dir, f"{stem}.labels.tif")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                sidecar["created"] = json.load(fh).get("created", sidecar["created"])
        except (OSError, json.JSONDecodeError):
            pass
    sidecar["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2)
    lab = rasterize_labels(sidecar["rois"], tuple(shape))
    tifffile.imwrite(label_path, lab)
    return json_path, label_path


def load_annotations(json_path):
    with open(json_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------- self-test --------------------------------- #

def _selftest():
    import tempfile

    target = os.path.join(
        BASE_DIR, "2026-07-21_uptake-timecourse",
        "T=30min,s1b-eGFP_0016_fitc.tiff")
    if os.path.exists(target):
        raw = load_raw(target)
        src_path = target
    else:  # synthetic fallback so the test runs anywhere
        raw = (np.random.default_rng(0).integers(1200, 4095, (2048, 2448))).astype(np.uint16)
        src_path = None

    black, white = auto_levels(raw)
    disp = compute_display(raw, black, white, 0.7)
    assert disp.dtype == np.uint8 and disp.shape == raw.shape
    # FIREWALL: display array must not be the raw data.
    assert disp.dtype != raw.dtype
    assert not np.array_equal(disp.astype(np.uint16), raw)

    # synthetic polygon (a diamond) inside the field
    cy, cx = raw.shape[0] // 2, raw.shape[1] // 2
    verts = [[cx, cy - 40], [cx + 40, cy], [cx, cy + 40], [cx - 40, cy]]
    area = polygon_area(verts)
    assert abs(area - 3200.0) < 1.0, area  # diamond area = 2*40*40
    ctr = polygon_centroid(verts)
    assert abs(ctr[0] - cx) < 1e-6 and abs(ctr[1] - cy) < 1e-6

    boxes, side = generate_tiles(raw.shape, k=20, seed=0)
    assert len(boxes) == 20 and side > 0
    mode = tile_of_centroid(ctr, boxes)
    assert mode == "free" or mode.startswith("tile_")

    roi = {"id": 1, "vertices": verts, "centroid": ctr, "area_px": area,
           "flag": None, "notes": "", "mode": mode,
           "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}

    source = {
        "path": os.path.abspath(src_path) if src_path else "<synthetic>",
        "filename": os.path.basename(src_path) if src_path else "<synthetic>",
        "filesize": os.path.getsize(src_path) if src_path else 0,
        "sha1": sha1_of_file(src_path) if src_path else "",
        "shape": list(raw.shape), "dtype": "uint16"}
    levels = {"black": black, "white": white, "gamma": 0.7,
              "auto_init": [black, white]}
    tiles = {"seed": 0, "K": 20, "box_side": side, "boxes": boxes}
    sidecar = build_sidecar(source, levels, tiles, [roi])

    with tempfile.TemporaryDirectory() as td:
        jp, lp = save_annotations(td, "selftest", sidecar, raw.shape)
        reloaded = load_annotations(jp)
        # vertices round-trip exactly
        assert reloaded["rois"][0]["vertices"] == verts
        # provenance recorded
        assert reloaded["source"]["shape"] == list(raw.shape)
        # label mask ids match
        lab = tifffile.imread(lp)
        assert lab.shape == raw.shape and lab.dtype == np.uint16
        assert lab.max() == 1
        rr, cc = sk_polygon(np.array([v[1] for v in verts]),
                            np.array([v[0] for v in verts]), shape=raw.shape)
        assert np.all(lab[rr, cc] == 1)
        # rasterized area within a couple percent of shoelace area
        assert abs(int((lab == 1).sum()) - area) / area < 0.05

    # puncta detector (seeded region growing): runs, reads raw,
    # more seeds admitted as the seed-intensity floor drops
    big = [[cx - 60, cy - 60], [cx + 60, cy - 60],
           [cx + 60, cy + 60], [cx - 60, cy + 60]]
    med = float(np.median(raw[cy - 60:cy + 60, cx - 60:cx + 60]))
    r_hi = detect_puncta(raw, big, raw.shape, seed_intensity=med * 3.0,
                         grow_frac=0.5, min_area=2)
    r_lo = detect_puncta(raw, big, raw.shape, seed_intensity=med * 1.1,
                         grow_frac=0.5, min_area=2)
    assert r_hi["cell_area"] > 0 and 0.0 <= r_hi["patch_area_frac"] <= 1.0
    assert r_lo["n_seeds"] >= r_hi["n_seeds"]  # lower floor -> >= seeds
    assert r_lo["lbl"].shape[0] > 0 and r_lo["lbl"].shape[1] > 0
    for key in ("n_seeds", "grow_frac", "seed_intensity", "interior_cv"):
        assert key in r_lo, key
    if r_lo["patches"]:
        p0 = r_lo["patches"][0]
        for key in ("label", "cx", "cy", "area", "peak", "integrated",
                    "dist_edge", "contour"):
            assert key in p0, key
        assert p0["peak"] >= 0 and p0["dist_edge"] >= 0
    # border erosion shrinks the usable cell area
    r_er = detect_puncta(raw, big, raw.shape, seed_intensity=med * 1.1,
                         grow_frac=0.5, min_area=2, erode_px=5)
    assert r_er["cell_area"] < r_lo["cell_area"]
    # radius cap: confining growth cannot make any patch larger than uncapped
    r_free = detect_puncta(raw, big, raw.shape, seed_intensity=med * 1.1,
                           grow_frac=0.3, min_area=1, max_radius=0)
    r_cap = detect_puncta(raw, big, raw.shape, seed_intensity=med * 1.1,
                          grow_frac=0.3, min_area=1, max_radius=3)
    assert r_cap["patch_area"] <= r_free["patch_area"]
    if r_cap["patches"]:
        # every patch fits inside a disc of radius 3 (<= its bounding 7x7 box)
        assert max(p["area"] for p in r_cap["patches"]) <= 7 * 7

    # auto-outline: a bright disc on a dim field -> closed polygon around seed
    field = np.full((240, 240), 800, np.uint16)
    ry, rx = np.ogrid[:240, :240]
    field[(ry - 120) ** 2 + (rx - 120) ** 2 <= 35 ** 2] = 3000
    ao = auto_outline(field, 120, 120, max_radius=60, sensitivity=0.5, close_px=3)
    assert ao is not None and len(ao) >= 8
    av = np.asarray(ao)
    assert abs(av[:, 0].mean() - 120) < 3 and abs(av[:, 1].mean() - 120) < 3
    frac = polygon_area(ao) / (np.pi * 35 * 35)
    assert 0.85 < frac < 1.15, frac  # radial edge fit hugs the true border
    # a bright overlapping neighbour occluding one wedge must not blow up the
    # outline — outlier rejection + circular interpolation bridge the break
    fo = field.copy()
    ang = np.arctan2(ry - 120, rx - 120)
    fo[((ry - 120) ** 2 + (rx - 120) ** 2 <= 55 ** 2) & (np.abs(ang - 0.6) < 0.5)] = 3000
    aoo = auto_outline(fo, 120, 120, max_radius=60, sensitivity=0.5, close_px=5)
    assert aoo is not None and 0.8 < polygon_area(aoo) / (np.pi * 35 * 35) < 1.25
    # clicking dark background finds nothing
    assert auto_outline(field, 5, 5, max_radius=40) is None
    # convex hull option still returns a valid closed outline
    aoc = auto_outline(field, 120, 120, max_radius=60, sensitivity=0.5,
                       close_px=3, convex=True)
    assert aoc is not None and len(aoc) >= 8

    # --- auto-select drag-to-expand ---
    ang0 = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = [[100 + 10 * np.cos(a), 100 + 10 * np.sin(a)] for a in ang0]
    # drag toward +x (target radius 25) grows the +x side to the cursor, leaves
    # the -x side unchanged, and never shrinks any side (expand-only)
    ex = np.asarray(expand_outline(ring, 100, 100, 125, 100,
                                   close_px=1, max_radius=200))
    er = np.hypot(ex[:, 0] - 100, ex[:, 1] - 100)
    ai = np.argmin(np.abs(((ang0 + np.pi) % (2 * np.pi)) - np.pi))  # angle ~0 (+x)
    aopp = np.argmin(np.abs(ang0 - np.pi))                          # angle ~pi (-x)
    assert er[ai] > 23.0, er[ai]          # +x side reached the cursor (~25)
    assert abs(er[aopp] - 10.0) < 0.6, er[aopp]   # -x side untouched
    assert er.min() >= 10.0 - 1e-6        # expand-only: nothing shrank
    # max_radius caps the growth
    exc = np.asarray(expand_outline(ring, 100, 100, 190, 100,
                                    close_px=1, max_radius=30))
    assert np.hypot(exc[:, 0] - 100, exc[:, 1] - 100).max() <= 30.0 + 1e-6
    # bidirectional: after growing the +x side to ~25, dragging the +x border
    # back INWARD (target radius 12) relaxes that same side instead of only
    # ever growing — so re-sculpting can shrink a previously expanded border
    sh = np.asarray(expand_outline(ex.tolist(), 100, 100, 112, 100,
                                   close_px=1, max_radius=200))
    sr = np.hypot(sh[:, 0] - 100, sh[:, 1] - 100)
    assert sr[ai] < er[ai] - 5.0, (sr[ai], er[ai])   # +x side pulled back in
    assert abs(sr[aopp] - 10.0) < 0.6, sr[aopp]      # -x side still untouched

    # --- brightfield pairing + cell count ---
    assert bf_partner_name("T=30min,s1b-eGFP_0016_fitc.tiff") == \
        "T=30min,s1b-eGFP_0016_trans.tiff"
    assert bf_partner_name("x_0016_trans.tif") == "x_0016_fitc.tif"
    assert bf_partner_name("no_token_0004.tiff") is None
    assert bf_partner_path("/d/a_fitc.tif", exists=lambda p: True) \
        == os.path.join("/d", "a_trans.tif")
    assert bf_partner_path("/d/a_fitc.tif", exists=lambda p: False) is None
    # composite: adding fluorescence brightens the green channel over base
    bf8 = np.full((20, 20), 100, np.uint8)
    fl8 = np.zeros((20, 20), np.uint8); fl8[8:12, 8:12] = 255
    comp = composite_overlay(bf8, fl8, alpha=0.8)
    assert comp.shape == (20, 20, 3) and comp.dtype == np.uint8
    assert comp[10, 10, 1] > comp[0, 0, 1] and comp[0, 0, 1] == 100
    # cell count: 6 dark discs on a gray field -> ~6 peak calls near centres
    bf = np.full((300, 300), 1600, np.uint16)
    by, bx = np.ogrid[:300, :300]
    centres = [(60, 60), (60, 150), (60, 240), (200, 90), (200, 200), (140, 150)]
    for cy, cx in centres:
        bf[(by - cy) ** 2 + (bx - cx) ** 2 <= 14 ** 2] = 700
    pts = detect_cells_bf(bf, min_distance=25, sensitivity=0.4, bg_sigma=30.0)
    assert 5 <= len(pts) <= 8, len(pts)
    # a flat field yields no cells
    assert detect_cells_bf(np.full((80, 80), 1000, np.uint16)) == []

    # cellpose mask -> centroids (pure, no model needed)
    lbl = np.zeros((20, 20), np.int32)
    lbl[2:6, 2:6] = 1          # centroid ~ (x=3.5, y=3.5)
    lbl[10:16, 12:18] = 2      # centroid ~ (x=14.5, y=12.5)
    cen = masks_to_centroids(lbl)
    assert len(cen) == 2, cen
    assert masks_to_centroids(np.zeros((10, 10), np.int32)) == []
    single = np.zeros((20, 20), np.int32); single[2:6, 2:6] = 7
    assert masks_to_centroids(single) == [[4, 4]], masks_to_centroids(single)

    # random sub-field sampling stays fully inside the image
    rng = np.random.default_rng(0)
    for _ in range(50):
        x0, y0, s = random_field_origin((300, 400), 128, rng)
        assert 0 <= x0 <= 400 - s and 0 <= y0 <= 300 - s and s == 128
    x0, y0, s = random_field_origin((100, 100), 500, rng)   # oversize -> clamp
    assert s == 100 and x0 == 0 and y0 == 0
    cf = crop_field(np.arange(400).reshape(20, 20), 3, 5, 8)
    assert cf.shape == (8, 8) and cf[0, 0] == 5 * 20 + 3
    rec = render_field_record(np.full((40, 40), 500, np.uint16), [[20, 20]])
    assert rec.shape == (40, 40, 3) and rec.dtype == np.uint8

    # per-cell fluorescence: a bright disc must score above a dim background
    flu = np.full((80, 80), 300, np.uint16)
    yy, xx = np.ogrid[:80, :80]
    flu[(yy - 40) ** 2 + (xx - 40) ** 2 <= 12 ** 2] = 2000
    pc, bgm, bgv = measure_cell_fluorescence(flu, [[40, 40]], radius=12, n_bg=50)
    assert len(pc) == 1 and pc[0]["net"] > 500 and bgm < 400, (pc, bgm)
    # a background-region point must score ~0 net
    pc0, _, _ = measure_cell_fluorescence(flu, [[10, 10]], radius=6, n_bg=50)
    assert abs(pc0[0]["net"]) < 100, pc0

    # label map: a real mask is kept, a hand-added cell gets a synthetic disc
    ml = np.zeros((60, 60), np.int32)
    ml[10:20, 10:20] = 5                       # one cellpose blob
    lm = build_cell_label_map((60, 60), ml,
                              points=[[14, 14], [45, 45]],
                              is_manual=[False, True], synth_radius=5)
    assert lm[14, 14] == 1 and int((lm == 1).sum()) == 100      # kept the mask
    assert lm[45, 45] == 2 and 0 < int((lm == 2).sum()) <= 81   # synth disc
    # radial edge search finds a bright cell's border on the brightfield: a disc
    # of radius ~8 on dark background should be delineated at close to its area.
    gedge = np.zeros((60, 60), np.float64)
    from skimage.draw import disk as _tdisk
    drr, dcc = _tdisk((30, 30), 8, shape=(60, 60))
    gedge[drr, dcc] = 1000.0
    em = radial_edge_mask(gedge, 30, 30, r_typ=8.0)
    true_area = int(len(drr))
    assert 0.7 * true_area <= int(em.sum()) <= 1.5 * true_area, int(em.sum())
    assert em[30, 30] and not em[0, 0]
    # a hand-added cell over that border is delineated by the edge, not a disc,
    # while the primary auto cell keeps its own mask (edge_gray drives manual).
    lm2 = build_cell_label_map((60, 60), ml,
                               points=[[14, 14], [30, 30]],
                               is_manual=[False, True], synth_radius=3,
                               edge_gray=gedge, edge_r_typ=8.0)
    assert lm2[14, 14] == 1 and int((lm2 == 1).sum()) == 100    # primary kept
    assert lm2[30, 30] == 2 and int((lm2 == 2).sum()) > 100     # edge >> disc(3)
    # interactive brush edits: expand claims only background; remove trims only
    # the target cell; a click just outside a border still resolves to its cell.
    ed = np.zeros((40, 40), np.int32)
    ed[10:20, 10:20] = 1                       # cell 1
    ed[10:20, 22:32] = 2                       # cell 2 (neighbour, gap between)
    a1 = int((ed == 1).sum())
    assert label_at_or_near(ed, 20, 15, search_r=4) == 1        # gap -> nearest is 1
    paint_expand(ed, 1, 20, 15, brush_r=3)                      # grow cell 1 right
    assert int((ed == 1).sum()) > a1 and int((ed == 2).sum()) == 100  # 2 untouched
    a1b = int((ed == 1).sum())
    paint_remove(ed, 1, 19, 15, brush_r=3)                     # trim cell 1's edge
    assert int((ed == 1).sum()) < a1b and int((ed == 2).sum()) == 100
    # integrate: exposure scales per-ms; positivity is the OPERATOR's call
    fi = np.full((60, 60), 200, np.float64)
    fi[10:20, 10:20] = 1200                    # cell 1 bright
    fi[41:50, 41:50] = 210                     # cell 2 ~ background
    pcI, bgI, tot, totpm, ndet, bgmI = integrate_cells(
        fi, lm, n_cells=2, black=500, exposure_ms=100.0, positive_ids={1})
    assert bgI < 300 and pcI[0]["detectable"] and not pcI[1]["detectable"], (bgI, pcI)
    assert pcI[0]["integrated_net"] > 0 and ndet == 1
    # the same pixels scored the OTHER way must follow the operator, not the
    # intensity -- brightness alone can no longer make a cell positive
    _pf, _, _, _, _ndf, _ = integrate_cells(
        fi, lm, n_cells=2, black=500, exposure_ms=100.0, positive_ids={2})
    assert _ndf == 1 and _pf[1]["detectable"] and not _pf[0]["detectable"]
    assert all(c["positive_call"] == "manual" for c in _pf)
    # no scoring at all -> nobody is positive AND the rows say so, so an unmade
    # call is never silently read as a field of negatives
    _pu, _, _, _, _ndu, _ = integrate_cells(
        fi, lm, n_cells=2, black=500, exposure_ms=100.0)
    assert _ndu == 0 and all(c["positive_call"] == "unscored" for c in _pu)
    # operator background: recorded ALONGSIDE the surface, never replacing it
    sq = [(30, 30), (58, 30), (58, 58), (30, 58)]      # cell-free corner, =200
    mb = manual_background_stats(fi, [sq])
    assert mb is not None and abs(mb["bg_manual"] - 200.0) < 1e-6, mb
    assert mb["n_regions"] == 1 and mb["n_px"] > 0
    pcM, _, _, _, _, _ = integrate_cells(
        fi, lm, n_cells=2, black=500, exposure_ms=100.0, positive_ids={1},
        manual_bg=mb["bg_manual"])
    # cell 1 is 1200 on a 200 background -> 1000 either way, and the automatic
    # net_local must be untouched by the manual column existing
    assert abs(pcM[0]["net_local_manual"] - 1000.0) < 1e-6, pcM[0]
    assert abs(pcM[0]["net_local_manual_rate"] - 10.0) < 1e-6
    assert abs(pcM[0]["net_local"] - pcI[0]["net_local"]) < 1e-9
    # undrawn -> blank, never 0, so "no regions" cannot read as "background 0"
    assert not np.isfinite(pcI[0]["bg_manual"])
    assert not np.isfinite(pcI[0]["net_local_manual"])
    # a polygon needs >=3 vertices to enclose anything
    assert manual_background_stats(fi, [[(1, 1), (5, 5)]]) is None
    # between-region spread is reported, not smoothed away
    hot = np.full((60, 60), 200, np.float64)
    hot[40:58, 2:20] = 260
    mb2 = manual_background_stats(
        hot, [sq, [(2, 40), (19, 40), (19, 57), (2, 57)]])
    assert mb2["n_regions"] == 2 and mb2["region_spread"] > 50, mb2
    # ...and the FIELD summary must carry that through as null, not 0, so an
    # unscored field cannot be averaged in downstream as a field of negatives
    _su_s = summarize_field_integrated(pcI, [False, False], bgI, 100.0, tot,
                                       totpm, ndet)
    assert _su_s["n_detectable"] == 1 and _su_s["positive_call"] == "manual"
    assert _su_s["pct_detectable"] is not None
    _su_u = summarize_field_integrated(_pu, [False, False], bgI, 100.0, tot,
                                       totpm, _ndu)
    assert _su_u["n_detectable"] is None and _su_u["positive_call"] == "unscored"
    assert _su_u["pct_detectable"] is None
    # threshold-free aggregates must still be reported for an unscored field --
    # not scoring positivity does not invalidate the intensities
    assert not np.isnan(_su_u["mean_intensity_all"])
    # both backgrounds reach the QC panel, and neither is shown as 0 when absent
    assert _su_s["bg_manual"] is None and _su_s["net_local_manual_median"] is None
    assert "no operator regions" in bg_qc_lines(_su_s)
    _su_m = summarize_field_integrated(pcM, [False, False], bgI, 100.0, tot,
                                       totpm, ndet)
    assert abs(_su_m["bg_manual"] - 200.0) < 1e-6, _su_m
    assert _su_m["net_local_manual_median"] is not None
    _txt = bg_qc_lines(_su_m)
    assert "(auto)" in _txt and "(operator)" in _txt and "diff" in _txt, _txt
    # poly2 surface (primary) and the annulus cross-check both read the true
    # background (200) around the bright cell; they must not disagree
    assert abs(pcI[0]["bg_value_used"] - 200.0) < 1.0, pcI[0]["bg_value_used"]
    assert abs(pcI[0]["bg_annulus_median"] - 200.0) < 1.0, pcI[0]["bg_annulus_median"]
    assert not pcI[0]["annulus_disagreement"], pcI[0]
    assert abs(pcI[0]["net_mean"] - 1000.0) < 1.0, pcI[0]["net_mean"]
    assert abs(pcI[0]["net_sum"] - pcI[0]["net_mean"] * pcI[0]["area"]) < 1e-3
    # provisional per-ms normalises the area MEAN by exposure
    assert abs(pcI[0]["net_mean_per_ms_provisional"]
               - pcI[0]["net_mean"] / 100.0) < 1e-6
    # QC: interior, unsaturated cell passes both gates; no saturated pixels
    assert not pcI[0]["touches_border"] and pcI[0]["qc_pass_intensity"]
    assert pcI[0]["qc_pass_proportion"] and pcI[0]["frac_saturated"] == 0.0
    assert pcI[0]["bg_annulus_area_px"] > 0
    assert pcI[0]["bg_method"] == "poly2_surface"
    # ROI polygons: full-image coords enclose the cell centroid, re-rasterisable
    polys = label_map_to_polygons(lm, 2, x0=5, y0=7)
    p1 = np.array(polys[1])
    assert p1.shape[0] >= 4                                   # a closed ring
    assert p1[:, 0].min() >= 5 and p1[:, 1].min() >= 7        # offset applied
    assert 5 + 9 <= p1[:, 0].max() <= 5 + 20                  # cell 1 is cols 10-19
    assert abs(tot - sum(c["integrated_net"] for c in pcI)) < 1e-6
    # saturation trips qc_pass_intensity but NOT qc_pass_proportion
    fsat = fi.copy(); fsat[10:20, 10:20] = SAT_LEVEL
    pcS, _, _, _, _, _ = integrate_cells(fsat, lm, 2, black=500, exposure_ms=100.0)
    assert pcS[0]["frac_saturated"] == 1.0
    assert not pcS[0]["qc_pass_intensity"] and pcS[0]["qc_pass_proportion"]
    # --- FITC<->TRANS registration helpers ---
    # shift_label_map moves labels by (dy,dx), fills exposed edges with 0, and
    # preserves ids exactly (no wrap-around).
    lm_s = np.zeros((20, 20), np.int32); lm_s[8:12, 4:8] = 7
    sh = shift_label_map(lm_s, 3, 5)             # down 3, right 5
    assert (sh == 7).sum() == (lm_s == 7).sum()  # area conserved (no wrap/clip)
    ys, xs = np.where(sh == 7)
    assert ys.min() == 11 and xs.min() == 9      # moved by (+3,+5)
    assert set(np.unique(sh)) == {0, 7}          # id preserved, edges are 0
    assert shift_label_map(lm_s, 0, 0) is lm_s   # no-op returns same array
    # estimate_channel_shift recovers a known synthetic offset: build a FITC with
    # blobs, make TRANS the same content shifted so masks would land off unless
    # corrected; the estimator returns the shift that re-aligns TRANS onto FITC.
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (128, 128)).astype(np.float64)
    from scipy import ndimage as _ndi_st
    base = _ndi_st.gaussian_filter(base, 2.0)
    fitc_t = base.copy()
    trans_t = np.roll(np.roll(base, -6, axis=1), -2, axis=0)  # trans lags fitc
    dy_e, dx_e, resp_e = estimate_channel_shift(fitc_t, trans_t, max_shift=40)
    # phase_cross_correlation may be unavailable in this env -> (0,0,0) is allowed
    if resp_e != 0.0:
        assert abs(dx_e - 6) <= 1 and abs(dy_e - 2) <= 1, (dy_e, dx_e)
    # an over-max shift is rejected (returns 0,0) rather than a wild value
    trans_big = np.roll(base, -80, axis=1)
    dy_b, dx_b, _ = estimate_channel_shift(fitc_t, trans_big, max_shift=40)
    assert (dy_b, dx_b) == (0, 0)
    # a cell clipped by the field edge fails both QC gates
    led = np.zeros((60, 60), np.int32); led[0:10, 0:10] = 1
    pcB, _, _, _, _, _ = integrate_cells(fi, led, 1, black=500, exposure_ms=100.0)
    assert pcB[0]["touches_border"]
    assert not pcB[0]["qc_pass_intensity"] and not pcB[0]["qc_pass_proportion"]
    # zero exposure -> per-ms is NaN, raw integration still valid
    _, _, _, totpm0, _, _ = integrate_cells(fi, lm, 2, black=500, exposure_ms=0)
    assert np.isnan(totpm0)

    # series helpers: condition parsing, discovery, deterministic crop, summary
    assert condition_of_field("S1b-eGFP-500nM-1_0003") == "S1b-eGFP-500nM-1"
    assert condition_of_field("eGFP-neg_0012") == "eGFP-neg"
    pm = parse_field_metadata("T=30min,S1b-eGFP-500nM-1_0002_fitc")
    assert pm["concentration_nM"] == 500 and pm["replicate_id"] == 1, pm
    assert pm["timepoint"] == "30min" and pm["field_index"] == 2, pm
    assert pm["channel"] == "fitc", pm
    pm2 = parse_field_metadata("eGFP-1uM-2_0007_trans")
    assert pm2["concentration_nM"] == 1000 and pm2["replicate_id"] == 2, pm2
    pm3 = parse_field_metadata("NEG_0001")
    assert pm3["concentration_nM"] is None and pm3["channel"] is None, pm3
    assert pm3["field_index"] == 1, pm3
    fake = {"S1b-eGFP-500nM-1_0002", "S1b-eGFP-500nM-1_0010",
            "eGFP-neg_0001", "notafield", "readme.txt"}
    conds = discover_conditions(
        "X", exists=lambda p: os.path.basename(p) in fake,
        lister=lambda d: list(fake))
    assert conds["S1b-eGFP-500nM-1"] == ["S1b-eGFP-500nM-1_0002",
                                         "S1b-eGFP-500nM-1_0010"], conds
    assert "notafield" not in conds and "readme" not in conds
    o1 = series_field_origin((2048, 2448), 512, seed=7, index=3)
    o2 = series_field_origin((2048, 2448), 512, seed=7, index=3)
    o3 = series_field_origin((2048, 2448), 512, seed=7, index=4)
    assert o1 == o2 and o1 != o3, (o1, o2, o3)   # reproducible, varies by field
    assert o1[2] == 512
    summ = summarize_field_fluor(
        [{"mean": 2000, "net": 148}, {"mean": 1900, "net": 90}],
        [False, True], bg_med=1850, bg=np.array([1840, 1850, 1900, 1860.]))
    assert summ["n_total"] == 2 and summ["n_auto"] == 1 and summ["n_manual"] == 1
    assert abs(summ["net_median"] - 119.0) < 1e-6

    # stratified sub-field sampling: geometry, non-overlap, poly2 background
    reg = usable_region((2048, 2448), border_frac=0.12)
    assert reg[0] == 246 and reg[1] == 246, reg           # 0.12*2048 = 245.76
    assert reg[2] == 2202 and reg[3] == 1802, reg
    gc = grid_cells(reg, 3, 3)
    assert len(gc) == 9 and gc[0][:2] == (246, 246), gc
    assert gc[-1][2] == 2202 and gc[-1][3] == 1802, gc[-1]
    rng = np.random.default_rng(0)
    placed, shp = [], (2048, 2448)
    for c in gc:
        cand = draw_in_cell(c, 300, rng, placed, shp)
        assert cand is not None and cand[2] == 300
        assert not any(_squares_overlap(cand, p) for p in placed)
        placed.append(cand)
    assert len(placed) == 9
    # sub-field capacity: 512px seats 3 on these frames, 1000px provably cannot
    assert subfield_capacity(shp, 512, 3) == 3
    assert subfield_capacity(shp, 1000, 3) < 3
    ms = max_subfield_size(shp, 3)
    assert 512 <= ms < 1000, ms
    assert subfield_capacity(shp, ms, 3) == 3, ms
    assert len(place_origins(shp, 512, 3, np.random.default_rng(1))) == 3
    # poly2 recovers a known tilted plane: bg = 100 + 0.5x + 0.25y
    yy, xx = np.mgrid[0:64, 0:64]
    plane = (100 + 0.5 * xx + 0.25 * yy).astype(np.float64)
    empty = np.zeros((64, 64), bool)
    coeffs, rmse, nfit = poly2_background(plane, empty, dilate_px=0)
    assert rmse < 1e-6 and nfit == 64 * 64, (rmse, nfit)
    got = float(eval_poly2(coeffs, [10.0], [20.0])[0])
    assert abs(got - (100 + 0.5 * 10 + 0.25 * 20)) < 1e-4, got
    # robust full-frame background recovers a curved surface under bright cells
    # AND under debris that is NOT in the cell mask (the p10 block anchor never
    # sees the bright tail); a plain least-squares fit is dragged up by debris.
    _rng = np.random.default_rng(5)
    Hf, Wf = 512, 640
    _yy, _xx = np.mgrid[0:Hf, 0:Wf]
    _u, _v = (_xx - Wf / 2) / (Wf / 2), (_yy - Hf / 2) / (Hf / 2)
    _tru = 600.0 - 40 * _u * _u - 25 * _v * _v + 10 * _u
    _cells = np.zeros((Hf, Wf), bool)
    for _y, _x in zip(_rng.integers(30, Hf - 30, 120),
                      _rng.integers(30, Wf - 30, 120)):
        _cells[_y - 10:_y + 10, _x - 10:_x + 10] = True
    _img = _tru + _rng.normal(0, 6, (Hf, Wf))
    _img[_cells] += 400
    _c, _m = poly2_background_full_frame(_img, _cells, dilate_px=6)
    _err = eval_poly2(_c, _xx.ravel().astype(float),
                      _yy.ravel().astype(float)) - _tru.ravel()
    assert _m["bg_order"] == 2 and _m["bg_fit_scope"] == "full_frame", _m
    assert abs(_err.mean()) < 8.0, _err.mean()
    _dirty = _img.copy()
    for _y, _x in zip(_rng.integers(20, Hf - 20, 150),
                      _rng.integers(20, Wf - 20, 150)):
        _dirty[_y - 4:_y + 4, _x - 4:_x + 4] += 1800.0
    _cd, _ = poly2_background_full_frame(_dirty, _cells, dilate_px=6)
    _ed = eval_poly2(_cd, _xx.ravel().astype(float),
                     _yy.ravel().astype(float)) - _tru.ravel()
    _co, _, _ = poly2_background(_dirty, _cells, dilate_px=6)
    _eo = eval_poly2(_co, _xx.ravel().astype(float),
                     _yy.ravel().astype(float)) - _tru.ravel()
    assert abs(_ed.mean()) < 8.0, _ed.mean()
    assert abs(_eo.mean()) > 3 * abs(_ed.mean()), (_eo.mean(), _ed.mean())
    # dual metrics: local subtraction cancels a dose term common to cell and
    # medium; absolute subtraction retains it. That is the whole point of
    # carrying both, so assert the cancellation explicitly.
    _lo = cell_metric_set(raw_mean=900.0, bg_surface=600.0, exposure_ms=400.0,
                          pedestal_dn=100.0)
    _hi = cell_metric_set(raw_mean=1400.0, bg_surface=1100.0, exposure_ms=400.0,
                          pedestal_dn=100.0)
    assert _lo["net_local"] == _hi["net_local"] == 300.0
    assert _hi["net_absolute"] - _lo["net_absolute"] == 500.0
    assert _hi["medium_absolute"] - _lo["medium_absolute"] == 500.0
    # pedestal comes off BEFORE the exposure divide, so doubling exposure on the
    # same physical scene leaves the rate unchanged
    _e1 = cell_metric_set(1000.0, 600.0, 200.0, pedestal_dn=200.0)
    _e2 = cell_metric_set(1800.0, 1000.0, 400.0, pedestal_dn=200.0)
    assert abs(_e1["net_absolute_rate"] - _e2["net_absolute_rate"]) < 1e-12
    # zero-area ROIs are detectable before they can reach a CSV
    _lz = np.zeros((10, 10), np.int32)
    _lz[2:5, 2:5] = 1
    _lz[6:9, 6:9] = 3
    assert empty_label_ids(_lz, 3) == [2]
    assert empty_label_ids(_lz, 0) == []
    # variance ratio: identical groups -> ~0; well-separated -> large
    same = [{"subfield_id": "a", "net_mean": v} for v in (1., 2., 3.)] + \
           [{"subfield_id": "b", "net_mean": v} for v in (1., 2., 3.)]
    assert _variance_ratio_between_within(same) < 1e-6
    sep = [{"subfield_id": "a", "net_mean": v} for v in (1., 1.1, 0.9)] + \
          [{"subfield_id": "b", "net_mean": v} for v in (10., 10.1, 9.9)]
    assert _variance_ratio_between_within(sep) > 100.0
    # padded border recovery: a 40x40-window label_map padded by 8px, with an
    # inner window (8,8,24). Three cells: fully-inside, straddling the inner
    # edge (centroid still inside), and centred out in the pad (dropped).
    lm = np.zeros((40, 40), np.int32)
    lm[14:20, 14:20] = 1                 # inside inner window
    lm[8:14, 26:34] = 2                  # centroid ~x=29,y=10.5 inside inner
    lm[2:6, 2:6] = 3                     # centroid ~(3.5,3.5) in the pad -> drop
    inner = (8, 8, 24)                   # analysis window occupies [8,32)
    assert _count_inner_cells(lm, 3, *inner) == 2
    flc = np.full((40, 40), 100.0)
    # top/left crop edges are the real image boundary; right/bottom are padding
    rws, _ = measure_subfield(flc, lm, 3, 0, 0, None, inner=inner,
                              edge_boundary=(True, True, False, False))
    assert len(rws) == 2, rws
    assert {r["cell_id"] for r in rws} == {1, 2}
    assert all(r["touches_border"] is False for r in rws)
    # a cell hugging the true (left) image edge stays flagged
    lm2 = np.zeros((40, 40), np.int32)
    lm2[10:16, 0:6] = 1
    r2, _ = measure_subfield(flc, lm2, 1, 0, 0, None, inner=(0, 0, 40),
                             edge_boundary=(True, True, False, False))
    assert r2[0]["touches_border"] is True
    # EXIF UserComment parse: 8-byte 'ASCII\x00\x00\x00' prefix + JSON + NULs.
    uc = (b"ASCII\x00\x00\x00" + json.dumps({
        "effectivePixelSize": 3.55,
        "imageCreationSummary": {"physicalChannelName": "FITC", "gain": 8,
                                 "ledIntensity": 100, "exposure": 425}}).encode()
        + b"\x00\x00")
    md = parse_echo_usercomment(uc)
    assert md["exposure_ms"] == 425 and md["gain"] == 8, md
    assert md["channel"] == "FITC" and abs(md["pixel_size_um"] - 3.55) < 1e-6, md
    assert parse_echo_usercomment(b"not json")["exposure_ms"] is None
    # flat-file series discovery + iteration (fake directory listing).
    fake = ["T=0,eGFP_0001_fitc.tiff", "T=0,eGFP_0003_fitc.tiff",
            "T=0,eGFP_0001_fitc.jpg", "T=0,eGFP_0002_trans.tiff",
            "T=30min,s1b-eGFP_0016_fitc.tiff", "readme.txt"]
    mem = flat_series_members(os.path.join("d", "T=0,eGFP_0003_fitc.tiff"),
                              lister=lambda _d: fake)
    assert [os.path.basename(p) for p in mem] == \
        ["T=0,eGFP_0001_fitc.tiff", "T=0,eGFP_0003_fitc.tiff"], mem
    nxt = next_series_member(mem, os.path.join("d", "T=0,eGFP_0001_fitc.tiff"))
    assert os.path.basename(nxt) == "T=0,eGFP_0003_fitc.tiff", nxt
    assert next_series_member(mem, mem[-1]) is None
    aod = analysis_out_dir(os.path.join("d", "sub", "T=0,eGFP_0003_fitc.tiff"),
                           "T=0,eGFP_0003")
    assert aod.replace("\\", "/").endswith(
        "sub/ChromeCut_analysis/T=0,eGFP_0003"), aod

    # canvas-interaction math: multiplicative zoom, clamp, snap-to-100%.
    t, snap = zoom_target(2.0, True, 0.1, 32.0)     # 2.0 * 1.15 = 2.3
    assert abs(t - 2.3) < 1e-9 and not snap, (t, snap)
    t, snap = zoom_target(30.0, True, 0.1, 32.0)    # clamp at max
    assert t == 32.0, t
    t, snap = zoom_target(0.05, False, 0.1, 32.0)   # clamp at min
    assert t == 0.1, t
    t, snap = zoom_target(1.05, False, 0.1, 32.0)   # step lands near 1.0 -> snap
    assert t == 1.0 and snap, (t, snap)
    t, snap = zoom_target(0.94, True, 0.1, 32.0)    # crosses up through 1.0 -> snap
    assert t == 1.0 and snap, (t, snap)
    # edge auto-pan: zero clear of margins; signed + proportional inside them.
    assert edge_pan_delta(400, 300, 800, 600, 40, 28) == (0.0, 0.0)
    dx, dy = edge_pan_delta(5, 300, 800, 600, 40, 28)   # deep in left margin
    assert dx < 0 and dy == 0.0, (dx, dy)
    dxr, _ = edge_pan_delta(798, 300, 800, 600, 40, 28)  # right margin
    assert dxr > 0 and abs(dxr) <= 28, dxr
    _, dyd = edge_pan_delta(400, 599, 800, 600, 40, 28)  # bottom margin
    assert dyd > 0, dyd
    # deeper into the margin -> faster
    assert abs(edge_pan_delta(2, 300, 800, 600)[0]) > \
        abs(edge_pan_delta(30, 300, 800, 600)[0])
    # ROI Tab-cycle: wraps forward/back; handles missing/None current.
    assert roi_cycle([3, 7, 9], 7, True) == 9
    assert roi_cycle([3, 7, 9], 9, True) == 3      # wrap
    assert roi_cycle([3, 7, 9], 3, False) == 9     # wrap back
    assert roi_cycle([3, 7, 9], None, True) == 3
    assert roi_cycle([3, 7, 9], 42, False) == 9    # unknown -> last on back
    assert roi_cycle([], 1, True) is None

    print("selftest OK — display firewall, vertex round-trip, mask ids, "
          "provenance, tiles, puncta detector (seeded growth + erosion), "
          "auto-outline, drag-to-expand, brightfield pairing/overlay/cell-count, "
          "cellpose centroids, random sub-field sampling, "
          "stratified grid + poly2 background all pass.")


# --------------------------------- GUI ------------------------------------- #

def safe_remove_item(scene, item):
    """Remove `item` from `scene` only if it is still a live, owned object.

    QGraphicsScene.clear() frees every item's underlying C++ object while our
    Python handles keep pointing at the corpse. Calling removeItem() (or any
    method) on one of those is a use-after-free that corrupts the heap and
    kills the process outright (Windows 0xc0000374) with no traceback. Probing
    `item.scene()` first raises a catchable RuntimeError instead. Returns True
    when an item was actually removed.
    """
    if item is None or scene is None:
        return False
    try:
        if item.scene() is scene:
            scene.removeItem(item)
            return True
    except RuntimeError:
        pass                     # already-deleted C++ object: nothing to remove
    except Exception:
        pass
    return False


def _run_gui(initial_path):
    from PyQt5 import QtCore, QtGui, QtWidgets
    from PyQt5.QtCore import Qt
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from matplotlib.path import Path as MplPath

    # ---- undo commands ----
    class AddRoiCommand(QtWidgets.QUndoCommand):
        def __init__(self, win, roi):
            super().__init__(f"Add ROI {roi['id']}")
            self.win, self.roi = win, roi

        def redo(self):
            self.win._insert_roi(self.roi)

        def undo(self):
            self.win._remove_roi(self.roi["id"])

    class DeleteRoiCommand(QtWidgets.QUndoCommand):
        def __init__(self, win, roi):
            super().__init__(f"Delete ROI {roi['id']}")
            self.win, self.roi = win, roi

        def redo(self):
            self.win._remove_roi(self.roi["id"])

        def undo(self):
            self.win._insert_roi(self.roi)

    class MoveRoiCommand(QtWidgets.QUndoCommand):
        def __init__(self, win, rid, old_v, new_v):
            super().__init__(f"Move ROI {rid}")
            self.win, self.rid = win, rid
            self.old_v = [list(p) for p in old_v]
            self.new_v = [list(p) for p in new_v]

        def redo(self):
            self.win._apply_roi_geometry(self.rid, self.new_v)

        def undo(self):
            self.win._apply_roi_geometry(self.rid, self.old_v)

    # ---- canvas ----
    class Canvas(QtWidgets.QGraphicsView):
        traceFinished = QtCore.pyqtSignal(list)   # ellipse tool -> polygon verts
        autoPressed = QtCore.pyqtSignal(int, int)   # auto-select: outline the click
        autoDragged = QtCore.pyqtSignal(int, int)   # auto-select: expand toward cursor
        autoReleased = QtCore.pyqtSignal(int, int)  # auto-select: commit outline
        cursorMoved = QtCore.pyqtSignal(int, int)
        roiClicked = QtCore.pyqtSignal(int)         # select only this ROI
        roiCtrlClicked = QtCore.pyqtSignal(int)     # toggle ROI in multi-select
        roisMoved = QtCore.pyqtSignal(list, float, float)  # ids, dx, dy (committed)
        rightClicked = QtCore.pyqtSignal(int, int)  # scene x, y
        countAdd = QtCore.pyqtSignal(int, int)      # count mode: add a cell marker
        countRemove = QtCore.pyqtSignal(int, int)   # count mode: remove nearest marker
        delinExpand = QtCore.pyqtSignal(int, int)   # delineate mode: grow border out
        delinRemove = QtCore.pyqtSignal(int, int)   # delineate mode: trim border in

        def __init__(self, win):
            super().__init__()
            self.win = win
            self.scene_ = QtWidgets.QGraphicsScene(self)
            self.setScene(self.scene_)
            # smooth vector overlays (selection shapes); keep the raw pixmap
            # unsmoothed so pixels stay accurate for measurement/inspection.
            self.setRenderHint(QtGui.QPainter.Antialiasing, True)
            self.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, False)
            self.setTransformationAnchor(self.AnchorUnderMouse)
            self.setResizeAnchor(self.AnchorUnderMouse)
            self.setMouseTracking(True)
            self.setBackgroundBrush(QtGui.QColor(28, 28, 30))  # macOS dark bg
            self.pixmap_item = None
            self._ellipse_anchor = None
            self._ellipse_item = None
            self._mode = "navigate"
            self._qimg = None  # keep ref alive
            # live ROI-move state (navigate mode, left-drag on a selected cell).
            # Moves the whole current selection together.
            self._move_ids = []
            self._move_start = None
            self._move_items = []   # list of (poly, label, label_base_pos)
            self._moved = False
            self._auto_active = False   # left button held in auto-select (drag = expand)
            self._delin_paint = None    # "expand"/"trim" while a delineate brush is held
            self._delin_last = None     # last painted (x, y) to interpolate fast drags
            # ---- zoom / pan / navigation state ----
            self._max_scale = 32.0      # hard ceiling: 32x actual pixels
            self._space_pan = False     # space held -> temporary hand-pan from any mode
            self._prev_drag_mode = None # drag mode to restore after a space/middle pan
            self._mid_pan = None        # last viewport pos during a middle-button pan
            self._marquee_arm = False   # 'Z' pressed -> next left-drag is a zoom box
            self._marquee_item = None   # rubber-band rect while drawing a marquee
            self._marquee_anchor = None
            self._brush_item = None     # zoom-invariant delineate brush cursor (scene circle)
            self._brush_diam = 16       # image-space brush diameter (px), mirrors dock
            self._brush_resize = None   # (anchor_x_screen, start_diam) during Alt-drag
            self._edge_timer = QtCore.QTimer(self)
            self._edge_timer.setInterval(16)   # ~display refresh for smooth auto-pan
            self._edge_timer.timeout.connect(self._edge_pan_tick)
            self._edge_vpos = None      # last cursor viewport pos (for edge auto-pan)
            self.setFocusPolicy(Qt.StrongFocus)   # receive key events for nav

        # macOS system-blue marquee for an in-progress selection.
        def _sel_pen(self):
            pen = QtGui.QPen(QtGui.QColor(10, 132, 255), 1.6)
            pen.setCosmetic(True)     # constant 1.6 px at any zoom
            pen.setJoinStyle(Qt.RoundJoin)
            pen.setCapStyle(Qt.RoundCap)
            return pen

        def _sel_brush(self):
            return QtGui.QBrush(QtGui.QColor(10, 132, 255, 45))

        def set_mode(self, mode):
            self._mode = mode
            if mode == "navigate":
                self.setDragMode(self.ScrollHandDrag)
                self.viewport().setCursor(Qt.OpenHandCursor)
            elif mode in ("delineate", "score"):
                self.setDragMode(self.NoDrag)
                self.viewport().setCursor(Qt.PointingHandCursor)
            else:
                self.setDragMode(self.NoDrag)
                self.viewport().setCursor(Qt.CrossCursor)

        def set_image(self, disp8):
            h, w = disp8.shape
            self._qimg = QtGui.QImage(disp8.tobytes(), w, h, w,
                                      QtGui.QImage.Format_Grayscale8)
            self._place_pixmap(QtGui.QPixmap.fromImage(self._qimg), w, h)

        def set_rgb(self, rgb8):
            """Display an (H, W, 3) uint8 image (brightfield / overlay)."""
            rgb8 = np.ascontiguousarray(rgb8, dtype=np.uint8)
            h, w, _ = rgb8.shape
            self._qimg = QtGui.QImage(rgb8.tobytes(), w, h, 3 * w,
                                      QtGui.QImage.Format_RGB888)
            self._place_pixmap(QtGui.QPixmap.fromImage(self._qimg), w, h)

        def _place_pixmap(self, pm, w, h):
            if self.pixmap_item is None:
                self.pixmap_item = self.scene_.addPixmap(pm)
                self.pixmap_item.setTransformationMode(Qt.FastTransformation)
                self.setSceneRect(0, 0, w, h)
                self.fitInView(self.pixmap_item, Qt.KeepAspectRatio)
            else:
                self.pixmap_item.setPixmap(pm)

        def fit_rect(self, x, y, w, h):
            self.fitInView(QtCore.QRectF(x, y, w, h), Qt.KeepAspectRatio)

        def fit_whole(self):
            if self.pixmap_item is not None:
                self.fitInView(self.pixmap_item, Qt.KeepAspectRatio)
                self._after_zoom(False)

        # ---- zoom plumbing ----
        def _current_scale(self):
            return float(self.transform().m11())

        def _fit_scale(self):
            """Scale at which the whole field fits the viewport = zoom-out floor."""
            if self.pixmap_item is None:
                return 0.01
            vw = max(1, self.viewport().width())
            vh = max(1, self.viewport().height())
            sr = self.sceneRect()
            if sr.width() <= 0 or sr.height() <= 0:
                return 0.01
            return min(vw / sr.width(), vh / sr.height())

        def _min_scale(self):
            return self._fit_scale()

        def _apply_scale(self, target, anchor_mouse=True):
            cur = self._current_scale()
            if cur <= 0 or abs(target - cur) < 1e-9:
                return
            prev = self.transformationAnchor()
            self.setTransformationAnchor(
                self.AnchorUnderMouse if anchor_mouse else self.AnchorViewCenter)
            self.scale(target / cur, target / cur)
            self.setTransformationAnchor(prev)

        def _zoom_notch(self, up, anchor_mouse=True):
            cur = self._current_scale()
            target, snapped = zoom_target(cur, up, self._min_scale(),
                                          self._max_scale)
            if abs(target - cur) < 1e-9:
                return
            self._apply_scale(target, anchor_mouse=anchor_mouse)
            self._after_zoom(snapped)

        def zoom_to(self, scale, anchor_mouse=False):
            target = max(self._min_scale(), min(self._max_scale, float(scale)))
            self._apply_scale(target, anchor_mouse=anchor_mouse)
            self._after_zoom(abs(target - 1.0) < 1e-9)

        def _after_zoom(self, snapped):
            """Post-zoom housekeeping: pixel-accurate sampling above 1:1, smooth
            below; refresh the brush + navigator; note a 1:1 snap in the status
            bar (1:1 is where true pixel edges are visible)."""
            s = self._current_scale()
            if self.pixmap_item is not None:
                self.pixmap_item.setTransformationMode(
                    Qt.FastTransformation if s >= 1.0 - 1e-6
                    else Qt.SmoothTransformation)
            self._update_brush_cursor()
            if hasattr(self.win, "_update_navigator"):
                self.win._update_navigator()
            if snapped:
                self.win.statusBar().showMessage("Zoom 100% (1:1 actual pixels)")
            elif hasattr(self.win, "_note_zoom"):
                self.win._note_zoom(s)

        def wheelEvent(self, ev):
            mods = ev.modifiers()
            # Trackpad scroll semantics: Shift+wheel = horizontal pan,
            # Ctrl/Cmd+wheel = vertical pan (users expect scroll, not zoom).
            if mods & (Qt.ShiftModifier | Qt.ControlModifier | Qt.MetaModifier):
                d = ev.angleDelta().y() or ev.angleDelta().x()
                if mods & Qt.ShiftModifier:
                    bar = self.horizontalScrollBar()
                else:
                    bar = self.verticalScrollBar()
                bar.setValue(bar.value() - d)
                ev.accept()
                return
            self._zoom_notch(ev.angleDelta().y() > 0, anchor_mouse=True)
            ev.accept()

        def event(self, ev):
            # Trackpad pinch (macOS): same cursor-anchored, clamped zoom.
            if ev.type() == QtCore.QEvent.NativeGesture:
                if ev.gestureType() == Qt.ZoomNativeGesture:
                    cur = self._current_scale()
                    target = max(self._min_scale(),
                                 min(self._max_scale, cur * (1.0 + ev.value())))
                    self._apply_scale(target, anchor_mouse=True)
                    self._after_zoom(False)
                    return True
            return super().event(ev)

        def reset_scene(self):
            """Empty the scene AND drop every cached item handle.

            scene_.clear() frees the C++ side of every item; any handle we keep
            afterwards is a dangling pointer, and the next touch (e.g. the
            delineate brush cursor calling setVisible/setRect on it) is a
            use-after-free that kills the process. Clearing and forgetting must
            therefore happen together, in one place.
            """
            self.scene_.clear()
            self.pixmap_item = None
            self._brush_item = None
            self._marquee_item = None
            self._marquee_anchor = None
            self._ellipse_item = None
            self._ellipse_anchor = None
            self._move_items = []
            self._move_ids = []

        # ---- zoom-invariant brush cursor (delineate mode) ----
        def set_brush_diameter(self, diam):
            self._brush_diam = max(1, int(diam))
            self._update_brush_cursor()

        def _ensure_brush_items(self):
            if self._brush_item is None:
                # halo (black, thick) under core (white, thin); both cosmetic so
                # the OUTLINE stays a constant, legible thickness while the DISC
                # DIAMETER is in scene units (scales true-to-life with zoom).
                halo = self.scene_.addEllipse(0, 0, 1, 1)
                core = self.scene_.addEllipse(0, 0, 1, 1)
                hp = QtGui.QPen(QtGui.QColor(0, 0, 0, 200), 3.0)
                hp.setCosmetic(True)
                cp = QtGui.QPen(QtGui.QColor(255, 255, 255, 230), 1.3)
                cp.setCosmetic(True)
                for it, pen in ((halo, hp), (core, cp)):
                    it.setPen(pen)
                    it.setBrush(QtGui.QBrush())   # hollow (NoBrush style needs a QBrush)
                    it.setZValue(60)
                    it.setVisible(False)
                self._brush_item = (halo, core)
            return self._brush_item

        def _update_brush_cursor(self):
            show = (self._mode == "delineate" and self.pixmap_item is not None
                    and self._edge_vpos is not None)
            if not show:
                if self._brush_item is not None:
                    for it in self._brush_item:
                        it.setVisible(False)
                return
            halo, core = self._ensure_brush_items()
            sp = self.mapToScene(self._edge_vpos)
            r = self._brush_diam / 2.0
            for it in (halo, core):
                it.setRect(sp.x() - r, sp.y() - r, self._brush_diam,
                           self._brush_diam)
                it.setVisible(True)

        # ---- panning that never requires a mode switch ----
        def _start_temp_pan(self, ev):
            """Begin a hand-pan (space-drag or middle-button) from any mode by
            temporarily forcing ScrollHandDrag, then synthesising a left-press so
            Qt's built-in drag-scroll takes over."""
            self._prev_drag_mode = self.dragMode()
            self.setDragMode(self.ScrollHandDrag)
            self.viewport().setCursor(Qt.ClosedHandCursor)
            fake = QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonPress, ev.pos(),
                Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
            super().mousePressEvent(fake)

        def _end_temp_pan(self, ev):
            fake = QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonRelease, ev.pos(),
                Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
            super().mouseReleaseEvent(fake)
            if self._prev_drag_mode is not None:
                self.setDragMode(self._prev_drag_mode)
                self._prev_drag_mode = None
            self._restore_mode_cursor()

        def _restore_mode_cursor(self):
            m = self._mode
            self.viewport().setCursor(
                Qt.OpenHandCursor if m == "navigate"
                else Qt.PointingHandCursor if m == "delineate"
                else Qt.CrossCursor)

        # ---- edge auto-pan while tracing a perimeter ----
        def _drag_active(self):
            return (self._auto_active or self._delin_paint is not None or
                    (self._mode == "ellipse" and self._ellipse_item is not None))

        def _emit_active_drag(self, x, y):
            if self._auto_active:
                self.autoDragged.emit(x, y)
            elif self._delin_paint == "expand":
                self.delinExpand.emit(x, y)
            elif self._delin_paint == "trim":
                self.delinRemove.emit(x, y)
            elif self._mode == "ellipse" and self._ellipse_item is not None:
                a = self._ellipse_anchor
                self._ellipse_item.setRect(min(a.x(), x), min(a.y(), y),
                                           abs(x - a.x()), abs(y - a.y()))

        def _edge_pan_tick(self):
            if self._edge_vpos is None or not self._drag_active():
                self._edge_timer.stop()
                return
            dx, dy = edge_pan_delta(self._edge_vpos.x(), self._edge_vpos.y(),
                                    self.viewport().width(),
                                    self.viewport().height())
            if dx == 0 and dy == 0:
                return
            hb, vb = self.horizontalScrollBar(), self.verticalScrollBar()
            hb.setValue(int(round(hb.value() + dx)))
            vb.setValue(int(round(vb.value() + dy)))
            sp = self.mapToScene(self._edge_vpos)
            self._emit_active_drag(int(sp.x()), int(sp.y()))
            self._update_brush_cursor()

        def _maybe_start_edge_timer(self):
            if self._drag_active() and not self._edge_timer.isActive():
                self._edge_timer.start()

        # ---- keyboard navigation ----
        def keyPressEvent(self, ev):
            k = ev.key()
            if k == Qt.Key_Space and not ev.isAutoRepeat():
                self._space_pan = True
                self.viewport().setCursor(Qt.OpenHandCursor)
                ev.accept(); return
            if k == Qt.Key_Z and self._mode in ("auto", "ellipse", "navigate"):
                self._marquee_arm = True
                self.viewport().setCursor(Qt.CrossCursor)
                self.win.statusBar().showMessage("Marquee zoom: drag a box.")
                ev.accept(); return
            if k == Qt.Key_BracketLeft:
                self.win.adjust_brush(-2); ev.accept(); return
            if k == Qt.Key_BracketRight:
                self.win.adjust_brush(+2); ev.accept(); return
            if k == Qt.Key_F:
                self.fit_whole(); ev.accept(); return
            if k in (Qt.Key_1, Qt.Key_2, Qt.Key_4, Qt.Key_8):
                self.zoom_to({Qt.Key_1: 1.0, Qt.Key_2: 2.0,
                              Qt.Key_4: 4.0, Qt.Key_8: 8.0}[k],
                             anchor_mouse=False)
                ev.accept(); return
            if k in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
                fine = bool(ev.modifiers() & Qt.ShiftModifier)
                self._arrow_pan(k, fine); ev.accept(); return
            if k in (Qt.Key_Tab, Qt.Key_Backtab):
                self.win.cycle_roi(forward=(k == Qt.Key_Tab)); ev.accept(); return
            super().keyPressEvent(ev)

        def keyReleaseEvent(self, ev):
            if ev.key() == Qt.Key_Space and not ev.isAutoRepeat():
                self._space_pan = False
                self._restore_mode_cursor()
                ev.accept(); return
            if ev.key() == Qt.Key_Z:
                self._marquee_arm = False
                self._restore_mode_cursor()
                ev.accept(); return
            super().keyReleaseEvent(ev)

        def _arrow_pan(self, key, fine):
            hb, vb = self.horizontalScrollBar(), self.verticalScrollBar()
            step_h = 1 if fine else max(1, int(self.viewport().width() * 0.1))
            step_v = 1 if fine else max(1, int(self.viewport().height() * 0.1))
            if key == Qt.Key_Left:
                hb.setValue(hb.value() - step_h)
            elif key == Qt.Key_Right:
                hb.setValue(hb.value() + step_h)
            elif key == Qt.Key_Up:
                vb.setValue(vb.value() - step_v)
            elif key == Qt.Key_Down:
                vb.setValue(vb.value() + step_v)
            self._update_brush_cursor()

        def _finish_marquee(self, ev):
            rect = self._marquee_item.rect() if self._marquee_item else None
            if self._marquee_item is not None:
                self.scene_.removeItem(self._marquee_item)
                self._marquee_item = None
            self._marquee_anchor = None
            self._marquee_arm = False
            self._restore_mode_cursor()
            if rect is not None and rect.width() > 3 and rect.height() > 3:
                self.fitInView(rect, Qt.KeepAspectRatio)
                # respect the zoom ceiling after a tiny-box marquee
                if self._current_scale() > self._max_scale:
                    self.zoom_to(self._max_scale, anchor_mouse=False)
                self._after_zoom(False)

        def mousePressEvent(self, ev):
            # Space-drag or middle-button = hand-pan from ANY mode (no mode
            # switch, so a trace is never interrupted to reposition the view).
            if (ev.button() == Qt.MiddleButton or
                    (self._space_pan and ev.button() == Qt.LeftButton)):
                self._start_temp_pan(ev)
                ev.accept(); return
            # Alt+left-drag in delineate mode resizes the brush live (Photoshop).
            if (self._mode == "delineate" and ev.button() == Qt.LeftButton
                    and ev.modifiers() & Qt.AltModifier):
                self._brush_resize = (ev.pos().x(), self._brush_diam)
                ev.accept(); return
            # 'Z' armed -> next left-drag draws a zoom box (marquee zoom).
            if self._marquee_arm and ev.button() == Qt.LeftButton:
                self._marquee_anchor = self.mapToScene(ev.pos())
                self._marquee_item = self.scene_.addRect(
                    QtCore.QRectF(self._marquee_anchor, self._marquee_anchor),
                    self._sel_pen(), self._sel_brush())
                self._marquee_item.setZValue(50)
                ev.accept(); return
            # Count mode: left = add a cell marker, right = remove the nearest.
            if self._mode == "count":
                sp = self.mapToScene(ev.pos())
                if ev.button() == Qt.LeftButton:
                    self.countAdd.emit(int(sp.x()), int(sp.y()))
                    ev.accept(); return
                if ev.button() == Qt.RightButton:
                    self.countRemove.emit(int(sp.x()), int(sp.y()))
                    ev.accept(); return
            # Delineate mode: right = grow the border out, left = trim it in.
            # Hold and drag to paint continuously (like a brush).
            if self._mode == "delineate":
                sp = self.mapToScene(ev.pos())
                if ev.button() == Qt.RightButton:
                    self._delin_paint = "expand"
                    self._delin_last = (int(sp.x()), int(sp.y()))
                    self.delinExpand.emit(int(sp.x()), int(sp.y()))
                    self._maybe_start_edge_timer()
                    ev.accept(); return
                if ev.button() == Qt.LeftButton:
                    self._delin_paint = "trim"
                    self._delin_last = (int(sp.x()), int(sp.y()))
                    self.delinRemove.emit(int(sp.x()), int(sp.y()))
                    self._maybe_start_edge_timer()
                    ev.accept(); return
            # Score mode: left = call this cell fluorescence-POSITIVE, right =
            # call it negative. Same left-add/right-remove convention as count
            # mode, and negative is the default so an unvisited cell and a
            # right-clicked one mean the same thing.
            if self._mode == "score" and ev.button() in (Qt.LeftButton,
                                                         Qt.RightButton):
                sp = self.mapToScene(ev.pos())
                self.win._score_at(int(sp.x()), int(sp.y()),
                                   ev.button() == Qt.LeftButton)
                ev.accept(); return
            # Background-region mode: each left click drops a polygon vertex;
            # clicking back on the first vertex closes the region. Right click
            # takes back the last vertex.
            if self._mode == "bgpoly" and ev.button() in (Qt.LeftButton,
                                                          Qt.RightButton):
                sp = self.mapToScene(ev.pos())
                if ev.button() == Qt.RightButton:
                    self.win._bg_poly_undo()
                else:
                    # The close-on-first-vertex target must stay the same size
                    # on SCREEN at any zoom, so the scene-space radius tracks
                    # the view scale.
                    scale = max(abs(self.transform().m11()), 1e-6)
                    self.win._bg_poly_click(float(sp.x()), float(sp.y()),
                                            12.0 / scale)
                ev.accept(); return
            # Right button (any mode): remove a punctum under the cursor, else
            # clear the current selection. Handled by the main window.
            if ev.button() == Qt.RightButton:
                if self.win.levels_accepted:
                    sp = self.mapToScene(ev.pos())
                    self.rightClicked.emit(int(sp.x()), int(sp.y()))
                ev.accept()
                return
            if self._mode == "auto" and ev.button() == Qt.LeftButton:
                sp = self.mapToScene(ev.pos())
                self._auto_active = True
                self.autoPressed.emit(int(sp.x()), int(sp.y()))
                self._maybe_start_edge_timer()
                ev.accept()
                return
            if self._mode == "ellipse" and ev.button() == Qt.LeftButton:
                self._ellipse_anchor = self.mapToScene(ev.pos())
                self._ellipse_item = QtWidgets.QGraphicsEllipseItem()
                self._ellipse_item.setPen(self._sel_pen())
                self._ellipse_item.setBrush(self._sel_brush())
                self.scene_.addItem(self._ellipse_item)
                self._maybe_start_edge_timer()
                ev.accept()
                return
            if self._mode == "navigate" and ev.button() == Qt.LeftButton:
                sp = self.mapToScene(ev.pos())
                roi = self.win._roi_at(sp.x(), sp.y())
                if roi is not None:
                    rid = int(roi["id"])
                    if ev.modifiers() & Qt.ControlModifier:
                        # Ctrl+click -> add/remove from the multi-selection
                        self.roiCtrlClicked.emit(rid)
                    elif rid in self.win.selected_ids:
                        # grab an already-selected cell -> move the whole group
                        self._begin_move(list(self.win.selected_ids), sp)
                    else:
                        # click a new cell -> select only it (drag again to move)
                        self.roiClicked.emit(rid)
                    ev.accept()
                    return
                # empty space -> let ScrollHandDrag pan the view
            super().mousePressEvent(ev)

        def _begin_move(self, ids, sp):
            self._move_ids = ids
            self._move_start = sp
            self._move_items = []
            for mid in ids:
                it = self.win.roi_items.get(mid)
                if it is not None:
                    self._move_items.append(
                        (it["poly"], it["label"], it["label"].pos()))
            self._moved = False
            self.viewport().setCursor(Qt.ClosedHandCursor)

        def mouseMoveEvent(self, ev):
            self._edge_vpos = ev.pos()
            sp = self.mapToScene(ev.pos())
            self.cursorMoved.emit(int(sp.x()), int(sp.y()))
            # Rubber-band the edge from the last vertex to the cursor, so the
            # region being drawn is visible before it is closed.
            if self._mode == "bgpoly":
                self.win._bg_poly_hover(float(sp.x()), float(sp.y()))
            # Alt-drag live brush resize (works in image space at any zoom).
            if self._brush_resize is not None:
                ax, d0 = self._brush_resize
                s = max(1e-6, self._current_scale())
                self.win.set_brush_diameter(int(round(d0 + (ev.pos().x() - ax) / s)))
                ev.accept()
                return
            if self._marquee_item is not None:
                self._marquee_item.setRect(
                    QtCore.QRectF(self._marquee_anchor, sp).normalized())
                ev.accept()
                return
            if self._mode == "delineate":
                self._update_brush_cursor()
            self._maybe_start_edge_timer()
            if self._auto_active:
                self.autoDragged.emit(int(sp.x()), int(sp.y()))
                ev.accept()
                return
            if self._delin_paint is not None:
                x1, y1 = int(sp.x()), int(sp.y())
                # interpolate along the drag so fast strokes stay continuous
                x0p, y0p = self._delin_last or (x1, y1)
                steps = max(1, int(np.hypot(x1 - x0p, y1 - y0p)))
                sig = self.delinExpand if self._delin_paint == "expand" else self.delinRemove
                for i in range(1, steps + 1):
                    xi = int(round(x0p + (x1 - x0p) * i / steps))
                    yi = int(round(y0p + (y1 - y0p) * i / steps))
                    sig.emit(xi, yi)
                self._delin_last = (x1, y1)
                ev.accept()
                return
            if self._move_ids and self._move_items:
                dx = sp.x() - self._move_start.x()
                dy = sp.y() - self._move_start.y()
                if abs(dx) > 1 or abs(dy) > 1:
                    self._moved = True
                for poly, label, base in self._move_items:
                    poly.setPos(dx, dy)
                    label.setPos(base.x() + dx, base.y() + dy)
                ev.accept()
                return
            if self._mode == "ellipse" and self._ellipse_item is not None:
                a = self._ellipse_anchor
                x0, y0 = min(a.x(), sp.x()), min(a.y(), sp.y())
                w, h = abs(sp.x() - a.x()), abs(sp.y() - a.y())
                self._ellipse_item.setRect(x0, y0, w, h)
                ev.accept()
                return
            super().mouseMoveEvent(ev)

        def mouseReleaseEvent(self, ev):
            # End a temporary hand-pan (middle button, or space+left).
            if self._prev_drag_mode is not None and ev.button() in (
                    Qt.MiddleButton, Qt.LeftButton):
                self._end_temp_pan(ev)
                ev.accept()
                return
            if self._brush_resize is not None and ev.button() == Qt.LeftButton:
                self._brush_resize = None
                ev.accept()
                return
            if self._marquee_item is not None and ev.button() == Qt.LeftButton:
                self._finish_marquee(ev)
                ev.accept()
                return
            if self._delin_paint is not None and ev.button() in (
                    Qt.LeftButton, Qt.RightButton):
                self._delin_paint = None
                self._delin_last = None
                self._edge_timer.stop()
                ev.accept()
                return
            if self._auto_active and ev.button() == Qt.LeftButton:
                sp = self.mapToScene(ev.pos())
                self._auto_active = False
                self._edge_timer.stop()
                self.autoReleased.emit(int(sp.x()), int(sp.y()))
                ev.accept()
                return
            if self._move_ids and ev.button() == Qt.LeftButton:
                sp = self.mapToScene(ev.pos())
                dx = sp.x() - self._move_start.x()
                dy = sp.y() - self._move_start.y()
                # drop the visual offsets; the main window rebuilds the
                # authoritative geometry at the new coordinates.
                for poly, label, base in self._move_items:
                    poly.setPos(0, 0)
                    label.setPos(base)
                ids = self._move_ids
                moved = self._moved
                self._move_ids = []
                self._move_items = []
                self._move_start = None
                self._moved = False
                self.viewport().setCursor(Qt.OpenHandCursor)
                if moved:
                    self.roisMoved.emit([int(i) for i in ids],
                                        float(dx), float(dy))
                ev.accept()
                return
            if self._mode == "ellipse" and self._ellipse_item is not None \
                    and ev.button() == Qt.LeftButton:
                sp = self.mapToScene(ev.pos())
                a = self._ellipse_anchor
                self.scene_.removeItem(self._ellipse_item)
                self._ellipse_item = None
                self._ellipse_anchor = None
                cx, cy = (a.x() + sp.x()) / 2.0, (a.y() + sp.y()) / 2.0
                rx, ry = abs(sp.x() - a.x()) / 2.0, abs(sp.y() - a.y()) / 2.0
                if rx >= 2.0 and ry >= 2.0:
                    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                    pts = [[float(cx + rx * np.cos(t)),
                            float(cy + ry * np.sin(t))] for t in ang]
                    self.traceFinished.emit(pts)
                ev.accept()
                return
            super().mouseReleaseEvent(ev)

    # ---- histogram ----
    class Histogram(FigureCanvasQTAgg):
        def __init__(self):
            self.fig = Figure(figsize=(3, 1.6), tight_layout=True)
            super().__init__(self.fig)
            self.ax = self.fig.add_subplot(111)
            self.raw_sample = None

        def set_raw(self, raw):
            flat = raw.ravel()
            if flat.size > 200000:
                flat = flat[:: flat.size // 200000]
            self.raw_sample = flat

        def redraw(self, black, white, gamma):
            if self.raw_sample is None:
                return
            self.ax.clear()
            self.ax.hist(self.raw_sample, bins=128, color="0.5", log=True)
            self.ax.axvline(black, color="black", lw=1.2)
            self.ax.axvline(white, color="white", lw=1.2)
            xs = np.linspace(black, white, 64)
            d = np.clip((xs - black) / max(1.0, white - black), 0, 1) ** gamma
            tw = self.ax.twinx()
            tw.plot(xs, d, color="red", lw=1.0)
            tw.set_ylim(0, 1)
            tw.set_yticks([])
            self.ax.set_yticks([])
            self.ax.set_xlim(0, SAT_LEVEL)
            self.ax.tick_params(labelsize=6)
            self.draw_idle()

    # ---- batch-series QC gate ----
    class QcDialog(QtWidgets.QDialog):
        """Verification gate shown after each field is measured: the brightfield
        crop with cell rings (verify the COUNT) beside the fluorescence crop
        colored by per-cell net eGFP (verify the SCORE), plus a stats line and
        Accept / Redo / Skip. done() codes: 1=accept, 2=redo, 3=skip."""
        ACCEPT, REDO, SKIP = 1, 2, 3

        def __init__(self, title, bf_png, fitc_png, stats_text, parent=None):
            super().__init__(parent)
            self.setWindowTitle(title)
            self.setModal(True)
            lay = QtWidgets.QVBoxLayout(self)
            imrow = QtWidgets.QHBoxLayout()
            for png in (bf_png, fitc_png):
                lbl = QtWidgets.QLabel()
                lbl.setAlignment(Qt.AlignCenter)
                if png and os.path.exists(png):
                    pm = QtGui.QPixmap(png).scaled(
                        460, 460, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    lbl.setPixmap(pm)
                imrow.addWidget(lbl)
            lay.addLayout(imrow)
            stats = QtWidgets.QLabel(stats_text)
            stats.setStyleSheet("font-family: monospace;")
            stats.setWordWrap(True)
            lay.addWidget(stats)
            brow = QtWidgets.QHBoxLayout()
            b_acc = QtWidgets.QPushButton("Accept && save →")
            b_redo = QtWidgets.QPushButton("Redo this field")
            b_skip = QtWidgets.QPushButton("Skip field")
            b_acc.setDefault(True)
            b_acc.clicked.connect(lambda: self.done(self.ACCEPT))
            b_redo.clicked.connect(lambda: self.done(self.REDO))
            b_skip.clicked.connect(lambda: self.done(self.SKIP))
            brow.addWidget(b_acc)
            brow.addWidget(b_redo)
            brow.addWidget(b_skip)
            lay.addLayout(brow)

    # ---- main window ----
    class Main(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("ChromeCut Cell Annotator")
            self.resize(1400, 900)
            self.raw = None
            self.source = None
            self.black = 0
            self.white = SAT_LEVEL
            self.gamma = 1.0
            self.auto_init = [0, SAT_LEVEL]
            self.levels_accepted = False
            self.rois = []            # list of dicts
            self.roi_items = {}       # id -> {"poly": item, "label": item}
            self.next_id = 1
            self.retrace_id = None
            self.selected_ids = []    # multi-selection (ordered); last = primary
            self._primary = None      # id of the primary (detected) ROI
            self._clipboard = []      # list of vertex-lists (copy/paste)
            self._last_cursor = None  # last raw (x,y) under the cursor
            self._last_auto_id = None  # id of the most recent auto-select (right-click undoes it)
            self._auto_expand = None   # live drag-to-expand state for auto-select
            self._auto_preview_item = None  # temporary outline shown while dragging
            self.tiles = {"seed": 0, "K": 20, "box_side": 0, "boxes": []}
            # ---- brightfield companion + cell count ----
            self.bf_raw = None          # brightfield array (2-D or HxWx3), display/count only
            self.bf_is_rgb = False
            self.bf_source = None       # provenance for the brightfield file
            self.bf_confirmed = False   # user confirmed fluor/brightfield are the same field
            self.bf_alpha = 0.6         # fluorescence opacity in the overlay
            self.view_layer = "fluor"   # "fluor" | "overlay" | "bright"
            self.cell_points = []       # [[x, y], ...] counted cell centres
            self.cell_is_manual = []    # bool per point: True = hand-added, False = auto
            self.cell_items = []        # scene marker items (parallel to cell_points)
            self.count_fields = []      # recorded sub-field samples (image + number)
            self._count_rng = np.random.default_rng()
            self._field_rect_item = None  # scene rect showing the sampled region
            self._last_bbox = None      # bbox of the most recent analysed field
            self._cp_masks = None       # retained Cellpose label image (crop-local)
            self._cp_masks_bbox = None  # bbox the retained masks belong to
            self._cp_meta = {}          # RESOLVED detector params from last detect
            self._delin_labels = None   # editable crop-local label map (or None)
            self._delin_bbox = None     # [x0, y0, w, h] the label map belongs to
            self._delin_items = {}      # cid -> QGraphicsPathItem contour overlay
            self._delin_local = None    # crop-local [[x, y], ...] used to build map
            self._delin_manual = None   # bool per point (parallel to _delin_local)
            self._delin_ncells = 0      # point count when map was built (staleness)
            # cids the operator scored fluorescence-positive. Keyed to the label
            # ids in _delin_labels, so it is only meaningful while that exact map
            # is live and is cleared whenever the map is.
            self._delin_positive = set()
            self._delin_scored = False  # True once the operator opened scoring
            # (dx, dy) applied to the delineation overlay while scoring. The
            # borders are traced on TRANS/brightfield, but Measure registers them
            # onto FITC before integrating; without the same shift the operator
            # would be judging different pixels than the ones measured.
            self._score_shift = (0, 0)
            # Operator-drawn cell-free regions, in FULL-IMAGE coords. Recorded
            # alongside the automatic surface, never instead of it, so the two
            # backgrounds can be compared on the same cells before either is
            # trusted. Cleared per image, not per crop: the constant is a
            # property of the field.
            self._bg_polys = []         # completed regions: [[(x, y), ...], ...]
            self._bg_cur = []           # vertices of the region being drawn
            self._bg_items = []         # scene items for completed regions
            self._bg_cur_items = []     # scene items for the in-progress region
            self.exposure_ms = 100      # FITC acquisition exposure (ms) for per-ms norm
            # Per-image acquisition metadata persisted with every measure. bit_depth
            # sets the saturation ceiling; gain is needed to compare across sessions
            # if it ever changes. Blank/derived until wired to camera metadata.
            self._bit_depth = int(round(np.log2(SAT_LEVEL + 1)))  # 12 for 4095
            self._gain = ""             # camera gain (read from image EXIF on open)
            self._pixel_size_um = None  # effective pixel size (um), from image EXIF
            self._acq_metadata = {}     # last image's parsed EXIF acquisition dict
            self._out_override = None   # when set, measure_fluorescence writes here
            self._imgflow = None        # browse-to-analyze per-image controller state
            self._well_id = ""          # plate well, if tracked
            self._acq_date = ""         # acquisition date, if tracked
            self._field_order = ""      # acquisition-sequence index (series mode)
            self._blinded = ""          # blinding/randomisation of acquisition order
            self._pending_field = None  # (x0, y0, side) picked but not yet detected
            self._fl_disp_cache = None  # cached fluorescence display8 (invalidate on levels)
            self._bf_disp_cache = None  # cached brightfield display8 (invalidate on bf load)
            self.tile_items = []
            self.puncta_items = []
            self.flash_items = []
            self._series = None         # batch-series controller state (or None)
            self._det = None            # current detection result (selected ROI)
            self._det_by_label = {}     # label id -> patch dict (for hover)
            self._prev_det = None       # previous detection on the same ROI
            self._prev_roi_id = None
            self.undo = QtWidgets.QUndoStack(self)
            self._flash_timer = QtCore.QTimer(self)
            self._flash_timer.setSingleShot(True)
            self._flash_timer.setInterval(900)
            self._flash_timer.timeout.connect(self._clear_flash)

            self.canvas = Canvas(self)
            self.canvas.traceFinished.connect(self._on_trace)
            self.canvas.autoPressed.connect(self._on_auto_press)
            self.canvas.autoDragged.connect(self._on_auto_drag)
            self.canvas.autoReleased.connect(self._on_auto_release)
            self.canvas.cursorMoved.connect(self._on_cursor)
            self.canvas.roiClicked.connect(self._select_only)
            self.canvas.roiCtrlClicked.connect(self._toggle_select)
            self.canvas.roisMoved.connect(self._on_rois_moved)
            self.canvas.rightClicked.connect(self._on_right_click)
            self.canvas.countAdd.connect(self._on_count_add)
            self.canvas.countRemove.connect(self._on_count_remove)
            self.canvas.delinExpand.connect(self._on_delin_expand)
            self.canvas.delinRemove.connect(self._on_delin_remove)
            self.setCentralWidget(self.canvas)

            self._build_dock()
            self.canvas._brush_diam = 2 * self.n_brush.value()  # sync cursor<->dock
            self._build_shortcuts()
            self._build_menu()
            self._count_method_changed()   # set initial diam/blob control visibility
            self._field_mode_changed()     # set initial sub-field size visibility
            self.statusBar().showMessage("Open a TIFF to begin.")
            self._set_controls_enabled(False)

        # ---------- dock ----------
        def _build_dock(self):
            dock = QtWidgets.QDockWidget("Controls", self)
            dock.setAllowedAreas(Qt.RightDockWidgetArea)
            w = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(w)

            # File
            fbox = QtWidgets.QGroupBox("File")
            fl = QtWidgets.QHBoxLayout(fbox)
            b_open = QtWidgets.QPushButton("Open TIFF")
            b_save = QtWidgets.QPushButton("Save")
            b_load = QtWidgets.QPushButton("Load")
            b_open.clicked.connect(self.open_tiff)
            b_save.clicked.connect(self.save)
            b_load.clicked.connect(self.load)
            for b in (b_open, b_save, b_load):
                fl.addWidget(b)
            lay.addWidget(fbox)

            # Random sub-field sampling (top-level tool: pick the region first)
            self.field_box = QtWidgets.QGroupBox("Random sub-field sampling")
            fv = QtWidgets.QGridLayout(self.field_box)
            self.cmb_field = QtWidgets.QComboBox()
            self.cmb_field.addItem("Whole image")
            self.cmb_field.addItem("Random sub-field")
            self.cmb_field.setToolTip(
                "Whole image: analyse the entire field (slow for Cellpose). "
                "Random sub-field: sample a fixed-size crop at full resolution "
                "(fast); repeat to accumulate independent density samples.")
            self.cmb_field.currentIndexChanged.connect(self._field_mode_changed)
            fv.addWidget(QtWidgets.QLabel("Field"), 0, 0)
            fv.addWidget(self.cmb_field, 0, 1, 1, 2)
            self.n_field_size = QtWidgets.QSpinBox()
            self.n_field_size.setRange(128, 4096)
            self.n_field_size.setSingleStep(64)
            self.n_field_size.setValue(512)
            self.n_field_size.setSuffix(" px")
            self.n_field_size.setToolTip("Side length of the random sub-field crop.")
            self.lbl_field_size = QtWidgets.QLabel("Sub-field size")
            fv.addWidget(self.lbl_field_size, 1, 0)
            fv.addWidget(self.n_field_size, 1, 1, 1, 2)
            self.b_field_pick = QtWidgets.QPushButton("Confirm size & pick field")
            self.b_field_pick.setToolTip(
                "Drop a random crop window of the chosen size onto the image and "
                "zoom to it. Then click Detect cells to count inside that window. "
                "Click again for a different random location.")
            self.b_field_pick.clicked.connect(self.pick_field)
            fv.addWidget(self.b_field_pick, 2, 0, 1, 3)
            self.lbl_fields = QtWidgets.QLabel("Fields recorded: 0")
            fv.addWidget(self.lbl_fields, 3, 0, 1, 2)
            self.b_field_whole = QtWidgets.QPushButton("Fit whole")
            self.b_field_whole.setToolTip("Zoom back out to the full image.")
            self.b_field_whole.clicked.connect(lambda: self.canvas.fit_whole())
            self.b_field_reset = QtWidgets.QPushButton("Reset fields")
            self.b_field_reset.setToolTip("Forget the recorded samples (saved "
                                          "images/CSV on disk are kept).")
            self.b_field_reset.clicked.connect(self.reset_fields)
            fv.addWidget(self.b_field_whole, 3, 2)
            fv.addWidget(self.b_field_reset, 4, 2)
            lay.addWidget(self.field_box)

            # Levels
            self.levels_box = QtWidgets.QGroupBox("Display levels (view only)")
            gl = QtWidgets.QGridLayout(self.levels_box)
            self.s_black, self.n_black = self._slider_spin(0, SAT_LEVEL, 0)
            self.s_white, self.n_white = self._slider_spin(0, SAT_LEVEL, SAT_LEVEL)
            self.s_gamma = QtWidgets.QSlider(Qt.Horizontal)
            self.s_gamma.setRange(10, 300)
            self.s_gamma.setValue(100)
            self.n_gamma = QtWidgets.QDoubleSpinBox()
            self.n_gamma.setRange(0.1, 3.0)
            self.n_gamma.setSingleStep(0.05)
            self.n_gamma.setValue(1.0)
            gl.addWidget(QtWidgets.QLabel("Black"), 0, 0)
            gl.addWidget(self.s_black, 0, 1)
            gl.addWidget(self.n_black, 0, 2)
            gl.addWidget(QtWidgets.QLabel("White"), 1, 0)
            gl.addWidget(self.s_white, 1, 1)
            gl.addWidget(self.n_white, 1, 2)
            gl.addWidget(QtWidgets.QLabel("Gamma"), 2, 0)
            gl.addWidget(self.s_gamma, 2, 1)
            gl.addWidget(self.n_gamma, 2, 2)
            self.hist = Histogram()
            gl.addWidget(self.hist, 3, 0, 1, 3)
            b_auto = QtWidgets.QPushButton("Auto p1/p99.5")
            b_auto.clicked.connect(self.auto_levels)
            self.b_accept = QtWidgets.QPushButton("Accept Levels")
            self.b_accept.clicked.connect(self.accept_levels)
            gl.addWidget(b_auto, 4, 0, 1, 2)
            gl.addWidget(self.b_accept, 4, 2)
            self._wire_levels()
            lay.addWidget(self.levels_box)

            # Mode
            self.mode_box = QtWidgets.QGroupBox("Mode")
            mv = QtWidgets.QVBoxLayout(self.mode_box)
            ml = QtWidgets.QHBoxLayout()
            self.r_nav = QtWidgets.QRadioButton("Navigate")
            self.r_auto = QtWidgets.QRadioButton("Auto-select")
            self.r_ellipse = QtWidgets.QRadioButton("Ellipse")
            self.r_auto.setToolTip("Click a cell — its border is outlined "
                                   "automatically (region-grow from the click, "
                                   "closed across breaks from overlaps/anomalies). "
                                   "Keep holding and drag toward a border to expand "
                                   "that side out to the cursor; release to keep it. "
                                   "Tune the sliders below if it grabs too much or "
                                   "too little.")
            self.r_ellipse.setToolTip("Manual fallback: click one edge of the cell "
                                      "and drag across it — the ellipse opens "
                                      "toward the cursor with independent width and "
                                      "height.")
            self.r_nav.setChecked(True)
            self.r_nav.toggled.connect(self._mode_changed)
            self.r_auto.toggled.connect(self._mode_changed)
            self.r_ellipse.toggled.connect(self._mode_changed)
            ml.addWidget(self.r_nav)
            ml.addWidget(self.r_auto)
            ml.addWidget(self.r_ellipse)
            mv.addLayout(ml)

            # auto-select tuning
            ag = QtWidgets.QGridLayout()
            self.s_ar_sens = QtWidgets.QSlider(Qt.Horizontal)
            self.s_ar_sens.setRange(5, 95)       # frac = value/100
            self.s_ar_sens.setValue(50)
            self.n_ar_sens = QtWidgets.QDoubleSpinBox()
            self.n_ar_sens.setRange(0.05, 0.95)
            self.n_ar_sens.setSingleStep(0.05)
            self.n_ar_sens.setValue(0.50)
            self.s_ar_rad = QtWidgets.QSlider(Qt.Horizontal)
            self.s_ar_rad.setRange(10, 200)
            self.s_ar_rad.setValue(60)
            self.n_ar_rad = QtWidgets.QSpinBox()
            self.n_ar_rad.setRange(10, 200)
            self.n_ar_rad.setValue(60)
            self.s_ar_close = QtWidgets.QSlider(Qt.Horizontal)
            self.s_ar_close.setRange(0, 15)
            self.s_ar_close.setValue(5)
            self.n_ar_close = QtWidgets.QSpinBox()
            self.n_ar_close.setRange(0, 15)
            self.n_ar_close.setValue(5)
            self.c_ar_convex = QtWidgets.QCheckBox("Circle (snap to median radius)")
            lbl_s = QtWidgets.QLabel("Sensitivity")
            lbl_s.setToolTip("Edge level between local background and the clicked "
                             "pixel. Higher = tighter to the bright core (smaller "
                             "outline); lower = includes dimmer edges.")
            lbl_r = QtWidgets.QLabel("Max radius (px)")
            lbl_r.setToolTip("Largest cell the click can grab; also the search "
                             "window. Keep a bit above your biggest cell.")
            lbl_c = QtWidgets.QLabel("Smoothing")
            lbl_c.setToolTip("Angular smoothing of the radial border. Higher = "
                             "rounder outline that bridges bigger occlusion gaps; "
                             "lower = follows real concavities. Right-click undoes "
                             "the last auto outline so you can re-tune and retry.")
            ag.addWidget(lbl_s, 0, 0)
            ag.addWidget(self.s_ar_sens, 0, 1)
            ag.addWidget(self.n_ar_sens, 0, 2)
            ag.addWidget(lbl_r, 1, 0)
            ag.addWidget(self.s_ar_rad, 1, 1)
            ag.addWidget(self.n_ar_rad, 1, 2)
            ag.addWidget(lbl_c, 2, 0)
            ag.addWidget(self.s_ar_close, 2, 1)
            ag.addWidget(self.n_ar_close, 2, 2)
            ag.addWidget(self.c_ar_convex, 3, 0, 1, 3)
            mv.addLayout(ag)
            self._link_slider_spin(self.s_ar_sens, self.n_ar_sens, scale=100.0)
            self._link_slider_spin(self.s_ar_rad, self.n_ar_rad, scale=1.0)
            self._link_slider_spin(self.s_ar_close, self.n_ar_close, scale=1.0)

            hint = QtWidgets.QLabel(
                "Auto-select: click a cell to outline it · hold & drag toward a border to expand that side · right-click = undo & re-tune. "
                "Navigate: drag bg = pan · click = select · Ctrl+click = multi · "
                "drag selection = move · right-click = remove punctum / deselect · "
                "Ctrl+D duplicate · Ctrl+C/V copy-paste · Esc deselect · Del delete")
            hint.setWordWrap(True)
            hint.setStyleSheet("color: #8e8e93; font-size: 11px;")
            mv.addWidget(hint)
            lay.addWidget(self.mode_box)

            # Brightfield companion + cell count
            self.bf_box = QtWidgets.QGroupBox("Brightfield && cell count")
            bv = QtWidgets.QVBoxLayout(self.bf_box)
            row1 = QtWidgets.QHBoxLayout()
            self.b_bf_load = QtWidgets.QPushButton("Load brightfield…")
            self.b_bf_load.setToolTip("Load the transmitted-light (_trans) partner "
                                      "of this fluorescence field. Auto-paired on "
                                      "open; use this to pick it manually.")
            self.b_bf_load.clicked.connect(self.load_brightfield)
            self.lbl_bf = QtWidgets.QLabel("no brightfield")
            self.lbl_bf.setStyleSheet("color: #8e8e93;")
            row1.addWidget(self.b_bf_load)
            row1.addWidget(self.lbl_bf, 1)
            bv.addLayout(row1)

            vrow = QtWidgets.QHBoxLayout()
            vrow.addWidget(QtWidgets.QLabel("View:"))
            self.r_view_fluor = QtWidgets.QRadioButton("Fluor")
            self.r_view_overlay = QtWidgets.QRadioButton("Overlay")
            self.r_view_bright = QtWidgets.QRadioButton("Brightfield")
            self.r_view_fluor.setChecked(True)
            for r in (self.r_view_fluor, self.r_view_overlay, self.r_view_bright):
                r.toggled.connect(self._view_changed)
                vrow.addWidget(r)
            bv.addLayout(vrow)

            arow = QtWidgets.QHBoxLayout()
            arow.addWidget(QtWidgets.QLabel("Overlay opacity"))
            self.s_bf_alpha = QtWidgets.QSlider(Qt.Horizontal)
            self.s_bf_alpha.setRange(0, 100)
            self.s_bf_alpha.setValue(60)
            self.s_bf_alpha.valueChanged.connect(self._alpha_changed)
            arow.addWidget(self.s_bf_alpha, 1)
            bv.addLayout(arow)

            self.c_bf_confirm = QtWidgets.QCheckBox(
                "Confirm fluor & brightfield are the same field")
            self.c_bf_confirm.setToolTip("Use Overlay to check the green "
                                         "fluorescence lands on the brightfield "
                                         "cells, then confirm to unlock counting.")
            self.c_bf_confirm.toggled.connect(self._confirm_changed)
            bv.addWidget(self.c_bf_confirm)

            crow = QtWidgets.QGridLayout()
            self.b_detect = QtWidgets.QPushButton("Detect cells")
            self.b_detect.clicked.connect(self.detect_cells)
            crow.addWidget(self.b_detect, 0, 0)
            self.lbl_cellcount = QtWidgets.QLabel("0 cells")
            self.lbl_cellcount.setStyleSheet("font-weight: 600; font-size: 15px;")
            crow.addWidget(self.lbl_cellcount, 0, 1, 1, 2)
            self.cmb_method = QtWidgets.QComboBox()
            self.cmb_method.addItem("Cellpose (learned)")
            self.cmb_method.addItem("Blob (classic)")
            self.cmb_method.setToolTip(
                "Cellpose: pretrained segmentation, robust on confluent "
                "brightfield. Blob: fast classic heuristic, parameter-sensitive.")
            if not cellpose_available():
                self.cmb_method.setItemText(0, "Cellpose (not installed)")
                self.cmb_method.model().item(0).setEnabled(False)
                self.cmb_method.setCurrentIndex(1)
            self.cmb_method.currentIndexChanged.connect(self._count_method_changed)
            crow.addWidget(QtWidgets.QLabel("Method"), 1, 0)
            crow.addWidget(self.cmb_method, 1, 1, 1, 2)

            self.n_cp_diam = QtWidgets.QSpinBox()
            self.n_cp_diam.setRange(0, 400)
            self.n_cp_diam.setValue(0)
            self.n_cp_diam.setToolTip("Approx cell diameter in px for Cellpose. "
                                      "0 = let Cellpose estimate it.")
            self.lbl_cp_diam = QtWidgets.QLabel("Cell diam (px, 0=auto)")
            crow.addWidget(self.lbl_cp_diam, 2, 0)
            crow.addWidget(self.n_cp_diam, 2, 1)

            self.s_cnt_sens = QtWidgets.QDoubleSpinBox()
            self.s_cnt_sens.setRange(0.05, 0.95)
            self.s_cnt_sens.setSingleStep(0.05)
            self.s_cnt_sens.setValue(0.40)
            self.s_cnt_sens.setToolTip("Higher = fewer, more confident cell calls.")
            self.n_cnt_dist = QtWidgets.QSpinBox()
            self.n_cnt_dist.setRange(3, 200)
            self.n_cnt_dist.setValue(22)
            self.n_cnt_dist.setToolTip("Minimum spacing (px) between two counted "
                                       "cells — set near a typical cell diameter.")
            self.lbl_cnt_sens = QtWidgets.QLabel("Sensitivity")
            self.lbl_cnt_dist = QtWidgets.QLabel("Min sep (px)")
            crow.addWidget(self.lbl_cnt_sens, 3, 0)
            crow.addWidget(self.s_cnt_sens, 3, 1)
            crow.addWidget(self.lbl_cnt_dist, 4, 0)
            crow.addWidget(self.n_cnt_dist, 4, 1)
            bv.addLayout(crow)

            erow = QtWidgets.QHBoxLayout()
            self.c_count_edit = QtWidgets.QCheckBox("Edit count (click add / right-click remove)")
            self.c_count_edit.toggled.connect(self._count_edit_changed)
            self.b_count_clear = QtWidgets.QPushButton("Clear")
            self.b_count_clear.clicked.connect(self.clear_count)
            erow.addWidget(self.c_count_edit, 1)
            erow.addWidget(self.b_count_clear)
            bv.addLayout(erow)

            xrow = QtWidgets.QHBoxLayout()
            xrow.addWidget(QtWidgets.QLabel("FITC exposure (ms):"))
            self.n_exposure = QtWidgets.QSpinBox()
            self.n_exposure.setRange(0, 1000)
            self.n_exposure.setValue(int(self.exposure_ms))
            self.n_exposure.setToolTip(
                "Acquisition exposure of the fluorescence channel. Integrated "
                "signal is also reported per-ms so fields shot at different "
                "exposures compare directly. 0 disables per-ms normalisation.")
            self.n_exposure.valueChanged.connect(
                lambda v: setattr(self, "exposure_ms", int(v)))
            xrow.addWidget(self.n_exposure, 1)
            bv.addLayout(xrow)

            drow = QtWidgets.QHBoxLayout()
            self.b_delineate = QtWidgets.QPushButton("Delineate cells (edit borders)")
            self.b_delineate.setToolTip(
                "Draw each cell's border in the view so you can correct it before "
                "measuring. Auto cells use the brightfield mask; hand-added cells "
                "get a brightfield-edge outline. Then right-click INSIDE a border "
                "to grow it outward, or left-click OUTSIDE to trim it. Measure "
                "reuses these edited borders.")
            self.b_delineate.clicked.connect(self.start_delineate)
            drow.addWidget(self.b_delineate, 1)
            drow.addWidget(QtWidgets.QLabel("Brush (px):"))
            self.n_brush = QtWidgets.QSpinBox()
            self.n_brush.setRange(1, 60)
            self.n_brush.setValue(6)
            self.n_brush.setToolTip("Radius of the expand/trim brush in pixels.")
            self.n_brush.valueChanged.connect(self._on_brush_spin)
            drow.addWidget(self.n_brush)
            bv.addLayout(drow)

            srow = QtWidgets.QHBoxLayout()
            self.b_score = QtWidgets.QPushButton("Score positives (click cells)")
            self.b_score.setToolTip(
                "Step 2, after delineating. Click each cell that is "
                "fluorescence-POSITIVE (left-click = positive, right-click = "
                "negative); positives fill yellow. The count comes from these "
                "calls — the tool no longer decides positivity from intensity, "
                "which made the call depend on the display black level.")
            self.b_score.clicked.connect(self.start_scoring)
            srow.addWidget(self.b_score, 1)
            self.b_score_clear = QtWidgets.QPushButton("Clear")
            self.b_score_clear.setToolTip("Reset every cell to negative.")
            self.b_score_clear.clicked.connect(self.clear_scores)
            srow.addWidget(self.b_score_clear)
            bv.addLayout(srow)
            self.lbl_score = QtWidgets.QLabel("positive: 0 / 0  (0%)")
            bv.addWidget(self.lbl_score)

            grow = QtWidgets.QHBoxLayout()
            self.b_bg = QtWidgets.QPushButton(
                f"Draw background regions ({BG_REGIONS_TARGET})")
            self.b_bg.setToolTip(
                f"Optional. Click out {BG_REGIONS_TARGET} polygons over empty "
                "areas with no cells and no debris, representative of this "
                "field's background: left-click each corner, then click the "
                "first dot to close. Right-click undoes a corner.\n\n"
                "This does NOT replace the automatic background surface — both "
                "are measured on the same cells and written side by side "
                "(net_local vs net_local_manual) so they can be compared.")
            self.b_bg.clicked.connect(self.start_bg_regions)
            grow.addWidget(self.b_bg, 1)
            self.b_bg_clear = QtWidgets.QPushButton("Clear")
            self.b_bg_clear.setToolTip("Discard all drawn background regions.")
            self.b_bg_clear.clicked.connect(self.clear_bg_regions)
            grow.addWidget(self.b_bg_clear)
            bv.addLayout(grow)
            self.lbl_bg = QtWidgets.QLabel(
                f"background regions: 0 / {BG_REGIONS_TARGET}")
            bv.addWidget(self.lbl_bg)

            self.b_measure = QtWidgets.QPushButton(
                "Measure fluorescence (auto + manual)")
            self.b_measure.setToolTip(
                "Done reviewing? Integrate eGFP on the RAW fluorescence image "
                "minus background, over the delineated borders. The positive "
                "count is whatever you scored — no intensity threshold is "
                "applied. Writes a per-cell CSV + delineation overlay.")
            self.b_measure.clicked.connect(self.measure_fluorescence)
            bv.addWidget(self.b_measure)
            lay.addWidget(self.bf_box)

            # Tiles
            self.tile_box = QtWidgets.QGroupBox("Tile guide (optional)")
            tl = QtWidgets.QGridLayout(self.tile_box)
            self.n_k = QtWidgets.QSpinBox()
            self.n_k.setRange(1, 200)
            self.n_k.setValue(20)
            self.n_seed = QtWidgets.QSpinBox()
            self.n_seed.setRange(0, 99999)
            self.n_seed.setValue(0)
            b_gen = QtWidgets.QPushButton("Generate")
            b_clear = QtWidgets.QPushButton("Clear")
            self.c_show = QtWidgets.QCheckBox("Show tiles")
            b_gen.clicked.connect(self.gen_tiles)
            b_clear.clicked.connect(self.clear_tiles)
            self.c_show.toggled.connect(self._refresh_tiles)
            tl.addWidget(QtWidgets.QLabel("K"), 0, 0)
            tl.addWidget(self.n_k, 0, 1)
            tl.addWidget(QtWidgets.QLabel("Seed"), 0, 2)
            tl.addWidget(self.n_seed, 0, 3)
            tl.addWidget(b_gen, 1, 0, 1, 2)
            tl.addWidget(b_clear, 1, 2)
            tl.addWidget(self.c_show, 1, 3)
            lay.addWidget(self.tile_box)

            # ROI list
            self.roi_box = QtWidgets.QGroupBox("ROIs")
            rl = QtWidgets.QVBoxLayout(self.roi_box)
            self.roi_list = QtWidgets.QListWidget()
            self.roi_list.setSelectionMode(
                QtWidgets.QAbstractItemView.ExtendedSelection)
            self.roi_list.itemSelectionChanged.connect(self._on_selection_changed)
            rl.addWidget(self.roi_list)
            hb = QtWidgets.QHBoxLayout()
            b_del = QtWidgets.QPushButton("Delete")
            b_ret = QtWidgets.QPushButton("Re-select")
            b_del.clicked.connect(self.delete_selected)
            b_ret.clicked.connect(self.retrace_selected)
            hb.addWidget(b_del)
            hb.addWidget(b_ret)
            rl.addLayout(hb)
            self.c_flag = QtWidgets.QCheckBox("Flag ambiguous")
            self.c_flag.toggled.connect(self._flag_changed)
            rl.addWidget(self.c_flag)
            self.e_notes = QtWidgets.QLineEdit()
            self.e_notes.setPlaceholderText("notes for selected ROI")
            self.e_notes.editingFinished.connect(self._notes_changed)
            rl.addWidget(self.e_notes)
            lay.addWidget(self.roi_box)

            # Puncta detection (selected ROI) — reads RAW inside polygon.
            # Every parameter has a drag slider + spinbox; both drive a live
            # re-detect so the count updates in real time as you drag.
            self.punc_box = QtWidgets.QGroupBox("Puncta detect (selected ROI)")
            pl = QtWidgets.QGridLayout(self.punc_box)

            self.s_seedint = QtWidgets.QSlider(Qt.Horizontal)
            self.s_seedint.setRange(0, SAT_LEVEL)
            self.s_seedint.setValue(2500)
            self.n_seedint = QtWidgets.QSpinBox()
            self.n_seedint.setRange(0, SAT_LEVEL)
            self.n_seedint.setValue(2500)

            self.s_grow = QtWidgets.QSlider(Qt.Horizontal)
            self.s_grow.setRange(10, 100)         # frac = value/100 -> 0.10..1.00
            self.s_grow.setValue(50)
            self.n_grow = QtWidgets.QDoubleSpinBox()
            self.n_grow.setRange(0.10, 1.00)
            self.n_grow.setSingleStep(0.05)
            self.n_grow.setValue(0.50)

            self.s_minarea = QtWidgets.QSlider(Qt.Horizontal)
            self.s_minarea.setRange(1, 200)
            self.s_minarea.setValue(2)
            self.n_minarea = QtWidgets.QSpinBox()
            self.n_minarea.setRange(1, 200)
            self.n_minarea.setValue(2)

            self.s_erode = QtWidgets.QSlider(Qt.Horizontal)
            self.s_erode.setRange(0, 15)
            self.s_erode.setValue(2)
            self.n_erode = QtWidgets.QSpinBox()
            self.n_erode.setRange(0, 15)
            self.n_erode.setValue(2)

            self.s_radius = QtWidgets.QSlider(Qt.Horizontal)
            self.s_radius.setRange(0, 30)         # 0 = unlimited
            self.s_radius.setValue(5)
            self.n_radius = QtWidgets.QSpinBox()
            self.n_radius.setRange(0, 30)
            self.n_radius.setValue(5)

            lbl_seed = QtWidgets.QLabel("Seed intensity")
            lbl_seed.setToolTip("Raw-intensity floor for punctum PEAKS: local "
                                "maxima in the ROI at/above this value become "
                                "seeds. Higher = fewer puncta. (Auto-set from the "
                                "image on Accept Levels; drag to override.)")
            lbl_grow = QtWidgets.QLabel("Grow fraction")
            lbl_grow.setToolTip("Each seed grows to 8-connected neighbours whose "
                                "raw value is >= this fraction of ITS OWN peak "
                                "(0.5 = half-max). Lower = larger puncta. Every "
                                "punctum is bounded relative to its own peak, so "
                                "dim and bright puncta both get true boundaries.")
            lbl_min = QtWidgets.QLabel("Min size (px)")
            lbl_min.setToolTip("Selection minimum: grown puncta smaller than this "
                               "many pixels are discarded as specks.")
            lbl_er = QtWidgets.QLabel("Exclude border (px)")
            lbl_er.setToolTip("Erode the traced ROI by N px before detecting, so "
                              "puncta hugging the hand-drawn boundary (possibly a "
                              "neighbour's signal) don't count. Makes the score "
                              "robust to trace tightness. 1–2 px recommended.")
            lbl_rad = QtWidgets.QLabel("Max radius (px)")
            lbl_rad.setToolTip("Confine each punctum's growth to a disc of this "
                               "radius around its seed. Keeps overlapping puncta "
                               "that share an intensity ridge as separate discs "
                               "instead of fusing into one multi-lobed blob. "
                               "0 = unlimited (grow freely).")

            pl.addWidget(lbl_seed, 0, 0)
            pl.addWidget(self.s_seedint, 0, 1)
            pl.addWidget(self.n_seedint, 0, 2)
            pl.addWidget(lbl_grow, 1, 0)
            pl.addWidget(self.s_grow, 1, 1)
            pl.addWidget(self.n_grow, 1, 2)
            pl.addWidget(lbl_min, 2, 0)
            pl.addWidget(self.s_minarea, 2, 1)
            pl.addWidget(self.n_minarea, 2, 2)
            pl.addWidget(lbl_er, 3, 0)
            pl.addWidget(self.s_erode, 3, 1)
            pl.addWidget(self.n_erode, 3, 2)
            pl.addWidget(lbl_rad, 4, 0)
            pl.addWidget(self.s_radius, 4, 1)
            pl.addWidget(self.n_radius, 4, 2)

            self.b_detect = QtWidgets.QPushButton("Re-detect")
            self.b_detect.clicked.connect(self.detect_selected)
            pl.addWidget(self.b_detect, 5, 0)
            self.lbl_count = QtWidgets.QLabel("—")
            self.lbl_count.setWordWrap(True)
            pl.addWidget(self.lbl_count, 5, 1, 1, 2)

            # bidirectional slider <-> spinbox links (guarded against feedback)
            self._link_slider_spin(self.s_seedint, self.n_seedint, scale=1.0)
            self._link_slider_spin(self.s_grow, self.n_grow, scale=100.0)
            self._link_slider_spin(self.s_minarea, self.n_minarea, scale=1.0)
            self._link_slider_spin(self.s_erode, self.n_erode, scale=1.0)
            self._link_slider_spin(self.s_radius, self.n_radius, scale=1.0)

            self._det_timer = QtCore.QTimer(self)
            self._det_timer.setSingleShot(True)
            self._det_timer.setInterval(60)
            self._det_timer.timeout.connect(self.detect_selected)
            for wdg in (self.n_seedint, self.n_grow, self.n_minarea,
                        self.n_erode, self.n_radius):
                wdg.valueChanged.connect(lambda _=0: self._det_timer.start())
            lay.addWidget(self.punc_box)

            lay.addStretch(1)
            w.setMinimumWidth(340)   # keep sliders/spinboxes usable when narrowed
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(w)
            dock.setWidget(scroll)
            self.addDockWidget(Qt.RightDockWidgetArea, dock)

        def _link_slider_spin(self, slider, spin, scale=1.0):
            """Keep an int slider and a spinbox in sync. spin_value = slider/scale.
            Casts to int for QSpinBox so a float never reaches setValue (which
            would raise and silently block the drag)."""
            is_int = isinstance(spin, QtWidgets.QSpinBox)

            def s2n(v):
                val = v / scale
                if is_int:
                    val = int(round(val))
                spin.blockSignals(True)
                spin.setValue(val)
                spin.blockSignals(False)
                spin.valueChanged.emit(spin.value())

            def n2s(v):
                slider.blockSignals(True)
                slider.setValue(int(round(v * scale)))
                slider.blockSignals(False)

            slider.valueChanged.connect(s2n)
            spin.valueChanged.connect(n2s)

        def _slider_spin(self, lo, hi, val):
            s = QtWidgets.QSlider(Qt.Horizontal)
            s.setRange(lo, hi)
            s.setValue(val)
            n = QtWidgets.QSpinBox()
            n.setRange(lo, hi)
            n.setValue(val)
            return s, n

        def _wire_levels(self):
            self._lv_timer = QtCore.QTimer(self)
            self._lv_timer.setSingleShot(True)
            self._lv_timer.setInterval(40)
            self._lv_timer.timeout.connect(self._apply_levels)
            for s, n in ((self.s_black, self.n_black),
                         (self.s_white, self.n_white)):
                s.valueChanged.connect(n.setValue)
                n.valueChanged.connect(s.setValue)
                s.valueChanged.connect(lambda _=0: self._lv_timer.start())
            self.s_gamma.valueChanged.connect(
                lambda v: self.n_gamma.setValue(v / 100.0))
            self.n_gamma.valueChanged.connect(
                lambda v: self.s_gamma.setValue(int(round(v * 100))))
            self.n_gamma.valueChanged.connect(lambda _=0: self._lv_timer.start())

        def _build_shortcuts(self):
            QtWidgets.QShortcut(QtGui.QKeySequence.Undo, self, self.undo.undo)
            QtWidgets.QShortcut(QtGui.QKeySequence.Redo, self, self.undo.redo)
            QtWidgets.QShortcut(QtGui.QKeySequence(Qt.Key_Escape), self,
                                self._deselect)
            QtWidgets.QShortcut(QtGui.QKeySequence.Delete, self,
                                self.delete_selected)
            QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+D"), self,
                                self._duplicate_selection)
            QtWidgets.QShortcut(QtGui.QKeySequence.Copy, self,
                                self._copy_selection)
            QtWidgets.QShortcut(QtGui.QKeySequence.Paste, self,
                                self._paste_clipboard)

        def _set_controls_enabled(self, on):
            for box in (self.levels_box, self.mode_box, self.tile_box,
                        self.roi_box, self.punc_box, self.bf_box,
                        self.field_box):
                box.setEnabled(on)
            self.mode_box.setEnabled(on and self.levels_accepted)
            self.roi_box.setEnabled(on and self.levels_accepted)
            self.punc_box.setEnabled(on and self.levels_accepted)
            self._update_count_enabled()

        def _update_count_enabled(self):
            """Counting sub-controls unlock only once a brightfield is loaded and
            the user has confirmed it matches the fluorescence field."""
            ok = self.bf_raw is not None and self.bf_confirmed
            for wdg in (self.b_detect, self.cmb_method, self.n_cp_diam,
                        self.s_cnt_sens, self.n_cnt_dist,
                        self.c_count_edit, self.b_count_clear, self.b_measure,
                        self.b_delineate, self.b_score, self.b_score_clear):
                wdg.setEnabled(ok)
            # Background regions are drawn on FITC alone, so they must not wait
            # on the brightfield pairing the cell-counting controls need.
            for wdg in (self.b_bg, self.b_bg_clear):
                wdg.setEnabled(self.raw is not None)
            has_bf = self.bf_raw is not None
            self.c_bf_confirm.setEnabled(has_bf)
            for r in (self.r_view_overlay, self.r_view_bright):
                r.setEnabled(has_bf)
            self.s_bf_alpha.setEnabled(has_bf)

        # ---------- file ----------
        def open_tiff(self, path=None):
            if not path:
                path, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, "Open TIFF", BASE_DIR, "TIFF (*.tif *.tiff)")
            if not path:
                return
            try:
                self.raw = load_raw(path)
            except Exception as exc:  # noqa: BLE001
                QtWidgets.QMessageBox.critical(self, "Load error", str(exc))
                return
            self.source = {
                "path": os.path.abspath(path),
                "filename": os.path.basename(path),
                "filesize": os.path.getsize(path),
                "sha1": sha1_of_file(path),
                "shape": list(self.raw.shape),
                "dtype": "uint16"}
            self._reset_brightfield_state()
            self._clear_all_rois()
            self.clear_tiles()
            self.levels_accepted = False
            self.hist.set_raw(self.raw)
            # Drop the delineation overlays FIRST, while their QGraphicsItems are
            # still live. reset_scene() deletes every item's C++ object; calling
            # removeItem() on those afterwards is a double-free that corrupts the
            # heap (Windows 0xc0000374) and kills the process with no traceback.
            self._invalidate_delineation()
            self.canvas.reset_scene()    # nukes stale ROI + count markers
            # Every handle to a now-freed item must be forgotten here too, or the
            # next redraw touches dead memory.
            self.cell_items = []
            self._field_rect_item = None
            self._auto_preview_item = None
            # Background regions belong to the field they were drawn on, so a
            # new image starts with none. The item handles must be dropped here
            # too: reset_scene() already freed them, and a later redraw that
            # called removeItem() on those would be the same double-free.
            self._bg_polys, self._bg_cur = [], []
            self._bg_items, self._bg_cur_items = [], []
            self._update_bg_label()
            self._set_controls_enabled(True)
            self.b_accept.setEnabled(True)
            self.canvas.set_mode("navigate")
            self.r_nav.setChecked(True)
            self.auto_levels()
            self._apply_acquisition_metadata(path)
            self._try_autopair_brightfield(path)
            self.statusBar().showMessage(
                f"Loaded {self.source['filename']} {self.raw.shape} — set levels, then Accept.")

        def _apply_acquisition_metadata(self, path):
            """Pull exposure/gain/pixel-size from the image's EXIF and adopt them
            as ground truth, so these are read FROM THE IMAGE rather than typed.
            A file without the metadata leaves the current values untouched."""
            md = extract_acquisition_metadata(path)
            self._acq_metadata = md
            if md.get("exposure_ms") is not None:
                self.exposure_ms = int(round(float(md["exposure_ms"])))
                self.n_exposure.blockSignals(True)
                self.n_exposure.setValue(int(self.exposure_ms))
                self.n_exposure.blockSignals(False)
                self.n_exposure.setToolTip(
                    f"Read from image EXIF ({md['exposure_ms']} ms). "
                    "Override only if the metadata is wrong.")
            if md.get("gain") is not None:
                self._gain = md["gain"]
            if md.get("pixel_size_um") is not None:
                self._pixel_size_um = float(md["pixel_size_um"])

        def _reset_brightfield_state(self):
            self.bf_raw = None
            self.bf_is_rgb = False
            self.bf_source = None
            self.bf_confirmed = False
            self.bf_alpha = self.s_bf_alpha.value() / 100.0
            self.view_layer = "fluor"
            self.cell_points = []
            self.cell_is_manual = []
            self.cell_items = []
            self._bf_disp_cache = None
            self._fl_disp_cache = None
            for wdg in (self.r_view_fluor, self.r_view_overlay, self.r_view_bright,
                        self.c_bf_confirm, self.c_count_edit):
                wdg.blockSignals(True)
            self.r_view_fluor.setChecked(True)
            self.c_bf_confirm.setChecked(False)
            self.c_count_edit.setChecked(False)
            for wdg in (self.r_view_fluor, self.r_view_overlay, self.r_view_bright,
                        self.c_bf_confirm, self.c_count_edit):
                wdg.blockSignals(False)
            self.lbl_bf.setText("no brightfield")
            self.lbl_bf.setStyleSheet("color: #8e8e93;")
            self.count_fields = []
            self._last_bbox = None
            self._pending_field = None
            self._draw_field_rect(None)
            self._update_fields_label()
            self._update_cellcount_label()

        def save(self):
            if self.raw is None:
                return
            if not self.levels_accepted:
                QtWidgets.QMessageBox.information(
                    self, "Accept levels", "Accept levels before saving.")
                return
            stem = os.path.splitext(self.source["filename"])[0]
            levels = {"black": self.black, "white": self.white,
                      "gamma": round(self.gamma, 3), "auto_init": self.auto_init}
            sidecar = build_sidecar(self.source, levels, self.tiles, self.rois)
            if self.bf_source is not None or self.cell_points:
                sidecar["cell_count"] = {
                    "total": len(self.cell_points),
                    "points": [[int(x), int(y)] for x, y in self.cell_points],
                    "points_manual": [bool(m) for m in self.cell_is_manual],
                    "auto": int(sum(1 for m in self.cell_is_manual if not m)),
                    "manual": int(sum(1 for m in self.cell_is_manual if m)),
                    "confirmed_match": bool(self.bf_confirmed),
                    "method": self._count_method(),
                    "params": {"sensitivity": float(self.s_cnt_sens.value()),
                               "min_sep_px": int(self.n_cnt_dist.value()),
                               "cellpose_diameter": int(self.n_cp_diam.value())},
                    "field_mode": self._field_mode(),
                    "sub_field_px": int(self.n_field_size.value()),
                    "fields": self.count_fields,
                    "brightfield": self.bf_source}
            jp, lp = save_annotations(OUT_DIR, stem, sidecar, self.raw.shape)
            msg = f"Saved {len(self.rois)} ROIs"
            if self.cell_points:
                msg += f" + {len(self.cell_points)} counted cells"
            self.statusBar().showMessage(f"{msg} -> {jp}")

        def load(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load annotations", OUT_DIR, "ROI JSON (*.rois.json)")
            if not path:
                return
            data = load_annotations(path)
            if self.raw is None:
                tif = data["source"]["path"]
                if os.path.exists(tif):
                    self.open_tiff(tif)
                else:
                    QtWidgets.QMessageBox.warning(
                        self, "Missing image",
                        "Open the source TIFF first, then Load.")
                    return
            src = data["source"]
            if src.get("sha1") and self.source and \
                    src["sha1"] != self.source["sha1"]:
                QtWidgets.QMessageBox.warning(
                    self, "Provenance mismatch",
                    "Annotation was made on a DIFFERENT image "
                    f"({src['filename']}). Positions may not align.")
            self._clear_all_rois()
            self.tiles = data.get("tiles", self.tiles)
            self._refresh_tiles()
            for roi in data["rois"]:
                self._insert_roi(roi)
                self.next_id = max(self.next_id, int(roi["id"]) + 1)
            lv = data.get("levels", {})
            if lv:
                self.n_black.setValue(int(lv.get("black", 0)))
                self.n_white.setValue(int(lv.get("white", SAT_LEVEL)))
                self.n_gamma.setValue(float(lv.get("gamma", 1.0)))
            cc = data.get("cell_count")
            if cc:
                bf = cc.get("brightfield") or {}
                bfp = bf.get("path")
                if bfp and os.path.exists(bfp):
                    self.load_brightfield(bfp, auto=True)
                    self.c_bf_confirm.setChecked(bool(cc.get("confirmed_match")))
                method = cc.get("method")
                if method == "cellpose" and cellpose_available():
                    self.cmb_method.setCurrentIndex(0)
                elif method == "blob":
                    self.cmb_method.setCurrentIndex(1)
                params = cc.get("params", {})
                if "sensitivity" in params:
                    self.s_cnt_sens.setValue(float(params["sensitivity"]))
                if "min_sep_px" in params:
                    self.n_cnt_dist.setValue(int(params["min_sep_px"]))
                if "cellpose_diameter" in params:
                    self.n_cp_diam.setValue(int(params["cellpose_diameter"]))
                if cc.get("field_mode") == "sub":
                    self.cmb_field.setCurrentIndex(1)
                elif cc.get("field_mode") == "whole":
                    self.cmb_field.setCurrentIndex(0)
                if "sub_field_px" in cc:
                    self.n_field_size.setValue(int(cc["sub_field_px"]))
                self.count_fields = list(cc.get("fields", []))
                self._update_fields_label()
                self.cell_points = [[int(x), int(y)] for x, y in cc.get("points", [])]
                man = cc.get("points_manual", [])
                self.cell_is_manual = ([bool(v) for v in man]
                                       if len(man) == len(self.cell_points)
                                       else [False] * len(self.cell_points))
                self._redraw_markers()
                self._update_cellcount_label()
            self.statusBar().showMessage(f"Loaded {len(self.rois)} ROIs from {os.path.basename(path)}")

        # ---------- levels ----------
        def auto_levels(self):
            if self.raw is None:
                return
            lo, hi = auto_levels(self.raw)
            self.auto_init = [lo, hi]
            self.n_gamma.setValue(1.0)
            self.n_black.setValue(lo)
            self.n_white.setValue(hi)
            self._apply_levels()

        def _apply_levels(self):
            if self.raw is None:
                return
            self.black = int(self.n_black.value())
            self.white = max(self.black + 1, int(self.n_white.value()))
            self.gamma = float(self.n_gamma.value())
            self._fl_disp_cache = None          # levels changed -> recompute fluor
            self._refresh_view()
            self.hist.redraw(self.black, self.white, self.gamma)

        # ---------- brightfield companion + cell count ----------
        def _fluor_disp8(self):
            if self._fl_disp_cache is None:
                self._fl_disp_cache = compute_display(
                    self.raw, self.black, self.white, self.gamma)
            return self._fl_disp_cache

        def _bf_disp8(self):
            if self._bf_disp_cache is None and self.bf_raw is not None:
                g = bf_to_gray(self.bf_raw)
                lo, hi = auto_levels(g)
                self._bf_disp_cache = compute_display(g, lo, hi, 1.0)
            return self._bf_disp_cache

        def _refresh_view(self):
            """Single place that pushes a pixmap to the canvas, honouring the
            chosen layer (fluorescence / overlay / brightfield)."""
            if self.raw is None:
                return
            layer = self.view_layer
            if layer == "bright" and self.bf_raw is not None:
                self.canvas.set_image(self._bf_disp8())
            elif layer == "overlay" and self.bf_raw is not None:
                self.canvas.set_rgb(composite_overlay(
                    self._bf_disp8(), self._fluor_disp8(), self.bf_alpha))
            else:
                self.canvas.set_image(self._fluor_disp8())

        def load_brightfield(self, path=None, auto=False):
            if not path:
                start = os.path.dirname(self.source["path"]) if self.source else BASE_DIR
                path, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, "Load brightfield TIFF", start, "TIFF (*.tif *.tiff)")
            if not path:
                return
            try:
                arr, is_rgb = load_image_any(path)
            except Exception as exc:  # noqa: BLE001
                if not auto:
                    QtWidgets.QMessageBox.critical(self, "Brightfield load error", str(exc))
                return
            bf_shape = arr.shape[:2]
            if self.raw is not None and tuple(bf_shape) != tuple(self.raw.shape):
                QtWidgets.QMessageBox.warning(
                    self, "Size mismatch",
                    f"Brightfield {bf_shape} does not match fluorescence "
                    f"{self.raw.shape}. Overlay/count need the same field.")
            self.bf_raw = arr
            self.bf_is_rgb = is_rgb
            self.bf_source = {
                "path": os.path.abspath(path),
                "filename": os.path.basename(path),
                "sha1": sha1_of_file(path),
                "shape": list(bf_shape),
                "is_rgb": bool(is_rgb)}
            self.bf_confirmed = False
            self._bf_disp_cache = None
            self.c_bf_confirm.blockSignals(True)
            self.c_bf_confirm.setChecked(False)
            self.c_bf_confirm.blockSignals(False)
            self.lbl_bf.setText(self.bf_source["filename"])
            self.lbl_bf.setStyleSheet("color: #30d158;")
            self._update_count_enabled()
            # default to the overlay so the user can immediately verify the match
            self.r_view_overlay.setChecked(True)
            self.statusBar().showMessage(
                f"Brightfield loaded: {self.bf_source['filename']} — check the "
                "overlay, then confirm the match to enable counting.")

        def _try_autopair_brightfield(self, fluor_path):
            partner = bf_partner_path(fluor_path)
            if partner:
                self.load_brightfield(partner, auto=True)

        def _view_changed(self):
            if self.r_view_bright.isChecked():
                self.view_layer = "bright"
            elif self.r_view_overlay.isChecked():
                self.view_layer = "overlay"
            else:
                self.view_layer = "fluor"
            if self.view_layer != "fluor" and self.bf_raw is None:
                self.r_view_fluor.setChecked(True)
                return
            self._refresh_view()

        def _alpha_changed(self, v):
            self.bf_alpha = v / 100.0
            if self.view_layer == "overlay":
                self._refresh_view()

        def _confirm_changed(self, on):
            self.bf_confirmed = bool(on) and self.bf_raw is not None
            self._update_count_enabled()
            if self.bf_confirmed:
                self.statusBar().showMessage(
                    "Match confirmed — click Detect cells, or Edit count to click "
                    "cells by hand. Counting ignores cell size and shape.")

        def _count_method_changed(self, *_):
            cp = self._count_method() == "cellpose"
            for w in (self.lbl_cp_diam, self.n_cp_diam):
                w.setVisible(cp)
            for w in (self.lbl_cnt_sens, self.s_cnt_sens,
                      self.lbl_cnt_dist, self.n_cnt_dist):
                w.setVisible(not cp)

        def _count_method(self):
            return "cellpose" if self.cmb_method.currentIndex() == 0 else "blob"

        def _field_mode(self):
            return "sub" if self.cmb_field.currentIndex() == 1 else "whole"

        def _field_mode_changed(self, *_):
            sub = self._field_mode() == "sub"
            self.lbl_field_size.setVisible(sub)
            self.n_field_size.setVisible(sub)
            self.b_field_pick.setText(
                "Confirm size & pick field" if sub else "Select whole image")
            # a mode switch invalidates any previously picked window
            self._pending_field = None
            self._draw_field_rect(None)

        def pick_field(self):
            """Choose the analysis region up front and show it on the canvas so
            the user sees the sampled window before detecting inside it."""
            if self.raw is None:
                self.statusBar().showMessage("Open an image first.")
                return
            if self._field_mode() != "sub":
                self._pending_field = (0, 0, None)
                self._draw_field_rect(None)
                self.canvas.fit_whole()
                self.statusBar().showMessage(
                    "Whole image selected — click Detect cells to count.")
                return
            x0, y0, side = random_field_origin(
                self.raw.shape, int(self.n_field_size.value()), self._count_rng)
            self._pending_field = (x0, y0, side)
            self._draw_field_rect([x0, y0, side, side])
            self.canvas.fit_rect(x0, y0, side, side)
            self.statusBar().showMessage(
                f"Sub-field {side}px at ({x0}, {y0}) — click Detect cells to count "
                "inside it, or Confirm again for a different location.")

        def _detector_params(self):
            """The RESOLVED detector parameters from the last run — not just the
            typed inputs. For Cellpose this includes the auto-estimated diameter
            actually used, the model_type, thresholds and the cellpose version, so
            'cellpose_diameter: 0' is never the only record of a segmentation."""
            if self._count_method() == "cellpose":
                p = {"cellpose_diameter_input": int(self.n_cp_diam.value())}
                p.update(self._cp_meta or {})
                return p
            p = {"sensitivity": float(self.s_cnt_sens.value()),
                 "min_sep_px": int(self.n_cnt_dist.value())}
            p.update(self._cp_meta or {})
            return p

        def _run_detector(self, img):
            """Return (centres [[x, y], ...], masks_label|None) in img-local
            coords. Cellpose also hands back its label image so fluorescence can
            later be integrated inside each cell's true brightfield boundary, and
            fills self._cp_meta with the RESOLVED run parameters."""
            if self._count_method() == "cellpose":
                meta = {}
                res = detect_cells_cellpose_labeled(
                    img, diameter=float(self.n_cp_diam.value()), meta_out=meta)
                self._cp_meta = meta
                return res
            self._cp_meta = {"method": "blob",
                             "sensitivity": float(self.s_cnt_sens.value()),
                             "min_sep_px": int(self.n_cnt_dist.value())}
            return (detect_cells_bf(
                img, min_distance=int(self.n_cnt_dist.value()),
                sensitivity=float(self.s_cnt_sens.value())), None)

        def detect_cells(self):
            if self.bf_raw is None or not self.bf_confirmed:
                return
            cp = self._count_method() == "cellpose"
            if cp and not cellpose_available():
                self.statusBar().showMessage(
                    "Cellpose is not installed — switch Method to Blob, or "
                    "pip install cellpose.")
                return
            # choose the analysis field: use the window the user picked up front;
            # if they clicked Detect without picking, pick one now.
            if self._field_mode() == "sub":
                if self._pending_field is None or self._pending_field[2] is None:
                    self.pick_field()
                if self._pending_field is None or self._pending_field[2] is None:
                    return
                x0, y0, side = self._pending_field
            else:
                x0, y0, side = 0, 0, None
            if side is None:
                crop = self.bf_raw
                bbox = [0, 0, int(self.bf_raw.shape[1]), int(self.bf_raw.shape[0])]
            else:
                crop = crop_field(self.bf_raw, x0, y0, side)
                bbox = [x0, y0, side, side]
            if cp:
                self.statusBar().showMessage(
                    "Running Cellpose (CPU) on the field — the window may look "
                    "frozen; please wait...")
                QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
                QtWidgets.QApplication.processEvents()
            try:
                local, masks = self._run_detector(crop)
            except Exception as exc:
                if cp:
                    QtWidgets.QApplication.restoreOverrideCursor()
                self.statusBar().showMessage(f"Detection failed: {exc}")
                return
            if cp:
                QtWidgets.QApplication.restoreOverrideCursor()
            # offset crop-local centres into full-image coords for display
            local = [[int(x), int(y)] for x, y in local]
            self.cell_points = [[x + bbox[0], y + bbox[1]] for x, y in local]
            self.cell_is_manual = [False] * len(self.cell_points)
            self._invalidate_delineation()
            self._last_bbox = bbox
            # retain the segmentation (crop-local) for per-cell fluor integration
            self._cp_masks = masks
            self._cp_masks_bbox = list(bbox)
            self.r_view_bright.setChecked(True)   # show calls on the brightfield
            self._redraw_markers()
            self._draw_field_rect(bbox if side is not None else None)
            self._update_cellcount_label()
            rec = self._record_field(bbox, crop, local)
            # A recorded sub-field is spent: drop it so the NEXT Detect samples a
            # FRESH random location (matching "Detect again for a new field")
            # instead of silently re-counting the same crop. Measurement already
            # reads _last_bbox, so this does not disturb the current field; the
            # series drives its own per-field origin so it is left untouched.
            if (side is not None and getattr(self, "_series", None) is None
                    and getattr(self, "_imgflow", None) is None):
                self._pending_field = None
            if side is not None:
                self.canvas.fit_rect(*bbox)   # zoom in to review the sampled crop
            else:
                self.canvas.fit_whole()
            n = len(self.count_fields)
            self.statusBar().showMessage(
                f"Field {n}: {len(self.cell_points)} cells "
                f"({'sub-field %dpx' % bbox[2] if side is not None else 'whole image'}) "
                f"recorded -> {os.path.basename(rec['images']['bright'])}. "
                "Edit to correct, Fit whole, then Detect again for a new field.")

        def _draw_field_rect(self, bbox):
            if self._field_rect_item is not None:
                safe_remove_item(self.canvas.scene_, self._field_rect_item)
                self._field_rect_item = None
            if bbox is None:
                return
            x, y, w, h = bbox
            pen = QtGui.QPen(QtGui.QColor(0, 200, 255), 2.0)
            pen.setCosmetic(True)
            self._field_rect_item = self.canvas.scene_.addRect(
                x, y, w, h, pen, QtGui.QBrush(Qt.NoBrush))
            self._field_rect_item.setZValue(25)

        def _field_out_dir(self):
            stem = os.path.splitext(self.source["filename"])[0]
            d = os.path.join(OUT_DIR, "count_fields", stem)
            os.makedirs(d, exist_ok=True)
            return d, stem

        def _record_field(self, bbox, crop, local_pts):
            import matplotlib.image as mpimg
            d, stem = self._field_out_dir()
            idx = len(self.count_fields) + 1
            base = f"{stem}_field{idx:02d}"
            bright = render_field_record(crop, local_pts)
            bpath = os.path.join(d, base + "_bright.png")
            mpimg.imsave(bpath, bright)
            images = {"bright": bpath}
            # matching fluorescence overlay of the same region, for context
            try:
                x0, y0, w, h = bbox
                fl_crop = crop_field(self.raw, x0, y0, w) if w == h else \
                    self.raw[y0:y0 + h, x0:x0 + w]
                fl8 = compute_display(fl_crop, self.black, self.white, self.gamma)
                g = bf_to_gray(crop)
                lo, hi = auto_levels(g)
                bf8 = compute_display(g, lo, hi, 1.0)
                over = composite_overlay(bf8, fl8, self.bf_alpha)
                opath = os.path.join(d, base + "_overlay.png")
                mpimg.imsave(opath, over)
                images["overlay"] = opath
            except Exception:
                pass
            rec = {
                "index": idx,
                "bbox": [int(v) for v in bbox],
                "whole_image": bbox[2] == self.bf_raw.shape[1] and
                               bbox[3] == self.bf_raw.shape[0],
                "count": len(local_pts),
                "count_edited": len(local_pts),
                "method": self._count_method(),
                "params": self._detector_params(),
                "images": images,
                "created": datetime.datetime.now().isoformat(timespec="seconds")}
            self.count_fields.append(rec)
            self._write_fields_csv()
            self._update_fields_label()
            return rec

        def _write_fields_csv(self):
            if not self.count_fields:
                return
            import csv, io
            d, stem = self._field_out_dir()
            path = os.path.join(OUT_DIR, "count_fields", f"{stem}_fields.csv")
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["index", "x0", "y0", "w", "h", "count",
                        "count_edited", "method", "params", "bright_png",
                        "created"])
            for r in self.count_fields:
                bx = r["bbox"]
                w.writerow([r["index"], bx[0], bx[1], bx[2], bx[3],
                            r["count"], r.get("count_edited", r["count"]),
                            r["method"], json.dumps(r["params"]),
                            os.path.basename(r["images"]["bright"]),
                            r["created"]])
            data = buf.getvalue()
            # OneDrive sync (or the file being open in Excel) can hold a write
            # lock, so open+write throws PermissionError mid-edit. Write to a temp
            # file and atomically replace; if even that is blocked, warn in the
            # status bar rather than letting an uncaught error hit the Qt loop
            # (which spammed the crash log on every marker edit).
            tmp = path + ".tmp"
            try:
                with open(tmp, "w", newline="", encoding="utf-8") as fh:
                    fh.write(data)
                os.replace(tmp, path)
            except PermissionError:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                self.statusBar().showMessage(
                    f"Could not update {os.path.basename(path)} — it looks "
                    "locked (OneDrive sync or open in Excel). Edits are kept in "
                    "memory; close the file to let it save.")

        def _update_fields_label(self):
            n = len(self.count_fields)
            if not n:
                self.lbl_fields.setText("Fields recorded: 0")
                return
            counts = [r.get("count_edited", r["count"]) for r in self.count_fields]
            mean = sum(counts) / n
            self.lbl_fields.setText(
                f"Fields recorded: {n}  |  mean {mean:.1f}  |  total {sum(counts)}")

        def reset_fields(self):
            self.count_fields = []
            self._draw_field_rect(None)
            self._last_bbox = None
            self._pending_field = None
            self._update_fields_label()
            self.statusBar().showMessage(
                "Recorded fields cleared (files on disk kept).")

        def _marker_item(self, x, y, manual=False):
            r = 5.0
            # auto calls = red rings; hand-added = cyan so the user can see at a
            # glance which cells the detector missed and they supplied.
            color = QtGui.QColor(0, 220, 255) if manual else QtGui.QColor(255, 59, 48)
            pen = QtGui.QPen(color, 1.6 if manual else 1.4)
            pen.setCosmetic(True)
            item = self.canvas.scene_.addEllipse(x - r, y - r, 2 * r, 2 * r,
                                                 pen, QtGui.QBrush(Qt.NoBrush))
            item.setZValue(30)
            return item

        def _redraw_markers(self):
            for it in self.cell_items:
                safe_remove_item(self.canvas.scene_, it)
            if len(self.cell_is_manual) != len(self.cell_points):
                self.cell_is_manual = [False] * len(self.cell_points)
            self.cell_items = [self._marker_item(x, y, manual=m)
                               for (x, y), m in
                               zip(self.cell_points, self.cell_is_manual)]

        def _update_cellcount_label(self):
            self.lbl_cellcount.setText(f"{len(self.cell_points)} cells")

        def _count_edit_changed(self, on):
            if on:
                if self.bf_raw is None or not self.bf_confirmed:
                    self.c_count_edit.setChecked(False)
                    return
                if self.view_layer == "fluor":
                    self.r_view_bright.setChecked(True)
                self.canvas.set_mode("count")
                self.statusBar().showMessage(
                    "Edit count: left-click adds a cell, right-click removes the "
                    "nearest. Uncheck when done.")
            else:
                self._mode_changed()   # restore navigate/auto/ellipse

        def _on_count_add(self, x, y):
            self.cell_points.append([int(x), int(y)])
            self.cell_is_manual.append(True)
            self.cell_items.append(self._marker_item(x, y, manual=True))
            self._invalidate_delineation()
            self._update_cellcount_label()
            self._sync_edited_field()

        def _on_count_remove(self, x, y):
            if not self.cell_points:
                return
            pts = np.asarray(self.cell_points, dtype=np.float64)
            d2 = ((pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2)
            i = int(np.argmin(d2))
            if d2[i] > (40.0 ** 2):   # ignore clicks far from any marker
                return
            safe_remove_item(self.canvas.scene_, self.cell_items.pop(i))
            self.cell_points.pop(i)
            if i < len(self.cell_is_manual):
                self.cell_is_manual.pop(i)
            self._invalidate_delineation()
            self._update_cellcount_label()
            self._sync_edited_field()

        def _sync_edited_field(self):
            """Push a hand-corrected count into the most recent recorded field so
            the saved CSV/sidecar reflect the reviewed number (the PNG remains the
            raw detector snapshot)."""
            if not self.count_fields or self._last_bbox is None:
                return
            self.count_fields[-1]["count_edited"] = len(self.cell_points)
            self._write_fields_csv()
            self._update_fields_label()

        def clear_count(self):
            for it in self.cell_items:
                safe_remove_item(self.canvas.scene_, it)
            self.cell_items = []
            self.cell_points = []
            self.cell_is_manual = []
            self._invalidate_delineation()
            self._update_cellcount_label()

        def _auto_cell_radius(self, masks, local, manual):
            """Median equivalent radius (px) of the Cellpose cells the auto
            points actually landed on; falls back to half the Cellpose diameter
            setting (or 12 px). Used to size hand-added cells consistently."""
            areas = []
            if masks is not None:
                H, W = masks.shape[:2]
                for (lx, ly), m in zip(local, manual):
                    if m or not (0 <= ly < H and 0 <= lx < W):
                        continue
                    sid = int(masks[ly, lx])
                    if sid > 0:
                        areas.append(int((masks == sid).sum()))
            if areas:
                return float(np.sqrt(np.median(areas) / np.pi))
            d = float(self.n_cp_diam.value())
            return d / 2.0 if d > 0 else 12.0

        def _measure_bbox(self):
            """The analysis window: the sampled sub-field if one was used, else the
            whole image. Returns [x0, y0, w, h] as ints."""
            if self._last_bbox is not None:
                return [int(v) for v in self._last_bbox]
            return [0, 0, int(self.raw.shape[1]), int(self.raw.shape[0])]

        def _local_manual(self, x0, y0, w, h):
            """Crop-local cell centres + manual flags for cells inside the window.
            Returns (local, manual, dropped)."""
            local, manual, dropped = [], [], 0
            for (x, y), m in zip(self.cell_points, self.cell_is_manual):
                lx, ly = int(x) - x0, int(y) - y0
                if 0 <= lx < w and 0 <= ly < h:
                    local.append([lx, ly])
                    manual.append(bool(m))
                else:
                    dropped += 1
            return local, manual, dropped

        def _compute_label_map(self, x0, y0, w, h, local, manual):
            """Delineate every cell in the window into a crop-local label map
            (cid = point index + 1). Auto cells keep their retained Cellpose mask
            when it matches this exact window; hand-added cells get a radial
            brightfield-edge outline sized to the typical auto-cell radius, or a
            disc if no brightfield. Returns (label_map, r_typ)."""
            masks = None
            if (self._cp_masks is not None
                    and self._cp_masks_bbox == [x0, y0, w, h]
                    and tuple(self._cp_masks.shape[:2]) == (h, w)):
                masks = self._cp_masks
            r_typ = self._auto_cell_radius(masks, local, manual)
            synth_r = max(4, int(round(r_typ)))
            edge_gray = None
            if self.bf_raw is not None:
                try:
                    edge_gray = bf_to_gray(self.bf_raw[y0:y0 + h, x0:x0 + w])
                except Exception:
                    edge_gray = None
            label_map = build_cell_label_map(
                (h, w), masks, local, manual, synth_r,
                edge_gray=edge_gray, edge_r_typ=r_typ)
            return label_map, r_typ

        def _field_bg_surface(self, reg_dy, reg_dx):
            """Order-2 background surface fit over the WHOLE field, in full-image
            pixel coordinates. Returns None when the frame cannot be segmented,
            which drops the caller back to a crop-scope fit.

            Scope matters: a 600px window on a confluent field leaves too few
            cell-free pixels to constrain 6 coefficients and the fit diverges by
            thousands of DN. Cellpose on a full frame costs ~2 min, so the result
            is cached per image and reused by every sub-field of that image.

            Diameter is pinned rather than auto-estimated: auto costs >25 min per
            frame, and this mask only has to exclude cells from the fit (it is
            dilated 18px first), so boundary precision is irrelevant here."""
            key = (self.source or {}).get("path", "")
            if getattr(self, "_bgsurf_key", None) == key:
                return self._bgsurf
            self._bgsurf_key, self._bgsurf = key, None
            if self.bf_raw is None or self.raw.shape != self.bf_raw.shape:
                return None
            try:
                lab = _cellpose_masks(self.bf_raw, diameter=BG_SEG_DIAMETER)
                if reg_dy or reg_dx:
                    lab = shift_label_map(lab, reg_dy, reg_dx)
                coeffs, meta = poly2_background_full_frame(
                    self.raw, lab > 0, dilate_px=18)
            except Exception:
                return None
            self._bgsurf, self._bgsurf_meta = coeffs, meta
            return coeffs

        def _delin_is_valid(self, x0, y0, w, h, local):
            """True when the edited label map still matches the current window and
            the marked cells (same bbox, shape, and point set)."""
            return (self._delin_labels is not None
                    and self._delin_bbox == [x0, y0, w, h]
                    and tuple(self._delin_labels.shape[:2]) == (h, w)
                    and self._delin_local == local
                    and self._delin_ncells == len(self.cell_points))

        def measure_fluorescence(self):
            """Completion step: delineate every marked cell and integrate eGFP on
            the RAW fluorescence image. Cellpose cells keep their true brightfield
            outline; hand-added cells (which Cellpose missed) are delineated by a
            radial brightfield edge search sized to the typical auto-cell radius.
            The positive count is whatever the operator scored; no intensity
            threshold is applied. Reports integrated net density per cell — raw and
            per-ms — plus a field total, and writes a per-cell CSV with delineation
            overlays for QC."""
            if self.raw is None or not self.cell_points:
                self.statusBar().showMessage(
                    "Nothing to measure — detect cells (and hand-add any misses) "
                    "first.")
                return
            # analysis window: the sampled sub-field if one was used, else whole
            x0, y0, w, h = self._measure_bbox()
            fl_crop = self.raw[y0:y0 + h, x0:x0 + w]
            local, manual, dropped = self._local_manual(x0, y0, w, h)
            if not local:
                self.statusBar().showMessage(
                    "No marked cells fall inside the analysed field.")
                return
            # Reuse the user-edited delineation if it still matches this window and
            # cell set; otherwise recompute the label map from the brightfield.
            if self._delin_is_valid(x0, y0, w, h, local):
                label_map = self._delin_labels
            else:
                label_map, _ = self._compute_label_map(x0, y0, w, h, local, manual)
            # Register the brightfield-derived label map onto FITC. Cellpose
            # segments the TRANS channel, which the ECHO scope saves with a
            # small fixed optical offset from FITC, so masks otherwise land a
            # few px off the fluorescent cells. Estimate the global shift once
            # per field on the full frames, then apply it to a COPY of the
            # label map (never mutate self._delin_labels).
            reg_dy = reg_dx = 0
            reg_resp = 0.0
            # Distinguish "estimated a shift of (0,0)" from "never estimated":
            # both leave the map untouched, but only the first is a measurement.
            reg_applied = False
            if self.bf_raw is not None and self.raw.shape == self.bf_raw.shape:
                reg_dy, reg_dx, reg_resp = estimate_channel_shift(
                    self.raw, bf_to_gray(self.bf_raw))
                reg_applied = True
                if reg_dy or reg_dx:
                    label_map = shift_label_map(label_map, reg_dy, reg_dx)
            exposure = int(self.exposure_ms)
            bf_gray_full = (bf_to_gray(self.bf_raw[y0:y0 + h, x0:x0 + w])
                            if self.bf_raw is not None else None)
            # An ROI with no pixels is a UI accident (a marker dropped on a cell
            # another marker already owns). Refuse the whole measure rather than
            # writing NaN rows that later pollute pooled means.
            empties = empty_label_ids(label_map, len(local))
            if empties:
                pts = ", ".join(f"#{i} at ({local[i-1][0] + x0}, "
                                f"{local[i-1][1] + y0})" for i in empties[:6])
                QtWidgets.QMessageBox.warning(
                    self, "Zero-area ROI",
                    f"{len(empties)} marked cell(s) have no pixels of their own "
                    f"— they sit inside a territory another marker already "
                    f"claimed:\n\n{pts}\n\nRemove or move them, then measure "
                    f"again.")
                return
            # Positivity comes from the operator's scoring, and only when it was
            # made against THIS label map. If the delineation was rebuilt (or
            # never run) the cell ids differ, so the calls cannot be trusted and
            # the field is measured unscored rather than mis-attributed.
            scored = (self._delin_scored
                      and self._delin_is_valid(x0, y0, w, h, local))
            if not scored and getattr(self, "_show_dialogs", True):
                if QtWidgets.QMessageBox.question(
                        self, "Not scored",
                        "No fluorescence-positive calls exist for these borders.\n\n"
                        "Click 'Delineate cells', then 'Score positives', to make "
                        "them.\n\nMeasure anyway? Intensities will still be "
                        "written; the positive count will be recorded as "
                        "unscored, not as zero.",
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
                        QtWidgets.QMessageBox.Cancel
                ) != QtWidgets.QMessageBox.Yes:
                    return
            positive_ids = set(self._delin_positive) if scored else None
            surf = self._field_bg_surface(reg_dy, reg_dx)
            # Operator background runs ALONGSIDE the surface, never instead of
            # it: net_local stays surface-subtracted so prior results remain
            # comparable, and net_local_manual is the back-to-back read.
            bgman = self._bg_manual_stats()
            per_cell, bg_med, tot_net, tot_per_ms, n_det, bg_meta = \
                integrate_cells(
                    fl_crop, label_map, n_cells=len(local),
                    black=int(self.black), exposure_ms=exposure,
                    bf_gray=bf_gray_full, bg_surface=surf,
                    crop_origin=(x0, y0), positive_ids=positive_ids,
                    manual_bg=(bgman["bg_manual"] if bgman else None))
            nets = np.array([c["integrated_net"] for c in per_cell], dtype=float)
            n_auto = sum(1 for m in manual if not m)
            n_man = sum(1 for m in manual if m)
            # Clearly-labeled home for the re-analysable dataset: raw crops + ROI
            # masks + self-describing per-cell CSV all land here, apart from the
            # QC/annotation scratch under results/annotations.
            paired = (getattr(self, "_out_override", None)
                      or os.path.join(BASE_DIR, "results", "roi_dataset"))
            os.makedirs(paired, exist_ok=True)
            stem = os.path.splitext(self.source["filename"])[0]
            base = f"{stem}_x{x0}_y{y0}_{w}px"
            # Self-describing provenance so per-field CSVs concatenate into a
            # plate table for analyze_plates.py. field_order/blinded come from
            # the series runner when present; is_positive + threshold columns are
            # left null on purpose — positivity is called downstream against a
            # frozen, versioned threshold, never baked into acquisition.
            sha = tool_git_sha()
            field_order = getattr(self, "_field_order", "")
            blinded = getattr(self, "_blinded", "")
            acq_date = getattr(self, "_acq_date", "")
            gain = getattr(self, "_gain", "")
            bit_depth = getattr(self, "_bit_depth", "")
            # Lift acquisition factors out of the filename into their own columns
            # so downstream analysis never re-parses the string. GUI-set values win
            # over parsed guesses when present.
            fmeta = parse_field_metadata(stem)
            condition = fmeta["condition"]
            concentration_nM = fmeta["concentration_nM"]
            replicate_id = fmeta["replicate_id"]
            timepoint = fmeta["timepoint"]
            well_id = getattr(self, "_well_id", "") or (fmeta["well_id"] or "")
            # RESOLVED segmentation params (what Cellpose actually used), captured
            # at detect time. Empty when the delineation predates a fresh detect.
            cp = getattr(self, "_cp_meta", {}) or {}
            def _cpv(k):
                v = cp.get(k, "")
                return "" if v is None else v
            cp_method = _cpv("method")
            cp_version = _cpv("cellpose_version")
            cp_model = _cpv("model_type")
            cp_resolved_dia = _cpv("resolved_diameter")
            cp_flow = _cpv("flow_threshold")
            cp_cellprob = _cpv("cellprob_threshold")
            raw_fitc_path = self.source.get("path", "")
            raw_fitc_sha256 = file_sha256(raw_fitc_path) or ""
            # Mask centroids (crop-local -> full-image) — the true area centre of
            # each ROI, distinct from the click point (x_full/y_full).
            cents = {}
            try:
                coms = ndi.center_of_mass(
                    np.ones_like(label_map), label_map,
                    list(range(1, len(local) + 1)))
                for i, (cy, cx) in enumerate(coms, start=1):
                    if np.isfinite(cx) and np.isfinite(cy):
                        cents[i] = (cx + x0, cy + y0)
            except Exception:
                pass
            # One row per cell in RAW vocabulary. We persist raw_sum/mean/median/max
            # and the background actually used (not just net) so the background
            # method, area normalisation, saturation exclusion and thresholding can
            # all be re-decided offline. No `detectable`/positivity here — that is a
            # threshold call, frozen later in analyze_plates.py.
            import csv
            csvp = os.path.join(paired, base + "_fluor.csv")
            with open(csvp, "w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh)
                wr.writerow([
                    "schema_version", "tool_git_sha",
                    "condition", "concentration_nM", "replicate_id", "timepoint",
                    "date", "well_id", "field_id", "field_order", "blinded",
                    "raw_fitc_path", "raw_fitc_sha256",
                    "cellpose_method", "cellpose_version", "cellpose_model_type",
                    "cellpose_resolved_diameter", "cellpose_flow_threshold",
                    "cellpose_cellprob_threshold",
                    "cell_id", "source",
                    "crop_x", "crop_y", "crop_w", "crop_h",
                    "x_full", "y_full", "centroid_x", "centroid_y", "area_px",
                    "raw_sum", "raw_mean", "raw_median", "raw_max",
                    "bg_method", "bg_value_used",
                    "bg_annulus_median", "bg_annulus_mad",
                    "annulus_disagreement", "bg_annulus_area_px",
                    "net_sum", "net_mean",
                    "exposure_ms", "gain", "bit_depth",
                    "net_mean_per_ms_provisional", "dark_flat_applied",
                    "n_sat_px", "frac_saturated",
                    "touches_border", "focus_score",
                    "registration_shift_x", "registration_shift_y",
                    "registration_response", "registration_applied",
                    "qc_pass_intensity", "qc_pass_proportion",
                    "operator_positive", "positive_call"]
                    + METRIC_COLUMNS
                    + ["bg_fit_scope", "n_cellfree_px_used", "bg_residual_rms"]
                    # Operator-background twin of net_local, for the auto-vs-
                    # manual comparison. Blank when no regions were drawn.
                    + ["bg_manual", "net_local_manual", "net_local_manual_rate",
                       "bg_manual_n_regions", "bg_manual_region_spread",
                       "bg_manual_n_px"])
                for cid, ((lx, ly), c, m) in enumerate(
                        zip(local, per_cell, manual), start=1):
                    pm = c["net_mean_per_ms_provisional"]
                    fs = c["focus_score"]
                    amed = c["bg_annulus_median"]
                    amad = c["bg_annulus_mad"]
                    cx, cy = cents.get(cid, ("", ""))
                    wr.writerow([
                        SCHEMA_VERSION, sha,
                        condition,
                        "" if concentration_nM is None else concentration_nM,
                        "" if replicate_id is None else replicate_id,
                        timepoint or "",
                        acq_date, well_id, stem, field_order, blinded,
                        raw_fitc_path, raw_fitc_sha256,
                        cp_method, cp_version, cp_model,
                        cp_resolved_dia, cp_flow, cp_cellprob,
                        cid, "manual" if m else "auto",
                        x0, y0, w, h,
                        lx + x0, ly + y0,
                        "" if cx == "" else f"{cx:.1f}",
                        "" if cy == "" else f"{cy:.1f}", c["area"],
                        f"{c['integrated_raw']:.1f}", f"{c['mean']:.2f}",
                        f"{c['cell_median']:.2f}", f"{c['cell_max']:.0f}",
                        c["bg_method"], f"{c['bg_value_used']:.2f}",
                        "" if not np.isfinite(amed) else f"{amed:.2f}",
                        "" if not np.isfinite(amad) else f"{amad:.2f}",
                        int(c["annulus_disagreement"]),
                        c["bg_annulus_area_px"],
                        f"{c['net_sum']:.1f}", f"{c['net_mean']:.3f}",
                        exposure, gain, bit_depth,
                        "" if not np.isfinite(pm) else f"{pm:.5f}", 0,
                        c["n_sat_px"], f"{c['frac_saturated']:.4f}",
                        int(c["touches_border"]),
                        "" if not np.isfinite(fs) else f"{fs:.3f}",
                        reg_dx, reg_dy, f"{reg_resp:.4f}", int(reg_applied),
                        int(c["qc_pass_intensity"]),
                        int(c["qc_pass_proportion"]),
                        # blank, not 0, when nobody scored this field -- an
                        # unmade call must not read as a negative call
                        ("" if c["positive_call"] == "unscored"
                         else int(c["detectable"])),
                        c["positive_call"]]
                        + metric_cells(c)
                        + [bg_meta.get("bg_fit_scope", ""),
                           bg_meta.get("n_cellfree_px_used", ""),
                           f"{bg_meta.get('bg_residual_rms', float('nan')):.3f}"]
                        + [("" if not np.isfinite(c["bg_manual"])
                            else f"{c['bg_manual']:.2f}"),
                           ("" if not np.isfinite(c["net_local_manual"])
                            else f"{c['net_local_manual']:.3f}"),
                           ("" if not np.isfinite(c["net_local_manual_rate"])
                            else f"{c['net_local_manual_rate']:.6f}"),
                           (bgman["n_regions"] if bgman else ""),
                           (f"{bgman['region_spread']:.2f}" if bgman else ""),
                           (bgman["n_px"] if bgman else "")])
            # ROI + raw bundle: the label mask and the raw 16-bit crop(s) make this
            # measure self-contained and re-analysable forever, independent of any
            # choice made now. Sidecar JSON carries portable polygons + metadata.
            roi_npz = os.path.join(paired, base + "_roi.npz")
            npz_arrays = {"labels": label_map.astype(np.int32),
                          "fitc": np.ascontiguousarray(fl_crop)}
            if self.bf_raw is not None:
                npz_arrays["trans"] = np.ascontiguousarray(
                    self.bf_raw[y0:y0 + h, x0:x0 + w])
            np.savez_compressed(roi_npz, **npz_arrays)
            polys = label_map_to_polygons(label_map, len(local), x0, y0)
            roi_meta = {
                "schema_version": SCHEMA_VERSION, "tool_git_sha": sha,
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "condition": condition, "concentration_nM": concentration_nM,
                "replicate_id": replicate_id, "timepoint": timepoint,
                "date": acq_date, "well_id": well_id,
                "field_id": stem, "field_order": field_order, "blinded": blinded,
                "raw_fitc": self.source, "raw_fitc_sha256": raw_fitc_sha256,
                "raw_trans": getattr(self, "bf_source", None),
                "crop": {"x": x0, "y": y0, "w": w, "h": h},
                "registration": {"shift_x": reg_dx, "shift_y": reg_dy,
                                 "response": round(reg_resp, 4),
                                 "applied_to": "trans_label_map"},
                "exposure_ms": exposure, "gain": gain, "bit_depth": bit_depth,
                "sat_level": SAT_LEVEL, "black_display_at_acq": int(self.black),
                "segmentation": {
                    "method": cp_method, "cellpose_version": cp_version,
                    "model_type": cp_model, "resolved_diameter": cp_resolved_dia,
                    "flow_threshold": cp_flow,
                    "cellprob_threshold": cp_cellprob},
                "labels_npz": os.path.basename(roi_npz),
                "labels_dtype": "int32", "labels_shape": [h, w],
                # The regions themselves, not just the value they produced, so
                # the operator background can be re-derived or re-judged later.
                "manual_background": (
                    None if not bgman else
                    {**{k: v for k, v in bgman.items()},
                     "polygons_full": [[[round(px, 1), round(py, 1)]
                                        for px, py in verts]
                                       for verts in self._bg_polys]}),
                "cells": [
                    {"cell_id": cid, "x_full": lx + x0, "y_full": ly + y0,
                     "centroid_x": (None if cents.get(cid) is None
                                    else round(cents[cid][0], 1)),
                     "centroid_y": (None if cents.get(cid) is None
                                    else round(cents[cid][1], 1)),
                     "source": "manual" if m else "auto", "area_px": c["area"],
                     "polygon_full": polys.get(cid, [])}
                    for cid, ((lx, ly), c, m) in enumerate(
                        zip(local, per_cell, manual), start=1)]}
            with open(os.path.join(paired, base + "_roi.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(roi_meta, fh, indent=2)
            pm_tot = "" if not np.isfinite(tot_per_ms) else f"{tot_per_ms:.1f}"
            fitc_png = self._save_delineation_png(
                fl_crop, label_map, local, manual, nets, base, paired,
                "_fluor_delineation",
                f"Per-cell eGFP integrated net (n={len(local)}, "
                # "unscored" must not print as 0 here either -- the overlay is
                # the figure that gets read months later, out of context.
                f"positive={n_det if scored else 'unscored'}, "
                f"bg={bg_med:.0f}" + (f"/{bgman['bg_manual']:.0f}op" if bgman
                                      else "")
                + f", exp={exposure}ms"
                + (f", reg=+{reg_dx},{reg_dy}px" if (reg_dx or reg_dy) else "")
                + ")")
            bf_png = None
            if self.bf_raw is not None:
                bf_crop = bf_to_gray(self.bf_raw[y0:y0 + h, x0:x0 + w])
                bf_png = self._save_delineation_png(
                    bf_crop, label_map, local, manual, None, base, paired,
                    "_bf_delineation",
                    f"Brightfield delineation (cyan=hand-added, red=auto; "
                    f"n={len(local)})")
            summ = summarize_field_integrated(
                per_cell, manual, bg_med, exposure, tot_net, tot_per_ms, n_det)
            npos = ("unscored" if not scored else str(n_det))
            summary = (f"Measured {len(local)} cells "
                       f"({n_auto} auto + {n_man} hand-added), {npos} positive. "
                       f"bg={bg_med:.0f}; field total net="
                       f"{tot_net:.0f}" + (f" ({pm_tot}/ms)" if pm_tot else "")
                       + f"; median cell net={np.median(nets):.0f}. "
                       f"CSV+overlay -> {os.path.basename(fitc_png)}")
            if bgman:
                # Back-to-back read: the two backgrounds and the median cell
                # value each produces, so a divergence is visible immediately
                # rather than only after the CSVs are pooled.
                nl_auto = np.median([c["net_local"] for c in per_cell
                                     if np.isfinite(c["net_local"])])
                nl_man = np.median([c["net_local_manual"] for c in per_cell
                                    if np.isfinite(c["net_local_manual"])])
                summary += (f"  |  bg auto={bg_med:.0f} vs manual="
                            f"{bgman['bg_manual']:.0f} "
                            f"({bgman['n_regions']} regions, spread "
                            f"{bgman['region_spread']:.0f}); "
                            f"median net_local auto={nl_auto:.1f} vs manual="
                            f"{nl_man:.1f}")
            if dropped:
                summary += f"  ({dropped} marks outside field skipped)"
            self.statusBar().showMessage(summary)
            if getattr(self, "_show_dialogs", True):
                try:
                    QtWidgets.QMessageBox.information(
                        self, "Fluorescence measured",
                        summary.replace("; ", "\n"))
                except Exception:
                    pass
            return {"csv": csvp, "fitc_png": fitc_png, "bf_png": bf_png,
                    "roi_npz": roi_npz,
                    "roi_json": os.path.join(paired, base + "_roi.json"),
                    "bbox": [x0, y0, w, h], "field_total_net": tot_net,
                    "field_total_net_per_ms": tot_per_ms, "n_detectable": n_det,
                    "summary": summ}

        # ---------- interactive delineation ----------
        def start_delineate(self):
            """Build the editable label map for the current field and draw each
            cell's border in the view. Then the user corrects borders in place:
            right-click INSIDE a cell grows it outward, left-click OUTSIDE trims
            it (brush radius = the Brush spinbox). Measure reuses these edits."""
            if self.raw is None or not self.cell_points:
                self.statusBar().showMessage(
                    "Nothing to delineate — detect cells (and hand-add any "
                    "misses) first.")
                return
            x0, y0, w, h = self._measure_bbox()
            local, manual, dropped = self._local_manual(x0, y0, w, h)
            if not local:
                self.statusBar().showMessage(
                    "No marked cells fall inside the analysed field.")
                return
            label_map, _ = self._compute_label_map(x0, y0, w, h, local, manual)
            self._delin_labels = label_map
            self._delin_bbox = [x0, y0, w, h]
            self._delin_local = [list(p) for p in local]
            self._delin_manual = list(manual)
            self._delin_ncells = len(self.cell_points)
            # A rebuilt map renumbers cells, so any prior calls would land on the
            # wrong ones. Scoring restarts with the borders it was made against.
            self._delin_positive = set()
            self._delin_scored = False
            self._score_shift = (0, 0)
            self._redraw_delineation()
            self._update_score_label()
            # Leave count-edit first: unchecking it fires _mode_changed(), which
            # would otherwise restore the radio mode and clobber "delineate".
            self.c_count_edit.blockSignals(True)
            self.c_count_edit.setChecked(False)
            self.c_count_edit.blockSignals(False)
            # Show the delineation on the brightfield (where the borders live) and
            # enter delineate mode LAST so it is the active interaction.
            if self.bf_raw is not None:
                self.r_view_bright.setChecked(True)
            self.canvas.set_mode("delineate")
            msg = (f"Delineating {len(local)} cells. Right-click INSIDE a border "
                   f"to grow it, left-click OUTSIDE to trim. Then Measure.")
            if dropped:
                msg += f"  ({dropped} marks outside field ignored)"
            self.statusBar().showMessage(msg)

        def _clear_delin_items(self):
            for it in self._delin_items.values():
                safe_remove_item(self.canvas.scene_, it)
            self._delin_items = {}

        def _redraw_delineation(self):
            """Draw one contour path item per cell over the full-image scene."""
            self._clear_delin_items()
            if self._delin_labels is None:
                return
            # One pass over the label map yields every cell's bounding box, so
            # the per-cell loop below never rescans the whole field.
            slices = ndi.find_objects(self._delin_labels)
            for cid in range(1, self._delin_ncells + 1):
                sl = slices[cid - 1] if cid - 1 < len(slices) else None
                self._redraw_one_delin(cid, sl)

        def _delin_path(self, cid, sl=None):
            """QPainterPath of cell `cid`'s border(s) in full-image coordinates,
            or None if the cell has no pixels. `sl` is the cell's precomputed
            (row, col) bounding slice; pass it when redrawing many cells."""
            from skimage.measure import find_contours
            lm = self._delin_labels
            if lm is None:
                return None
            x0 = self._delin_bbox[0] + self._score_shift[0]
            y0 = self._delin_bbox[1] + self._score_shift[1]
            # Trace the contour on the cell's BOUNDING BOX, not the whole field.
            # find_contours costs scale with the array it walks, so tracing each
            # of ~100 cells across a full 1000x1000 crop made every Delineate
            # take seconds; a cell's box is a tiny fraction of that.
            if sl is None:
                mask = (lm == cid)
                box = ndi.find_objects(mask.astype(np.uint8))
                if not box or box[0] is None:
                    return None
                sl = box[0]
                sub = mask[sl]
            else:
                sub = (lm[sl] == cid)
            sy, sx = sl
            oy, ox = sy.start, sx.start
            padded = np.zeros((sub.shape[0] + 2, sub.shape[1] + 2), bool)
            padded[1:-1, 1:-1] = sub
            path = QtGui.QPainterPath()
            for cont in find_contours(padded.astype(float), 0.5):
                if len(cont) < 3:
                    continue
                pts = [(c - 1 + ox + x0, r - 1 + oy + y0) for r, c in cont]
                path.moveTo(float(pts[0][0]), float(pts[0][1]))
                for px, py in pts[1:]:
                    path.lineTo(float(px), float(py))
                path.closeSubpath()
            return path if not path.isEmpty() else None

        def _redraw_one_delin(self, cid, sl=None):
            """(Re)draw a single cell's contour, replacing any prior item."""
            old = self._delin_items.pop(cid, None)
            if old is not None:
                safe_remove_item(self.canvas.scene_, old)
            path = self._delin_path(cid, sl)
            if path is None:
                return
            manual = (0 <= cid - 1 < len(self._delin_manual)
                      and self._delin_manual[cid - 1])
            color = QtGui.QColor(0, 220, 220) if manual else QtGui.QColor(255, 70, 70)
            pen = QtGui.QPen(color)
            pen.setCosmetic(True)
            pen.setWidth(2)
            # Positivity is shown as a FILL, orthogonally to the outline colour,
            # so the auto/manual distinction stays readable while scoring.
            positive = cid in self._delin_positive
            brush = (QtGui.QBrush(QtGui.QColor(255, 214, 10, 70)) if positive
                     else QtGui.QBrush(Qt.NoBrush))
            if positive:
                pen = QtGui.QPen(QtGui.QColor(255, 214, 10))
                pen.setCosmetic(True)
                pen.setWidth(3)
            item = self.canvas.scene_.addPath(path, pen, brush)
            item.setZValue(50)
            self._delin_items[cid] = item

        def _delin_edit(self, xf, yf, expand):
            """Apply one brush edit at full-image (xf, yf). expand=True grows the
            cell under/near the click; expand=False trims the cell whose border the
            click is just outside of. Redraws only the affected cell."""
            if self._delin_labels is None:
                self.statusBar().showMessage("Click 'Delineate cells' first.")
                return
            # Editing works in the label map's own (unregistered) frame, so undo
            # the scoring-time display offset before the first brush stroke.
            if self._score_shift != (0, 0):
                self._score_shift = (0, 0)
                self._redraw_delineation()
            x0, y0, w, h = self._delin_bbox
            cx, cy = int(xf) - x0, int(yf) - y0
            if not (0 <= cx < w and 0 <= cy < h):
                return
            br = int(self.n_brush.value())
            cid = label_at_or_near(self._delin_labels, cx, cy,
                                   search_r=br + 2)
            if cid <= 0:
                self.statusBar().showMessage(
                    "No cell border near that click — click closer to a cell.")
                return
            if expand:
                paint_expand(self._delin_labels, cid, cx, cy, br)
            else:
                paint_remove(self._delin_labels, cid, cx, cy, br)
            self._redraw_one_delin(cid)

        # ---------- manual fluorescence scoring ----------
        def start_scoring(self):
            """Enter the scoring step: click each cell that is fluorescence-
            positive. Requires a live delineation, because the calls are keyed to
            that label map's cell ids — scoring a map that is about to be rebuilt
            would silently attach the calls to different cells."""
            if self._delin_labels is None:
                self.statusBar().showMessage(
                    "Delineate cells first — scoring is keyed to the delineated "
                    "cell borders.")
                return
            self._delin_scored = True
            # Show the borders where Measure will actually read them: on FITC,
            # after the same TRANS->FITC registration Measure applies.
            dy = dx = 0
            if self.bf_raw is not None and self.raw.shape == self.bf_raw.shape:
                dy, dx, _ = estimate_channel_shift(
                    self.raw, bf_to_gray(self.bf_raw))
            self._score_shift = (int(dx), int(dy))
            # Score on the FLUORESCENCE image: the operator is judging eGFP
            # signal, so showing the brightfield they delineated on would be the
            # wrong evidence for this decision.
            self.r_view_fluor.setChecked(True)
            self._redraw_delineation()
            self.canvas.set_mode("score")
            self._update_score_label()
            self.statusBar().showMessage(
                f"Scoring {self._delin_ncells} cells. LEFT-click a cell = "
                f"fluorescence POSITIVE, RIGHT-click = negative. Then Measure. "
                f"(borders registered onto FITC by {dx:+d},{dy:+d} px)")

        def _score_at(self, xf, yf, positive):
            """Set one cell's positive/negative call from a click at full-image
            (xf, yf)."""
            if self._delin_labels is None or self._delin_bbox is None:
                return
            x0, y0, w, h = self._delin_bbox
            cx = int(xf) - x0 - self._score_shift[0]
            cy = int(yf) - y0 - self._score_shift[1]
            if not (0 <= cx < w and 0 <= cy < h):
                return
            # Only a click INSIDE a cell scores it. Unlike the delineate brush
            # there is no search radius: a near-miss must not flip a neighbour.
            cid = int(self._delin_labels[cy, cx])
            if cid <= 0:
                self.statusBar().showMessage(
                    "Click inside a cell's border to score it.")
                return
            if positive:
                self._delin_positive.add(cid)
            else:
                self._delin_positive.discard(cid)
            self._redraw_one_delin(cid)
            self._update_score_label()

        def clear_scores(self):
            marked = sorted(self._delin_positive)
            self._delin_positive = set()
            for cid in marked:
                self._redraw_one_delin(cid)
            self._update_score_label()

        def _update_score_label(self):
            n = len(self._delin_positive)
            tot = self._delin_ncells
            pct = (100.0 * n / tot) if tot else 0.0
            self.lbl_score.setText(f"positive: {n} / {tot}  ({pct:.0f}%)")

        # ---------- operator-drawn background regions ----------
        def start_bg_regions(self):
            """Enter background-region mode: click out polygons over cell-free,
            debris-free areas that represent this field's background."""
            if self.raw is None:
                return
            # Background must be judged on the FITC pixels it will be subtracted
            # from, not on brightfield.
            self.r_view_fluor.setChecked(True)
            self.canvas.set_mode("bgpoly")
            self._update_bg_label()
            self.statusBar().showMessage(
                f"Draw {BG_REGIONS_TARGET} background regions: LEFT-click each "
                f"corner, then click the FIRST dot to close. Right-click undoes "
                f"a corner. Pick empty areas with no cells or debris.")

        def _bg_poly_click(self, x, y, snap_r):
            """One vertex click. Clicking within `snap_r` of the first vertex
            closes the region (>=3 vertices)."""
            if self._bg_cur and len(self._bg_cur) >= 3:
                fx, fy = self._bg_cur[0]
                if (x - fx) ** 2 + (y - fy) ** 2 <= snap_r * snap_r:
                    self._bg_polys.append(list(self._bg_cur))
                    self._bg_cur = []
                    self._redraw_bg_regions()
                    self._update_bg_label()
                    n = len(self._bg_polys)
                    self.statusBar().showMessage(
                        f"Background region {n} closed."
                        + ("" if n >= BG_REGIONS_TARGET else
                           f" {BG_REGIONS_TARGET - n} to go."))
                    return
            self._bg_cur.append((float(x), float(y)))
            self._redraw_bg_regions()
            self._update_bg_label()

        def _bg_poly_undo(self):
            """Right-click: take back the last vertex, or the last closed region
            once the in-progress one is empty."""
            if self._bg_cur:
                self._bg_cur.pop()
            elif self._bg_polys:
                self._bg_cur = list(self._bg_polys.pop())
                if self._bg_cur:
                    self._bg_cur.pop()
            self._redraw_bg_regions()
            self._update_bg_label()

        def _bg_poly_hover(self, x, y):
            if self._bg_cur:
                self._redraw_bg_regions(hover=(x, y))

        def clear_bg_regions(self):
            self._bg_polys, self._bg_cur = [], []
            self._redraw_bg_regions()
            self._update_bg_label()

        def _redraw_bg_regions(self, hover=None):
            for it in self._bg_items + self._bg_cur_items:
                safe_remove_item(self.canvas.scene_, it)
            self._bg_items, self._bg_cur_items = [], []
            pen = QtGui.QPen(QtGui.QColor(0, 190, 255))
            pen.setCosmetic(True)
            pen.setWidth(2)
            brush = QtGui.QBrush(QtGui.QColor(0, 190, 255, 55))
            for verts in self._bg_polys:
                poly = QtGui.QPolygonF([QtCore.QPointF(vx, vy)
                                        for vx, vy in verts])
                self._bg_items.append(
                    self.canvas.scene_.addPolygon(poly, pen, brush))
            if not self._bg_cur:
                return
            # In-progress region: open path to the cursor, plus a fat first dot
            # that is the click target for closing.
            dash = QtGui.QPen(QtGui.QColor(255, 255, 255))
            dash.setCosmetic(True)
            dash.setWidth(2)
            dash.setStyle(Qt.DashLine)
            pts = list(self._bg_cur) + ([hover] if hover else [])
            path = QtGui.QPainterPath(QtCore.QPointF(*pts[0]))
            for vx, vy in pts[1:]:
                path.lineTo(QtCore.QPointF(vx, vy))
            self._bg_cur_items.append(self.canvas.scene_.addPath(path, dash))
            fx, fy = self._bg_cur[0]
            r = 5.0 / max(abs(self.canvas.transform().m11()), 1e-6)
            dot = self.canvas.scene_.addEllipse(
                fx - r, fy - r, 2 * r, 2 * r, pen,
                QtGui.QBrush(QtGui.QColor(255, 255, 0)))
            self._bg_cur_items.append(dot)

        def _update_bg_label(self):
            n, pend = len(self._bg_polys), len(self._bg_cur)
            txt = f"background regions: {n} / {BG_REGIONS_TARGET}"
            if pend:
                txt += f"  (+{pend} pts drawing)"
            st = self._bg_manual_stats()
            if st:
                txt += (f"   median {st['bg_manual']:.0f} DN"
                        f"  spread {st['region_spread']:.0f}")
            self.lbl_bg.setText(txt)

        def _bg_manual_stats(self):
            """Manual background for the CURRENT image, or None if undrawn."""
            if self.raw is None or not self._bg_polys:
                return None
            return manual_background_stats(self.raw, self._bg_polys)

        def _on_delin_expand(self, xf, yf):
            self._delin_edit(xf, yf, expand=True)

        def _on_delin_remove(self, xf, yf):
            self._delin_edit(xf, yf, expand=False)

        def _invalidate_delineation(self):
            """Drop the editable map + overlays; the cell set or field changed."""
            self._clear_delin_items()
            self._delin_labels = None
            self._delin_bbox = None
            self._delin_local = None
            self._delin_manual = None
            self._delin_positive = set()
            self._delin_scored = False
            self._score_shift = (0, 0)
            self._delin_ncells = 0
            if self.canvas._mode == "delineate":
                self.canvas.set_mode("navigate")

        def _save_delineation_png(self, crop, label_map, local, manual, nets,
                                  base, out_dir, suffix, title):
            """Render a crop with each cell's delineation outline. If `nets` is
            given, outlines are colored by integrated net fluorescence (with a
            colorbar); otherwise red (auto) / cyan (hand-added). Cells with no
            delineated pixels get a small marker at their point."""
            import matplotlib.pyplot as plt
            from matplotlib import cm, colors as mcolors
            from skimage.measure import find_contours
            g = crop
            if g.ndim == 3:
                g = g[..., :3].mean(axis=2)
            lo, hi = np.percentile(g, [1.0, 99.5])
            disp = np.clip((g - lo) / (hi - lo + 1e-9), 0, 1)
            man = np.asarray(manual, dtype=bool)
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.imshow(disp, cmap="gray")
            sm = None
            if nets is not None and len(nets):
                finite = np.asarray(nets)[np.isfinite(nets)]
                vmin = float(finite.min()) if finite.size else 0.0
                vmax = float(finite.max()) if finite.size else 1.0
                if vmax <= vmin:
                    vmax = vmin + 1.0
                sm = cm.ScalarMappable(
                    norm=mcolors.Normalize(vmin=vmin, vmax=vmax), cmap="inferno")
            for i in range(1, len(local) + 1):
                mask = label_map == i
                if not mask.any():
                    lx, ly = local[i - 1]
                    ax.plot(lx, ly, "x", ms=5,
                            color="cyan" if man[i - 1] else "red")
                    continue
                if nets is not None:
                    col = (sm.to_rgba(nets[i - 1]) if np.isfinite(nets[i - 1])
                           else (0, 0, 0, 1))
                else:
                    col = "cyan" if man[i - 1] else "red"
                for cont in find_contours(mask.astype(float), 0.5):
                    ax.plot(cont[:, 1], cont[:, 0], color=col, linewidth=1.3)
            if sm is not None:
                sm.set_array([])
                fig.colorbar(sm, ax=ax, fraction=0.046,
                             label="integrated net eGFP (raw DN)")
            ax.set_title(title)
            ax.axis("off")
            fig.tight_layout()
            out = os.path.join(out_dir, base + suffix + ".png")
            fig.savefig(out, dpi=130, bbox_inches="tight")
            plt.close(fig)
            return out

        # ---------- batch series ----------
        def _build_menu(self):
            tb = self.addToolBar("Series")
            tb.setMovable(False)

            def _act(text, slot):
                a = QtWidgets.QAction(text, self)
                a.triggered.connect(slot)
                tb.addAction(a)
                return a

            self.act_series_start = _act("Start series…", self.start_series)
            self.lbl_series = QtWidgets.QLabel("   (no series)   ")
            tb.addWidget(self.lbl_series)
            self.act_series_confirm = _act("Confirm field & QC →",
                                           self.series_confirm_field)
            self.act_series_skip = _act("Skip field", self.series_skip)
            self.act_series_end = _act("End series", self.series_end)
            for a in (self.act_series_confirm, self.act_series_skip,
                      self.act_series_end):
                a.setEnabled(False)
            tb.addSeparator()
            # Browse-to-analyze flow: pick one well image, curate 3 dispersed
            # sub-fields, write results beside the images, auto-advance the series.
            self.act_img_start = _act("Analyze image…", self.start_image_analysis)
            self.lbl_imgflow = QtWidgets.QLabel("      ")
            tb.addWidget(self.lbl_imgflow)
            self.act_img_confirm = _act("Confirm sub-field →",
                                        self.imgflow_confirm_subfield)
            self.act_img_skip = _act("Skip sub-field", self.imgflow_skip_subfield)
            self.act_img_end = _act("Stop analysis", self.imgflow_end)
            for a in (self.act_img_confirm, self.act_img_skip, self.act_img_end):
                a.setEnabled(False)

        def start_series(self):
            # Auto-find experiment folders under BASE_DIR (dirs that actually
            # contain '<condition>_<index>' field subfolders), so the user picks
            # from a list instead of blindly browsing a directory tree.
            candidates = []
            for name in sorted(os.listdir(BASE_DIR)):
                p = os.path.join(BASE_DIR, name)
                if os.path.isdir(p) and discover_conditions(p):
                    n = sum(len(v) for v in discover_conditions(p).values())
                    candidates.append((f"{name}   ({n} fields)", p))
            exp = None
            if candidates:
                labels = [c[0] for c in candidates] + ["Browse for another folder…"]
                choice, ok = QtWidgets.QInputDialog.getItem(
                    self, "Choose experiment folder",
                    "Experiment folders found next to the tool:",
                    labels, 0, False)
                if not ok:
                    return
                if choice != labels[-1]:
                    exp = dict((c[0], c[1]) for c in candidates)[choice]
            if exp is None:
                exp = QtWidgets.QFileDialog.getExistingDirectory(
                    self, "Choose the experiment folder (holds field subfolders)",
                    BASE_DIR)
            if not exp:
                return
            conds = discover_conditions(exp)
            if not conds:
                QtWidgets.QMessageBox.warning(
                    self, "No fields",
                    "No '<condition>_<index>' field folders found here.")
                return
            cond, ok = QtWidgets.QInputDialog.getItem(
                self, "Condition", "Loop which condition?",
                sorted(conds), 0, False)
            if not ok:
                return
            size, ok = QtWidgets.QInputDialog.getInt(
                self, "Sub-field size",
                "Conserved sub-field size (px) for this series:",
                512, 64, 4096, 32)
            if not ok:
                return
            # Fresh random seed every run so crop placement differs each time;
            # still editable/shown so a run can be reproduced by re-entering it.
            default_seed = int(np.random.default_rng().integers(0, 100000))
            seed, ok = QtWidgets.QInputDialog.getInt(
                self, "Seed",
                "Random seed for crop placement (auto-randomised each run; "
                "note it to reproduce this exact sampling):",
                default_seed, 0, 99999, 1)
            if not ok:
                return
            exposure, ok = QtWidgets.QInputDialog.getInt(
                self, "FITC exposure",
                "Fluorescence-channel exposure for this series (ms, 0 = no "
                "per-ms normalisation):", int(self.exposure_ms), 0, 1000, 1)
            if not ok:
                return
            self.exposure_ms = int(exposure)
            self.n_exposure.blockSignals(True)
            self.n_exposure.setValue(int(exposure))
            self.n_exposure.blockSignals(False)
            master = os.path.join(OUT_DIR, "auto_count", "series")
            os.makedirs(master, exist_ok=True)
            self._series = {
                "exp": exp, "condition": cond, "fields": conds[cond],
                "size": int(size), "seed": int(seed), "exposure": int(exposure),
                "idx": 0, "csv": os.path.join(master, f"{cond}_series.csv"),
                "results": []}
            self._series_init_csv()
            for a in (self.act_series_confirm, self.act_series_skip,
                      self.act_series_end):
                a.setEnabled(True)
            self.act_series_start.setEnabled(False)
            self._series_load_current()

        def _series_load_current(self):
            s = self._series
            if s is None:
                return
            if s["idx"] >= len(s["fields"]):
                self._series_finish()
                return
            field = s["fields"][s["idx"]]
            ch = field_channel_paths(s["exp"], field)
            if not ch.get("fitc") or not ch.get("trans"):
                self.statusBar().showMessage(
                    f"Field {field}: missing fitc/trans TIFF — skipping.")
                s["idx"] += 1
                self._series_load_current()
                return
            self.open_tiff(ch["fitc"])
            self.load_brightfield(ch["trans"], auto=True)
            self.accept_levels()
            # same field by construction of the folder → confirm the pair
            self.bf_confirmed = True
            self.c_bf_confirm.blockSignals(True)
            self.c_bf_confirm.setChecked(True)
            self.c_bf_confirm.blockSignals(False)
            self._update_count_enabled()
            # force sub-field mode at the conserved size, then place the seeded crop
            self.cmb_field.setCurrentIndex(1)
            self.n_field_size.setValue(int(s["size"]))
            x0, y0, side = series_field_origin(
                self.raw.shape, s["size"], s["seed"], s["idx"])
            self._pending_field = (x0, y0, side)
            self._draw_field_rect([x0, y0, side, side])
            self.detect_cells()             # Cellpose pre-marks cells on the crop
            self.c_count_edit.setChecked(True)   # open hand-correction mode
            self.r_view_fluor.setChecked(True)   # show FITC so levels can be set
            self.lbl_series.setText(
                f"   {s['condition']}  field {s['idx'] + 1}/{len(s['fields'])}: "
                f"{field}  (exp {s.get('exposure', self.exposure_ms)}ms)   ")
            self.statusBar().showMessage(
                "Correct markers (left-click add / right-click remove), then "
                "'Delineate cells' and 'Score positives' to call which cells are "
                "fluorescence-positive. Then 'Confirm field & QC'.")

        def series_confirm_field(self):
            if self._series is None:
                return
            if self.c_count_edit.isChecked():
                self.c_count_edit.setChecked(False)   # finalize the point set
            prev = getattr(self, "_show_dialogs", True)
            self._show_dialogs = False        # suppress the standalone info box
            res = self.measure_fluorescence()
            self._show_dialogs = prev
            if not res:
                self.statusBar().showMessage(
                    "Mark at least one cell before confirming.")
                return
            s = self._series
            field = s["fields"][s["idx"]]
            su = res["summary"]
            stats = (
                f"{s['condition']}   field {s['idx'] + 1}/{len(s['fields'])}: "
                f"{field}\ncrop x{res['bbox'][0]} y{res['bbox'][1]} "
                f"{res['bbox'][2]}px\n"
                f"cells: {su['n_total']}  (auto {su['n_auto']} + manual "
                f"{su['n_manual']})   positive: "
                f"{su['n_detectable'] if su['positive_call'] == 'manual' else 'not scored'}\n"
                f"{bg_qc_lines(su)}\n"
                f"exposure: {su['exposure_ms']:.0f} ms\n"
                f"field total net: {su['field_total_net']:.0f} DN   "
                f"({su['field_total_net_per_ms']:.1f} DN/ms)\n"
                f"per-cell net median: {su['cell_net_median']:.0f}   "
                f"mean: {su['cell_net_mean']:.0f}")
            if not prev:
                code = QcDialog.ACCEPT           # headless/testing: auto-accept
            else:
                dlg = QcDialog(
                    f"QC — field {s['idx'] + 1}/{len(s['fields'])}",
                    res["bf_png"], res["fitc_png"], stats, self)
                code = dlg.exec_()
                # A parented dialog outlives exec_(); without this every field
                # leaks its two full-size QC pixmaps for the whole session.
                dlg.deleteLater()
            if code == QcDialog.REDO:
                self._series_load_current()      # rerun the same field
                return
            if code == QcDialog.ACCEPT:
                self._series_append_row(field, res)
                self.statusBar().showMessage(
                    f"Saved {field}: {su['n_total']} cells "
                    f"({su['n_detectable'] if su['positive_call'] == 'manual' else 'unscored'}"
                    f" positive), field total net "
                    f"{su['field_total_net']:.0f} DN.")
            s["idx"] += 1
            self._series_load_current()

        def series_skip(self):
            if self._series is None:
                return
            self._series["idx"] += 1
            self._series_load_current()

        def series_end(self):
            if self._series is not None:
                self._series_finish(aborted=True)

        def _series_finish(self, aborted=False):
            s = self._series
            n = len(s["results"]) if s else 0
            csv_path = s["csv"] if s else ""
            self._series = None
            for a in (self.act_series_confirm, self.act_series_skip,
                      self.act_series_end):
                a.setEnabled(False)
            self.act_series_start.setEnabled(True)
            self.lbl_series.setText("   (no series)   ")
            msg = (f"Series {'ended early' if aborted else 'complete'}: "
                   f"{n} fields saved → {os.path.basename(csv_path)}")
            self.statusBar().showMessage(msg)
            if getattr(self, "_show_dialogs", True):
                try:
                    QtWidgets.QMessageBox.information(self, "Series done", msg)
                except Exception:
                    pass

        SERIES_HEADER = ["condition", "field", "idx", "x0", "y0", "size",
                         "n_total", "n_auto", "n_manual", "manual_frac",
                         "n_detectable", "positive_call",
                         "bg_median", "bg_manual", "net_local_median",
                         "net_local_manual_median",
                         "exposure_ms", "field_total_net",
                         "field_total_net_per_ms", "cell_net_median",
                         "cell_net_mean", "per_cell_csv", "created"]

        def _series_init_csv(self):
            s = self._series
            import csv
            if os.path.exists(s["csv"]):
                with open(s["csv"], newline="", encoding="utf-8") as fh:
                    old = next(csv.reader(fh), [])
                if old == self.SERIES_HEADER:
                    return                # append into an existing run's CSV
                # An older file has fewer columns; appending wide rows into it
                # would silently shift every value right of the new ones. Start a
                # sibling instead of rewriting or corrupting the operator's data.
                stem, ext = os.path.splitext(s["csv"])
                s["csv"] = f"{stem}_bg{ext}"
                if os.path.exists(s["csv"]):
                    return
            with open(s["csv"], "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(self.SERIES_HEADER)

        def _series_append_row(self, field, res):
            s = self._series
            su = res["summary"]
            bx = res["bbox"]
            import csv
            row = [s["condition"], field, s["idx"], bx[0], bx[1], bx[2],
                   su["n_total"], su["n_auto"], su["n_manual"],
                   round(su["manual_frac"], 4),
                   su["n_detectable"], su["positive_call"],
                   f"{su['bg_median']:.2f}",
                   # blank, not 0, when no operator regions were drawn
                   "" if su["bg_manual"] is None else f"{su['bg_manual']:.2f}",
                   ("" if su["net_local_median"] is None
                    else f"{su['net_local_median']:.3f}"),
                   ("" if su["net_local_manual_median"] is None
                    else f"{su['net_local_manual_median']:.3f}"),
                   f"{su['exposure_ms']:.0f}", f"{su['field_total_net']:.2f}",
                   f"{su['field_total_net_per_ms']:.4f}",
                   f"{su['cell_net_median']:.2f}", f"{su['cell_net_mean']:.2f}",
                   os.path.basename(res["csv"]),
                   datetime.datetime.now().isoformat(timespec="seconds")]
            assert len(row) == len(self.SERIES_HEADER), "series row/header drift"
            with open(s["csv"], "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(row)
            s["results"].append(row)

        # ---------- browse-to-analyze one image (3 dispersed sub-fields) --------
        def start_image_analysis(self):
            """Browse for one well image, then curate 3 dispersed sub-fields on
            it. Results land in a 'ChromeCut_analysis/<rid>' folder beside the
            image; the app then auto-advances through the named series (same
            condition prefix, next field index) or offers to browse again."""
            if self._series is not None:
                self.statusBar().showMessage(
                    "Finish the folder series before starting image analysis.")
                return
            src = getattr(self, "source", None)
            start_dir = os.path.dirname(src["path"]) if src else BASE_DIR
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Choose a FITC image to analyze", start_dir,
                "TIFF (*.tif *.tiff)")
            if not path:
                return
            size, ok = QtWidgets.QInputDialog.getInt(
                self, "Sub-field size",
                "Conserved sub-field size (px) sampled on each image:",
                512, 64, 4096, 32)
            if not ok:
                return
            size = self._imgflow_check_size(path, size, 3)
            if size is None:
                return
            seed = int(np.random.default_rng().integers(0, 2 ** 31 - 1))
            members = flat_series_members(path)
            norm = lambda p: os.path.normcase(os.path.abspath(p))
            names = [norm(m) for m in members]
            if norm(path) not in names:
                members = [path] + members
                names = [norm(m) for m in members]
            self._imgflow = {
                "members": members, "member_idx": names.index(norm(path)),
                "n_sub": 3, "size": int(size), "seed": int(seed),
                "sub_idx": 0, "origins": [], "sub_results": [],
                "rid": None, "out_dir": None, "cp_meta": {}, "seg_channel": None}
            for a in (self.act_img_confirm, self.act_img_skip, self.act_img_end):
                a.setEnabled(True)
            self.act_img_start.setEnabled(False)
            self.act_series_start.setEnabled(False)
            self._imgflow_load_image()

        def _imgflow_check_size(self, path, size, n_sub):
            """Refuse to start a run whose sub-field size cannot seat n_sub
            non-overlapping origins: the old behaviour silently finished each
            image short (2 of 3) with no warning anywhere in the outputs.
            Returns the size to use, or None to abort."""
            try:
                shape = tifffile.imread(path).shape
            except Exception:
                return size
            cap = subfield_capacity(shape, size, n_sub)
            if cap >= n_sub:
                return size
            best = max_subfield_size(shape, n_sub)
            if not getattr(self, "_show_dialogs", True):
                return best or size
            msg = (f"A {size}px sub-field only fits {cap} of {n_sub} "
                   f"non-overlapping positions in these {shape[1]}x{shape[0]}px "
                   f"images, so every image would finish short.\n\n")
            if best:
                msg += f"Largest size that fits all {n_sub} is {best}px."
                btn = QtWidgets.QMessageBox.question(
                    self, "Sub-field too large", msg + f"\n\nUse {best}px?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
                    | QtWidgets.QMessageBox.Cancel)
                if btn == QtWidgets.QMessageBox.Cancel:
                    return None
                return best if btn == QtWidgets.QMessageBox.Yes else size
            QtWidgets.QMessageBox.warning(self, "Sub-field too large", msg)
            return size

        def _imgflow_load_image(self):
            fl = self._imgflow
            if fl is None:
                return
            if fl["member_idx"] >= len(fl["members"]):
                self._imgflow_prompt_next()
                return
            path = fl["members"][fl["member_idx"]]
            if not os.path.exists(path):
                fl["member_idx"] += 1
                self._imgflow_load_image()
                return
            self.open_tiff(path)                 # also reads EXIF exposure/gain
            stem = os.path.splitext(os.path.basename(path))[0]
            cand = _re.sub(r"_fitc(\.tiff?)$", r"_trans\1", path, flags=_re.I)
            if cand != path and os.path.exists(cand):
                self.load_brightfield(cand, auto=True)
                fl["seg_channel"] = "trans"
            else:
                self.load_brightfield(path, auto=True)   # segment on FITC itself
                fl["seg_channel"] = "fitc_fallback"
            self.accept_levels()
            self.bf_confirmed = True
            self.c_bf_confirm.blockSignals(True)
            self.c_bf_confirm.setChecked(True)
            self.c_bf_confirm.blockSignals(False)
            self._update_count_enabled()
            base = _re.sub(r"_(fitc|trans|gfp|egfp|dapi|txred|cy5|bf|phase)$", "",
                           stem, flags=_re.I)
            rid = _re.sub(r"[^A-Za-z0-9._=,+-]+", "_", base)
            fl["rid"] = rid
            fl["out_dir"] = analysis_out_dir(path, rid)
            os.makedirs(fl["out_dir"], exist_ok=True)
            self._out_override = fl["out_dir"]
            fl["origins"] = self._imgflow_origins(self.raw.shape, fl)
            fl["sub_idx"] = 0
            fl["sub_results"] = []
            fl["cp_meta"] = {}
            if not fl["origins"]:
                self.statusBar().showMessage(
                    f"{rid}: image too small for a {fl['size']}px sub-field — "
                    "skipping.")
                fl["member_idx"] += 1
                self._imgflow_load_image()
                return
            self._imgflow_load_subfield()

        def _imgflow_origins(self, shape, fl):
            """3 dispersed, non-overlapping sub-field origins via the stratified
            3x3 grid (same procedure as the automated sampler), so the interactive
            replicate covers the well instead of clustering."""
            rng = np.random.default_rng([int(fl["seed"]), int(fl["member_idx"])])
            return place_origins(shape, fl["size"], fl["n_sub"], rng)

        def _imgflow_load_subfield(self):
            fl = self._imgflow
            if fl is None:
                return
            # Drive the loop by how many origins were actually placed, NOT the
            # requested n_sub: a large sub-field size may not fit 3x in the grid,
            # so origins can be shorter. Indexing past it used to raise a silent
            # IndexError inside the Qt slot, freezing the view on the current
            # sub-field. When we run out of origins the image is done.
            n_avail = len(fl["origins"])
            if fl["sub_idx"] >= n_avail:
                self._imgflow_finish_image()
                return
            x0, y0, side = fl["origins"][fl["sub_idx"]]
            self.cmb_field.setCurrentIndex(1)     # sub-field mode
            self.n_field_size.setValue(int(side))
            self._pending_field = (x0, y0, side)
            self._draw_field_rect([x0, y0, side, side])
            self.detect_cells()
            self.c_count_edit.setChecked(True)
            self.r_view_fluor.setChecked(True)
            if not fl.get("cp_meta") and getattr(self, "_cp_meta", None):
                fl["cp_meta"] = dict(self._cp_meta)
            self.lbl_imgflow.setText(
                f"   {fl['rid']}  sub-field {fl['sub_idx'] + 1}/{n_avail}  "
                f"(image {fl['member_idx'] + 1}/{len(fl['members'])}, "
                f"exp {self.exposure_ms}ms)   ")
            self.statusBar().showMessage(
                "Correct markers (left-click add / right-click remove), then "
                "'Delineate cells' and 'Score positives', then 'Confirm "
                "sub-field'.")

        def imgflow_confirm_subfield(self):
            fl = self._imgflow
            if fl is None:
                return
            if self.c_count_edit.isChecked():
                self.c_count_edit.setChecked(False)
            prev = getattr(self, "_show_dialogs", True)
            self._show_dialogs = False
            res = self.measure_fluorescence()
            self._show_dialogs = prev
            if not res:
                self.statusBar().showMessage(
                    "Mark at least one cell before confirming.")
                return
            su = res["summary"]
            stats = (
                f"{fl['rid']}   sub-field {fl['sub_idx'] + 1}/{fl['n_sub']}\n"
                f"crop x{res['bbox'][0]} y{res['bbox'][1]} {res['bbox'][2]}px\n"
                f"cells: {su['n_total']}  (auto {su['n_auto']} + manual "
                f"{su['n_manual']})   positive: "
                f"{su['n_detectable'] if su['positive_call'] == 'manual' else 'not scored'}\n"
                f"{bg_qc_lines(su)}\n"
                f"exposure: {su['exposure_ms']:.0f} ms   gain: {self._gain}\n"
                f"field total net: {su['field_total_net']:.0f} DN   "
                f"per-cell net mean: {su['cell_net_mean']:.0f}")
            if not prev:
                code = QcDialog.ACCEPT
            else:
                dlg = QcDialog(
                    f"QC — sub-field {fl['sub_idx'] + 1}/{fl['n_sub']}",
                    res["bf_png"], res["fitc_png"], stats, self)
                code = dlg.exec_()
                dlg.deleteLater()
            if code == QcDialog.REDO:
                self._imgflow_load_subfield()
                return
            if code == QcDialog.ACCEPT:
                fl["sub_results"].append(
                    {"res": res, "origin": fl["origins"][fl["sub_idx"]]})
            fl["sub_idx"] += 1
            # _imgflow_load_subfield advances to the next origin, or finishes the
            # image when the placed origins are exhausted (single source of truth).
            self._imgflow_load_subfield()

        def imgflow_skip_subfield(self):
            fl = self._imgflow
            if fl is None:
                return
            fl["sub_idx"] += 1
            self._imgflow_load_subfield()

        def imgflow_end(self):
            self._out_override = None
            self._imgflow = None
            for a in (self.act_img_confirm, self.act_img_skip, self.act_img_end):
                a.setEnabled(False)
            self.act_img_start.setEnabled(True)
            self.act_series_start.setEnabled(True)
            self.lbl_imgflow.setText("      ")
            self.statusBar().showMessage("Image analysis stopped.")

        def _imgflow_finish_image(self):
            fl = self._imgflow
            if fl is None:
                return
            self._imgflow_write_outputs(fl)
            n = len(fl["sub_results"])
            self.statusBar().showMessage(
                f"{fl['rid']}: {n}/{fl['n_sub']} sub-fields saved -> "
                f"{fl['out_dir']}")
            fl["member_idx"] += 1
            if fl["member_idx"] >= len(fl["members"]):
                self._imgflow_prompt_next()
                return
            nxt = os.path.basename(fl["members"][fl["member_idx"]])
            if getattr(self, "_show_dialogs", True):
                short = ("" if n >= fl["n_sub"] else
                         f"\n\nNOTE: only {n} of {fl['n_sub']} sub-fields were "
                         f"saved for this image.")
                btn = QtWidgets.QMessageBox.question(
                    self, "Image complete",
                    f"Saved {n}/{fl['n_sub']} sub-fields for '{fl['rid']}'."
                    f"{short}\n\nMove on to '{nxt}'?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
                if btn != QtWidgets.QMessageBox.Yes:
                    self.imgflow_end()
                    return
            self._imgflow_load_image()

        def _imgflow_prompt_next(self):
            fl = self._imgflow
            done_rid = fl["rid"] if fl else ""
            if getattr(self, "_show_dialogs", True):
                btn = QtWidgets.QMessageBox.question(
                    self, "Series complete",
                    f"Finished the '{done_rid}' series.\n\n"
                    "Browse for another image to analyze?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
                if btn == QtWidgets.QMessageBox.Yes:
                    self.imgflow_end()
                    self.start_image_analysis()
                    return
            self.imgflow_end()

        def _imgflow_write_outputs(self, fl):
            """Roll up one image's curated sub-fields into files beside the data:
            subfields_<rid>.csv (a row per sub-field) and summary_<rid>.json (the
            pooled across-sub-field stats + the EXIF acquisition settings). The
            per-cell CSVs / ROI bundles already went into this folder via the
            _out_override that measure_fluorescence honoured."""
            import csv
            rid, out_dir = fl["rid"], fl["out_dir"]
            subs = fl["sub_results"]
            subs_path = os.path.join(out_dir, f"subfields_{rid}.csv")
            with open(subs_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["replicate_id", "subfield_index", "x0", "y0", "size",
                            "n_total", "n_auto", "n_manual", "manual_frac",
                            "n_detectable", "positive_call",
                            "bg_median", "exposure_ms", "gain",
                            "field_total_net", "field_total_net_per_ms",
                            "cell_net_median", "cell_net_mean", "per_cell_csv"])
                for i, sr in enumerate(subs, start=1):
                    su = sr["res"]["summary"]
                    ox, oy, osz = sr["origin"]
                    w.writerow([rid, i, ox, oy, osz, su["n_total"], su["n_auto"],
                                su["n_manual"], round(su["manual_frac"], 4),
                                su["n_detectable"], su["positive_call"],
                                f"{su['bg_median']:.2f}",
                                f"{su['exposure_ms']:.0f}", self._gain,
                                f"{su['field_total_net']:.2f}",
                                f"{su['field_total_net_per_ms']:.4f}",
                                f"{su['cell_net_median']:.2f}",
                                f"{su['cell_net_mean']:.2f}",
                                os.path.basename(sr["res"]["csv"])])
            means = np.array([sr["res"]["summary"]["cell_net_mean"]
                              for sr in subs], float)
            total_cells = int(sum(sr["res"]["summary"]["n_total"] for sr in subs))
            k = int(means.size)
            rep_mean = float(means.mean()) if k else float("nan")
            rep_sd = float(means.std(ddof=1)) if k > 1 else float("nan")
            rep_cv = (float(rep_sd / rep_mean)
                      if (k > 1 and rep_mean) else float("nan"))
            path = fl["members"][fl["member_idx"]]
            fmeta = parse_field_metadata(
                os.path.splitext(os.path.basename(path))[0])
            md = getattr(self, "_acq_metadata", {}) or {}
            summary = {
                "replicate_id": rid, "condition": fmeta.get("condition"),
                "concentration_nM": fmeta.get("concentration_nM"),
                "well_id": fmeta.get("well_id"),
                "date": datetime.date.today().isoformat(),
                "segmentation_channel": fl.get("seg_channel"),
                "n_subfields_requested": fl["n_sub"],
                "n_subfields_accepted": k, "total_cells": total_cells,
                "cells_per_subfield": [sr["res"]["summary"]["n_total"]
                                       for sr in subs],
                "cell_net_mean_per_subfield": [round(float(m), 3)
                                               for m in means.tolist()],
                # Operator's fluorescence-positive calls. None for a sub-field
                # that was never scored, so a missing call stays distinguishable
                # from a scored zero when these are summed downstream.
                "positives_per_subfield": [sr["res"]["summary"]["n_detectable"]
                                           for sr in subs],
                # Back-to-back background read, kept per sub-field rather than
                # averaged: the whole point of carrying both is to see where and
                # by how much they diverge. Manual entries are null where no
                # regions were drawn, never 0.
                "bg_auto_per_subfield": [
                    round(sr["res"]["summary"]["bg_median"], 2) for sr in subs],
                "bg_manual_per_subfield": [
                    (None if sr["res"]["summary"]["bg_manual"] is None
                     else round(sr["res"]["summary"]["bg_manual"], 2))
                    for sr in subs],
                "net_local_median_per_subfield": [
                    (None if sr["res"]["summary"]["net_local_median"] is None
                     else round(sr["res"]["summary"]["net_local_median"], 3))
                    for sr in subs],
                "net_local_manual_median_per_subfield": [
                    (None if sr["res"]["summary"]["net_local_manual_median"]
                     is None else
                     round(sr["res"]["summary"]["net_local_manual_median"], 3))
                    for sr in subs],
                "replicate_mean": rep_mean,
                "replicate_sd_between_subfields": rep_sd,
                "replicate_cv_between_subfields": rep_cv,
                "acquisition": {
                    "exposure_ms": md.get("exposure_ms"), "gain": md.get("gain"),
                    "led_intensity": md.get("led_intensity"),
                    "channel": md.get("channel"),
                    "pixel_size_um": md.get("pixel_size_um"),
                    "source": "image_exif"},
                "cellpose": fl.get("cp_meta", {}), "sub_field_size": fl["size"],
                "sampling_grid": "3x3", "rng_seed": fl["seed"],
                "schema_version": SUBFIELD_SCHEMA_VERSION,
                "tool_git_sha": tool_git_sha()}
            with open(os.path.join(out_dir, f"summary_{rid}.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)

        def accept_levels(self):
            if self.raw is None:
                return
            self._apply_levels()
            self.levels_accepted = True
            self.mode_box.setEnabled(True)
            self.roi_box.setEnabled(True)
            self.punc_box.setEnabled(True)
            seed_def = int(np.clip(np.percentile(self.raw, 99), 1, SAT_LEVEL))
            for w in (self.s_seedint, self.n_seedint):
                w.blockSignals(True)
                w.setValue(seed_def)
                w.blockSignals(False)
            self.r_auto.setChecked(True)
            self.statusBar().showMessage(
                f"Levels accepted (black={self.black} white={self.white} "
                f"gamma={self.gamma:.2f}). Auto-select on — click a cell.")

        # ---------- mode ----------
        def _mode_changed(self):
            if self.r_nav.isChecked():
                self.canvas.set_mode("navigate")
            elif self.r_ellipse.isChecked():
                self.canvas.set_mode("ellipse")
            elif self.r_auto.isChecked():
                self.canvas.set_mode("auto")

        # ---------- tiles ----------
        def gen_tiles(self):
            if self.raw is None:
                return
            boxes, side = generate_tiles(
                self.raw.shape, self.n_k.value(), self.n_seed.value())
            self.tiles = {"seed": int(self.n_seed.value()), "K": int(self.n_k.value()),
                          "box_side": side, "boxes": boxes}
            self.c_show.setChecked(True)
            self._refresh_tiles()

        def clear_tiles(self):
            self.tiles = {"seed": int(self.n_seed.value()), "K": int(self.n_k.value()),
                          "box_side": 0, "boxes": []}
            self._refresh_tiles()

        def _refresh_tiles(self):
            for it in self.tile_items:
                safe_remove_item(self.canvas.scene_, it)
            self.tile_items = []
            if not self.c_show.isChecked():
                return
            pen = QtGui.QPen(QtGui.QColor(80, 160, 255), 0, Qt.DashLine)
            for (x, y, w, h) in self.tiles["boxes"]:
                it = self.canvas.scene_.addRect(x, y, w, h, pen)
                it.setZValue(5)
                self.tile_items.append(it)

        # ---------- ROI lifecycle ----------
        def _commit_roi(self, pts):
            """Build an ROI dict from vertices, push it onto the undo stack, and
            return its id. Honours a pending re-select target if set."""
            ctr = polygon_centroid(pts)
            if self.retrace_id is not None:
                rid = self.retrace_id
                self.retrace_id = None
            else:
                rid = self.next_id
                self.next_id += 1
            roi = {"id": rid, "vertices": [list(p) for p in pts], "centroid": ctr,
                   "area_px": polygon_area(pts), "flag": None, "notes": "",
                   "mode": tile_of_centroid(ctr, self.tiles["boxes"]),
                   "timestamp": datetime.datetime.now().isoformat(timespec="seconds")}
            self.undo.push(AddRoiCommand(self, roi))
            return rid

        def _on_trace(self, pts):
            rid = self._commit_roi(pts)
            self._select_only(rid)
            self.detect_selected()

        def _path_from_verts(self, verts):
            path = QtGui.QPainterPath(QtCore.QPointF(verts[0][0], verts[0][1]))
            for p in verts[1:]:
                path.lineTo(p[0], p[1])
            path.closeSubpath()
            return path

        def _on_auto_press(self, x, y):
            """Left-press in auto-select: outline the clicked cell and show it as
            a live preview. Holding and dragging then reshapes it (see
            _on_auto_drag); the release commits it (see _on_auto_release).

            Pressing INSIDE the ROI just committed by auto-select continues
            sculpting that SAME ROI (drag out to grow a side, drag in to relax
            it) rather than stacking a new overlapping outline."""
            self._auto_expand = None
            self._clear_auto_preview()
            if self.raw is None:
                return
            hit = self._roi_at(x, y)
            if hit is not None and hit["id"] == self._last_auto_id:
                # Re-sculpt the existing auto ROI in place. Anchor on the PRESS
                # point (not the centroid): after an asymmetric grow the centroid
                # drifts toward the bulge, which would make "drag +x" ambiguous.
                base = [list(p) for p in hit["vertices"]]
                self._auto_expand = {"cx": float(x), "cy": float(y),
                                     "base": base, "current": base,
                                     "edit_rid": hit["id"]}
                items = self.roi_items.get(hit["id"])
                if items:
                    items["poly"].setVisible(False)  # avoid double outline while dragging
                self._auto_preview_item = self.canvas.scene_.addPath(
                    self._path_from_verts(base), self.canvas._sel_pen())
                self._auto_preview_item.setBrush(self.canvas._sel_brush())
                self._auto_preview_item.setZValue(30)
                self.statusBar().showMessage(
                    f"Auto-select ROI #{hit['id']}: drag toward any border to "
                    "grow that side (area only enlarges), then release.")
                return
            verts = auto_outline(
                self.raw, x, y,
                max_radius=int(self.n_ar_rad.value()),
                sensitivity=float(self.n_ar_sens.value()),
                close_px=int(self.n_ar_close.value()),
                convex=self.c_ar_convex.isChecked())
            if verts is None or len(verts) < 3:
                self.statusBar().showMessage(
                    "Auto-select: no cell found here — click the brighter core, "
                    "lower Sensitivity, or raise Max radius.")
                return
            self._auto_expand = {"cx": float(x), "cy": float(y),
                                 "base": verts, "current": verts,
                                 "edit_rid": None}
            self._auto_preview_item = self.canvas.scene_.addPath(
                self._path_from_verts(verts), self.canvas._sel_pen())
            self._auto_preview_item.setBrush(self.canvas._sel_brush())
            self._auto_preview_item.setZValue(30)
            self.statusBar().showMessage(
                "Auto-select: drag toward a border to expand that side, "
                "then release to keep the outline.")

        def _on_auto_drag(self, x, y):
            if not self._auto_expand or self._auto_preview_item is None:
                return
            ex = self._auto_expand
            cx, cy = ex["cx"], ex["cy"]
            if abs(x - cx) < 2 and abs(y - cy) < 2:
                return  # too close to the anchor to define a direction; hold shape
            cand = expand_outline(
                ex["base"], cx, cy, float(x), float(y),
                close_px=int(self.n_ar_close.value()),
                max_radius=int(self.n_ar_rad.value()))
            # Ratchet: while the button is held the area only ever GROWS. Each
            # vertex keeps the largest radius (distance from the anchor) it has
            # reached, so sweeping the cursor toward a border pushes that side
            # out and moving back never pulls it in — the selection only enlarges.
            base = np.asarray(ex["base"], dtype=float)
            ang = np.arctan2(base[:, 1] - cy, base[:, 0] - cx)
            cand = np.asarray(cand, dtype=float)
            acc = np.asarray(ex["current"], dtype=float)
            cand_r = np.hypot(cand[:, 0] - cx, cand[:, 1] - cy)
            acc_r = np.hypot(acc[:, 0] - cx, acc[:, 1] - cy)
            r = np.maximum(acc_r, cand_r)
            verts = [[float(cx + rr * np.cos(a)), float(cy + rr * np.sin(a))]
                     for rr, a in zip(r, ang)]
            ex["current"] = verts
            self._auto_preview_item.setPath(self._path_from_verts(verts))

        def _on_auto_release(self, x, y):
            ex = self._auto_expand
            self._auto_expand = None
            self._clear_auto_preview()
            if not ex:
                return
            edit_rid = ex.get("edit_rid")
            verts = ex.get("current", ex["base"])
            if edit_rid is not None:
                # Re-sculpting an existing ROI: restore its outline, then apply
                # the new geometry undoably (no new overlapping ROI is created).
                items = self.roi_items.get(edit_rid)
                if items:
                    items["poly"].setVisible(True)
                if len(verts) < 3:
                    return
                roi = next((r for r in self.rois if r["id"] == edit_rid), None)
                if roi is None:
                    return
                old_v = [list(p) for p in roi["vertices"]]
                changed = (len(old_v) != len(verts) or
                           not np.allclose(np.asarray(old_v, dtype=float),
                                           np.asarray(verts, dtype=float),
                                           atol=1e-6))
                if changed:
                    self.undo.push(MoveRoiCommand(self, edit_rid, old_v, verts))
                self.statusBar().showMessage(
                    f"Auto-select ROI #{edit_rid} reshaped — drag a border again "
                    "to adjust, right-click to undo, or click another cell.")
                return
            if len(verts) < 3:
                return
            rid = self._commit_roi(verts)
            self._select_only(rid)
            self.detect_selected()
            self._last_auto_id = rid
            self.statusBar().showMessage(
                f"Auto-select ROI #{rid} — drag inside it to reshape, "
                "right-click to undo and re-tune, or click another cell.")

        def _clear_auto_preview(self):
            if self._auto_preview_item is not None:
                safe_remove_item(self.canvas.scene_, self._auto_preview_item)
                self._auto_preview_item = None

        # cosmetic pen: constant width at any zoom, rounded joins (Apple feel)
        def _roi_pen(self, color):
            pen = QtGui.QPen(color, 1.6)
            pen.setCosmetic(True)
            pen.setJoinStyle(Qt.RoundJoin)
            return pen

        def _create_roi_graphics(self, roi):
            """Build the scene items (outline + id label) for an ROI. Shared by
            fresh inserts and in-place geometry updates (move / undo)."""
            v = roi["vertices"]
            path = QtGui.QPainterPath(QtCore.QPointF(v[0][0], v[0][1]))
            for p in v[1:]:
                path.lineTo(p[0], p[1])
            path.closeSubpath()
            poly = self.canvas.scene_.addPath(
                path, self._roi_pen(QtGui.QColor(48, 209, 88)))  # Apple green
            poly.setData(0, roi["id"])
            poly.setZValue(10)
            label = self.canvas.scene_.addSimpleText(str(roi["id"]))
            label.setBrush(QtGui.QColor(240, 240, 245))
            label.setPos(roi["centroid"][0], roi["centroid"][1])
            label.setZValue(11)
            label.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations, True)
            return {"poly": poly, "label": label}

        def _insert_roi(self, roi):
            self.rois.append(roi)
            self.rois.sort(key=lambda r: r["id"])
            self.roi_items[roi["id"]] = self._create_roi_graphics(roi)
            self._rebuild_list()

        def _roi_at(self, x, y):
            """Topmost ROI whose polygon contains (x, y), or None. rois are kept
            sorted ascending by id, so the last match is the highest id — the one
            that wins on overlap, matching the label-rasterization rule."""
            hit = None
            for r in self.rois:
                v = r["vertices"]
                if len(v) >= 3 and MplPath(v).contains_point((x, y)):
                    hit = r
            return hit

        # ---------- selection model (multi-select; last = primary) ----------
        def _row_of(self, rid):
            for i, r in enumerate(self.rois):
                if r["id"] == rid:
                    return i
            return None

        def _primary_id(self):
            return self._primary

        def current_selection_id(self):
            return self._primary

        # ---- brush size (canvas keys/Alt-drag <-> dock spinbox) ----
        # The dock spinbox is a RADIUS; the canvas cursor/_brush_diam is a
        # DIAMETER. Keep them in lock-step (diam = 2*radius) so the on-canvas
        # brush circle always matches the pixels the delineate paint actually
        # touches (which reads n_brush as a radius).
        def set_brush_diameter(self, diam):
            rad = int(round(float(diam) / 2.0))
            rad = max(self.n_brush.minimum(), min(self.n_brush.maximum(), rad))
            self.n_brush.blockSignals(True)
            self.n_brush.setValue(rad)
            self.n_brush.blockSignals(False)
            self.canvas._brush_diam = 2 * rad
            self.canvas._update_brush_cursor()

        def adjust_brush(self, delta):
            self.set_brush_diameter(self.canvas._brush_diam + int(delta))

        def _on_brush_spin(self, radius):
            # dock spinbox (radius) drove the change -> mirror onto the cursor
            self.canvas._brush_diam = 2 * int(radius)
            self.canvas._update_brush_cursor()

        def cycle_roi(self, forward=True):
            ids = [r["id"] for r in self.rois]
            nxt = roi_cycle(ids, self._primary, forward)
            if nxt is None:
                return
            self._select_only(nxt)
            r = next((x for x in self.rois if x["id"] == nxt), None)
            verts = r.get("vertices") if r else None
            if verts:
                xs = [p[0] for p in verts]
                ys = [p[1] for p in verts]
                pad = 40
                x0, y0 = min(xs) - pad, min(ys) - pad
                w = max(1.0, (max(xs) - min(xs)) + 2 * pad)
                h = max(1.0, (max(ys) - min(ys)) + 2 * pad)
                self.canvas.fit_rect(x0, y0, w, h)
                cap = self.canvas._max_scale
                if self.canvas._current_scale() > cap:
                    self.canvas.zoom_to(cap, anchor_mouse=False)
                self.canvas._after_zoom(False)
            self.detect_selected()

        def _current_roi(self):
            if self._primary is None:
                return None
            return next((r for r in self.rois if r["id"] == self._primary), None)

        def _select_only(self, rid):
            row = self._row_of(rid)
            if row is None:
                return
            self.roi_list.blockSignals(True)
            self.roi_list.clearSelection()
            it = self.roi_list.item(row)
            it.setSelected(True)
            self.roi_list.setCurrentItem(
                it, QtCore.QItemSelectionModel.NoUpdate)
            self.roi_list.blockSignals(False)
            self._on_selection_changed()

        def _toggle_select(self, rid):
            row = self._row_of(rid)
            if row is None:
                return
            self.roi_list.blockSignals(True)
            it = self.roi_list.item(row)
            it.setSelected(not it.isSelected())
            if it.isSelected():
                self.roi_list.setCurrentItem(
                    it, QtCore.QItemSelectionModel.NoUpdate)
            self.roi_list.blockSignals(False)
            self._on_selection_changed()

        def _select_ids(self, ids):
            self.roi_list.blockSignals(True)
            self.roi_list.clearSelection()
            last = None
            for rid in ids:
                row = self._row_of(rid)
                if row is not None:
                    it = self.roi_list.item(row)
                    it.setSelected(True)
                    last = it
            if last is not None:
                self.roi_list.setCurrentItem(
                    last, QtCore.QItemSelectionModel.NoUpdate)
            self.roi_list.blockSignals(False)
            self._on_selection_changed()

        def _deselect(self):
            self.roi_list.blockSignals(True)
            self.roi_list.clearSelection()
            self.roi_list.setCurrentRow(-1)
            self.roi_list.blockSignals(False)
            self._on_selection_changed()

        def _on_selection_changed(self):
            rows = sorted({i.row() for i in self.roi_list.selectedIndexes()})
            ids = [self.rois[r]["id"] for r in rows if 0 <= r < len(self.rois)]
            cur = self.roi_list.currentRow()
            if 0 <= cur < len(self.rois) and self.rois[cur]["id"] in ids:
                primary = self.rois[cur]["id"]
            else:
                primary = ids[-1] if ids else None
            self.selected_ids = ids
            self._primary = primary
            self._restyle_selection()
            # selection change resets the live detection (as before)
            self._clear_puncta()
            self._clear_flash()
            self._det = None
            self._det_by_label = {}
            self._prev_det = None
            self._prev_roi_id = None
            self.lbl_count.setText("—")
            roi = self._current_roi()
            if roi is not None:
                self.c_flag.blockSignals(True)
                self.c_flag.setChecked(roi["flag"] is not None)
                self.c_flag.blockSignals(False)
                self.e_notes.blockSignals(True)
                self.e_notes.setText(roi["notes"])
                self.e_notes.blockSignals(False)

        def _restyle_selection(self):
            green = QtGui.QColor(48, 209, 88)
            orange = QtGui.QColor(255, 159, 10)
            for rid, items in self.roi_items.items():
                poly = items["poly"]
                if rid == self._primary:
                    poly.setPen(self._roi_pen(orange))
                    poly.setBrush(QtGui.QBrush(QtGui.QColor(255, 159, 10, 32)))
                elif rid in self.selected_ids:
                    poly.setPen(self._roi_pen(orange))
                    poly.setBrush(QtGui.QBrush(Qt.NoBrush))
                else:
                    poly.setPen(self._roi_pen(green))
                    poly.setBrush(QtGui.QBrush(Qt.NoBrush))

        # ---------- geometry edits (move / duplicate / paste) ----------
        def _apply_roi_geometry(self, rid, vertices):
            """Move/replace an ROI's outline in place (MoveRoiCommand redo/undo).
            Recomputes centroid/area/tile, rebuilds the scene items, preserves the
            selection, and re-detects if this is the primary."""
            roi = next((r for r in self.rois if r["id"] == rid), None)
            if roi is None:
                return
            roi["vertices"] = [list(p) for p in vertices]
            roi["centroid"] = polygon_centroid(roi["vertices"])
            roi["area_px"] = polygon_area(roi["vertices"])
            roi["mode"] = tile_of_centroid(roi["centroid"], self.tiles["boxes"])
            items = self.roi_items.pop(rid, None)
            if items:
                safe_remove_item(self.canvas.scene_, items["poly"])
                safe_remove_item(self.canvas.scene_, items["label"])
            self.roi_items[rid] = self._create_roi_graphics(roi)
            self._rebuild_list()
            self._restyle_selection()
            if self._primary == rid:
                self.detect_selected()

        def _on_rois_moved(self, ids, dx, dy):
            moving = [rid for rid in ids
                      if any(r["id"] == rid for r in self.rois)]
            if not moving:
                return
            self.undo.beginMacro("Move ROIs")
            for rid in moving:
                roi = next(r for r in self.rois if r["id"] == rid)
                old_v = [list(p) for p in roi["vertices"]]
                new_v = [[p[0] + dx, p[1] + dy] for p in roi["vertices"]]
                self.undo.push(MoveRoiCommand(self, rid, old_v, new_v))
            self.undo.endMacro()

        def _duplicate_selection(self):
            if not self.selected_ids:
                return
            new_ids = []
            self.undo.beginMacro("Duplicate ROIs")
            for rid in list(self.selected_ids):
                roi = next((r for r in self.rois if r["id"] == rid), None)
                if roi is None:
                    continue
                pts = [[x + 14, y + 14] for x, y in roi["vertices"]]
                new_ids.append(self._commit_roi(pts))
            self.undo.endMacro()
            if new_ids:
                self._select_ids(new_ids)
                self.statusBar().showMessage(
                    f"Duplicated {len(new_ids)} shape(s) (Ctrl+D).")

        def _copy_selection(self):
            self._clipboard = []
            for rid in self.selected_ids:
                roi = next((r for r in self.rois if r["id"] == rid), None)
                if roi is not None:
                    self._clipboard.append([list(p) for p in roi["vertices"]])
            if self._clipboard:
                self.statusBar().showMessage(
                    f"Copied {len(self._clipboard)} shape(s) (Ctrl+C).")

        def _paste_clipboard(self):
            if not self._clipboard:
                return
            pool = np.array([p for shape in self._clipboard for p in shape],
                            dtype=np.float64)
            gx, gy = float(pool[:, 0].mean()), float(pool[:, 1].mean())
            if self._last_cursor is not None:
                dx, dy = self._last_cursor[0] - gx, self._last_cursor[1] - gy
            else:
                dx = dy = 16.0
            new_ids = []
            self.undo.beginMacro("Paste ROIs")
            for shape in self._clipboard:
                pts = [[x + dx, y + dy] for x, y in shape]
                new_ids.append(self._commit_roi(pts))
            self.undo.endMacro()
            if new_ids:
                self._select_ids(new_ids)
                self.statusBar().showMessage(
                    f"Pasted {len(new_ids)} shape(s) (Ctrl+V).")

        def _on_right_click(self, x, y):
            # in auto-select mode, right-click instantly undoes the last auto
            # outline so the user can re-tune the sliders and click again
            if (self.canvas._mode == "auto" and self._last_auto_id is not None
                    and self._last_auto_id in {r["id"] for r in self.rois}):
                self.undo.undo()
                self._last_auto_id = None
                self.statusBar().showMessage(
                    "Auto-select undone — adjust the sliders and click the cell again.")
                return
            # a punctum under the cursor -> remove just that punctum
            p = self._patch_at(x, y)
            if p is not None:
                self._remove_punctum(p["label"])
                return
            # otherwise clear the current selection
            self._deselect()

        def _remove_roi(self, rid):
            self.rois = [r for r in self.rois if r["id"] != rid]
            items = self.roi_items.pop(rid, None)
            if items:
                safe_remove_item(self.canvas.scene_, items["poly"])
                safe_remove_item(self.canvas.scene_, items["label"])
            if rid in self.selected_ids:
                self.selected_ids = [i for i in self.selected_ids if i != rid]
            if self._primary == rid:
                self._primary = self.selected_ids[-1] if self.selected_ids else None
            self._rebuild_list()
            self._restyle_selection()

        def _clear_all_rois(self):
            for rid in list(self.roi_items):
                items = self.roi_items.pop(rid)
                safe_remove_item(self.canvas.scene_, items["poly"])
                safe_remove_item(self.canvas.scene_, items["label"])
            self.rois = []
            self.next_id = 1
            self.selected_ids = []
            self._primary = None
            self.undo.clear()
            self._rebuild_list()

        def _rebuild_list(self):
            self.roi_list.blockSignals(True)
            self.roi_list.clear()
            for r in self.rois:
                flag = r["flag"] or "-"
                self.roi_list.addItem(
                    f"#{r['id']}  {int(r['area_px'])}px  {r['mode']}  {flag}")
            # restore the multi-selection + primary after the rebuild
            row_of = {r["id"]: i for i, r in enumerate(self.rois)}
            for sid in self.selected_ids:
                if sid in row_of:
                    self.roi_list.item(row_of[sid]).setSelected(True)
            if self._primary in row_of:
                self.roi_list.setCurrentItem(
                    self.roi_list.item(row_of[self._primary]),
                    QtCore.QItemSelectionModel.NoUpdate)
            self.roi_list.blockSignals(False)
            self.statusBar().showMessage(f"{len(self.rois)} ROIs")

        def delete_selected(self):
            roi = self._current_roi()
            if roi is not None:
                self.undo.push(DeleteRoiCommand(self, roi))

        def retrace_selected(self):
            roi = self._current_roi()
            if roi is None:
                return
            self.retrace_id = roi["id"]
            self.undo.push(DeleteRoiCommand(self, roi))
            self.r_auto.setChecked(True)
            self.statusBar().showMessage(f"Re-select ROI #{roi['id']}: click the cell to auto-outline it.")

        def _flag_changed(self, on):
            roi = self._current_roi()
            if roi is None:
                return
            roi["flag"] = "ambiguous" if on else None
            self._rebuild_list()

        def _notes_changed(self):
            roi = self._current_roi()
            if roi is not None:
                roi["notes"] = self.e_notes.text()

        # ---------- puncta detection ----------
        def _clear_puncta(self):
            for it in self.puncta_items:
                safe_remove_item(self.canvas.scene_, it)
            self.puncta_items = []

        def _clear_flash(self):
            for it in self.flash_items:
                safe_remove_item(self.canvas.scene_, it)
            self.flash_items = []

        def _draw_contour(self, contour, pen, z, transient=False):
            if len(contour) < 2:
                return
            path = QtGui.QPainterPath(
                QtCore.QPointF(contour[0][0], contour[0][1]))
            for x, y in contour[1:]:
                path.lineTo(x, y)
            path.closeSubpath()
            it = self.canvas.scene_.addPath(path, pen)
            it.setZValue(z)
            (self.flash_items if transient else self.puncta_items).append(it)

        def _flash_diff(self, res, roi_id):
            """Momentarily highlight patches that dropped out / appeared vs the
            previous detection on the SAME ROI, so a count change shows WHICH
            spots moved — real spots vs noise."""
            if self._prev_det is None or self._prev_roi_id != roi_id:
                return
            y0, y1, x0, x1 = res["bbox"]
            new_lbl, old_lbl = res["lbl"], self._prev_det["lbl"]
            drop_pen = QtGui.QPen(QtGui.QColor(255, 190, 0), 0)   # amber = lost
            add_pen = QtGui.QPen(QtGui.QColor(0, 220, 255), 0)    # cyan = gained
            n_drop = n_add = 0
            for p in self._prev_det["patches"]:
                r, c = int(round(p["cy"] - y0)), int(round(p["cx"] - x0))
                if 0 <= r < new_lbl.shape[0] and 0 <= c < new_lbl.shape[1] \
                        and new_lbl[r, c] == 0:
                    self._draw_contour(p["contour"], drop_pen, 14, transient=True)
                    n_drop += 1
            for p in res["patches"]:
                r, c = int(round(p["cy"] - y0)), int(round(p["cx"] - x0))
                if 0 <= r < old_lbl.shape[0] and 0 <= c < old_lbl.shape[1] \
                        and old_lbl[r, c] == 0:
                    self._draw_contour(p["contour"], add_pen, 14, transient=True)
                    n_add += 1
            if self.flash_items:
                self._flash_timer.start()
            return n_drop, n_add

        def detect_selected(self):
            self._clear_puncta()
            self._clear_flash()
            roi = self._current_roi()
            if roi is None or self.raw is None:
                self.lbl_count.setText("select an ROI")
                self._det = None
                return
            res = detect_puncta(
                self.raw, roi["vertices"], self.raw.shape,
                seed_intensity=float(self.n_seedint.value()),
                grow_frac=float(self.n_grow.value()),
                min_area=int(self.n_minarea.value()),
                erode_px=int(self.n_erode.value()),
                max_radius=int(self.n_radius.value()))
            diff = self._flash_diff(res, roi["id"])
            self._det = res
            self._det_by_label = {p["label"]: p for p in res["patches"]}
            self._prev_det = res
            self._prev_roi_id = roi["id"]
            self._draw_puncta_overlay()
            delta = ""
            if diff and (diff[0] or diff[1]):
                delta = f"  (−{diff[0]} amber / +{diff[1]} cyan)"
            self._update_count_label(delta)
            self.statusBar().showMessage(
                f"ROI #{roi['id']}: {res['n_patches']} patches from {res['n_seeds']} seeds "
                f"(seed≥{int(self.n_seedint.value())}, grow×{self.n_grow.value():.2f}) "
                f"— right-click a patch to remove it (count is threshold-dependent)")

        def _draw_puncta_overlay(self):
            """(Re)draw punctum contours from the current detection result."""
            self._clear_puncta()
            if self._det is None:
                return
            pen = QtGui.QPen(QtGui.QColor(255, 40, 40), 0)
            for p in self._det["patches"]:
                self._draw_contour(p["contour"], pen, 12)

        def _update_count_label(self, delta=""):
            if self._det is None:
                self.lbl_count.setText("—")
                return
            res = self._det
            rid = self.current_selection_id()
            cv = res["interior_cv"]
            self.lbl_count.setText(
                f"#{rid}: {res['n_patches']} patches ({res['n_seeds']} seeds), "
                f"{res['patch_area']}px ({res['patch_area_frac']*100:.1f}% of cell)  |  "
                f"interior CV={cv:.3f}{delta}")

        def _remove_punctum(self, lid):
            """Drop a single punctum from the current detection (right-click).
            Manual curation on the live result — re-detecting (any slider change
            or reselecting the cell) recomputes from scratch and brings it back."""
            if self._det is None:
                return
            lbl = self._det["lbl"]
            lbl[lbl == lid] = 0
            self._det["patches"] = [q for q in self._det["patches"]
                                    if q["label"] != lid]
            self._det_by_label.pop(lid, None)
            self._det["n_patches"] = len(self._det["patches"])
            self._det["patch_area"] = sum(q["area"] for q in self._det["patches"])
            ca = self._det["cell_area"]
            self._det["patch_area_frac"] = (self._det["patch_area"] / ca) if ca else 0.0
            self._draw_puncta_overlay()
            self._update_count_label("  (curated)")
            self.statusBar().showMessage(
                "Removed 1 punctum (manual). Re-detecting resets manual removals.")

        def _patch_at(self, x, y):
            if self._det is None:
                return None
            y0, y1, x0, x1 = self._det["bbox"]
            lbl = self._det["lbl"]
            r, c = y - y0, x - x0
            if 0 <= r < lbl.shape[0] and 0 <= c < lbl.shape[1]:
                lid = int(lbl[r, c])
                if lid > 0:
                    return self._det_by_label.get(lid)
            return None

        def _on_cursor(self, x, y):
            if self.raw is None:
                return
            if 0 <= y < self.raw.shape[0] and 0 <= x < self.raw.shape[1]:
                self._last_cursor = (x, y)
                val = int(self.raw[y, x])
                mode = self.canvas._mode if self.levels_accepted else "navigate"
                self.statusBar().showMessage(
                    f"({x},{y}) raw={val}  |  {len(self.rois)} ROIs  |  {mode}")
                p = self._patch_at(x, y)
                if p is not None:
                    QtWidgets.QToolTip.showText(
                        QtGui.QCursor.pos(),
                        f"patch #{p['label']}\n"
                        f"area: {p['area']} px\n"
                        f"peak: {p['peak']:.0f}\n"
                        f"integrated: {p['integrated']:.0f}\n"
                        f"dist to edge: {p['dist_edge']:.1f} px")
                else:
                    QtWidgets.QToolTip.hideText()

    app = QtWidgets.QApplication(sys.argv)
    win = Main()
    win.show()
    if initial_path:
        win.open_tiff(initial_path)
    sys.exit(app.exec_())


def _install_crash_logging():
    """Route both native crashes (segfaults) and uncaught Python exceptions to a
    dated crash log next to the tool, so a GUI that vanishes leaves evidence.

    Cellpose/torch on CPU can SEGFAULT inside the sparse-tensor dynamics step; a
    segfault kills the process with no Python traceback and the GUI window just
    disappears. faulthandler dumps the native C stack in that case; the excepthook
    catches ordinary Python errors that would otherwise scroll past on close."""
    import faulthandler
    log_dir = os.path.join(BASE_DIR, "results")
    try:
        os.makedirs(log_dir, exist_ok=True)
    except Exception:
        log_dir = BASE_DIR
    log_path = os.path.join(log_dir, "chromecut_crash.log")
    try:
        fh = open(log_path, "a", buffering=1, encoding="utf-8")
        fh.write(f"\n===== session {datetime.datetime.now().isoformat()} "
                 f"pid={os.getpid()} =====\n")
        faulthandler.enable(file=fh, all_threads=True)
    except Exception:
        fh = sys.stderr

    def _hook(exc_type, exc, tb):
        import traceback
        traceback.print_exception(exc_type, exc, tb, file=fh)
        try:
            fh.flush()
        except Exception:
            pass
        traceback.print_exception(exc_type, exc, tb)  # keep console behaviour

    sys.excepthook = _hook
    return log_path


def _cli_sample_replicate(args):
    """Headless pilot: `--sample-replicate <fitc.tiff> [--trans p] [--n N]
    [--min-cells M] [--size S] [--seed X] [--diameter D] [--flow F]
    [--cellprob C] [--pad P] [--exposure-ms E] [--out DIR]`. Auto-pairs the
    trans TIFF from the fitc name when --trans is omitted."""
    def opt(flag, default=None, cast=str):
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args):
                return cast(args[i + 1])
        return default

    i = args.index("--sample-replicate")
    fitc = args[i + 1] if i + 1 < len(args) else None
    if not fitc or not os.path.exists(fitc):
        print(f"[sample-replicate] fitc image not found: {fitc}")
        return
    trans = opt("--trans")
    if trans is None:
        cand = _re.sub(r"_fitc(\.tiff?|\.jpg)$", r"_trans\1", fitc, flags=_re.I)
        trans = cand if (cand != fitc and os.path.exists(cand)) else None
    summary = sample_replicate(
        fitc, trans_path=trans, out_dir=opt("--out"),
        n_subfields=opt("--n", 5, int), min_cells=opt("--min-cells", 10, int),
        size=opt("--size", 512, int), seed=opt("--seed", None, int),
        cp_diameter=opt("--diameter", 42.0, float),
        cp_flow=opt("--flow", 0.4, float),
        cp_cellprob=opt("--cellprob", 0.0, float),
        pad=opt("--pad", 64, int),
        exposure_ms=opt("--exposure-ms", None, float))
    print("\n===== REPLICATE SUMMARY (summary_<rid>.json) =====")
    print(json.dumps(summary, indent=2))


def main():
    args = [a for a in sys.argv[1:]]
    if "--selftest" in args:
        _selftest()
        return
    if "--sample-replicate" in args:
        _cli_sample_replicate(args)
        return
    log_path = _install_crash_logging()
    initial = args[0] if args else None
    try:
        _run_gui(initial)
    except Exception:
        import traceback
        traceback.print_exc()
        print(f"\n[ChromeCut] Uncaught error above was also written to:\n"
              f"  {log_path}\n")
        raise


if __name__ == "__main__":
    main()
