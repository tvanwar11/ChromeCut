"""ChromeCut object counter (Stage 1).

Headline count = connected components of a closed+filled foreground footprint
(`n_resolved_components`) — NOT "n_cells". In a crowded field this UNDER-counts
genuinely abutting cells; that deficit is quantified per field via an estimated
fusion rate from the diagnostic split pass.

Design decisions (see plan):
 - Empirical saturation gate (measured, not assumed).
 - Background = large-structuring-element white top-hat (SE > largest clump),
   computed via a downsampled grey-opening for speed; over/under-subtraction is
   inspectable in the QC panel's bgsub image.
 - Threshold reported under BOTH Li and Otsu (largest count lever here).
 - CLOSE_RAD is small (rim-gap scale). A no-close variant is also counted so the
   effect of closing is explicit.
 - MIN_AREA is a frozen physical floor, never re-derived from the tuned mask.
 - No clear_border: edge objects kept and flagged; excluded from radius estimate.
 - Object radius estimated on the PRE-closing mask (uncontaminated by merges).
 - Split pass (distance -> h-maxima -> watershed) is DIAGNOSTIC ONLY. It never
   feeds the headline count. Each cut is scored valley-vs-ridge on RAW intensity;
   valley cuts estimate genuine fusions -> per-field est_fusion_rate.

Usage:
  python chromecut_counter.py --single "<path>.tiff"
  python chromecut_counter.py                      # all *_fitc.tiff in INPUT_DIR
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage import filters, morphology, measure, segmentation, transform, exposure
from skimage.feature import peak_local_max
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_DIR = "2026-07-21_uptake-timecourse"
OUT = "results"

PARAMS = dict(
    stretch_pct=(1.0, 99.5),   # QC display stretch only
    sat_level=4095,            # measured hard clip
    near_sat=4090,             # near-saturation gate (>=)
    tophat_radius=90,          # SE radius; MUST exceed the largest legit clump radius
    tophat_downscale=4,        # compute background on a downsampled image for speed
    threshold="li",            # headline threshold; both li & otsu are reported
    close_rad=2,               # rim-gap scale (small!) — NOT object scale
    min_area=150,              # frozen physical debris floor (px^2)
    h_min=None,                # h-maxima height for split seeds (auto if None)
    valley_factor=0.90,        # cut is a "valley" if cut_mean < factor*min(interior_mean)
)


# ----------------------------- helpers ------------------------------------- #

def load(path):
    return tifffile.imread(path).astype(np.uint16)


def stretch(img, lo, hi):
    return np.clip((img.astype(np.float32) - lo) / max(1e-6, hi - lo), 0, 1)


def background_subtract(img, radius, ds):
    """White top-hat via downsampled grey-opening (SE larger than largest clump)."""
    small = transform.downscale_local_mean(img.astype(np.float32), (ds, ds))
    bg_small = ndi.grey_opening(small, footprint=morphology.disk(max(1, radius // ds)))
    bg = transform.resize(bg_small, img.shape, order=1, preserve_range=True)
    return np.clip(img.astype(np.float32) - bg, 0, None)


def threshold_mask(bgsub, method):
    vals = bgsub[bgsub > 0]
    if vals.size == 0:
        return np.zeros(bgsub.shape, bool), 0.0
    t = filters.threshold_li(vals) if method == "li" else filters.threshold_otsu(vals)
    return bgsub > t, float(t)


def footprint_from_mask(mask, close_rad, min_area):
    m = mask
    if close_rad > 0:
        m = morphology.binary_closing(m, morphology.disk(close_rad))
    m = ndi.binary_fill_holes(m)
    m = morphology.remove_small_objects(m, min_area)
    return m


def estimate_radius(preclose_mask, min_area, shape):
    """Median equivalent radius of non-edge components on the PRE-closing mask."""
    lbl = measure.label(preclose_mask)
    H, W = shape
    rr = []
    for r in measure.regionprops(lbl):
        if r.area < min_area:
            continue
        minr, minc, maxr, maxc = r.bbox
        if minr == 0 or minc == 0 or maxr == H or maxc == W:
            continue  # edge object: truncated geometry
        rr.append(r.equivalent_diameter / 2.0)
    return float(np.median(rr)) if rr else 10.0


def edge_flags(lbl, shape):
    H, W = shape
    flags = {}
    for r in measure.regionprops(lbl):
        minr, minc, maxr, maxc = r.bbox
        flags[r.label] = int(minr == 0 or minc == 0 or maxr == H or maxc == W)
    return flags


# ------------------------- diagnostic split pass --------------------------- #

def _touching_pairs(sub):
    """Sub-label pairs that touch under 4-connectivity, returned sorted.

    `morphology.disk(1)` is the 4-connected cross, so `ra & dilate(rb, disk(1))`
    is empty unless the two regions are 4-adjacent. Every non-adjacent pair was
    therefore always discarded by the `cut.sum() < 3` test below, after paying
    for a dilation over the whole component. Enumerating adjacency first costs
    one pass over the component and changes no result: on a confluent field it
    is the difference between 9,870 pairs and the few hundred that touch.
    """
    out = []
    for a, b in ((sub[:, :-1], sub[:, 1:]), (sub[:-1, :], sub[1:, :])):
        m = (a != b) & (a > 0) & (b > 0)
        if not m.any():
            continue
        av, bv = a[m], b[m]
        out.append(np.stack([np.minimum(av, bv), np.maximum(av, bv)], axis=1))
    if not out:
        return []
    pairs = np.unique(np.concatenate(out, axis=0), axis=0)
    return [(int(x), int(y)) for x, y in pairs]


def diagnostic_split(footprint, raw, obj_radius, h_min, valley_factor):
    """Watershed split for DIAGNOSIS ONLY. Returns split-label image, count, and
    per-cut valley/ridge scoring on RAW intensity. est_fusion = valley cuts."""
    dist = ndi.distance_transform_edt(footprint)
    if h_min is None:
        h_min = max(1.0, 0.3 * float(obj_radius))
    hmax = morphology.h_maxima(dist, h_min)
    markers = measure.label(hmax)
    if markers.max() == 0:
        markers, _ = ndi.label(footprint)
    split = segmentation.watershed(-dist, markers, mask=footprint)

    unsplit = measure.label(footprint)
    valley_cuts, ridge_cuts = 0, 0
    cut_records = []
    for comp in measure.regionprops(unsplit):
        sub = split[comp.slice] * (unsplit[comp.slice] == comp.label)
        sublabels = [v for v in np.unique(sub) if v != 0]
        if len(sublabels) < 2:
            continue  # this component was not split
        raw_sub = raw[comp.slice].astype(np.float32)

        # Per-sub-label bounding box, mask and mean, computed ONCE. Everything
        # below works inside these boxes rather than over the whole component,
        # which on a confluent field is most of the frame.
        props = {r.label: r for r in measure.regionprops(sub)}
        means = {lb: float(raw_sub[p.slice][p.image].mean())
                 for lb, p in props.items()}

        for la, lb in _touching_pairs(sub):
            pa, pb = props[la], props[lb]
            # Union box, padded by 1 so a dilation inside it matches a dilation
            # over the whole component. disk(1) reaches exactly one pixel.
            y0 = max(0, min(pa.slice[0].start, pb.slice[0].start) - 1)
            y1 = min(sub.shape[0], max(pa.slice[0].stop, pb.slice[0].stop) + 1)
            x0 = max(0, min(pa.slice[1].start, pb.slice[1].start) - 1)
            x1 = min(sub.shape[1], max(pa.slice[1].stop, pb.slice[1].stop) + 1)
            win = sub[y0:y1, x0:x1]
            ra = win == la
            rb = win == lb
            # cut = pixels of ra adjacent to rb
            cut = ra & ndi.binary_dilation(rb, morphology.disk(1))
            if cut.sum() < 3:
                continue
            cut_mean = float(raw_sub[y0:y1, x0:x1][cut].mean())
            ia, ib = means[la], means[lb]
            is_valley = cut_mean < valley_factor * min(ia, ib)
            if is_valley:
                valley_cuts += 1
            else:
                ridge_cuts += 1
            cut_records.append((comp.label, cut_mean, ia, ib, int(is_valley)))
    return split, int(len(np.unique(split)) - 1), valley_cuts, ridge_cuts, cut_records


# ------------------------------ per field ---------------------------------- #

def process(path, params, qc_dir, obj_dir):
    name = os.path.splitext(os.path.basename(path))[0]
    img = load(path)
    H, W = img.shape
    lo, hi = np.percentile(img, params["stretch_pct"])

    bgsub = background_subtract(img, params["tophat_radius"], params["tophat_downscale"])

    rows = {}
    masks = {}
    for method in ("li", "otsu"):
        raw_mask, t = threshold_mask(bgsub, method)
        preclose = morphology.remove_small_objects(raw_mask, params["min_area"])
        fp_close = footprint_from_mask(raw_mask, params["close_rad"], params["min_area"])
        fp_noclose = footprint_from_mask(raw_mask, 0, params["min_area"])
        lbl_close = measure.label(fp_close)
        lbl_noclose = measure.label(fp_noclose)
        rows[method] = dict(
            threshold=t,
            n_close=int(lbl_close.max()),
            n_noclose=int(lbl_noclose.max()),
        )
        masks[method] = dict(preclose=preclose, fp_close=fp_close, lbl=lbl_close)

    # headline uses the configured threshold + closing
    hm = params["threshold"]
    lbl = masks[hm]["lbl"]
    fp = masks[hm]["fp_close"]
    preclose = masks[hm]["preclose"]
    obj_r = estimate_radius(preclose, params["min_area"], (H, W))
    eflags = edge_flags(lbl, (H, W))
    n_edge = int(sum(eflags.values()))
    n_components = int(lbl.max())

    split, n_split, valley, ridge, cuts = diagnostic_split(
        fp, img, obj_r, params["h_min"], params["valley_factor"])
    est_fusion_rate = valley / n_components if n_components else 0.0

    # per-object table
    obj_rows = []
    for r in measure.regionprops(lbl, intensity_image=img):
        circ = 4 * np.pi * r.area / (r.perimeter ** 2) if r.perimeter > 0 else np.nan
        obj_rows.append(dict(
            field=name, id=r.label,
            cy=round(r.centroid[0], 1), cx=round(r.centroid[1], 1),
            area=int(r.area), equiv_diam=round(r.equivalent_diameter, 1),
            eccentricity=round(r.eccentricity, 3), solidity=round(r.solidity, 3),
            circularity=round(circ, 3), mean_int=int(r.mean_intensity),
            max_int=int(r.max_intensity),
            sat_frac=round(float((img[r.slice][r.image] >= params["near_sat"]).mean()), 4),
            edge_flag=eflags[r.label],
        ))
    pd.DataFrame(obj_rows).to_csv(os.path.join(obj_dir, f"objects_{name}.csv"), index=False)

    qc_panel(img, bgsub, preclose, fp, lbl, name, lo, hi, n_components, qc_dir)
    splitdiff_panel(img, lbl, split, cuts, name, lo, hi, qc_dir)

    return dict(
        field=name,
        n_resolved_components=n_components,
        n_li_close=rows["li"]["n_close"], n_li_noclose=rows["li"]["n_noclose"],
        n_otsu_close=rows["otsu"]["n_close"], n_otsu_noclose=rows["otsu"]["n_noclose"],
        thr_li=round(rows["li"]["threshold"], 1), thr_otsu=round(rows["otsu"]["threshold"], 1),
        n_edge=n_edge, est_object_radius=round(obj_r, 1),
        count_split_diag=n_split, valley_cuts=valley, ridge_cuts=ridge,
        est_fusion_rate=round(est_fusion_rate, 3),
    )


# ------------------------------- QC panels --------------------------------- #

def qc_panel(img, bgsub, preclose, fp, lbl, name, lo, hi, n, qc_dir):
    disp = stretch(img, lo, hi)
    fig, ax = plt.subplots(1, 5, figsize=(26, 6))
    ax[0].imshow(disp, cmap="gray"); ax[0].set_title("raw (stretch)")
    ax[1].imshow(np.log1p(bgsub), cmap="magma"); ax[1].set_title("background-subtracted")
    ax[2].imshow(preclose, cmap="gray"); ax[2].set_title("pre-closing mask")
    ax[3].imshow(fp, cmap="gray"); ax[3].set_title("closed+filled footprint")
    ax[4].imshow(disp, cmap="gray")
    ax[4].contour(lbl > 0, levels=[0.5], colors="lime", linewidths=0.4)
    ax[4].set_title(f"labeled: n_resolved_components={n}")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(qc_dir, f"{name}_panel.png"), dpi=90)
    plt.close()


def splitdiff_panel(img, lbl, split, cuts, name, lo, hi, qc_dir):
    disp = stretch(img, lo, hi)
    boundaries = segmentation.find_boundaries(split, mode="inner")
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(disp, cmap="gray")
    # split cuts overlaid on RAW intensity: valley (blue) vs ridge (red)
    ys, xs = np.where(boundaries)
    ax.scatter(xs, ys, s=0.2, c="cyan", alpha=0.5)
    nv = sum(c[4] for c in cuts); nr = len(cuts) - nv
    ax.set_title(f"{name} split-diff (cyan=watershed cuts)  valley={nv} ridge={nr}")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(qc_dir, f"{name}_splitdiff.png"), dpi=90)
    plt.close()


# --------------------------------- main ------------------------------------ #

def main():
    ap = argparse.ArgumentParser(
        description="Count objects in fluorescence frames. The headline number is "
                    "resolved connected components, which is NOT a cell count: "
                    "abutting cells are undercounted by design, and the diagnostic "
                    "split pass estimates that undercount rather than hiding it.")
    ap.add_argument("--single", default=None, metavar="TIFF",
                    help="measure one named frame instead of a whole directory")
    ap.add_argument("--input-dir", default=INPUT_DIR, metavar="DIR",
                    help="directory to scan for *_fitc.tiff (default: %(default)s)")
    ap.add_argument("--out", default=OUT, metavar="DIR",
                    help="output DIRECTORY, not a file. counts.csv is written "
                         "inside it, alongside qc/ and objects/ subdirectories "
                         "(default: %(default)s)")
    ap.add_argument("--limit", type=int, default=None, metavar="N",
                    help="process only the first N frames found; ignored with --single")
    args = ap.parse_args()

    qc_dir = os.path.join(args.out, "qc")
    obj_dir = os.path.join(args.out, "objects")
    os.makedirs(qc_dir, exist_ok=True)
    os.makedirs(obj_dir, exist_ok=True)

    if args.single:
        files = [args.single]
    else:
        files = sorted(glob.glob(os.path.join(args.input_dir, "*_fitc.tiff")))
        if args.limit:
            files = files[:args.limit]

    summ = []
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {os.path.basename(f)}")
        summ.append(process(f, PARAMS, qc_dir, obj_dir))
    df = pd.DataFrame(summ)
    df.to_csv(os.path.join(args.out, "counts.csv"), index=False)
    print(df.to_string(index=False))
    print("wrote", os.path.join(args.out, "counts.csv"))


if __name__ == "__main__":
    main()
