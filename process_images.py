"""Module 2 - process_images: segment particles in a micrograph and measure size and shape.

Method: flat-field (adaptive) background correction -> Otsu threshold -> clean-up ->
distance-transform watershed to split touching particles -> per-particle metrics.
Metrics (lengths in um when um_per_px is given): area, equivalent diameter, perimeter,
Feret max / min, circularity, aspect ratio, elongation, solidity, convexity.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from skimage import filters, measure, morphology, segmentation


def flatten_background(g, mask, sigma=40):
    """Estimate illumination from background pixels only and divide it out."""
    keep = (~mask).astype(float)
    bg = ndi.gaussian_filter(g * keep, sigma) / np.maximum(ndi.gaussian_filter(keep, sigma), 1e-3)
    return g / np.maximum(bg, 1e-3)


def segment(gray, polarity="dark", min_area_px=30, split=True, split_h=1.5, denoise=1.0):
    """Return an integer label image (0 = background)."""
    g = filters.gaussian(gray, denoise) if denoise else gray.copy()
    if polarity == "bright":
        g = 1 - g
    mask = g < filters.threshold_otsu(g)                       # pass 1: rough particle mask
    flat = flatten_background(g, morphology.dilation(mask, morphology.disk(3)))
    bw = flat < filters.threshold_otsu(flat)                   # pass 2: on flat-fielded image
    bw = morphology.opening(bw, morphology.disk(1))
    bw = ndi.binary_fill_holes(bw)
    lab0 = measure.label(bw)
    bw = (np.bincount(lab0.ravel(), minlength=lab0.max() + 1) >= min_area_px)[lab0] & (lab0 > 0)
    if not split:
        return measure.label(bw)
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(bw), 1.0)
    markers = measure.label(morphology.h_maxima(dist, split_h))
    labels = segmentation.watershed(-dist, markers, mask=bw)
    return measure.label(labels > 0) if labels.max() == 0 else labels


def _feret(coords):
    """Max / min Feret diameter (pixels) from pixel coordinates via the convex hull."""
    pts = coords[:, ::-1].astype(float)
    if len(pts) < 3:
        return 1.0, 1.0
    try:
        hp = pts[ConvexHull(pts).vertices]
    except Exception:
        return float(np.ptp(pts)) + 1, 1.0
    ang = np.deg2rad(np.arange(0, 180, 2))
    proj = hp @ np.vstack([np.cos(ang), np.sin(ang)])
    w = np.ptp(proj, axis=0) + 1.0                              # +1 px: pixel extent
    return float(w.max()), float(w.min())


def measure_particles(labels, um_per_px=1.0, image_name=""):
    """DataFrame with one row per particle."""
    h, w = labels.shape
    rows = []
    for p in measure.regionprops(labels):
        fmax, fmin = _feret(p.coords)
        hull = ConvexHull(p.coords[:, ::-1]) if p.area >= 3 else None
        per = max(p.perimeter_crofton, 1e-6)
        r0, c0, r1, c1 = p.bbox
        rows.append(dict(
            image=image_name, particle_id=int(p.label),
            x_px=p.centroid[1], y_px=p.centroid[0],
            area_um2=p.area * um_per_px ** 2,
            eq_diameter_um=p.equivalent_diameter_area * um_per_px,
            perimeter_um=per * um_per_px,
            feret_max_um=fmax * um_per_px, feret_min_um=fmin * um_per_px,
            circularity=min(1.0, 4 * np.pi * p.area / per ** 2),
            aspect_ratio=p.axis_major_length / max(p.axis_minor_length, 1e-6),
            elongation=1 - p.axis_minor_length / max(p.axis_major_length, 1e-6),
            solidity=p.solidity,
            convexity=min(1.0, (hull.area if hull else per) / per),
            touches_border=bool(r0 == 0 or c0 == 0 or r1 == h or c1 == w)))
    return pd.DataFrame(rows)


def process_image(gray, um_per_px=1.0, image_name="", **seg_kw):
    labels = segment(gray, **seg_kw)
    return labels, measure_particles(labels, um_per_px, image_name)
