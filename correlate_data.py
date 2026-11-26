"""Module 4 - correlate_data: link each Raman spectrum to a particle and summarise morphology by chemistry."""
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def attach_spectra(df, label_img, spectra, labels, conf, max_dist_px=15.0):
    """Add chem_class / confidence / n_spectra columns to the particle table.

    A spectrum is assigned to the particle that contains its (x, y) position, else to the nearest
    particle centroid within max_dist_px. A particle with several spectra takes the class with the
    highest summed confidence. Spectra with no position fall back to particle order (with a warning).
    """
    df = df.copy()
    df["chem_class"], df["confidence"], df["n_spectra"] = "no_spectrum", np.nan, 0
    if df.empty or not spectra:
        return df, 0
    tree = cKDTree(df[["x_px", "y_px"]].to_numpy())
    ids = df["particle_id"].to_numpy()
    hits, unmatched, order_i = {}, 0, 0
    for s, lab, c in zip(spectra, labels, conf):
        if s["x"] is None:
            warnings.warn("spectrum without position: assigned by particle order")
            pid = ids[order_i % len(ids)]
            order_i += 1
        else:
            ix, iy = int(round(s["x"])), int(round(s["y_pos"]))
            inside = 0 <= iy < label_img.shape[0] and 0 <= ix < label_img.shape[1] and label_img[iy, ix] > 0
            if inside:
                pid = label_img[iy, ix]
            else:
                d, j = tree.query([s["x"], s["y_pos"]])
                if d > max_dist_px:
                    unmatched += 1
                    continue
                pid = ids[j]
        hits.setdefault(int(pid), []).append((lab, c))
    for pid, items in hits.items():
        score = {}
        for lab, c in items:
            score[lab] = score.get(lab, 0) + c
        best = max(score, key=score.get)
        row = df.index[df["particle_id"] == pid]
        df.loc[row, ["chem_class", "confidence", "n_spectra"]] = [
            best, np.mean([c for l, c in items if l == best]), len(items)]
    return df, unmatched


def summarize(df, include_border=False):
    """Per-class statistics (long table). 'area_pct_of_classified' = share of the projected particle
    area (of particles that have a spectrum) that belongs to the class, i.e. surface-area coverage."""
    d = df if include_border else df[~df["touches_border"]]
    rows = []
    for img, g in list(d.groupby("image")) + [("ALL IMAGES", d)]:
        have = g[g["chem_class"] != "no_spectrum"]
        for cls, c in have.groupby("chem_class"):
            q = c["eq_diameter_um"].quantile([0.1, 0.5, 0.9]).to_numpy()
            rows.append(dict(
                image=img, chem_class=cls, n_particles=len(c),
                pct_of_classified_number=100 * len(c) / len(have),
                area_pct_of_classified=100 * c["area_um2"].sum() / have["area_um2"].sum(),
                D10_um=q[0], D50_um=q[1], D90_um=q[2],
                mean_circularity=c["circularity"].mean(), mean_aspect_ratio=c["aspect_ratio"].mean(),
                mean_solidity=c["solidity"].mean(), mean_feret_max_um=c["feret_max_um"].mean()))
    return pd.DataFrame(rows)


def image_overview(df, include_border=False):
    d = df if include_border else df[~df["touches_border"]]
    return (d.groupby("image").agg(n_particles=("particle_id", "size"),
                                   n_with_spectrum=("chem_class", lambda s: int((s != "no_spectrum").sum())),
                                   median_eq_diameter_um=("eq_diameter_um", "median")).reset_index())
