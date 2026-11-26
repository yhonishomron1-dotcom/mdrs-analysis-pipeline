"""QC alerts: outliers, data-quality problems and batch-to-batch variation.

Levels: ALERT > WARNING > INFO.  Thresholds are in DEFAULTS and are screening rules, not regulatory
acceptance criteria - set limits appropriate for your own method.

Rules
 QC01 few particles            QC02 few particles of a class (INFO <30, WARNING <10)   QC03 many 'unclassified' spectra
 QC04 low spectrum coverage    QC05 spectra not matched to particles QC06 many low-SNR spectra
 QC07 many border particles    QC08 many size outliers (robust z)
 QC10 image differs from the other images in the run (D50 / composition; needs >= 3 images)
 QC11 batch differs from the reference batch (D50 +/-tol, D10 and D90 +/-2*tol, composition, KS test on size)
"""
import numpy as np
import pandas as pd
from scipy import stats

DEFAULTS = dict(min_particles=50, min_class_particles=30, very_few_class=10, unclassified_warn=0.10, unclassified_alert=0.25,
                min_spectrum_coverage=0.30, unmatched_warn=0.10, border_warn=0.20, outlier_warn=0.05,
                low_snr=5.0, low_snr_warn=0.10, tol_pct=15.0, area_pts=5.0, ks_p=0.01, ks_d=0.15)
RANK = {"ALERT": 0, "WARNING": 1, "INFO": 2}


def _a(level, rule, scope, item, metric, value, limit, msg):
    return dict(level=level, rule=rule, scope=scope, item=item, metric=metric, value=value, limit=limit, message=msg)


def add_size_outlier_flag(parts, z=3.5):
    """Flag particles whose size is extreme for their class in their image (modified z-score of log diameter)."""
    parts = parts.copy()
    parts["size_outlier"] = False
    for (_, cls), g in parts.groupby(["image", "chem_class"]):
        if cls in ("no_spectrum", "unclassified") or len(g) < 8:
            continue
        x = np.log(g["eq_diameter_um"].clip(lower=1e-6))
        mad = np.median(np.abs(x - x.median()))
        if mad > 0:
            parts.loc[g.index, "size_outlier"] = (0.6745 * (x - x.median()) / mad).abs() > z
    return parts


def image_checks(stats_df, parts, cfg=None):
    """Per-image data-quality rules. stats_df has one row per image (see run_pipeline)."""
    c = {**DEFAULTS, **(cfg or {})}
    out = []
    for r in stats_df.itertuples():
        img = r.image
        if r.n_particles_interior < c["min_particles"]:
            out.append(_a("WARNING", "QC01", "image", img, "particles", r.n_particles_interior, c["min_particles"],
                          f"Only {r.n_particles_interior} particles: size statistics may be unreliable"))
        g = parts[(parts["image"] == img) & ~parts["touches_border"]]
        for cls, n in g[~g["chem_class"].isin(["no_spectrum", "unclassified"])]["chem_class"].value_counts().items():
            if n < c["min_class_particles"]:
                out.append(_a("WARNING" if n < c["very_few_class"] else "INFO", "QC02", "image", img, f"n({cls})", int(n), c["min_class_particles"],
                              f"Only {n} {cls} particles: D90 and composition are uncertain"))
        if r.n_spectra:
            f = r.n_unclassified / r.n_spectra
            lvl = "ALERT" if f > c["unclassified_alert"] else "WARNING" if f > c["unclassified_warn"] else None
            if lvl:
                out.append(_a(lvl, "QC03", "image", img, "unclassified fraction", round(f, 3), c["unclassified_warn"],
                              f"{100 * f:.0f}% of spectra could not be classified with confidence"))
            if r.spectra_unmatched / r.n_spectra > c["unmatched_warn"]:
                out.append(_a("WARNING", "QC05", "image", img, "unmatched spectra fraction", round(r.spectra_unmatched / r.n_spectra, 3),
                              c["unmatched_warn"], f"{r.spectra_unmatched} spectra could not be matched to a particle (check x/y or calibration)"))
            if r.n_low_snr / r.n_spectra > c["low_snr_warn"]:
                out.append(_a("WARNING", "QC06", "image", img, "low-SNR fraction", round(r.n_low_snr / r.n_spectra, 3), c["low_snr_warn"],
                              f"{r.n_low_snr} spectra have SNR below {c['low_snr']:g}"))
        if r.frac_particles_with_spectrum < c["min_spectrum_coverage"]:
            out.append(_a("WARNING", "QC04", "image", img, "spectrum coverage", round(r.frac_particles_with_spectrum, 3),
                          c["min_spectrum_coverage"], "Few particles have a Raman spectrum: composition estimates are weak"))
        if r.border_fraction > c["border_warn"]:
            out.append(_a("WARNING", "QC07", "image", img, "border fraction", round(r.border_fraction, 3), c["border_warn"],
                          "Many particles touch the image border (excluded from statistics)"))
        gi = parts[(parts["image"] == img) & ~parts["touches_border"]]
        for cls, h in gi.groupby("chem_class"):
            if cls in ("no_spectrum", "unclassified") or len(h) < 8:
                continue
            f = h["size_outlier"].mean()
            if f > c["outlier_warn"] and h["size_outlier"].sum() >= 2:
                out.append(_a("WARNING", "QC08", "image", img, f"size outliers ({cls})", round(f, 3), c["outlier_warn"],
                              f"{int(h['size_outlier'].sum())} {cls} particles have extreme sizes (possible merged or fragmented particles)"))
    return out


def _rel(v, ref):
    return 100 * (v - ref) / ref if ref else np.nan


def consistency_checks(summary, target, cfg=None):
    """QC10: compare each image's target-class metrics with the median of the images in the same run."""
    c = {**DEFAULTS, **(cfg or {})}
    s = summary[(summary["chem_class"] == target) & (summary["image"] != "ALL IMAGES")]
    out = []
    if len(s) < 3:
        return out
    for metric in ["D50_um"]:                       # percentiles of ~50 particles are too noisy to alert on
        med = s[metric].median()
        for r in s.itertuples():
            d = _rel(getattr(r, metric), med)
            if abs(d) > c["tol_pct"]:
                out.append(_a("ALERT" if abs(d) > 2 * c["tol_pct"] else "WARNING", "QC10", "image", r.image, f"{target} {metric[:-3]}",
                              round(getattr(r, metric), 2), f"median {med:.2f} +/-{c['tol_pct']:g}%",
                              f"{target} {metric[:-3]} is {d:+.0f}% from the run median"))
    lim = 2 * c["area_pts"]                          # area share varies more between single images than between batches
    med = s["area_pct_of_classified"].median()
    for r in s.itertuples():
        d = r.area_pct_of_classified - med
        if abs(d) > lim:
            out.append(_a("ALERT" if abs(d) > 2 * lim else "WARNING", "QC10", "image", r.image, f"{target} area %",
                          round(r.area_pct_of_classified, 1), f"median {med:.1f} +/-{lim:g} pts",
                          f"{target} area share differs by {d:+.1f} percentage points from the run median"))
    return out


def batch_checks(batch_summary, parts_all, reference, target, cfg=None):
    """QC11: compare every batch with the reference batch.
    batch_summary: per-(batch, chem_class) table with D10/D50/D90 and area_pct_of_classified."""
    c = {**DEFAULTS, **(cfg or {})}
    out = []
    ref = batch_summary[batch_summary["batch"] == reference].set_index("chem_class")
    inner = parts_all[~parts_all["touches_border"] & ~parts_all["chem_class"].isin(["no_spectrum", "unclassified"])]
    for b, g in batch_summary.groupby("batch"):
        if b == reference:
            continue
        for r in g.itertuples():
            if r.chem_class not in ref.index:
                out.append(_a("WARNING", "QC11", "batch", b, f"class {r.chem_class}", "present", "absent in reference",
                              f"Class '{r.chem_class}' is not present in reference batch {reference}"))
                continue
            rr = ref.loc[r.chem_class]
            for metric, mult in [("D10_um", 2), ("D50_um", 1), ("D90_um", 2)]:     # tails are noisier: twice the tolerance
                if mult > 1 and min(r.n_particles, rr["n_particles"]) < c["min_class_particles"]:
                    continue
                lim = mult * c["tol_pct"]
                d = _rel(getattr(r, metric), rr[metric])
                if abs(d) > lim:
                    out.append(_a("ALERT" if abs(d) > 2 * lim else "WARNING", "QC11", "batch", b, f"{r.chem_class} {metric[:-3]}",
                                  round(getattr(r, metric), 2), f"ref {rr[metric]:.2f} +/-{lim:g}%",
                                  f"{r.chem_class} {metric[:-3]} is {d:+.0f}% vs reference batch {reference}"))
            a = inner[(inner["batch"] == b) & (inner["chem_class"] == r.chem_class)]["eq_diameter_um"]
            a0 = inner[(inner["batch"] == reference) & (inner["chem_class"] == r.chem_class)]["eq_diameter_um"]
            if len(a) >= 10 and len(a0) >= 10:
                ks = stats.ks_2samp(a, a0)
                if ks.pvalue < c["ks_p"] and ks.statistic > c["ks_d"]:
                    out.append(_a("WARNING", "QC11", "batch", b, f"{r.chem_class} size distribution", round(float(ks.statistic), 2),
                                  f"KS D<={c['ks_d']:g}", f"{r.chem_class} size distribution differs from {reference} (KS D={ks.statistic:.2f}, p={ks.pvalue:.1g})"))
            if r.chem_class == target:
                d = r.area_pct_of_classified - rr["area_pct_of_classified"]
                if abs(d) > c["area_pts"]:
                    out.append(_a("ALERT" if abs(d) > 2 * c["area_pts"] else "WARNING", "QC11", "batch", b, f"{target} area %",
                                  round(r.area_pct_of_classified, 1), f"ref {rr['area_pct_of_classified']:.1f} +/-{c['area_pts']:g} pts",
                                  f"{target} area share differs by {d:+.1f} percentage points vs {reference}"))
    return out


def to_frame(alerts):
    cols = ["level", "rule", "scope", "item", "metric", "value", "limit", "message"]
    if not alerts:
        alerts = [_a("INFO", "QC00", "run", "-", "-", "-", "-", "No QC alerts raised")]
    df = pd.DataFrame(alerts, columns=cols)
    return df.sort_values(["level", "rule"], key=lambda s: s.map(RANK) if s.name == "level" else s).reset_index(drop=True)
