#!/usr/bin/env python3
"""Main script - run the whole MDRS pipeline.

Single folder:
    python run_pipeline.py --input my_samples --refs my_refs --um-per-pixel 0.5 --out results
All batches at once (every sub-folder of --input-root that contains micrographs is one batch):
    python run_pipeline.py --input-root all_batches --refs my_refs --um-per-pixel 0.5 --out results
Use a saved model instead of retraining (see train_model.py):
    python run_pipeline.py --input my_samples --model my_model.joblib --um-per-pixel 0.5
Self-tests on synthetic data:
    python run_pipeline.py --demo            |   python run_pipeline.py --demo-batches

Stages: load_files -> process_images -> process_spectra -> correlate_data -> (qc_alerts) -> generate_reports
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import correlate_data as C
import generate_reports as R
import load_files as L
import process_images as PI
import process_spectra as PS
import qc_alerts as QC


# ------------------------------------------------------------------ helpers
def validate_against_truth(particles, truth, max_dist=8.0):
    """Compare detections with the synthetic ground truth (demo data only)."""
    rows = dict(truth_particles=0, detected_particles=0, matched=0)
    errs, ok, tot, unc = [], 0, 0, 0
    for img, t in truth.groupby("image"):
        d = particles[particles["image"] == img]
        if d.empty:
            continue
        dist, j = cKDTree(d[["x_px", "y_px"]].to_numpy()).query(t[["x", "y"]].to_numpy())
        hit = dist <= max_dist
        rows["truth_particles"] += len(t); rows["detected_particles"] += len(d); rows["matched"] += int(hit.sum())
        m, tm = d.iloc[j[hit]].reset_index(drop=True), t[hit].reset_index(drop=True)
        errs += list(100 * (m["eq_diameter_um"] - tm["true_diam_um"]) / tm["true_diam_um"])
        has = tm["has_spectrum"].to_numpy() & (m["chem_class"] != "no_spectrum").to_numpy()
        tot += int(has.sum()); unc += int(((m["chem_class"] == "unclassified") & has).sum())
        ok += int(((m["chem_class"] == tm["true_class"]) & has).sum())
    return pd.DataFrame({"metric": ["Detection recall (true particles found)", "Detection precision", "Median size error (%)",
                                    "Median absolute size error (%)", "Classification accuracy (particles with spectra)", "Unclassified fraction"],
                         "value": [rows["matched"] / max(rows["truth_particles"], 1), rows["matched"] / max(rows["detected_particles"], 1),
                                   float(np.median(errs)), float(np.median(np.abs(errs))), ok / max(tot, 1), unc / max(tot, 1)]})


def resolve_target(classes, requested):
    if requested and requested in classes:
        return requested
    if requested:
        print(f"warning: target class '{requested}' not in {list(classes)}; choosing automatically")
    api = [c for c in classes if "api" in c.lower()]
    return api[0] if api else sorted(classes)[0]


def load_library(refs, classifier, model, log):
    """Classifier + reference data, from a saved model or by training on reference folders."""
    if model:
        b = PS.load_model(model)
        log(f"loaded model {Path(model).name} ({b['report']['kind']}, CV accuracy {100 * b['report']['cv_accuracy']:.1f}%)")
        return dict(clf=b["model"], report=b["report"], prep=b["prep"], Xref=b["Xref"], yref=b["yref"], source=f"model {Path(model).name}")
    if not refs:
        raise SystemExit("Provide --refs (reference library) or --model (saved model).")
    spectra, labels = [], []
    for r in refs:
        s, l = L.load_reference_library(r)
        spectra += s; labels += list(l)
    prep = dict(grid=PS.DEFAULT_GRID)
    X, y = PS.preprocess(spectra, **prep), np.array(labels)
    clf, report = PS.train(X, y, classifier)
    log(f"{classifier.upper()} trained on {report['n']} reference spectra; CV accuracy {100 * report['cv_accuracy']:.1f}%")
    return dict(clf=clf, report=report, prep=prep, Xref=X, yref=y, source=f"{len(refs)} reference folder(s)")


def analyse_folder(input_dir, lib, cfg, log):
    images, spectra_files = L.find_files(input_dir)
    if not images:
        raise SystemExit(f"No micrographs found in {input_dir} (supported: {sorted(L.IMAGE_EXT)})")
    groups = L.group_spectra_by_image(images, spectra_files)
    log(f"{Path(input_dir).name}: {len(images)} micrographs, {len(spectra_files)} spectra files")
    min_area_px = max(10, int(np.pi * (cfg["min_diam_um"] / cfg["um_per_px"] / 2) ** 2))
    res, stats = [], []
    for im in images:
        gray = L.load_image(im)
        labels, df = PI.process_image(gray, cfg["um_per_px"], im.name, polarity=cfg["polarity"], min_area_px=min_area_px)
        spectra = [s for f in groups[im] for s in L.load_spectra_file(f)]
        unmatched, X, lab, snr = 0, np.empty((0, len(lib["prep"]["grid"]))), np.array([], dtype=object), np.array([])
        if spectra:
            X = PS.preprocess(spectra, **lib["prep"])
            lab, conf = PS.classify(lib["clf"], X, cfg["min_conf"])
            snr = PS.snr(spectra, **lib["prep"])
            df, unmatched = C.attach_spectra(df, labels, spectra, lab, conf, cfg["max_match_px"])
        else:
            df["chem_class"], df["confidence"], df["n_spectra"] = "no_spectrum", np.nan, 0
        stats.append(dict(image=im.name, n_particles=len(df), n_particles_interior=int((~df["touches_border"]).sum()),
                          n_spectra=len(spectra), spectra_unmatched=unmatched, n_unclassified=int((lab == "unclassified").sum()),
                          n_low_snr=int((snr < cfg["qc"]["low_snr"]).sum()), median_snr=float(np.median(snr)) if len(snr) else np.nan,
                          frac_particles_with_spectrum=float((df["chem_class"] != "no_spectrum").mean()) if len(df) else 0.0,
                          border_fraction=float(df["touches_border"].mean()) if len(df) else 0.0))
        log(f"  {im.name}: {len(df)} particles, {len(spectra)} spectra ({unmatched} unmatched)")
        res.append(dict(im=im, gray=gray, labels=labels, df=df, X=X, lab=lab))
    return res, pd.DataFrame(stats)


def write_outputs(out, res, stats, lib, cfg, params, truth, author, log):
    """Figures, QC, Excel and PDF for one folder. Returns (parts, summary, qc, ratio_tables, validation)."""
    out = Path(out); fig = out / "figures"; fig.mkdir(parents=True, exist_ok=True)
    keep = cfg["keep_border"]
    parts = QC.add_size_outlier_flag(pd.concat([r["df"] for r in res], ignore_index=True))
    summary, overview = C.summarize(parts, keep), C.image_overview(parts, keep)
    target = cfg["target"]
    cmap = R.class_colors(list(lib["yref"]) + list(parts["chem_class"].unique()))
    qc = QC.to_frame(QC.image_checks(stats, parts, cfg["qc"]) + QC.consistency_checks(summary, target, cfg["qc"]))

    pdf_imgs, ratio_tabs = [], []
    for r in res:
        im, df = r["im"], parts[parts["image"] == r["im"].name]
        a, d, h = fig / f"{im.stem}_annotated.png", fig / f"{im.stem}_distributions.png", fig / f"{im.stem}_ratio_map.png"
        R.save_annotated(r["gray"], r["labels"], df, cmap, a, im.name)
        R.save_distributions(df if keep else df[~df["touches_border"]], cmap, d, im.name)
        tab, pn, pa, n = R.ratio_map(df, r["gray"].shape, target, cfg["tiles"], cfg["min_tile_n"])
        R.save_ratio_heatmap(pn, pa, n, target, h, im.name, cfg["min_tile_n"])
        ratio_tabs.append(tab.assign(image=im.name))
        pdf_imgs.append((im.name, a, d, h))
    R.save_distributions(parts if keep else parts[~parts["touches_border"]], cmap, fig / "all_distributions.png", "All images")
    Xs, ls = np.vstack([r["X"] for r in res if len(r["X"])]), np.concatenate([r["lab"] for r in res if len(r["X"])])
    R.save_classifier_figs(lib["report"], lib["prep"]["grid"], lib["Xref"], lib["yref"], Xs, ls, PS.pca_fit(lib["Xref"]), cmap,
                           fig / "classifier_confusion.png", fig / "classifier_spectra.png")

    validation = validate_against_truth(parts, truth) if truth is not None else None
    rep = lib["report"]
    cm_df = pd.DataFrame(rep["confusion"], index=rep["classes"], columns=rep["classes"]).reset_index(names="true_class")
    sheets = {"Particles": parts.round(4), "Class_summary": summary.round(3), "Images": overview,
              "Image_QC_stats": stats.round(3), "QC_alerts": qc, "Ratio_map": pd.concat(ratio_tabs, ignore_index=True).round(2),
              "Classifier": cm_df, "Parameters": pd.DataFrame({"setting": list(params), "value": [str(v) for v in params.values()]})}
    if validation is not None:
        sheets["Validation"] = validation
    R.write_excel(out / "MDRS_results.xlsx", sheets)
    R.write_pdf(out / "MDRS_report.pdf", params, overview, summary, rep, pdf_imgs, fig / "all_distributions.png",
                (fig / "classifier_confusion.png", fig / "classifier_spectra.png"), validation, author, qc)
    n_a, n_w = int((qc.level == "ALERT").sum()), int((qc.level == "WARNING").sum())
    log(f"wrote {out}/MDRS_results.xlsx and MDRS_report.pdf   QC: {n_a} alert(s), {n_w} warning(s)")
    return parts, summary, qc, validation


def make_params(input_label, lib, cfg, classifier):
    return {"input": input_label, "classifier source": lib["source"], "classifier": lib["report"]["kind"],
            "calibration (um/pixel)": cfg["um_per_px"], "min confidence": cfg["min_conf"], "particle polarity": cfg["polarity"],
            "min particle diameter (um)": cfg["min_diam_um"], "spectrum-to-particle match radius (px)": cfg["max_match_px"],
            "border particles in statistics": cfg["keep_border"], "target class (ratio maps)": cfg["target"],
            "ratio-map tiles": cfg["tiles"], "QC size tolerance (%)": cfg["qc"]["tol_pct"]}


# ------------------------------------------------------------------ entry points
def run(input_dir, out_dir, lib, cfg, author="", truth=None, classifier="svm", t0=None):
    t0 = t0 or time.time()
    log = lambda m: print(f"[{time.time() - t0:5.1f}s] {m}", flush=True)
    res, stats = analyse_folder(input_dir, lib, cfg, log)
    return write_outputs(out_dir, res, stats, lib, cfg, make_params(str(input_dir), lib, cfg, classifier), truth, author, log)


def run_batch(root, out_dir, lib, cfg, author="", truth=None, reference=None, t0=None):
    t0 = t0 or time.time()
    log = lambda m: print(f"[{time.time() - t0:5.1f}s] {m}", flush=True)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    batches = [d for d in sorted(Path(root).iterdir()) if d.is_dir() and L.find_files(d)[0]]
    if not batches:
        raise SystemExit(f"No sub-folders with micrographs found in {root}")
    log(f"{len(batches)} batches: {', '.join(b.name for b in batches)}")
    all_parts, all_stats, all_qc, all_val = [], [], [], []
    for b in batches:
        res, stats = analyse_folder(b, lib, cfg, log)
        t = truth[truth["batch"] == b.name] if truth is not None and "batch" in truth else truth
        parts, summary, qc, val = write_outputs(out / b.name, res, stats, lib, cfg, make_params(str(b), lib, cfg, ""), t, author, log)
        all_parts.append(parts.assign(batch=b.name)); all_stats.append(stats.assign(batch=b.name))
        q = qc[qc["rule"] != "QC00"].copy(); q["item"] = b.name + "/" + q["item"]; all_qc.append(q)
        if val is not None:
            all_val.append(val.assign(batch=b.name))
    parts = pd.concat(all_parts, ignore_index=True)
    names = [b.name for b in batches]
    reference = reference if reference in names else next((n for n in names if "ref" in n.lower()), names[0])
    bsum = C.summarize(parts.assign(image=parts["batch"]), cfg["keep_border"])
    bsum = bsum[bsum["image"] != "ALL IMAGES"].rename(columns={"image": "batch"})
    qc = QC.to_frame([a for q in all_qc for a in q.to_dict("records")] +
                     QC.batch_checks(bsum, parts, reference, cfg["target"], cfg["qc"]))
    cmap = R.class_colors(list(lib["yref"]) + list(parts["chem_class"].unique()))
    figp = out / "batch_comparison.png"
    R.save_batch_comparison(bsum, parts, cfg["target"], reference, cfg["qc"]["tol_pct"], cfg["qc"]["area_pts"], cmap, figp)
    params = {"batch root": str(root), "batches": ", ".join(names), "reference batch": reference, **{k: v for k, v in make_params("", lib, cfg, "").items() if k != "input"}}
    R.write_excel(out / "BATCH_comparison.xlsx", {
        "Batch_summary": bsum.round(3), "QC_alerts": qc, "Image_QC_stats": pd.concat(all_stats, ignore_index=True).round(3),
        "Particles_all": parts.round(4), "Parameters": pd.DataFrame({"setting": list(params), "value": [str(v) for v in params.values()]})})
    R.write_batch_pdf(out / "BATCH_comparison.pdf", params, bsum, qc, figp, reference, author)
    n_a, n_w = int((qc.level == "ALERT").sum()), int((qc.level == "WARNING").sum())
    log(f"batch comparison written to {out} (reference: {reference})   QC total: {n_a} alert(s), {n_w} warning(s)")
    return parts, bsum, qc, (pd.concat(all_val) if all_val else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="one folder with micrographs and spectra")
    ap.add_argument("--input-root", help="folder whose sub-folders are batches (all processed at once)")
    ap.add_argument("--refs", nargs="+", help="reference library folder(s): one sub-folder per class")
    ap.add_argument("--model", help="saved model from train_model.py (used instead of --refs)")
    ap.add_argument("--out", default="mdrs_results")
    ap.add_argument("--um-per-pixel", type=float, default=1.0, help="image calibration (1.0 = results in pixels)")
    ap.add_argument("--classifier", choices=["svm", "knn", "rf"], default="svm")
    ap.add_argument("--min-confidence", type=float, default=0.7)
    ap.add_argument("--polarity", choices=["dark", "bright"], default="dark")
    ap.add_argument("--min-diam-um", type=float, default=1.0)
    ap.add_argument("--max-match-px", type=float, default=15.0)
    ap.add_argument("--keep-border", action="store_true")
    ap.add_argument("--target-class", help="class for ratio maps and QC (default: a class containing 'API')")
    ap.add_argument("--heatmap-tiles", type=int, default=4, help="ratio map is TILES x TILES")
    ap.add_argument("--qc-tol", type=float, default=15.0, help="QC relative tolerance for size metrics (%%)")
    ap.add_argument("--qc-reference", help="reference batch name for batch comparison (default: first batch containing 'ref')")
    ap.add_argument("--qc-fail", action="store_true", help="exit with status 2 if any QC ALERT is raised")
    ap.add_argument("--truth", help="ground_truth.csv (synthetic data only) for validation")
    ap.add_argument("--author", default="")
    ap.add_argument("--demo", action="store_true", help="synthetic single-folder test with validation")
    ap.add_argument("--demo-batches", action="store_true", help="synthetic 3-batch test (includes a drifted batch to trigger QC alerts)")
    a = ap.parse_args()

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.1f}s] {m}", flush=True)
    truth = pd.read_csv(a.truth) if a.truth else None
    if a.demo or a.demo_batches:
        import make_demo_data as M
        if a.demo:
            demo = M.generate(Path(a.out) / "demo_data"); a.input = str(demo / "samples")
        else:
            demo = M.generate_batches(Path(a.out) / "demo_data"); a.input_root = str(demo)
        a.refs, a.um_per_pixel, truth = [str(demo / "references")], M.UM_PER_PX, pd.read_csv(demo / "ground_truth.csv")
    if not (a.input or a.input_root):
        ap.error("give --input, --input-root, --demo or --demo-batches")

    lib = load_library(a.refs, a.classifier, a.model, log)
    cfg = dict(um_per_px=a.um_per_pixel, min_conf=a.min_confidence, polarity=a.polarity, min_diam_um=a.min_diam_um,
               max_match_px=a.max_match_px, keep_border=a.keep_border, tiles=a.heatmap_tiles, min_tile_n=3,
               target=resolve_target(lib["report"]["classes"], a.target_class), qc={**QC.DEFAULTS, "tol_pct": a.qc_tol})
    if a.input_root:
        _, _, qc, _ = run_batch(a.input_root, a.out, lib, cfg, a.author, truth, a.qc_reference, t0)
    else:
        _, _, qc, _ = run(a.input, a.out, lib, cfg, a.author, truth, a.classifier, t0)
    if a.qc_fail and (qc["level"] == "ALERT").any():
        print("QC ALERT raised - exiting with status 2")
        sys.exit(2)


if __name__ == "__main__":
    main()
