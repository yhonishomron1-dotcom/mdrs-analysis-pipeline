#!/usr/bin/env python3
"""Train, compare and save a Raman classification model from your own labelled reference spectra.

    python train_model.py --refs refs_batch1 refs_batch2 --out my_model.joblib
    python run_pipeline.py --input samples --model my_model.joblib ...

Reference folders have one sub-folder per class (e.g. API/, Excipient/). Several --refs folders are
merged, so you can keep adding measured reference spectra and retrain to improve accuracy.
Steps: pre-process -> 5-fold CV of SVM / k-NN / random forest -> small grid search on each ->
pick the best -> hold-out test (default 20 %) -> refit on all data -> save .joblib + text report.
Security: .joblib files are Python pickles. Only load model files you created or trust.
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import confusion_matrix

import load_files as L
import process_spectra as PS

GRIDS = {"svm": {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.1]},
         "knn": {"n_neighbors": [3, 5, 9]},
         "rf": {"n_estimators": [200, 400], "max_depth": [None, 10]}}


def _base(kind, params):
    """Plain (uncalibrated) estimator used for fast grid search."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    if kind == "svm":
        return SVC(kernel="rbf")
    if kind == "knn":
        return KNeighborsClassifier(metric="cosine", weights="distance")
    return RandomForestClassifier(random_state=0)


def train_and_save(refs_dirs, out_path, kinds=("svm", "knn", "rf"), grid_search=True, holdout=0.2, seed=0):
    spectra, labels = [], []
    for d in refs_dirs:
        s, l = L.load_reference_library(d)
        spectra += s; labels += list(l)
    y = np.array(labels)
    X = PS.preprocess(spectra)
    n_min = int(min(np.unique(y, return_counts=True)[1]))
    folds = min(5, n_min)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    lines = [f"Model training report - {datetime.now():%Y-%m-%d %H:%M}",
             f"Reference spectra: {len(y)}  classes: " + ", ".join(f"{c} ({int((y == c).sum())})" for c in sorted(set(y))),
             f"{folds}-fold cross-validation", ""]
    results = {}
    for k in kinds:
        base = _base(k, {})
        score = cross_val_score(base, X, y, cv=cv)
        best_p = {}
        if grid_search:
            gs = GridSearchCV(base, GRIDS[k], cv=cv).fit(X, y)
            best_p, score = gs.best_params_, cross_val_score(base.set_params(**gs.best_params_), X, y, cv=cv)
        results[k] = dict(mean=float(score.mean()), sd=float(score.std()), params=best_p)
        lines.append(f"{k:>4}: CV accuracy {100 * score.mean():.1f}% +/- {100 * score.std():.1f}%  params {best_p or 'default'}")
    best = max(results, key=lambda k: (results[k]["mean"], -results[k]["sd"]))
    lines += ["", f"Selected: {best}"]
    if holdout and n_min >= 5:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=holdout, stratify=y, random_state=seed)
        m = PS.make_classifier(best, n_min=int(min(np.unique(ytr, return_counts=True)[1])), **results[best]["params"]).fit(Xtr, ytr)
        pred = m.predict(Xte)
        lines.append(f"Hold-out test ({len(yte)} spectra): accuracy {100 * np.mean(pred == yte):.1f}%")
        lines.append("Confusion (rows = true, cols = predicted, order " + ", ".join(sorted(set(y))) + "):")
        lines.append(str(confusion_matrix(yte, pred, labels=sorted(set(y)))))
    model, report = PS.train(X, y, best, folds, results[best]["params"])
    bundle = dict(model=model, report=report, prep=dict(grid=PS.DEFAULT_GRID), Xref=X, yref=y, kind=best,
                  comparison=results, created=datetime.now().isoformat(timespec="seconds"), sklearn_version=sklearn.__version__)
    PS.save_model(out_path, bundle)
    Path(str(out_path) + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines)); print(f"\nsaved {out_path}")
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", nargs="+", required=True)
    ap.add_argument("--out", default="mdrs_model.joblib")
    ap.add_argument("--no-grid-search", action="store_true")
    ap.add_argument("--holdout", type=float, default=0.2)
    a = ap.parse_args()
    train_and_save(a.refs, a.out, grid_search=not a.no_grid_search, holdout=a.holdout)
