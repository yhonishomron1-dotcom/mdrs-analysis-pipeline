"""Module 3 - process_spectra: clean Raman spectra and classify them (e.g. API vs excipient).

Pre-processing : resample to a common axis -> Savitzky-Golay smoothing -> asymmetric-least-squares
                 baseline removal -> vector (L2) normalisation.
Classification : SVM, k-NN or random forest trained on a labelled reference library, with
                 cross-validated accuracy. Low-confidence predictions are labelled 'unclassified'.
Exploration    : PCA scores.
"""
import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

DEFAULT_GRID = np.arange(250, 1750, 2.0)      # cm-1, common axis for all spectra


def als_baseline(y, lam=1e5, p=0.01, niter=10):
    """Asymmetric least squares baseline (Eilers & Boelens)."""
    n = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
    P = lam * D.dot(D.T)
    w = np.ones(n)
    for _ in range(niter):
        z = spsolve(sparse.csc_matrix(sparse.diags(w) + P), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def preprocess(spectra, grid=DEFAULT_GRID, window=11, poly=3, lam=1e5, p=0.01):
    """List of spectrum dicts -> (n, len(grid)) matrix of cleaned, normalised spectra."""
    X = np.empty((len(spectra), len(grid)))
    for i, s in enumerate(spectra):
        y = np.interp(grid, s["wn"], s["y"])
        y = savgol_filter(y, window, poly)
        y = y - als_baseline(y, lam, p)
        X[i] = y / (np.linalg.norm(y) + 1e-12)
    return X


def make_classifier(kind="svm", n_min=10, **params):
    """params: svm -> C, gamma; knn -> n_neighbors; rf -> n_estimators, max_depth."""
    if kind == "svm":                      # calibrated so predict_proba gives usable confidences
        base = SVC(kernel="rbf", C=params.get("C", 10), gamma=params.get("gamma", "scale"))
        return CalibratedClassifierCV(base, cv=max(2, min(3, n_min)), ensemble=False)
    if kind == "knn":
        return KNeighborsClassifier(n_neighbors=params.get("n_neighbors", 5), metric="cosine", weights="distance")
    if kind == "rf":
        return RandomForestClassifier(n_estimators=params.get("n_estimators", 300),
                                      max_depth=params.get("max_depth"), random_state=0)
    raise ValueError("classifier must be svm, knn or rf")


def train(X, y, kind="svm", folds=5, params=None):
    """Fit on all reference spectra; also return cross-validated performance."""
    params = params or {}
    n_min = int(min(np.unique(y, return_counts=True)[1]))
    folds = min(folds, n_min)
    if folds < 2:
        raise ValueError("need at least 2 reference spectra per class")
    clf = make_classifier(kind, n_min=n_min, **params)
    pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0))
    classes = sorted(set(y))
    report = dict(kind=kind, params=params, classes=classes, n=len(y), cv_accuracy=float(np.mean(pred == y)),
                  confusion=confusion_matrix(y, pred, labels=classes))
    return clf.fit(X, y), report


def classify(clf, X, min_confidence=0.7):
    """Return (labels, confidence). Below min_confidence -> 'unclassified'."""
    proba = clf.predict_proba(X)
    best = proba.argmax(1)
    conf = proba[np.arange(len(X)), best]
    labels = np.where(conf >= min_confidence, clf.classes_[best], "unclassified")
    return labels, conf


def pca_fit(X, n=2):
    return PCA(n_components=n).fit(X)


def snr(spectra, grid=DEFAULT_GRID, window=11, poly=3, lam=1e5, p=0.01):
    """Rough signal-to-noise per spectrum: tallest baseline-corrected peak / std of (raw - smoothed)."""
    out = []
    for s in spectra:
        y = np.interp(grid, s["wn"], s["y"])
        sm = savgol_filter(y, window, poly)
        out.append(np.max(sm - als_baseline(sm, lam, p)) / max(np.std(y - sm), 1e-12))
    return np.array(out)


# ---------------------------------------------------------------- model persistence
def save_model(path, bundle):
    """Bundle = dict(model, report, prep, Xref, yref, ...). NOTE: joblib files are pickles - only load files you trust."""
    import joblib
    joblib.dump(bundle, path)


def load_model(path):
    import joblib
    b = joblib.load(path)
    missing = {"model", "report", "prep", "Xref", "yref"} - set(b)
    if missing:
        raise ValueError(f"{path} is not a valid model bundle (missing {sorted(missing)})")
    return b
