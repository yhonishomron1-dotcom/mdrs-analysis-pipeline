"""Module 1 - load_files: auto-detect and load micrographs and Raman spectra.

Images : .tif .tiff .png .jpg .jpeg .bmp
Spectra: .csv .txt .dat (text tables, any common delimiter) and .spc (needs the optional
         package `spc-spectra`; untested here).  Proprietary formats (Renishaw WiRE, ENVI, ...)
         must first be exported to CSV/TXT with the vendor software.

Spectrum-file conventions (so spectra can be tied to particles):
  * One spectrum per file : <image_stem>_x123.4_y210.7.txt   (2 columns: wavenumber, intensity)
  * Many spectra per file : <image_stem>_spectra.csv         (column 1 = wavenumber; each further
                            column is one spectrum whose header contains its position, e.g. x123.4_y210.7)
  x / y are pixel coordinates in the matching micrograph (x = column, y = row).
"""
import re
import warnings
from pathlib import Path

import numpy as np
from skimage import io

IMAGE_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
SPECTRA_EXT = {".csv", ".txt", ".dat", ".spc"}
_POS = re.compile(r"x\s*[=_]?\s*(-?\d+(?:\.\d+)?)\s*[_;,\s]+y\s*[=_]?\s*(-?\d+(?:\.\d+)?)", re.I)


def find_files(folder):
    """Recursively list (images, spectra files) in a folder."""
    files = sorted(p for p in Path(folder).rglob("*") if p.is_file())
    return ([p for p in files if p.suffix.lower() in IMAGE_EXT],
            [p for p in files if p.suffix.lower() in SPECTRA_EXT])


def load_image(path):
    """Load any supported image as a 2-D float array scaled 0-1 (first page of multi-page TIFFs)."""
    img = io.imread(str(path))
    if img.ndim == 4:
        img = img[0]
    if img.ndim == 3:
        img = img[..., :3].astype(float) @ np.array([0.2125, 0.7154, 0.0721])
    img = img.astype(float)
    lo, hi = img.min(), img.max()
    return (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)


def _read_table(path):
    """Numeric table from a text file with an unknown delimiter. Returns (header_tokens|None, ndarray)."""
    header, rows, ncol = None, [], None
    for line in Path(path).read_text(errors="ignore").splitlines():
        tok = [t for t in re.split(r"[,;\t ]+", line.strip()) if t != ""]
        if not tok:
            continue
        try:
            vals = [float(t) for t in tok]
        except ValueError:
            if not rows:
                header = tok
            continue
        if ncol is None:
            ncol = len(vals)
        if len(vals) == ncol:
            rows.append(vals)
    if not rows:
        raise ValueError("no numeric data found")
    return header, np.array(rows)


def _position(text):
    m = _POS.search(text)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def load_spectra_file(path):
    """Return a list of spectrum dicts: wn, y, label, x, y_pos, source."""
    path = Path(path)
    out = []
    if path.suffix.lower() == ".spc":
        try:
            import spc_spectra
        except ImportError:
            warnings.warn(f"{path.name}: .spc needs `pip install spc-spectra`; skipped")
            return out
        f = spc_spectra.File(str(path))
        wn = np.asarray(f.x, float)
        for i, sub in enumerate(f.sub):
            out.append(dict(wn=wn, y=np.asarray(sub.y, float), label=f"{path.stem}_{i}",
                            x=None, y_pos=None, source=path.name))
        return out
    header, tab = _read_table(path)
    if tab.shape[1] < 2:
        raise ValueError("need at least 2 columns (wavenumber, intensity)")
    wn = tab[:, 0]
    order = np.argsort(wn)
    wn = wn[order]
    fx, fy = _position(path.stem)
    for j in range(1, tab.shape[1]):
        name = header[j] if header and len(header) == tab.shape[1] else (
            header[j - 1] if header and len(header) == tab.shape[1] - 1 else f"{path.stem}_{j}")
        px, py = _position(name)
        if px is None:
            px, py = fx, fy
        out.append(dict(wn=wn, y=tab[order, j], label=name, x=px, y_pos=py, source=path.name))
    return out


def group_spectra_by_image(images, spectra_files):
    """Assign each spectra file to the image whose stem is the longest prefix of the file name."""
    groups = {p: [] for p in images}
    for sp in spectra_files:
        cands = [im for im in images if sp.stem.startswith(im.stem)]
        if cands:
            groups[max(cands, key=lambda p: len(p.stem))].append(sp)
        else:
            warnings.warn(f"{sp.name}: no matching micrograph (file name must start with the image name)")
    return groups


def load_reference_library(folder):
    """Training library: one sub-folder per class (e.g. references/API, references/Excipient)."""
    spectra, labels = [], []
    for cls_dir in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        for f in sorted(cls_dir.rglob("*")):
            if f.suffix.lower() in SPECTRA_EXT:
                for s in load_spectra_file(f):
                    spectra.append(s)
                    labels.append(cls_dir.name)
    if not spectra:
        raise ValueError(f"no reference spectra found under {folder}")
    return spectra, np.array(labels)
