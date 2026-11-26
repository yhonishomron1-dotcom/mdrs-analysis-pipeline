"""Synthetic MDRS-style demo data with a known ground truth (so the pipeline can be validated).

Creates   <out>/samples/     3 micrographs (.tif, .png, .jpg) + Raman spectra in two file layouts
          <out>/references/  labelled reference spectra (API / Excipient)
          <out>/ground_truth.csv
API particles are small and fairly round; excipient particles are larger and more elongated.
Their Raman spectra overlap (peaks near 1440 / 1460 cm-1), baselines are fluorescent, noise is added.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import io
from skimage.draw import ellipse

UM_PER_PX = 0.5
WN = np.arange(200, 1800, 1.5)
PEAKS = {"API": [(620, 12, 0.5), (1005, 8, 1.0), (1440, 14, 0.7), (1605, 10, 0.9)],
         "Excipient": [(350, 14, 0.6), (850, 12, 0.8), (1090, 10, 0.9), (1125, 10, 1.0), (1460, 14, 0.6)]}


def raman(cls, rng, noise=0.03):
    y = np.zeros_like(WN)
    for c, w, a in PEAKS[cls]:
        y += a * rng.uniform(0.85, 1.15) * np.exp(-0.5 * ((WN - c - rng.normal(0, 2)) / w) ** 2)
    t = (WN - WN[0]) / (WN[-1] - WN[0])
    y += rng.uniform(0.3, 1.5) * (1 - 0.6 * t + rng.normal(0, 0.1) * t ** 2)       # fluorescence baseline
    return y + rng.normal(0, noise, WN.size)


def make_image(rng, size=1024, n_api=70, n_exc=25, api_um=6.0, api_gradient=False):
    specs = [("API", rng.lognormal(np.log(api_um / UM_PER_PX / 2), 0.3), rng.uniform(1.0, 1.4)) for _ in range(n_api)]
    specs += [("Excipient", rng.lognormal(np.log(22 / UM_PER_PX / 2), 0.25), rng.uniform(1.2, 2.2)) for _ in range(n_exc)]
    rng.shuffle(specs)
    placed, truth = [], []
    for cls, r, ar in specs:
        for _ in range(200):
            cx, cy = rng.uniform(40, size - 40, 2)
            if api_gradient and cls == "API":                       # API concentrated towards the right side
                cx = 40 + (size - 80) * rng.beta(3.0, 1.2)
            rmax = r * ar
            if all(np.hypot(cx - p[0], cy - p[1]) > rmax + p[2] + 6 for p in placed):
                break
        else:
            continue
        placed.append((cx, cy, rmax))
        truth.append(dict(cls=cls, x=cx, y=cy, r=r, ar=ar, th=rng.uniform(0, np.pi)))
    img = 0.85 + 0.08 * np.linspace(0, 1, size)[None, :] * np.ones((size, 1))       # uneven illumination
    for t in truth:
        rr, cc = ellipse(t["y"], t["x"], t["r"] * t["ar"] ** 0.5, t["r"] / t["ar"] ** 0.5, shape=img.shape, rotation=t["th"])
        img[rr, cc] = rng.uniform(0.2, 0.35)
    img = ndi.gaussian_filter(img, 1.0) + rng.normal(0, 0.015, img.shape)
    return np.clip(img, 0, 1), truth


def generate(out, seed=0):
    out = Path(out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    gt = []
    for k, (ext, layout) in enumerate([(".tif", "matrix"), (".png", "single"), (".jpg", "matrix")], 1):
        stem = f"sample_{k:02d}"
        img, truth = make_image(rng)
        io.imsave(str(out / "samples" / f"{stem}{ext}"), (img * 255).astype(np.uint8), check_contrast=False)
        keep = [t for t in truth if rng.random() < 0.75]                                  # Raman on ~75% of particles
        cols, files = [], []
        for t in truth:
            area = np.pi * t["r"] ** 2
            gt.append(dict(image=f"{stem}{ext}", x=t["x"], y=t["y"], true_class=t["cls"],
                           true_diam_um=2 * t["r"] * UM_PER_PX, has_spectrum=t in keep))
        for t in keep:
            px, py = t["x"] + rng.normal(0, 1), t["y"] + rng.normal(0, 1)
            cols.append((f"x{px:.1f}_y{py:.1f}", raman(t["cls"], rng)))
        if layout == "matrix":
            df = pd.DataFrame({"wavenumber": WN, **{n: s for n, s in cols}})
            df.to_csv(out / "samples" / f"{stem}_spectra.csv", index=False, float_format="%.5f")
        else:
            for n, s in cols:
                np.savetxt(out / "samples" / f"{stem}_{n}.txt", np.c_[WN, s], fmt="%.4f", delimiter="\t")
    pd.DataFrame(gt).to_csv(out / "ground_truth.csv", index=False)
    for cls in PEAKS:
        d = out / "references" / cls
        d.mkdir(parents=True, exist_ok=True)
        ref = pd.DataFrame({"wavenumber": WN, **{f"ref_{i:02d}": raman(cls, rng) for i in range(40)}})
        ref.to_csv(d / f"{cls}_reference.csv", index=False, float_format="%.5f")
    return out


if __name__ == "__main__":
    import sys
    print("demo data written to", generate(sys.argv[1] if len(sys.argv) > 1 else "demo_data"))


def generate_batches(out, seed=1):
    """Three batches for testing batch comparison and QC alerts.
      batch_A_reference : normal                     (3 images)
      batch_B_similar   : normal, different random draw (2 images)
      batch_C_drifted   : larger API (9 um vs 6 um), API concentrated on one side, and one image with noisy spectra
    Writes <out>/<batch>/..., <out>/references/..., <out>/ground_truth.csv (column 'batch')."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    plan = {"batch_A_reference": [dict()] * 3, "batch_B_similar": [dict()] * 2,
            "batch_C_drifted": [dict(api_um=9.0, api_gradient=True), dict(api_um=9.0, api_gradient=True, noise=0.30)]}
    gt = []
    for batch, imgs in plan.items():
        d = out / batch
        d.mkdir(parents=True, exist_ok=True)
        for k, opt in enumerate(imgs, 1):
            noise = opt.get("noise", 0.03)
            stem = f"{batch[:7]}_{k:02d}"
            img, truth = make_image(rng, api_um=opt.get("api_um", 6.0), api_gradient=opt.get("api_gradient", False))
            io.imsave(str(d / f"{stem}.tif"), (img * 255).astype(np.uint8), check_contrast=False)
            keep = [t for t in truth if rng.random() < 0.75]
            cols = []
            for t in truth:
                gt.append(dict(batch=batch, image=f"{stem}.tif", x=t["x"], y=t["y"], true_class=t["cls"],
                               true_diam_um=2 * t["r"] * UM_PER_PX, has_spectrum=t in keep))
            for t in keep:
                cols.append((f"x{t['x'] + rng.normal(0, 1):.1f}_y{t['y'] + rng.normal(0, 1):.1f}", raman(t["cls"], rng, noise)))
            pd.DataFrame({"wavenumber": WN, **{n: s for n, s in cols}}).to_csv(d / f"{stem}_spectra.csv", index=False, float_format="%.5f")
    pd.DataFrame(gt).to_csv(out / "ground_truth.csv", index=False)
    for cls in PEAKS:
        dd = out / "references" / cls
        dd.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"wavenumber": WN, **{f"ref_{i:02d}": raman(cls, rng) for i in range(40)}}).to_csv(
            dd / f"{cls}_reference.csv", index=False, float_format="%.5f")
    return out
