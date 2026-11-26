"""Module 5 - generate_reports: annotated micrographs, plots, Excel workbook and PDF report."""
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from skimage import segmentation

PALETTE = ["#1D9E75", "#D85A30", "#378ADD", "#BA7517", "#7F77DD", "#D4537E"]
NEUTRAL = {"unclassified": "#888780", "no_spectrum": "#D3D1C7"}
TEAL, DARK, GRAY = colors.HexColor("#0F6E56"), colors.HexColor("#2C2C2A"), colors.HexColor("#888780")


def class_colors(classes):
    named = [c for c in sorted(set(classes)) if c not in NEUTRAL]
    out = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(named)}
    out.update({c: NEUTRAL[c] for c in set(classes) if c in NEUTRAL})
    return out


def _style():
    plt.rcParams.update({"figure.dpi": 150, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def save_annotated(gray, labels, df, cmap, path, title=""):
    """Micrograph with particle outlines coloured by chemical class."""
    _style()
    lut = np.zeros((labels.max() + 2, 4))
    for pid, cls in zip(df["particle_id"], df["chem_class"]):
        lut[pid] = matplotlib.colors.to_rgba(cmap.get(cls, "#888780"), 0.35)
    rgb = np.dstack([gray] * 3)
    fill = lut[labels]
    rgb = rgb * (1 - fill[..., 3:]) + fill[..., :3] * fill[..., 3:]
    edge = segmentation.find_boundaries(labels, mode="outer")
    rgb[edge] = [0.1, 0.1, 0.1]
    fig, ax = plt.subplots(figsize=(6, 6.3))
    ax.imshow(rgb); ax.axis("off"); ax.set_title(title)
    present = [c for c in cmap if c in set(df["chem_class"])]
    ax.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=cmap[c], label=c) for c in present],
              loc="lower center", ncol=len(present), bbox_to_anchor=(0.5, -0.07), frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def save_distributions(df, cmap, path, title=""):
    """Size histogram, cumulative size curve and aspect-ratio vs circularity, per class."""
    _style()
    d = df[df["chem_class"] != "no_spectrum"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    if len(d):
        bins = np.linspace(0, max(d["eq_diameter_um"].max(), 1), 25)
        for cls, g in d.groupby("chem_class"):
            ax[0].hist(g["eq_diameter_um"], bins=bins, alpha=0.6, color=cmap[cls], label=f"{cls} (n={len(g)})")
            v = np.sort(g["eq_diameter_um"])
            ax[1].plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=cmap[cls], lw=1.8)
            ax[2].scatter(g["aspect_ratio"], g["circularity"], s=10, alpha=0.6, color=cmap[cls])
        ax[0].legend(frameon=False)
    ax[0].set(xlabel="Equivalent diameter (um)", ylabel="Count", title="Size distribution")
    ax[1].set(xlabel="Equivalent diameter (um)", ylabel="Cumulative % (number)", title="Cumulative size")
    ax[2].set(xlabel="Aspect ratio", ylabel="Circularity", title="Morphology")
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def save_classifier_figs(report, grid, Xref, yref, Xs, ls, pca, cmap, path_conf, path_spec):
    _style()
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    cm_, cl = report["confusion"], report["classes"]
    ax.imshow(cm_, cmap="Blues"); ax.grid(False)
    ax.set_xticks(range(len(cl))); ax.set_xticklabels(cl); ax.set_yticks(range(len(cl))); ax.set_yticklabels(cl)
    ax.set(xlabel="Predicted", ylabel="True", title=f"Cross-validated ({report['kind']})")
    for i in range(len(cl)):
        for j in range(len(cl)):
            ax.text(j, i, int(cm_[i, j]), ha="center", va="center", color="white" if cm_[i, j] > cm_.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path_conf); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for cls in sorted(set(ls)):
        if cls == "unclassified":
            continue
        m, s = Xs[ls == cls].mean(0), Xs[ls == cls].std(0)
        ax[0].plot(grid, m, color=cmap.get(cls), label=f"{cls} (n={int((ls == cls).sum())})")
        ax[0].fill_between(grid, m - s, m + s, color=cmap.get(cls), alpha=0.2, lw=0)
    ax[0].set(xlabel="Raman shift (cm-1)", ylabel="Normalised intensity", title="Mean sample spectra by predicted class")
    ax[0].legend(frameon=False)
    Pr, Ps = pca.transform(Xref), pca.transform(Xs)
    for cls in sorted(set(yref)):
        ax[1].scatter(*Pr[yref == cls].T, s=18, facecolors="none", edgecolors=cmap.get(cls), label=f"reference {cls}")
    for cls in sorted(set(ls)):
        ax[1].scatter(*Ps[ls == cls].T, s=8, marker="x", color=cmap.get(cls, "#888780"), alpha=0.6)
    ax[1].set(xlabel=f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}%)",
              ylabel=f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}%)", title="PCA (x = sample spectra)")
    ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(path_spec); plt.close(fig)


def write_excel(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)


def write_pdf(path, params, overview, summary, report, per_image, batch_fig, class_figs, validation=None, author="", qc=None):
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=DARK)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=14, textColor=TEAL, spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, textColor=DARK, spaceBefore=8)
    title = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=22, textColor=TEAL, alignment=0)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5)
    smallb = ParagraphStyle("sb", parent=small, fontName="Helvetica-Bold", textColor=colors.white)

    def img(p, w):
        with Image.open(p) as im_:
            a, b = im_.size
        return RLImage(str(p), width=w * cm, height=w * cm * b / a)

    def tab(df, widths=None, fmt="{:.2f}"):
        rows = [[Paragraph(str(c).replace("_", " "), smallb) for c in df.columns]]
        for r in df.itertuples(index=False):
            rows.append([Paragraph(fmt.format(v) if isinstance(v, float) else str(v), small) for v in r])
        t = Table(rows, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1, hAlign="LEFT")
        style = [("BACKGROUND", (0, 0), (-1, 0), TEAL), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D3D1C7")),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
        if "level" in df.columns:
            tint = {"ALERT": "#F7C1C1", "WARNING": "#FAEEDA"}
            style += [("BACKGROUND", (0, i), (-1, i), colors.HexColor(tint[v])) for i, v in enumerate(df["level"], 1) if v in tint]
        t.setStyle(TableStyle(style))
        return t

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(GRAY)
        c.drawString(2 * cm, 1.2 * cm, "MDRS analysis pipeline report")
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
        c.restoreState()

    st = [Spacer(1, 0.8 * cm), Paragraph("MDRS analysis report", title),
          Paragraph(f"Particle morphology and Raman chemical classification<br/>{author + '<br/>' if author else ''}"
                    f"Generated {datetime.now():%Y-%m-%d %H:%M}", body),
          Paragraph("Analysis settings", h2),
          tab(pd.DataFrame({"setting": list(params), "value": [str(v) for v in params.values()]}), [6, 10], "{}"),
          Paragraph("Images analysed", h2), tab(overview, [5, 3.5, 3.5, 4], "{:.2f}"),
          Paragraph("Summary by chemical class", h2)]
    cols = ["image", "chem_class", "n_particles", "pct_of_classified_number", "area_pct_of_classified", "D10_um", "D50_um", "D90_um", "mean_circularity", "mean_aspect_ratio"]
    st.append(tab(summary[cols].round(2), [2.6, 1.9, 1.3, 1.8, 1.8, 1.2, 1.2, 1.2, 1.5, 1.5]))
    st.append(Paragraph("Percentages refer to particles that have a Raman spectrum. Area percentage = share of their projected area "
                        "(surface-area coverage). Diameters are equivalent circle diameters (number-weighted). "
                        "Particles touching the image border are excluded.", small))
    if qc is not None:
        st += [PageBreak(), Paragraph("QC alerts", h1),
               Paragraph("Screening rules for data quality, size outliers and variation between images. Thresholds are defaults "
                         "(see qc_alerts.py) and are not regulatory acceptance criteria.", body), Spacer(1, 6),
               tab(qc[["level", "rule", "item", "message"]], [2.1, 1.2, 3.4, 10.3], "{}")]
    st += [PageBreak(), Paragraph("Chemical classification", h1),
           Paragraph(f"A <b>{report['kind'].upper()}</b> classifier was trained on {report['n']} reference spectra "
                     f"({', '.join(report['classes'])}). Five-fold cross-validated accuracy: <b>{100 * report['cv_accuracy']:.1f}%</b>. "
                     "Predictions below the confidence threshold are labelled 'unclassified'. Cross-validation measures "
                     "performance on spectra like the training library only; validate on independent reference measurements.", body),
           Spacer(1, 6), img(class_figs[0], 6.5), Spacer(1, 6), img(class_figs[1], 17), PageBreak(),
           Paragraph("All images combined", h1), img(batch_fig, 17)]
    for name, annotated, dist, heat in per_image:
        st += [PageBreak(), Paragraph(name, h1), img(annotated, 10.5), Spacer(1, 4), img(dist, 17), Spacer(1, 4), img(heat, 13)]
    if validation is not None:
        st += [PageBreak(), Paragraph("Validation against synthetic ground truth", h1),
               Paragraph("The demo data are generated with a known answer. Detections are matched to true particles by position.", body),
               Spacer(1, 6), tab(validation, [8, 5], "{:.3f}")]
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=2 * cm, title="MDRS analysis report", author=author).build(st, onFirstPage=footer, onLaterPages=footer)


# ------------------------------------------------------------------ ratio heatmaps
def ratio_map(df, shape, target, tiles=4, min_n=3):
    """Share of the target class (e.g. API) per image tile, among classified particles.
    Returns (table, pct_by_number, pct_by_area, n_per_tile); tiles with fewer than min_n particles are NaN."""
    d = df[~df["chem_class"].isin(["no_spectrum", "unclassified"])]
    ey, ex = np.linspace(0, shape[0], tiles + 1), np.linspace(0, shape[1], tiles + 1)
    pn, pa = np.full((tiles, tiles), np.nan), np.full((tiles, tiles), np.nan)
    n = np.zeros((tiles, tiles), int)
    rows = []
    for i in range(tiles):
        for j in range(tiles):
            sel = d[(d["y_px"] >= ey[i]) & (d["y_px"] < ey[i + 1]) & (d["x_px"] >= ex[j]) & (d["x_px"] < ex[j + 1])]
            n[i, j] = len(sel)
            if len(sel) >= min_n:
                t = sel[sel["chem_class"] == target]
                pn[i, j], pa[i, j] = 100 * len(t) / len(sel), 100 * t["area_um2"].sum() / sel["area_um2"].sum()
            rows.append(dict(tile_row=i, tile_col=j, x_from_px=ex[j], x_to_px=ex[j + 1], y_from_px=ey[i], y_to_px=ey[i + 1],
                             n_classified=len(sel), target_pct_number=pn[i, j], target_pct_area=pa[i, j]))
    return pd.DataFrame(rows), pn, pa, n


def save_ratio_heatmap(pn, pa, n, target, path, title="", min_n=3):
    _style()
    cm_ = matplotlib.colormaps["YlGn"].copy(); cm_.set_bad("#E8E6DE")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.9))
    for a, arr, lab in [(ax[0], pn, f"{target} share by number (%)"), (ax[1], pa, f"{target} share by area (%)")]:
        im = a.imshow(np.ma.masked_invalid(arr), cmap=cm_, vmin=0, vmax=100)
        a.grid(False); a.set_xticks([]); a.set_yticks([]); a.set_title(lab)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                txt = f"{arr[i, j]:.0f}\nn={n[i, j]}" if not np.isnan(arr[i, j]) else f"n={n[i, j]}"
                a.text(j, i, txt, ha="center", va="center", fontsize=7, color="black")
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(f"{title}  -  {target} ratio map (grey: fewer than {min_n} classified particles)", fontsize=8.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------ batch comparison
def save_batch_comparison(bsum, parts_all, target, reference, tol_pct, area_pts, cmap, path):
    _style()
    batches = list(dict.fromkeys(bsum["batch"]))
    classes = [c for c in sorted(bsum["chem_class"].unique())]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    w = 0.8 / max(len(classes), 1)
    for k, cls in enumerate(classes):
        g = bsum[bsum["chem_class"] == cls].set_index("batch").reindex(batches)
        x = np.arange(len(batches)) + k * w - 0.4 + w / 2
        err = np.vstack([(g["D50_um"] - g["D10_um"]).fillna(0), (g["D90_um"] - g["D50_um"]).fillna(0)])
        ax[0].bar(x, g["D50_um"], w * 0.9, yerr=err, capsize=2, color=cmap.get(cls), label=cls)
        if cls == target and reference in batches:
            r = g.loc[reference, "D50_um"]
            ax[0].axhspan(r * (1 - tol_pct / 100), r * (1 + tol_pct / 100), color=cmap.get(cls), alpha=0.12, lw=0)
    ax[0].set_xticks(range(len(batches))); ax[0].set_xticklabels(batches, rotation=20, ha="right")
    ax[0].set(ylabel="D50 and D10-D90 (um)", title=f"Size by batch (band: ref {target} D50 +/-{tol_pct:g}%)"); ax[0].legend(frameon=False)
    t = bsum[bsum["chem_class"] == target].set_index("batch").reindex(batches)
    ax[1].bar(range(len(batches)), t["area_pct_of_classified"], color=cmap.get(target))
    if reference in batches and not np.isnan(t.loc[reference, "area_pct_of_classified"]):
        r = t.loc[reference, "area_pct_of_classified"]
        ax[1].axhspan(r - area_pts, r + area_pts, color="#888780", alpha=0.18, lw=0)
    ax[1].set_xticks(range(len(batches))); ax[1].set_xticklabels(batches, rotation=20, ha="right")
    ax[1].set(ylabel=f"{target} area share (%)", title=f"Composition (band: ref +/-{area_pts:g} pts)")
    inner = parts_all[~parts_all["touches_border"] & (parts_all["chem_class"] == target)]
    for k, b in enumerate(batches):
        v = np.sort(inner[inner["batch"] == b]["eq_diameter_um"])
        if len(v):
            ax[2].plot(v, 100 * np.arange(1, len(v) + 1) / len(v), lw=2.6 if b == reference else 1.4,
                       color=PALETTE[k % len(PALETTE)] if b != reference else "#2C2C2A", label=b)
    ax[2].set(xlabel="Equivalent diameter (um)", ylabel="Cumulative % (number)", title=f"{target} size distributions"); ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def write_batch_pdf(path, params, bsum, qc, fig_path, reference, author=""):
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=DARK)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=14, textColor=TEAL, spaceAfter=6)
    title = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=22, textColor=TEAL, alignment=0)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5)
    smallb = ParagraphStyle("sb", parent=small, fontName="Helvetica-Bold", textColor=colors.white)

    def tab(df, widths, fmt="{:.2f}"):
        rows = [[Paragraph(str(c).replace("_", " "), smallb) for c in df.columns]]
        for r in df.itertuples(index=False):
            rows.append([Paragraph(fmt.format(v) if isinstance(v, float) else str(v), small) for v in r])
        t = Table(rows, colWidths=[w * cm for w in widths], repeatRows=1, hAlign="LEFT")
        style = [("BACKGROUND", (0, 0), (-1, 0), TEAL), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D3D1C7")),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        if "level" in df.columns:
            tint = {"ALERT": "#F7C1C1", "WARNING": "#FAEEDA"}
            style += [("BACKGROUND", (0, i), (-1, i), colors.HexColor(tint[v])) for i, v in enumerate(df["level"], 1) if v in tint]
        t.setStyle(TableStyle(style))
        return t

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(GRAY)
        c.drawString(2 * cm, 1.2 * cm, "MDRS batch comparison"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
        c.restoreState()

    with Image.open(fig_path) as im_:
        a, b = im_.size
    W = 17 * cm
    cols = ["batch", "chem_class", "n_particles", "pct_of_classified_number", "area_pct_of_classified", "D10_um", "D50_um", "D90_um", "mean_circularity", "mean_aspect_ratio"]
    st = [Spacer(1, 0.6 * cm), Paragraph("MDRS batch comparison", title),
          Paragraph(f"Reference batch: <b>{reference}</b><br/>{author + '<br/>' if author else ''}Generated {datetime.now():%Y-%m-%d %H:%M}", body),
          Spacer(1, 8), tab(pd.DataFrame({"setting": list(params), "value": [str(v) for v in params.values()]}), [6, 11], "{}"),
          Spacer(1, 8), Paragraph("Summary by batch and chemical class", h1), tab(bsum[cols].round(2), [2.6, 1.8, 1.3, 1.8, 1.8, 1.3, 1.3, 1.3, 1.4, 1.4]),
          PageBreak(), Paragraph("Batch-to-batch comparison", h1), RLImage(str(fig_path), width=W, height=W * b / a),
          Spacer(1, 8), Paragraph("QC alerts", h1),
          Paragraph("Screening rules, not regulatory acceptance criteria. Per-batch details are in each batch folder's report.", body), Spacer(1, 6),
          tab(qc[["level", "rule", "scope", "item", "message"]], [2.1, 1.2, 1.4, 3.4, 8.9], "{}")]
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                      title="MDRS batch comparison", author=author).build(st, onFirstPage=footer, onLaterPages=footer)
