# MDRS analysis pipeline (Python)

## Project Status

⚠️ Research Prototype

This project demonstrates an MDRS-style workflow for particle morphology analysis, Raman spectral classification, QC screening, batch comparison, and automated reporting.

The pipeline has been tested only on synthetic datasets and has not been validated using real MDRS instrument data.


Batch analysis of Morphologically-Directed Raman Spectroscopy (MDRS) style data:
micrographs -> particle size/shape; Raman spectra -> chemical class (e.g. API vs excipient);
linked per particle, with ratio maps, QC alerts, an Excel workbook and a PDF report per batch.

## Quick start
    pip install -r requirements.txt
    python run_pipeline.py --demo-batches --out demo_results       # 3 synthetic batches incl. a drifted one (~35 s)
    python run_pipeline.py --demo --out demo_single                 # single synthetic folder with validation

    # your data - one folder
    python run_pipeline.py --input my_samples --refs my_refs --um-per-pixel 0.5 --out results
    # your data - ALL batches at once (each sub-folder of the root with micrographs = one batch)
    python run_pipeline.py --input-root all_batches --refs my_refs --um-per-pixel 0.5 --out results
    # train once, reuse the model
    python train_model.py --refs my_refs --out my_model.joblib
    python run_pipeline.py --input-root all_batches --model my_model.joblib --um-per-pixel 0.5 --out results

## The four added features
1. **Batch processing**: `--input-root`. Every batch gets its own report/workbook in `<out>/<batch>/`, plus
   `BATCH_comparison.pdf/.xlsx` comparing batches (size by class, composition, size distributions).
2. **Ratio heatmaps**: per image, the share of the target class (default: a class containing "API") per tile, by number
   and by area, among classified particles (`--heatmap-tiles N`, `--target-class NAME`). Tiles with < 3 classified particles
   are greyed out. With roughly 70 classified particles per image the grid is sparse: use few tiles or large fields of view.
   Tile values are also in the `Ratio_map` sheet.
3. **Model training**: `train_model.py` merges any number of reference folders, compares SVM / k-NN / random forest by
   cross-validation with a small grid search, runs a hold-out test, refits on all data and saves `.joblib` + `.txt` report.
   Keep adding measured reference spectra and retrain. Accuracy is only as good as the labelled spectra you supply.
4. **QC alerts**: screening rules written to the `QC_alerts` sheet, the PDF and the console. `--qc-fail` exits with status 2 on any ALERT
   (useful in automated runs); `--qc-tol` sets the size tolerance; `--qc-reference` picks the reference batch.

| Rule | Checks | Default limit |
|---|---|---|
| QC01 | few particles in an image | < 50 -> WARNING |
| QC02 | few particles of a class | < 30 INFO, < 10 WARNING |
| QC03 | unclassified spectra | > 10 % WARNING, > 25 % ALERT |
| QC04 | particles with a spectrum | < 30 % WARNING |
| QC05 | spectra not matched to a particle | > 10 % WARNING |
| QC06 | low signal-to-noise spectra (SNR < 5) | > 10 % WARNING |
| QC07 | particles touching the border | > 20 % WARNING |
| QC08 | size outliers within a class (modified z > 3.5) | > 5 % and >= 2 particles WARNING |
| QC10 | image vs the other images of the run (needs >= 3 images): target D50, area share | 15 % / 10 points (ALERT at 2x) |
| QC11 | batch vs reference batch: D50 +/-15 %, D10 and D90 +/-30 %, area share +/-5 points, KS test on size | ALERT at 2x |

All thresholds are in `qc_alerts.DEFAULTS`. They are screening defaults that I tuned on synthetic data, not regulatory
acceptance criteria: set limits appropriate to your own method and sample sizes. Percentiles from a few dozen particles are noisy,
which is why D10/D90 use wider limits.

## Modules (each usable on its own)
load_files.py, process_images.py, process_spectra.py, correlate_data.py, qc_alerts.py, generate_reports.py,
train_model.py, make_demo_data.py, run_pipeline.py (main).

## Input conventions
* **Micrographs**: .tif .tiff .png .jpg .jpeg .bmp; particles consistently darker (default) or brighter (`--polarity bright`) than background.
* **Calibration**: `--um-per-pixel`, otherwise lengths are in pixels.
* **Spectra** (.csv .txt .dat; .spc optional) must start with the image's file name:
  one spectrum per file `<image>_x123.4_y210.7.txt`, or many per file `<image>_spectra.csv` (column 1 wavenumber, one column per spectrum,
  header holds `x123.4_y210.7`). x = column, y = row in micrograph pixels.
* **Reference library**: one sub-folder per class, e.g. `refs/API/*.csv`, `refs/Excipient/*.csv`.
* **Batches**: one sub-folder per batch, each holding its micrographs and spectra.

## Limitations

Please read these limitations before using the pipeline.

- **Synthetic data only:** The workflow has been tested only on synthetic datasets. The demo spectra are intentionally well separated, so high classification accuracy on the synthetic examples should not be interpreted as indicative of performance on real MDRS data.

- **File formats:** Proprietary vendor formats (e.g. Renishaw WiRE, ENVI, Malvern project files) are not supported directly and must be exported to CSV/TXT format. Optional `.spc` support relies on the `spc-spectra` package and has not been validated on real datasets.

- **Image segmentation:** The segmentation workflow assumes reasonably uniform image contrast. Overlapping particles, agglomerates, debris, poor focus, or uneven illumination may require parameter tuning or alternative image-processing approaches.

- **Model files:** Saved `.joblib` models use Python pickle serialization. Only load model files that you created yourself or obtained from trusted sources.

- **Regulatory status:** This project is intended for research, evaluation, and educational purposes only. It does not include audit trails, electronic signatures, Part 11 compliance, validation documentation, or other controls required for regulated environments.

- **Not currently included:** GUI, Docker image, parallel processing, cloud deployment, database integration, or enterprise validation framework.
