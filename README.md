# Complex SAR Classification: Signal Processing and Scattering-Aware Evaluation

This project studies how signal processing choices affect land-cover classification from Sentinel-1 complex synthetic aperture radar (SAR) data. It combines three experiment pipelines with a shared classifier and evaluates both ordinary classification accuracy and the physical severity of classification errors.

The repository is organized around three questions:

1. **Which parts of the SAR spectrum carry useful class information, and can a model adapt when that information is filtered?**
2. **How do complex-valued representations, sub-apertures, and downsampling affect classification?**
3. **Can training and evaluation account for the ordering of land-cover classes by scattering regime?**

The experiments use the seven classes `AG`, `FR`, `HD`, `HR`, `LD`, `IR`, and `WR`. The scripts load paired `HH` and `HV` complex channels and labels, represent each patch as four real-valued planes (real and imaginary parts of each channel), and use a stratified 70% / 15% / 15% train, validation, and test split.

## Repository map

| Path | What it contains |
|---|---|
| [`sar_sp_part1_spectral.py`](sar_sp_part1_spectral.py) | Part 1 source: frequency filtering and spectral band experiments. |
| [`sar_sp_part2_operators.py`](sar_sp_part2_operators.py) | Part 2 source: signal-processing invariants, representations, sub-apertures, and decimation. |
| [`sar_sp_part3_human_err.py`](sar_sp_part3_human_err.py) | Part 3 source: order-aware training, semi-supervised learning, and metric validation. |
| `sar_sp_part1_spectral.ipynb`, `sar_sp_part2_operators.ipynb`, `sar_sp_part3_human_err.ipynb` | Notebook versions for interactive use. The Python percent scripts are the editable source of truth. |
| [`outputs/`](outputs/) | Generated tables, figures, predictions, and verdict summaries from all three parts. Current outputs sit directly in this folder. `outputs/old_outputs/` keeps earlier results. |
| [`SAR_Signal_Processing_ECC_EMC.pptx`](SAR_Signal_Processing_ECC_EMC.pptx) | Project presentation. |

## Dataset and input format

The experiments use the stratified `S1SLC_CVDL` Sentinel-1 dataset. The scripts look for scene files in `./sslc-cvdl` when run locally. Each scene needs `HH`, `HV`, and label files in `.npy` or `.mat` format. The loader streams the scene patches into a local memory-mapped cache (`./_s1slc_cache`) so it does not need to keep the full dataset in RAM.

In Google Colab, the scripts first check common Drive locations and then attempt to download the shared dataset folder. If anonymous download fails, they offer a Google Drive mount fallback. Dataset files and the cache are not part of this repository.

Class abbreviations are kept as provided by the dataset: `AG`, `FR`, `HD`, `HR`, `LD`, `IR`, and `WR`. The split is stratified by class and uses seed 42. The default runs also use additional seeds for selected comparisons and paired bootstrap confidence intervals.

## The three experiment parts

### Part 1: spectral filtering

[`sar_sp_part1_spectral.py`](sar_sp_part1_spectral.py) applies low-pass, high-pass, and band-pass frequency masks. It compares three evaluation protocols:

- **Test only:** train on the original data, then evaluate filtered inputs.
- **Gain matched:** normalize filtered inputs to help separate overall energy loss from spectral-shape effects.
- **Retrained:** train and evaluate using the filtered representation.

The purpose is to distinguish a distribution shift at evaluation time from information that is actually missing after filtering. The current verdict table reports that retraining substantially recovers performance after test-only filtering, and that every tested spectral ring retained information above the majority-class baseline after retraining. See [`outputs/part1_verdicts.csv`](outputs/part1_verdicts.csv), [`outputs/exp3_freq_filtering.csv`](outputs/exp3_freq_filtering.csv), and [`outputs/exp7a_bandpass_sweep.csv`](outputs/exp7a_bandpass_sweep.csv).

### Part 2: signal-processing operators and input representations

[`sar_sp_part2_operators.py`](sar_sp_part2_operators.py) checks Parseval energy conservation and the convolution theorem, then compares complex input representations and azimuth sub-apertures. It also studies 2× and 4× decimation with and without anti-alias filtering, using both test-only and retrained evaluations.

The saved checks report numerical agreement for the two signal-processing invariants. In the current results, phase-only input carries class information, magnitude performs better than phase alone, and retraining improves the 2× anti-aliased multi-look condition over its test-only evaluation. See [`outputs/part2_verdicts.csv`](outputs/part2_verdicts.csv), [`outputs/exp12_representations_subaperture.csv`](outputs/exp12_representations_subaperture.csv), and [`outputs/exp4_sampling_aliasing.csv`](outputs/exp4_sampling_aliasing.csv).

### Part 3: scattering-aware learning and evaluation

[`sar_sp_part3_human_err.py`](sar_sp_part3_human_err.py) tests whether the structure of the class labels can guide learning and evaluation:

- **ListMLE:** adds a listwise ordering loss to cross-entropy, using a cost matrix derived from the classes' scattering order. Ablations compare the proposed ordering with random and reversed orderings.
- **Graceful degradation:** checks whether order-aware training preserves scattering-aware performance when inputs are filtered or decimated.
- **FixMatch:** compares a 5%-labeled supervised baseline, standard fixed-threshold FixMatch, and FixMatch with an EMC-calibrated confidence threshold.
- **Metric validation:** relates EMC to errors across regimes and checks how rankings change under alternative cost matrices.

The current saved results show that the order-aware loss improves EMC over cross-entropy and is better than random or reversed ordering in the reported ablation; it also retains higher EMC in 5 of 6 tested degradation conditions. FixMatch with the EMC threshold improves accuracy over the 5%-labeled baseline, but its difference from fixed-threshold FixMatch is not statistically significant. EMC tracks cross-regime errors well in the tested settings (`R² = 0.949`), while robustness across all tested cost matrices falls short of the script's target. These mixed results are captured in [`outputs/part3_verdicts.csv`](outputs/part3_verdicts.csv); detailed tables are [`outputs/exp5_listmle_ablations.csv`](outputs/exp5_listmle_ablations.csv), [`outputs/exp5_degradation_probe.csv`](outputs/exp5_degradation_probe.csv), [`outputs/exp6_fixmatch_ssl.csv`](outputs/exp6_fixmatch_ssl.csv), [`outputs/exp7c_metric_redundancy.csv`](outputs/exp7c_metric_redundancy.csv), and [`outputs/exp7d_W_sensitivity_emc.csv`](outputs/exp7d_W_sensitivity_emc.csv).

## Metrics

All metrics are calculated on the held-out test split unless a result explicitly names another protocol.

| Metric | Meaning |
|---|---|
| **ACC** | Overall fraction of correctly classified patches. |
| **ACC_reg** | Fraction whose predicted and true labels belong to the same scattering regime. |
| **ECC** | Expected cost score from the confusion matrix and the class cost matrix `W`. |
| **EMC** | Mean normalized cost of the misclassified examples, computed only over errors. |
| **BACC** | Mean per-class recall (balanced accuracy). |

`W` assigns different penalties to different confusions based on class order and scattering regime. ACC treats every wrong label equally; ECC and EMC reflect that some mistakes are more severe than others under this project’s chosen ordering. Read the metric definitions and cost-matrix construction in the shared code near the start of each script before comparing results to another study.

## Setup and run

Use Python 3.10 or newer and install the common dependencies:

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scipy h5py ipython
```

Install a PyTorch build appropriate for your system from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). A CUDA-capable GPU is recommended for full runs; the scripts automatically select CUDA when it is available and otherwise run on CPU.

Place the dataset under `./sslc-cvdl/` with scene files containing `HH`, `HV`, and `label` in their filenames. Then run an experiment from the repository root:

```bash
python sar_sp_part1_spectral.py
python sar_sp_part2_operators.py
python sar_sp_part3_human_err.py
```

Each script is a standalone pipeline and builds its own dataset cache and train/validation/test split. Full runs train models and can take substantial time, especially on CPU. The `DEBUG_MODE` setting near the top of each script reduces the sample count, epochs, seeds, and bootstrap draws for a quick smoke run; debug results should not be compared to the committed full-run results.

To use the notebooks instead, open the corresponding `.ipynb` file in Jupyter or Colab and run its cells from top to bottom. The notebooks are convenient for inspecting intermediate plots and tables; keep the Python scripts as the canonical source when making code changes.

## Reading the outputs

The scripts write generated files to `./outputs/` locally and `/content/outputs/` in Colab. Tables are CSV files, plots are PNGs, and `part1_sp_pred_full_e4.pkl`, `part2_pred_full.pkl`, and `part3_pred_full.pkl` contain saved prediction data used by the analysis. Each `part*_verdicts.csv` records the pipeline's pre-defined checks and their observed outcomes. A `FAIL` is a reported experiment result, not a claim that the script failed to run.

Part-specific archives created by older Colab runs may still be encountered, but the repository keeps the current results together in `outputs/`. The `outputs/old_outputs/` subfolder contains earlier/legacy artifacts and is not the current verdict set.

## Reproducibility notes

- Seeds, epoch counts, batch sizes, debug settings, and data paths are defined near the top of each script.
- The default split is stratified and seeded, but results depend on the exact dataset files and their labels.
- Bootstrap comparisons use paired resampling in the scripts; inspect the CSV confidence intervals and verdict columns rather than relying only on rounded point estimates.
- The experiment checklists encode specific thresholds chosen for this project. A failed check should be interpreted alongside its measured value and the experiment design.
