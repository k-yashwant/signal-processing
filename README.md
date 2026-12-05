# Complex SAR Classification: Signal Processing & Scattering-Aware Evaluation (`ECC` / `EMC`)

This folder contains the three standalone experiment pipelines (written in `# %%` cell format) for Sentinel-1 complex SAR land-cover classification (`S1SLC_CVDL`, 7 classes: `AG, FR, HD, HR, LD, IR, WR`), signal-processing operator verification, and scattering-aware evaluation (`ECC` / `EMC` adapted from Zhao et al., NeurIPS 2024).

> **Note:** Unexecuted `.ipynb` files are omitted here; the `.py` files are the clean source of truth, and executed `.ipynb` notebooks with saved cell outputs can be added after running.

## Experiment Scripts

| Script | Scope | Key Outputs |
|---|---|---|
| `sar_sp_part1_spectral.py` | **Exp 3 & 7a:** Spectral filtering (`LPF`, `HPF`, `Band-pass` rings) across 3 seeds with `test_only`, `test_only_gain`, and 4-epoch `retrain` | `exp3_freq_filtering.csv`, `exp7a_bandpass_sweep.csv`, `exp3_exp7a_vs_baseline.csv`, `part1_verdicts.csv` |
| `sar_sp_part2_operators.py` | **Invariants, Exp 1–2, 7b & 4:** Parseval's theorem, class radial PSD, convolution theorem, complex representations & sub-apertures (3 seeds), and `2x`/`4x` decimation/anti-aliasing (`test_only` + `retrain`) | `fig_parseval_psd.png`, `exp12_representations_subaperture.csv`, `exp7b_seed_study.csv`, `exp4_sampling_aliasing.csv`, `part2_verdicts.csv` |
| `sar_sp_part3_human_err.py` | **Exp 5, 6 & 7c–d:** `ListMLE` order-aware training + graceful degradation probe, `FixMatch + EMC` semi-supervised learning, `EMC` vs. cross-regime error $R^2$, and cost-matrix $W$ sensitivity | `exp5_listmle_ablations.csv`, `exp5_degradation_probe.csv`, `exp6_fixmatch_ssl.csv`, `exp7c_metric_redundancy.csv`, `exp7d_W_sensitivity_emc.csv`, `part3_verdicts.csv` |

---

## Converting `.py` to `.ipynb`

### Option 1: Using `jupytext` (recommended)

```bash
pip install jupytext
jupytext --to notebook sar_sp_part1_spectral.py sar_sp_part2_operators.py sar_sp_part3_human_err.py
```

### Option 2: Built-in Python (no extra packages)

Run from inside `final/`:

```bash
python3 - <<'EOF'
import glob, json

for py_path in sorted(glob.glob("sar_sp_part*.py")):
    cells, cur_type, cur_lines = [], None, []

    def flush():
        if cur_type is None:
            return
        src = "\n".join(cur_lines).rstrip()
        lines = [l + "\n" for l in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        if cur_type == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines})

    with open(py_path) as f:
        for line in f.read().splitlines():
            if line.strip() == "# %% [markdown]":
                flush(); cur_type, cur_lines = "markdown", []
            elif line.strip() == "# %%":
                flush(); cur_type, cur_lines = "code", []
            elif cur_type is not None:
                cur_lines.append((line[2:] if line.startswith("# ") else ("" if line == "#" else line)) if cur_type == "markdown" else line)
    flush()

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = py_path[:-3] + ".ipynb"
    with open(nb_path, "w") as f:
        json.dump(nb, f, indent=1)
    print("Wrote", nb_path)
EOF
```

---

## Running in Google Colab

1. Convert the `.py` files to `.ipynb` using either option above and upload them to Google Colab (**Runtime -> Change runtime type -> T4 GPU**).
2. Click **Runtime -> Run all**. Each notebook automatically resolves the stratified `S1SLC_CVDL` dataset (`59,564` patches, `~4.77 GB`) by:
   - Checking `/content/sslc-cvdl` or `/content/drive/MyDrive/{sslc-cvdl,Stratifed,Stratified}`, or
   - Downloading automatically via `gdown` from the shared Google Drive folder (`1Ah8IkX6xQdkoegvtBJZ3uokgrndsE-gp`), with automatic fallback to `drive.mount("/content/drive")` if Drive rate-limits anonymous downloads.
3. Outputs are written to `/content/outputs/` and archived to `/content/part1_outputs.zip`, `/content/part2_outputs.zip`, and `/content/part3_outputs.zip`.
4. Save/download the executed `.ipynb` notebooks (with outputs intact) to commit/push alongside the results.
