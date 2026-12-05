# %% [markdown]
# # Complex SAR Classification: Signal Processing & Scattering-Aware Evaluation (`ECC` / `EMC`)
#
# Experiments on Sentinel-1 SLC (`S1SLC_CVDL`) patches (276,571 complex-valued HH+HV patches across 7 land-cover classes), streamed from disk to keep CPU memory usage low.
#
# **Outline**
# 1. **Data streaming & splitting:** Memory-mapped loading into `float16` `[Re(HH), Im(HH), Re(HV), Im(HV)]` tensors and a stratified 70/15/15 split.
# 2. **Scattering-aware metrics (`ECC`, `EMC`):** Cost matrix $W$ based on radar scattering regimes and evaluation metrics adapted from Zhao et al. (NeurIPS 2024).
# 3. **Signal processing operators & input representations:** Complex vs. magnitude vs. phase, 2D convolution theorem check, radial LPF/HPF, azimuth sub-apertures, and decimation/aliasing.
# 4. **Statistical checks:** Bootstrap confidence intervals, band-pass sweeps, multi-seed comparison, metric correlation, and cost-matrix sensitivity.

# %% [markdown]
# ## 0. Configuration
# Centralized configuration cell. Set `DEBUG_MODE = True` for a quick subset run (~2,000 patches) or `False` for the full dataset.

# %%
import json, math, os, random, time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from torch.utils.data import DataLoader, Dataset

DATA_PATH = "/kaggle/input/datasets/kotikalayashwant/sslc-cvdl"
DEBUG_MODE = False
DEBUG_MAX_PER_CLASS = 300
SEED = 42
EPOCHS = 2 if DEBUG_MODE else 8
BATCH = 64 if DEBUG_MODE else 256
RUN_BAND_RETRAIN = True
BAND_RETRAIN_EPOCHS = 1 if DEBUG_MODE else max(2, EPOCHS // 2)
EXTRA_SEEDS = (43,) if DEBUG_MODE else (43, 44)
N_BOOT = 100 if DEBUG_MODE else 1000

NUM_WORKERS = 2 if os.path.isdir("/kaggle") else 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEMP_DIR = "/kaggle/temp/s1slc_cache" if os.path.isdir("/kaggle") else "./_s1slc_cache"
OUT_DIR = "/kaggle/working/outputs" if os.path.isdir("/kaggle/working") else "./outputs"
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

CLASS_NAMES = ["AG", "FR", "HD", "HR", "LD", "IR", "WR"]
NUM_CLASSES = len(CLASS_NAMES)
METRIC_KEYS = ["ACC", "ACC_reg", "ECC", "EMC"]


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed_all()
print(f"Device: {DEVICE} | PyTorch {torch.__version__} | DEBUG_MODE={DEBUG_MODE}")

# %% [markdown]
# ## 1. Dataset Loading & Preprocessing
# Each scene folder contains complex **HH**, **HV**, and **label** arrays. Patches are streamed in chunks into a `float16` binary file on disk as 4-channel tensors `[Re(HH), Im(HH), Re(HV), Im(HV)]` of shape `100 × 100`.
#
# Locate available scene directories:

# %%
scenes = []
for dirpath, _, filenames in sorted(os.walk(DATA_PATH)):
    files = [os.path.join(dirpath, f) for f in filenames if f.lower().endswith((".npy", ".mat"))]
    hh = sorted(f for f in files if "hh" in os.path.basename(f).lower())
    hv = sorted(f for f in files if "hv" in os.path.basename(f).lower())
    lab = sorted(f for f in files if "label" in os.path.basename(f).lower())
    if hh and hv and lab:
        scenes.append(dict(name=os.path.basename(dirpath), hh=hh[0], hv=hv[0], label=lab[0]))

if not scenes:
    raise FileNotFoundError(f"No (HH, HV, label) scenes under {DATA_PATH}. Attach kotikalayashwant/sslc-cvdl in Kaggle.")
display(pd.DataFrame(scenes)[["name", "hh", "hv", "label"]])

# %% [markdown]
# Helper functions to load `.npy` (memory-mapped) or `.mat` files and standardize shapes to `[N, 2, 100, 100]` (`Re`, `Im`).

# %%
def load_array(path):
    if path.lower().endswith(".npy"):
        return np.load(path, mmap_mode="r")
    try:
        from scipy.io import loadmat
        d = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    except NotImplementedError:
        import h5py
        with h5py.File(path, "r") as f:
            d = {k: np.array(f[k]) for k in f.keys()}
    return d[max(d, key=lambda k: np.size(d[k]))]


def to_ri(arr, sel, n):
    """Select patches `sel` (slice or index array) and return [len(sel), 2, H, W] real/imag."""
    if arr.ndim == 3 and arr.shape[0] == n:
        sub = np.asarray(arr[sel])
    elif arr.ndim == 3 and arr.shape[2] == n:
        sub = np.transpose(np.asarray(arr[:, :, sel]), (2, 0, 1))
    elif arr.ndim == 4 and arr.shape[0] == n and arr.shape[1] == 2:
        return np.asarray(arr[sel])
    else:
        raise ValueError(f"Unexpected array shape {arr.shape} for n={n}")
    if not np.iscomplexobj(sub):
        raise ValueError(f"Expected complex data, got dtype={sub.dtype}")
    return np.stack([sub.real, sub.imag], axis=1)

# %% [markdown]
# Stream all scenes into a single `float16` memmap file in chunks of 2,048 patches (or a balanced subset in `DEBUG_MODE`).

# %%
bin_path = os.path.join(TEMP_DIR, "s1slc_debug_f16.bin" if DEBUG_MODE else "s1slc_all_f16.bin")
rng = np.random.default_rng(SEED)
per_scene_cap = max(1, DEBUG_MAX_PER_CLASS // len(scenes)) if DEBUG_MODE else None
CHUNK = 2048
ys = []
t0 = time.time()

with open(bin_path, "wb") as f_out:
    for sc in scenes:
        hh_raw, hv_raw = load_array(sc["hh"]), load_array(sc["hv"])
        y_raw = np.asarray(load_array(sc["label"])).reshape(-1).astype(np.int64)
        if y_raw.min() == 1 and y_raw.max() == NUM_CLASSES:   # 1-based labels -> 0-based
            y_raw = y_raw - 1
        n = len(y_raw)

        if DEBUG_MODE:
            keep = []
            for c in range(NUM_CLASSES):
                idx = np.flatnonzero(y_raw == c)
                if len(idx):
                    keep.append(rng.choice(idx, min(len(idx), per_scene_cap), replace=False))
            batches = [np.sort(np.concatenate(keep))]
        else:
            batches = [slice(s, min(n, s + CHUNK)) for s in range(0, n, CHUNK)]

        for sel in batches:
            xc = np.concatenate([to_ri(hh_raw, sel, n), to_ri(hv_raw, sel, n)], axis=1).astype(np.float16)
            xc.tofile(f_out)
            ys.append(y_raw[sel])
        print(f"  {sc['name']}: {sum(len(y) for y in ys[-len(batches):]):,} patches streamed")
        del hh_raw, hv_raw

Y_all = np.concatenate(ys)
X_mm = np.memmap(bin_path, dtype=np.float16, mode="r", shape=(len(Y_all), 4, 100, 100))
print(f"Ready in {time.time() - t0:.1f}s | X_mm {X_mm.shape} {X_mm.dtype} | {len(Y_all):,} labels")

# %% [markdown]
# ### Stratified 70 / 15 / 15 Split
# Shuffle each class independently and partition into train (70%), validation (15%), and test (15%) sets while preserving class proportions.

# %%
tr, va, te = [], [], []
rng = np.random.default_rng(SEED)
for c in range(NUM_CLASSES):
    idx = np.flatnonzero(Y_all == c)
    rng.shuffle(idx)
    n1, n2 = int(0.70 * len(idx)), int(0.85 * len(idx))
    tr.append(idx[:n1]); va.append(idx[n1:n2]); te.append(idx[n2:])
tr_i, va_i, te_i = np.concatenate(tr), np.concatenate(va), np.concatenate(te)

split_df = pd.DataFrame({
    "Train (70%)": np.bincount(Y_all[tr_i], minlength=NUM_CLASSES),
    "Val (15%)":   np.bincount(Y_all[va_i], minlength=NUM_CLASSES),
    "Test (15%)":  np.bincount(Y_all[te_i], minlength=NUM_CLASSES),
    "Total":       np.bincount(Y_all, minlength=NUM_CLASSES),
}, index=CLASS_NAMES)
split_df.loc["ALL"] = split_df.sum()
display(split_df)

fig, ax = plt.subplots(figsize=(8, 3.4))
split_df.iloc[:-1][["Train (70%)", "Val (15%)", "Test (15%)"]].plot(kind="bar", stacked=True, ax=ax, colormap="tab20c")
ax.set_title("S1SLC_CVDL stratified class distribution"); ax.set_ylabel("Patches"); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# Define a lazy-loading PyTorch `Dataset` backed by the disk memmap and a shared `DataLoader` helper.

# %%
class MemmapSplitDataset(Dataset):
    def __init__(self, indices):
        self.idx = indices

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return torch.from_numpy(np.array(X_mm[j], dtype=np.float32)), int(Y_all[j])


def make_loader(indices, shuffle=False, drop_last=False, batch_size=BATCH):
    return DataLoader(MemmapSplitDataset(indices), batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"))


dl_te = make_loader(te_i)

# %% [markdown]
# ### Sample Patches Across Classes
# Representative test patch per class (HH amplitude in dB) illustrating backscatter differences across water, vegetation, and urban classes.

# %%
fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(15, 2.6))
for c, ax in enumerate(axes):
    j = te_i[np.flatnonzero(Y_all[te_i] == c)[0]]
    x = X_mm[j].astype(np.float32)
    db = 20 * np.log10(np.hypot(x[0], x[1]) + 1e-6)
    ax.imshow(db, cmap="gray", vmin=np.percentile(db, 1), vmax=np.percentile(db, 99))
    ax.set_title(CLASS_NAMES[c]); ax.axis("off")
plt.suptitle("|HH| (dB), one test patch per class", y=1.05)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. Scattering-Aware Evaluation Metrics (`ECC` / `EMC`)
#
# Standard accuracy weights all misclassifications equally, regardless of whether an error stays within a similar land-cover type or crosses distinct scattering mechanisms.
#
# We adapt the `ECC` / `EMC` formulation from Zhao et al. (NeurIPS 2024) using a linear ordering of the 7 SAR classes grouped into three scattering regimes:
#
# | Regime | Scattering Mechanism | Classes | Description |
# |---|---|---|---|
# | 0 | **Specular** | `WR` | Smooth water surface reflects radar energy away (low backscatter) |
# | 1 | **Volume** | `AG`, `FR` | Diffuse scattering in vegetation with higher cross-polarization (`HV`) |
# | 2 | **Double-bounce** | `LD`, `IR`, `HD`, `HR` | Corner-like building/ground reflections with strong co-polarized return |
#
# Within the urban regime, classes are ordered by structural density: `LD → IR → HD → HR`, giving the sequence `WR, AG, FR, LD, IR, HD, HR`.
#
# **Cost matrix.** Using position index `pos(c)` and cross-regime penalty `C = 5`:
#
# $$W_{ij}=\begin{cases}1 & i=j\\ 1+|pos(i)-pos(j)| & \text{same regime}\\ C+|pos(i)-pos(j)| & \text{different regime}\end{cases}$$
#
# With $C=5$, cross-regime error weights are strictly larger than within-regime error weights.

# %%
SCATTER_ORDER = ["WR", "AG", "FR", "LD", "IR", "HD", "HR"]
REGIME_MAP = {"WR": 0, "AG": 1, "FR": 1, "LD": 2, "IR": 2, "HD": 2, "HR": 2}


def build_cost_matrix(kind="full", C=5):
    """kind: 'full' (ours) | 'flat' (same/different regime only) | 'noregime' (position distance only)."""
    pos = {c: SCATTER_ORDER.index(c) for c in CLASS_NAMES}
    Wm = np.ones((NUM_CLASSES, NUM_CLASSES))
    for i, a in enumerate(CLASS_NAMES):
        for j, b in enumerate(CLASS_NAMES):
            if i == j:
                continue
            d = abs(pos[a] - pos[b])
            same = REGIME_MAP[a] == REGIME_MAP[b]
            if kind == "noregime":
                Wm[i, j] = 1 + d
            elif kind == "flat":
                Wm[i, j] = 2 if same else C
            else:
                Wm[i, j] = (1 + d) if same else (C + d)
    return Wm


W = build_cost_matrix("full", 5)
REG = np.array([REGIME_MAP[c] for c in CLASS_NAMES])

same_reg = REG[:, None] == REG[None, :]
off_diag_same = same_reg & ~np.eye(NUM_CLASSES, dtype=bool)
assert W[off_diag_same].max() < W[~same_reg].min()          # cross-regime always costlier
assert np.allclose(W, W.T) and np.allclose(np.diag(W), 1)
assert W[CLASS_NAMES.index("WR"), CLASS_NAMES.index("HR")] == W.max()

display(pd.DataFrame(W, index=CLASS_NAMES, columns=CLASS_NAMES).astype(int))

# %% [markdown]
# Heatmap of the cost matrix $W$ ordered by scattering regime (dashed boxes mark within-regime blocks).

# %%
order_idx = [CLASS_NAMES.index(c) for c in SCATTER_ORDER]
W_plot = W[np.ix_(order_idx, order_idx)]

fig, ax = plt.subplots(figsize=(6.5, 5.2))
im = ax.imshow(W_plot, cmap="YlOrRd", vmin=1)
plt.colorbar(im, ax=ax, label="Misclassification cost W[i,j]")
ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(SCATTER_ORDER); ax.set_yticklabels(SCATTER_ORDER)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
ax.set_title("SAR scattering-aware cost matrix W\n(low = similar scattering, high = physically contradictory)", fontsize=10)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, int(W_plot[i, j]), ha="center", va="center",
                color="white" if W_plot[i, j] > 6 else "black", fontweight="bold")
for r1, r2 in [(0, 0), (1, 2), (3, 6)]:      # Specular | Volume | Double-bounce
    ax.add_patch(plt.Rectangle((r1 - 0.5, r1 - 0.5), r2 - r1 + 1, r2 - r1 + 1,
                               lw=2.5, edgecolor="blue", facecolor="none", ls="--"))
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_W_cost_matrix.png"), dpi=160)
plt.show()

# %% [markdown]
# ### Metric Definitions
# Given confusion matrix $S$ ($S_{ij}$ = true class $i$, predicted class $j$) over $N$ samples:
#
# - **ACC**: standard classification accuracy.
# - **ACC_reg**: fraction of predictions falling in the same scattering regime as the ground truth.
# - **ECC**: $\frac{1}{N}\sum_{ij} S_{ij} / W_{ij}$ (overall weighted accuracy giving partial credit inversely proportional to $W_{ij}$).
# - **EMC**: average of $1/(W_{ij}-1)$ over misclassified samples ($i \neq j$), measuring average error severity among mistakes.

# %%
def confusion_matrix(y_true, y_pred, n=NUM_CLASSES):
    return np.bincount(np.asarray(y_true, np.int64) * n + np.asarray(y_pred, np.int64), minlength=n * n).reshape(n, n)


def ecc_from_cm(S, W_mat=W):
    return float((S / W_mat).sum(dtype=np.float64) / S.sum())


def emc_from_cm(S, W_mat=W):
    off = S.copy(); np.fill_diagonal(off, 0)
    n_err = off.sum()
    if n_err == 0:
        return float("nan")
    Wm = W_mat - 1.0; np.fill_diagonal(Wm, 1.0)
    return float((off / Wm).sum(dtype=np.float64) / n_err)


def all_metrics(y_true, y_pred, W_mat=W):
    S = confusion_matrix(y_true, y_pred, len(W_mat))
    return dict(ACC=float(np.trace(S) / S.sum()),
                ACC_reg=float(S[REG[:, None] == REG[None, :]].sum() / S.sum()),
                ECC=ecc_from_cm(S, W_mat),
                EMC=emc_from_cm(S, W_mat))

# %% [markdown]
# ### Illustrative Example at Fixed Accuracy
# Comparison of three confusion patterns on 100 `HR` samples, all with `ACC = 0.90` (10 errors) but different error distributions.

# %%
y_true = np.full(100, CLASS_NAMES.index("HR"))
rows = []
for label, wrong in [("10 errors → HD (adjacent urban)", "HD"),
                     ("10 errors → FR (forest)", "FR"),
                     ("10 errors → WR (water)", "WR")]:
    y_pred = y_true.copy()
    y_pred[:10] = CLASS_NAMES.index(wrong)
    rows.append({"scenario": label, **all_metrics(y_true, y_pred)})
display(pd.DataFrame(rows).set_index("scenario").round(4))

# %% [markdown]
# All three cases have `ACC = 0.90`, while `ECC`, `EMC`, and `ACC_reg` decrease as errors move farther from the true scattering regime. Subsequent experiments report all four metrics.

# %% [markdown]
# ## 3. Model Architecture & Training Loop
#
# All experiments share the same `SmallResNet` backbone so comparisons reflect changes in input representation, signal processing, or loss function. `in_ch` adapts to the input channel count (2 for magnitude/phase, 4 for complex, 12 for sub-apertures).

# %%
class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False);      self.b2 = nn.BatchNorm2d(o)
        self.sk = None if (i == o and stride == 1) else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sk is None else self.sk(x)))


class SmallResNet(nn.Module):
    def __init__(self, in_ch=4, n_cls=NUM_CLASSES, w=(32, 64, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, w[0], 3, 2, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU())
        self.layers = nn.Sequential(Block(w[0], w[0], 1), Block(w[0], w[1], 2), Block(w[1], w[2], 2))
        self.fc = nn.Linear(w[2], n_cls)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1))


print(f"SmallResNet(in_ch=4): {sum(p.numel() for p in SmallResNet(4).parameters()):,} parameters")

# %% [markdown]
# Training uses SGD with Nesterov momentum, a one-cycle learning rate schedule, and automatic mixed precision on GPU.
# - `batch_transform`: optional GPU-side transform applied per batch for signal-processing experiments.
# - `score()`: computes `ACC`, `ACC_reg`, `ECC`, and `EMC` and caches raw predictions in `pred_store` for downstream analysis.

# %%
def train_model(in_ch=4, epochs=EPOCHS, seed=SEED, batch_transform=None):
    seed_all(seed)
    dl_tr = make_loader(tr_i, shuffle=True, drop_last=(len(tr_i) >= BATCH))
    m = SmallResNet(in_ch=in_ch).to(DEVICE)
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.05, total_steps=epochs * len(dl_tr))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    for _ in range(epochs):
        m.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            if batch_transform is not None:
                with torch.no_grad():
                    xb = batch_transform(xb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                loss = F.cross_entropy(m(xb), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    return m


@torch.no_grad()
def evaluate_model(model, batch_transform=None, loader=dl_te):
    model.eval()
    preds, trues = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        if batch_transform is not None:
            xb = batch_transform(xb)
        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            preds.append(model(xb).argmax(1).cpu())
        trues.append(yb)
    return torch.cat(trues).numpy(), torch.cat(preds).numpy()


pred_store = {}


def score(model, tfm=None, key=None, **meta):
    yt, yp = evaluate_model(model, tfm)
    if key is not None:
        pred_store[key] = (yt, yp)
    return {**all_metrics(yt, yp), **meta}

# %% [markdown]
# ## 4. Complex Input Representations
#
# Each complex pixel $z = I + jQ = |z|e^{j\phi}$ can be represented in three ways:
# - **Magnitude only** ($|z|$): amplitude across HH and HV (2 channels).
# - **Phase only** ($z/|z|$): unit-magnitude phasor (4 channels: $\cos\phi, \sin\phi$ for HH and HV).
# - **Full complex** ($[\mathrm{Re}(z), \mathrm{Im}(z)]$): both amplitude and phase (4 channels).
#
# Below we define conversion helpers and select one `HR` test patch as a visualization example.

# %%
def ri_to_complex(x):
    return torch.stack([torch.complex(x[:, 0], x[:, 1]), torch.complex(x[:, 2], x[:, 3])], dim=1)


def complex_to_ri(z):
    return torch.stack([z[:, 0].real, z[:, 0].imag, z[:, 1].real, z[:, 1].imag], dim=1)


def repr_magnitude_only(x):
    return ri_to_complex(x).abs()


def repr_phase_only(x, eps=1e-6):
    z = ri_to_complex(x)
    return complex_to_ri(z / (z.abs() + eps))


j = te_i[np.flatnonzero(Y_all[te_i] == CLASS_NAMES.index("HR"))[0]]
sample = torch.from_numpy(X_mm[j].astype(np.float32))[None]       # [1, 4, 100, 100]
z_s = ri_to_complex(sample)[0, 0]                                  # HH channel, complex

fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
db = 20 * torch.log10(z_s.abs() + 1e-6).numpy()
axes[0].imshow(db, cmap="gray", vmin=np.percentile(db, 1), vmax=np.percentile(db, 99)); axes[0].set_title("|z| (dB)")
axes[1].imshow(z_s.real.numpy(), cmap="RdBu", vmin=-np.percentile(z_s.real.abs().numpy(), 99), vmax=np.percentile(z_s.real.abs().numpy(), 99)); axes[1].set_title("Re(z)")
axes[2].imshow(z_s.imag.numpy(), cmap="RdBu", vmin=-np.percentile(z_s.imag.abs().numpy(), 99), vmax=np.percentile(z_s.imag.abs().numpy(), 99)); axes[2].set_title("Im(z)")
axes[3].imshow(torch.angle(z_s).numpy(), cmap="twilight"); axes[3].set_title("phase ∠z (looks like noise, but isn't)")
for a in axes: a.axis("off")
plt.suptitle(f"Running example: HR patch, HH channel", y=1.03)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Signal Processing Operators
#
# ### 5.1 Convolution Theorem Verification
# Verify equivalence between spatial-domain 2D convolution ($x * h$) and frequency-domain multiplication ($X \cdot H$) using a $5 \times 5$ Gaussian kernel.

# %%
xb_t = torch.from_numpy(np.asarray(X_mm[np.sort(te_i[:4])]).astype(np.float32))
z = ri_to_complex(xb_t).to(torch.complex128)
H_, W_ = z.shape[-2:]

ky, kx = torch.meshgrid(torch.arange(-2, 3), torch.arange(-2, 3), indexing="ij")
k_small = torch.exp(-(ky ** 2 + kx ** 2) / 2.0).to(torch.complex128)
k_small = k_small / k_small.sum()

z_spatial = torch.zeros_like(z)                          # circular convolution in space
h_pad = torch.zeros((H_, W_), dtype=torch.complex128)    # same kernel, zero-padded for the FFT
for dy in range(-2, 3):
    for dx in range(-2, 3):
        z_spatial += k_small[dy + 2, dx + 2] * torch.roll(z, shifts=(dy, dx), dims=(-2, -1))
        h_pad[dy % H_, dx % W_] = k_small[dy + 2, dx + 2]

z_freq = torch.fft.ifft2(torch.fft.fft2(z, dim=(-2, -1)) * torch.fft.fft2(h_pad), dim=(-2, -1))
max_err = float((z_spatial - z_freq).abs().max())
print(f"max |spatial convolution - IFFT(Z·H)| = {max_err:.2e}")
assert max_err < 1e-10

# %% [markdown]
# Spatial and FFT-based convolutions match up to floating-point precision.
#
# ### 5.2 Radial Frequency Filters (LPF / HPF)
# Given normalized radial frequency $R = \sqrt{f_y^2 + f_x^2}$ (in cycles/pixel, relative to Nyquist):
# - **Ideal LPF:** $H(R) = \mathbf{1}[R \le f_c]$
# - **Gaussian LPF:** $H(R) = \exp(-R^2 / 2f_c^2)$
# - **HPF:** $1 - H_{\text{LPF}}(R)$
#
# `apply_mask` applies the filter via 2D FFT, mask multiplication, and inverse 2D FFT across both polarizations.

# %%
def radial_grid(H, Wd, device="cpu"):
    fy = torch.fft.fftshift(torch.fft.fftfreq(H, d=0.5, device=device))
    fx = torch.fft.fftshift(torch.fft.fftfreq(Wd, d=0.5, device=device))
    FY, FX = torch.meshgrid(fy, fx, indexing="ij")
    return torch.sqrt(FY ** 2 + FX ** 2)


def radial_freq_mask(H, Wd, cutoff, mode="lpf", kind="gaussian", device="cpu"):
    R = radial_grid(H, Wd, device)
    mask = (R <= cutoff).float() if kind == "ideal" else torch.exp(-0.5 * (R / max(cutoff, 1e-4)) ** 2)
    return (1.0 - mask) if mode == "hpf" else mask


def apply_mask(x, mask):
    z = ri_to_complex(x)
    Z = torch.fft.fftshift(torch.fft.fft2(z, dim=(-2, -1)), dim=(-2, -1))
    z_f = torch.fft.ifft2(torch.fft.ifftshift(Z * mask.view(1, 1, *mask.shape), dim=(-2, -1)), dim=(-2, -1))
    return complex_to_ri(z_f)


def apply_freq_filter(x, cutoff, mode="lpf", kind="gaussian"):
    return apply_mask(x, radial_freq_mask(x.shape[-2], x.shape[-1], cutoff, mode, kind, x.device))


fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for ax, (mode, kind) in zip(axes, [("lpf", "ideal"), ("lpf", "gaussian"), ("hpf", "ideal"), ("hpf", "gaussian")]):
    ax.imshow(radial_freq_mask(100, 100, 0.35, mode, kind).numpy(), cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"{kind} {mode.upper()} (fc=0.35)"); ax.axis("off")
plt.suptitle("Frequency-domain masks (centre = DC)", y=1.03)
plt.tight_layout(); plt.show()

# %% [markdown]
# Visualize Gaussian LPF (smoothing) and HPF (high-frequency detail) outputs on the example patch.

# %%
z_lpf = ri_to_complex(apply_freq_filter(sample, 0.35, "lpf", "gaussian"))[0, 0]
z_hpf = ri_to_complex(apply_freq_filter(sample, 0.35, "hpf", "gaussian"))[0, 0]

fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
for ax, img, title, cmap in [
    (axes[0], z_s.abs().numpy(), "Original |HH|", "gray"),
    (axes[1], torch.log1p(torch.fft.fftshift(torch.fft.fft2(z_s)).abs()).numpy(), "2-D log-spectrum", "inferno"),
    (axes[2], z_lpf.abs().numpy(), "Gaussian LPF (0.35)", "gray"),
    (axes[3], z_hpf.abs().numpy(), "Gaussian HPF (0.35)", "gray"),
]:
    ax.imshow(img, cmap=cmap); ax.set_title(title); ax.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 5.3 Azimuth Sub-Aperture Decomposition
# Split the azimuth spectrum into **3 overlapping Hamming-weighted sub-bands** (50% overlap) and inverse-FFT each back to the spatial domain, yielding $4 \times 3 = 12$ channels.

# %%
def subaperture_decompose(x, n_sub=3, overlap=0.5):
    z = ri_to_complex(x)
    H = z.shape[2]
    Z = torch.fft.fftshift(torch.fft.fft2(z, dim=(-2, -1)), dim=(-2, -1))
    win_len = min(H, max(8, int(round(H / (n_sub - (n_sub - 1) * overlap)))))
    hamm = torch.hamming_window(win_len, periodic=False, device=x.device, dtype=torch.float32)
    outs, masks = [], []
    for st in np.linspace(0, H - win_len, n_sub).astype(int):
        mk = torch.zeros(H, device=x.device, dtype=torch.float32)
        mk[st:st + win_len] = hamm
        masks.append(mk)
        z_sub = torch.fft.ifft2(torch.fft.ifftshift(Z * mk.view(1, 1, H, 1), dim=(-2, -1)), dim=(-2, -1))
        outs.append(complex_to_ri(z_sub))
    return torch.cat(outs, dim=1), masks


subs, sub_masks = subaperture_decompose(sample, 3)

fig, axes = plt.subplots(1, 5, figsize=(16, 3.3))
axes[0].imshow(z_s.abs().numpy(), cmap="gray"); axes[0].set_title("Full aperture |HH|"); axes[0].axis("off")
for k in range(3):
    axes[1 + k].imshow(torch.hypot(subs[0, 4 * k], subs[0, 4 * k + 1]).numpy(), cmap="gray")
    axes[1 + k].set_title(f"Sub-look {k + 1}"); axes[1 + k].axis("off")
for k, mk in enumerate(sub_masks):
    axes[4].plot(mk.numpy(), label=f"Band {k + 1}")
axes[4].set_title("Hamming windows (azimuth freq)"); axes[4].set_xlabel("freq bin"); axes[4].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_subaperture_spectra.png"), dpi=160)
plt.show()

# %% [markdown]
# ### 5.4 Sampling, Multi-Looking, and Aliasing
# Decimation by factor $M$ without low-pass prefiltering causes high frequencies above $1/M$ to alias into lower frequencies. Multi-looking applies an anti-aliasing LPF prior to decimation.
#
# `decimate_and_reconstruct` decimates by `factor` (with or without an ideal anti-alias LPF) and resamples back to `100 × 100` using `nearest`, `bilinear`, or `fft_sinc` interpolation.

# %%
def decimate_and_reconstruct(x, factor=2, antialias=True, interp="bilinear"):
    B, _, H, Wd = x.shape
    x_in = apply_freq_filter(x, 1.0 / factor, "lpf", "ideal") if antialias else x
    x_dec = x_in[:, :, ::factor, ::factor]
    if interp in ("nearest", "bilinear"):
        return F.interpolate(x_dec, size=(H, Wd), mode=interp, align_corners=False if interp == "bilinear" else None)
    if interp == "fft_sinc":
        z_dec = ri_to_complex(x_dec)
        h_d, w_d = z_dec.shape[-2:]
        Z_dec = torch.fft.fftshift(torch.fft.fft2(z_dec, dim=(-2, -1)), dim=(-2, -1))
        Z_pad = torch.zeros((B, 2, H, Wd), dtype=Z_dec.dtype, device=x.device)
        y0, x0 = (H - h_d) // 2, (Wd - w_d) // 2
        Z_pad[:, :, y0:y0 + h_d, x0:x0 + w_d] = Z_dec * ((H * Wd) / (h_d * w_d))
        return complex_to_ri(torch.fft.ifft2(torch.fft.ifftshift(Z_pad, dim=(-2, -1)), dim=(-2, -1)))
    raise ValueError(interp)


fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, (title, img) in zip(axes, [
    ("Original", sample),
    ("4× aliased + nearest", decimate_and_reconstruct(sample, 4, False, "nearest")),
    ("4× anti-aliased + nearest", decimate_and_reconstruct(sample, 4, True, "nearest")),
    ("4× anti-aliased + FFT-sinc", decimate_and_reconstruct(sample, 4, True, "fft_sinc")),
]):
    ax.imshow(torch.hypot(img[0, 0], img[0, 1]).numpy(), cmap="gray"); ax.set_title(title); ax.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Experiments 1 & 2: Input Representations & Sub-Apertures
# Train models under identical hyperparameters on magnitude-only, phase-only, full-complex, and 3-sub-aperture inputs and evaluate on the test set.

# %%
reps = {
    "Magnitude Only |z| (no phase)":          (2,  repr_magnitude_only),
    "Phase Only z/|z| (no amplitude)":        (4,  repr_phase_only),
    "Full Complex [Re, Im]":                  (4,  None),
    "Complex + 3 Hamming Subapertures (FFT)": (12, lambda xb: subaperture_decompose(xb, 3)[0]),
}
exp12_rows = []
for name, (ch, tfm) in reps.items():
    t1 = time.time()
    m = train_model(in_ch=ch, batch_transform=tfm)
    exp12_rows.append(score(m, tfm, key=f"exp12_{name}", representation=name))
    print(f"{name}: trained + evaluated in {time.time() - t1:.1f}s")
    if name.startswith("Full Complex"):
        m_complex = m
    else:
        del m
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

df_exp12 = pd.DataFrame(exp12_rows).set_index("representation")[METRIC_KEYS]
df_exp12.to_csv(os.path.join(OUT_DIR, "exp12_representations_subaperture.csv"))
display(df_exp12.round(4))

ax = df_exp12[["ACC", "ECC", "EMC"]].plot(kind="bar", figsize=(9, 3.6), rot=15)
ax.set_title("Input representation: accuracy vs mistake severity"); ax.set_ylabel("Score"); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. Experiment 3: Frequency Filtering Evaluation
# Evaluate the trained full-complex model on test patches filtered with Ideal and Gaussian LPF/HPF across cutoff frequencies $f_c \in [0.1, 1.0]$ to measure sensitivity across spatial frequency bands.

# %%
cutoffs = [0.10, 0.20, 0.35, 0.50, 0.70, 1.00]
exp3_rows = []
for kind in ["gaussian", "ideal"]:
    for mode in ["lpf", "hpf"]:
        for cf in cutoffs:
            if cf == 1.00 and mode == "hpf":
                continue
            tfm = None if (cf == 1.00 and mode == "lpf") else (lambda xb, c=cf, m=mode, k=kind: apply_freq_filter(xb, c, m, k))
            exp3_rows.append(score(m_complex, tfm, key=f"filt_{kind}_{mode}_{cf}", kind=kind, mode=mode, cutoff=cf))

df_exp3 = pd.DataFrame(exp3_rows)
df_exp3.to_csv(os.path.join(OUT_DIR, "exp3_freq_filtering.csv"), index=False)
display(df_exp3.pivot_table(index=["kind", "mode"], columns="cutoff", values="ECC").round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, mode, title in [(axes[0], "lpf", "Low-pass"), (axes[1], "hpf", "High-pass")]:
    for kind, ls in [("gaussian", "-"), ("ideal", "--")]:
        d = df_exp3[(df_exp3["mode"] == mode) & (df_exp3["kind"] == kind)].sort_values("cutoff")
        for k, mk in [("ACC", "o"), ("ECC", "s"), ("EMC", "^")]:
            ax.plot(d["cutoff"], d[k], ls, marker=mk, label=f"{k} ({kind})")
    ax.set_title(title); ax.set_xlabel("Cutoff (fraction of Nyquist)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Score"); axes[1].legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_freq_filtering_curves.png"), dpi=160)
plt.show()

# %% [markdown]
# ## 8. Experiment 4: Decimation & Anti-Aliasing Evaluation
# Evaluate the trained full-complex model under $2\times$ and $4\times$ decimation, comparing aliased decimation against anti-aliased multi-looking across three upsampling methods.

# %%
exp4_rows = [score(m_complex, None, key="alias_original", factor=1, antialias=True, interp="original")]
for factor in [2, 4]:
    for aa in [True, False]:
        for interp in ["nearest", "bilinear", "fft_sinc"]:
            tfm = lambda xb, f=factor, a=aa, ip=interp: decimate_and_reconstruct(xb, f, a, ip)
            exp4_rows.append(score(m_complex, tfm, key=f"alias_{factor}_{aa}_{interp}",
                                   factor=factor, antialias=aa, interp=interp))

df_exp4 = pd.DataFrame(exp4_rows)
df_exp4.to_csv(os.path.join(OUT_DIR, "exp4_sampling_aliasing.csv"), index=False)
display(df_exp4[["factor", "antialias", "interp"] + METRIC_KEYS].round(4))

sub4 = df_exp4[df_exp4["factor"] > 1].copy()
sub4["label"] = sub4.apply(lambda r: f"{int(r['factor'])}x | {'AA' if r['antialias'] else 'Alias'} | {r['interp']}", axis=1)
x_pos, w_bar = np.arange(len(sub4)), 0.25
fig, ax = plt.subplots(figsize=(9.5, 4.2))
for off, k in [(-w_bar, "ACC"), (0, "ECC"), (w_bar, "EMC")]:
    ax.bar(x_pos + off, sub4[k], width=w_bar, label=k)
ax.set_xticks(x_pos); ax.set_xticklabels(sub4["label"], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("Score"); ax.set_title("Decimation & reconstruction: anti-aliased multi-looking vs aliasing")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_sampling_aliasing.png"), dpi=160)
plt.show()

# %% [markdown]
# ## 9. Statistical Analysis & Ablations
#
# ### 9.1 Bootstrap Confidence Intervals
# Resample test predictions 1,000 times with replacement to compute 95% confidence intervals (2.5th–97.5th percentiles) for all metrics.

# %%
def bootstrap_ci(yt, yp, W_mat=W, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(yt), np.asarray(yp)
    draws = {k: [] for k in METRIC_KEYS}
    for _ in range(n_boot):
        i = rng.integers(0, len(yt), len(yt))
        m = all_metrics(yt[i], yp[i], W_mat)
        for k in METRIC_KEYS:
            draws[k].append(m[k])
    out = {}
    for k in METRIC_KEYS:
        v = np.asarray(draws[k], dtype=float)
        v = v[~np.isnan(v)]
        out[k] = (float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return out


def ci_columns(key):
    ci = bootstrap_ci(*pred_store[key])
    return {f"{k}_{b}": ci[k][idx] for k in METRIC_KEYS for b, idx in (("lo", 1), ("hi", 2))}

# %% [markdown]
# ### 9.2 Band-Pass Spectral Sweep
# Evaluate radial frequency rings $f_{\text{lo}} \le R < f_{\text{hi}}$ under two settings:
# - **test-only**: apply band-pass filtering to test inputs of the full-complex model.
# - **retrain**: train and evaluate a model directly on the band-limited inputs.

# %%
BAND_EDGES = [0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 1.00, 1.50]


def apply_bandpass(x, lo, hi):
    R = radial_grid(x.shape[-2], x.shape[-1], x.device)
    return apply_mask(x, ((R >= lo) & (R < hi)).float())


band_rows = []
pred_store["clean"] = pred_store["exp12_Full Complex [Re, Im]"]

if RUN_BAND_RETRAIN:
    m_ref = train_model(in_ch=4, epochs=BAND_RETRAIN_EPOCHS)
    r = score(m_ref, key="retrain_fullband", protocol="retrain", lo=0.0, hi=1.5, centre=float("nan"))
    r.update(ci_columns("retrain_fullband"))
    band_rows.append(r)
    del m_ref

for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
    tfm = lambda xb, l=lo, h=hi: apply_bandpass(xb, l, h)

    key = f"band_test_{lo}-{hi}"
    r = score(m_complex, tfm, key=key, protocol="test_only", lo=lo, hi=hi, centre=(lo + hi) / 2)
    r.update(ci_columns(key))
    band_rows.append(r)

    if RUN_BAND_RETRAIN:
        m_b = train_model(in_ch=4, epochs=BAND_RETRAIN_EPOCHS, batch_transform=tfm)
        key = f"band_retrain_{lo}-{hi}"
        r = score(m_b, tfm, key=key, protocol="retrain", lo=lo, hi=hi, centre=(lo + hi) / 2)
        r.update(ci_columns(key))
        band_rows.append(r)
        del m_b
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

df_band = pd.DataFrame(band_rows)
df_band.to_csv(os.path.join(OUT_DIR, "exp7a_bandpass_sweep.csv"), index=False)
display(df_band[["protocol", "lo", "hi"] + METRIC_KEYS].round(4))

protocols = ["test_only"] + (["retrain"] if RUN_BAND_RETRAIN else [])
fig, axes = plt.subplots(1, len(protocols), figsize=(6 * len(protocols), 4.2), sharey=True, squeeze=False)
for ax, prot in zip(axes[0], protocols):
    d = df_band[(df_band["protocol"] == prot) & df_band["centre"].notna()].sort_values("centre")
    for k, mk in zip(["ACC", "ECC", "EMC"], ["o", "s", "^"]):
        ax.plot(d["centre"], d[k], marker=mk, label=k)
        ax.fill_between(d["centre"], d[f"{k}_lo"], d[f"{k}_hi"], alpha=0.2)
    ax.set_title(f"Band-pass sweep ({prot})"); ax.set_xlabel("Band centre (fraction of Nyquist)"); ax.grid(alpha=0.3)
axes[0][0].set_ylabel("Score (95% bootstrap CI)"); axes[0][0].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_bandpass_sweep.png"), dpi=160)
plt.show()

# %% [markdown]
# ### 9.3 Multi-Seed Evaluation & Paired Bootstrap Test
# Repeat magnitude-only and phase-only training across 3 random seeds (mean $\pm$ std) and compute a paired bootstrap confidence interval for `Magnitude − Phase`.

# %%
seed_reps = [("Full Complex", 4, None), ("Magnitude Only", 2, repr_magnitude_only), ("Phase Only", 4, repr_phase_only)]
seed_rows = []
for name, ch, tfm in seed_reps:
    for s in (SEED,) + tuple(EXTRA_SEEDS):
        m_s = train_model(in_ch=ch, seed=s, batch_transform=tfm)
        seed_rows.append(score(m_s, tfm, key=f"rep_{name}_{s}", representation=name, seed=s))
        del m_s
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

df_seed = pd.DataFrame(seed_rows)
summ = df_seed.groupby("representation")[METRIC_KEYS].agg(["mean", "std"])
summ.to_csv(os.path.join(OUT_DIR, "exp7b_seed_study.csv"))
display(summ.round(4))

yt, yp_mag = pred_store[f"rep_Magnitude Only_{SEED}"]
_, yp_ph = pred_store[f"rep_Phase Only_{SEED}"]
rng = np.random.default_rng(SEED)
diffs = {k: [] for k in METRIC_KEYS}
for _ in range(N_BOOT):
    i = rng.integers(0, len(yt), len(yt))
    ma, mb = all_metrics(yt[i], yp_mag[i]), all_metrics(yt[i], yp_ph[i])
    for k in METRIC_KEYS:
        diffs[k].append(ma[k] - mb[k])

diff_df = pd.DataFrame({
    k: {"mean_diff": np.nanmean(v), "ci_2.5%": np.nanpercentile(v, 2.5), "ci_97.5%": np.nanpercentile(v, 97.5)}
    for k, v in diffs.items()
}).T
print(f"Paired bootstrap difference (Magnitude − Phase, seed={SEED}):")
display(diff_df.round(4))

# %% [markdown]
# ## 10. Metric Correlation & Cost Matrix Sensitivity
#
# ### 10.1 Correlation with Cross-Regime Error Rate
# Across all evaluated conditions, compute the fraction of errors crossing scattering regimes and compare $R^2$ against `ACC` and `EMC`.

# %%
frames = [d.reset_index(drop=True)[METRIC_KEYS] for d in (df_exp12, df_exp3, df_exp4, df_band, df_seed)]
allm = pd.concat(frames, ignore_index=True).dropna()
allm = allm[allm["ACC"] < 1.0].copy()
allm["cross_err_frac"] = ((1.0 - allm["ACC_reg"]) / (1.0 - allm["ACC"])).clip(0, 1)
allm.to_csv(os.path.join(OUT_DIR, "exp7c_metric_redundancy.csv"), index=False)

r_emc = np.corrcoef(allm["EMC"], allm["cross_err_frac"])[0, 1]
print(f"n = {len(allm)} conditions | R² (EMC ~ cross-regime error fraction) = {r_emc ** 2:.3f}")
display(allm.corr(method="spearman").round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].scatter(allm["ACC"], allm["cross_err_frac"], s=14, alpha=0.6); axes[0].set_xlabel("ACC")
axes[1].scatter(allm["EMC"], allm["cross_err_frac"], s=14, alpha=0.6, color="tab:red"); axes[1].set_xlabel("EMC")
for a in axes: a.set_ylabel("Fraction of errors crossing regimes"); a.grid(alpha=0.3)
axes[0].set_title("Accuracy does not explain it"); axes[1].set_title("EMC does")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 10.2 Sensitivity to Cost Matrix Parameters
# Recompute `EMC` across all saved predictions under five variants of $W$:
#
# | Variant | Definition |
# |---|---|
# | `base(C=5)` | Default linear order with cross-regime penalty $C=5$ |
# | `C=3` / `C=10` | Lower / higher cross-regime penalty |
# | `flat` | Binary same-regime vs. cross-regime cost (no intra-regime distance) |
# | `no-regime` | Position distance only without regime penalty |
#
# Check Spearman rank correlation ($\rho$) across conditions.

# %%
variants = {
    "base(C=5)": W,
    "C=3": build_cost_matrix("full", 3),
    "C=10": build_cost_matrix("full", 10),
    "flat": build_cost_matrix("flat", 5),
    "no-regime": build_cost_matrix("noregime"),
}
names = list(pred_store)
tab = pd.DataFrame(
    {v: [emc_from_cm(confusion_matrix(*pred_store[k]), Wv) for k in names] for v, Wv in variants.items()},
    index=names,
)
tab.to_csv(os.path.join(OUT_DIR, "exp7d_W_sensitivity_emc.csv"))
print(f"Spearman rank correlation of EMC across {len(names)} conditions:")
display(tab.corr(method="spearman").round(3))

# %% [markdown]
# ## 11. Summary & Outputs
#
# Summary of all saved CSV tables and PNG figures generated in `OUT_DIR`.

# %%
summary_meta = {
    "debug_mode": DEBUG_MODE,
    "num_total": int(len(Y_all)), "num_train": int(len(tr_i)), "num_val": int(len(va_i)), "num_test": int(len(te_i)),
    "device": DEVICE,
    "outputs": sorted(os.listdir(OUT_DIR)),
}
with open(os.path.join(OUT_DIR, "run_summary.json"), "w") as f:
    json.dump(summary_meta, f, indent=2)

display(pd.DataFrame([{"file": fn, "size_kb": round(os.path.getsize(os.path.join(OUT_DIR, fn)) / 1024, 1)}
                      for fn in sorted(os.listdir(OUT_DIR))]))
print("DEBUG_MODE=True: results use ~2,000 patches only." if DEBUG_MODE
      else f"Full run complete on {summary_meta['num_total']:,} patches.")
