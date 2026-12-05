# %% [markdown]
# ## 0. Configuration

# %%
import json, math, os, pickle, random, subprocess, sys, time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from torch.utils.data import DataLoader, Dataset

IS_COLAB = ("google.colab" in sys.modules) or os.path.isdir("/content")

DRIVE_FOLDER_ID = "1Ah8IkX6xQdkoegvtBJZ3uokgrndsE-gp"
DRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}?usp=sharing"
DATA_DIR = "/content/sslc-cvdl" if IS_COLAB else "./sslc-cvdl"
DEBUG_MODE = False
DEBUG_MAX_PER_CLASS = 300
SEED = 42
EPOCHS = 2 if DEBUG_MODE else 8
SP_EPOCHS = 1 if DEBUG_MODE else max(3, EPOCHS // 2)
SSL_EPOCHS = 2 if DEBUG_MODE else 8
BATCH = 64 if DEBUG_MODE else 256
EXTRA_SEEDS = (43,) if DEBUG_MODE else (43, 44)
N_BOOT = 100 if DEBUG_MODE else 1000

NUM_WORKERS = 2 if IS_COLAB else 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEMP_DIR = "/content/s1slc_cache" if IS_COLAB else "./_s1slc_cache"
OUT_DIR = "/content/outputs" if IS_COLAB else "./outputs"
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def _has_scenes(root):
    if not root or not os.path.isdir(root):
        return False
    for _, _, filenames in os.walk(root):
        fs = [f.lower() for f in filenames if f.lower().endswith((".npy", ".mat"))]
        if any("hh" in f for f in fs) and any("hv" in f for f in fs) and any("label" in f for f in fs):
            return True
    return False


def resolve_data_path(default_dir=DATA_DIR):
    for cand in (
        default_dir,
        "/content/sslc-cvdl",
        "/content/drive/MyDrive/sslc-cvdl",
        "/content/drive/MyDrive/Stratifed",
        "/content/drive/MyDrive/Stratified",
    ):
        if _has_scenes(cand):
            return cand
    if IS_COLAB:
        os.makedirs(default_dir, exist_ok=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "gdown"])
            import gdown
            gdown.download_folder(
                url=f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}",
                output=default_dir,
                quiet=False,
            )
        except Exception as exc:
            print(f"Public Drive download failed ({exc}); falling back to Google Drive mount...")
        if _has_scenes(default_dir):
            return default_dir
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            for cand in (
                "/content/drive/MyDrive/sslc-cvdl",
                "/content/drive/MyDrive/Stratifed",
                "/content/drive/MyDrive/Stratified",
            ):
                if _has_scenes(cand):
                    return cand
        except Exception:
            pass
    raise FileNotFoundError(
        f"Dataset not found. Could not download {DRIVE_FOLDER_URL} into {default_dir}, "
        "and /content/drive/MyDrive/sslc-cvdl was not found."
    )


DATA_PATH = resolve_data_path(DATA_DIR)
env_name = "Colab" if IS_COLAB else "Local"


CLASS_NAMES = ["AG", "FR", "HD", "HR", "LD", "IR", "WR"]
NUM_CLASSES = len(CLASS_NAMES)
METRIC_KEYS = ["ACC", "ACC_reg", "ECC", "EMC"]


def seed_all(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


seed_all()
print(f"Env: {env_name} | Device: {DEVICE} | PyTorch {torch.__version__} | DEBUG_MODE={DEBUG_MODE} | DATA_PATH={DATA_PATH}")

# %% [markdown]
# ## 1. Dataset Loading & Stratified 70 / 15 / 15 Split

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
    raise FileNotFoundError(f"No (HH, HV, label) scenes under {DATA_PATH}. Check Google Drive link {DRIVE_FOLDER_URL}.")
display(pd.DataFrame(scenes)[["name", "hh", "hv", "label"]])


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
    """Select patches `sel` and return [len(sel), 2, H, W] real/imag."""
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
        if y_raw.min() == 1 and y_raw.max() == NUM_CLASSES:
            y_raw = y_raw - 1
        n = len(y_raw)
        if DEBUG_MODE:
            keep = []
            for c in range(NUM_CLASSES):
                idx = np.flatnonzero(y_raw == c)
                if len(idx):
                    keep.append(rng.choice(idx, min(len(idx), per_scene_cap), replace=False))
            sel_all = np.sort(np.concatenate(keep))
            batches = [sel_all[s:s + CHUNK] for s in range(0, len(sel_all), CHUNK)]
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

tr, va, te = [], [], []
rng = np.random.default_rng(SEED)
for c in range(NUM_CLASSES):
    idx = np.flatnonzero(Y_all == c)
    rng.shuffle(idx)
    n1, n2 = int(0.70 * len(idx)), int(0.85 * len(idx))
    tr.append(idx[:n1]); va.append(idx[n1:n2]); te.append(idx[n2:])
tr_i, va_i, te_i = np.concatenate(tr), np.concatenate(va), np.concatenate(te)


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
print(f"Split: Train={len(tr_i):,} | Val={len(va_i):,} | Test={len(te_i):,}")

# %% [markdown]
# ## 2. Scattering-Aware Evaluation Metrics (`ECC` / `EMC`) & Statistical Helpers

# %%
SCATTER_ORDER = ["WR", "AG", "FR", "LD", "IR", "HD", "HR"]
REGIME_MAP = {"WR": 0, "AG": 1, "FR": 1, "LD": 2, "IR": 2, "HD": 2, "HR": 2}


def build_cost_matrix(kind="full", C=5):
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


def balanced_acc(yt, yp):
    S = confusion_matrix(yt, yp)
    row_sums = S.sum(1)
    valid = row_sums > 0
    return float(np.mean(np.diag(S)[valid] / row_sums[valid]))


def all_metrics(y_true, y_pred, W_mat=W):
    S = confusion_matrix(y_true, y_pred, len(W_mat))
    return dict(ACC=float(np.trace(S) / S.sum()),
                ACC_reg=float(S[REG[:, None] == REG[None, :]].sum() / S.sum()),
                ECC=ecc_from_cm(S, W_mat),
                EMC=emc_from_cm(S, W_mat))


def sp_metrics(yt, yp):
    return {**all_metrics(yt, yp), "BACC": balanced_acc(yt, yp),
            "top_pred_frac": float(np.bincount(yp, minlength=NUM_CLASSES).max() / len(yp))}


def boot_metric_draws(yt, yps, n_boot=N_BOOT, seed=SEED):
    """Metrics on shared bootstrap resamples -> array [n_boot, len(yps), len(METRIC_KEYS)]."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(yps), len(METRIC_KEYS)))
    for b in range(n_boot):
        i = rng.integers(0, len(yt), len(yt))
        for s, yp in enumerate(yps):
            m = all_metrics(yt[i], yp[i])
            out[b, s] = [m[k] for k in METRIC_KEYS]
    return out


def verdict(lo, hi, seed_deltas):
    sd = np.asarray(seed_deltas, dtype=float)
    if lo > 0 and (sd > 0).all():
        return "better"
    if hi < 0 and (sd < 0).all():
        return "worse"
    return "n.s."


def paired_delta_ci(yt, yp, yp_base, n_boot=N_BOOT, seed=SEED):
    d = (boot_metric_draws(yt, [yp], n_boot, seed) - boot_metric_draws(yt, [yp_base], n_boot, seed))[:, 0, :]
    m, mb = all_metrics(yt, yp), all_metrics(yt, yp_base)
    out = {}
    for j, k in enumerate(METRIC_KEYS):
        lo, hi = np.nanpercentile(d[:, j], [2.5, 97.5])
        diff = m[k] - mb[k]
        out[f"{k}_d"] = float(diff)
        out[f"{k}_d_lo"] = float(lo)
        out[f"{k}_d_hi"] = float(hi)
        out[f"{k}_verdict"] = verdict(lo, hi, [diff])
    return out

# %% [markdown]
# ## 3. Shared Model (`SmallResNet`), Training Loop & Signal Helpers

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


def train_model(in_ch=4, epochs=EPOCHS, seed=SEED, batch_transform=None, loss_fn=None):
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
                logits = m(xb)
                loss = F.cross_entropy(logits, yb) if loss_fn is None else loss_fn(logits, yb)
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()
    return m


@torch.no_grad()
def evaluate_many(model, tfms, loader=dl_te):
    model.eval()
    preds = {k: [] for k in tfms}
    trues = []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        for k, t in tfms.items():
            xi = xb if t is None else t(xb)
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                preds[k].append(model(xi).argmax(1).cpu())
        trues.append(yb)
    yt = torch.cat(trues).numpy()
    return {k: (yt, torch.cat(v).numpy()) for k, v in preds.items()}


def ri_to_complex(x):
    return torch.stack([torch.complex(x[:, 0], x[:, 1]), torch.complex(x[:, 2], x[:, 3])], dim=1)


def complex_to_ri(z):
    return torch.stack([z[:, 0].real, z[:, 0].imag, z[:, 1].real, z[:, 1].imag], dim=1)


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


def apply_bandpass(x, lo, hi):
    R = radial_grid(x.shape[-2], x.shape[-1], x.device)
    return apply_mask(x, ((R >= lo) & (R < hi)).float())


print(f"SmallResNet(in_ch=4): {sum(p.numel() for p in SmallResNet(4).parameters()):,} params | Core ready.")

# %% [markdown]
# # Part 2: Parseval's Theorem, Convolution Check, Representations, Sub-Apertures & Retrained Aliasing
#
# Covers fundamental DSP invariants (**Parseval energy conservation** + class-wise radial PSD, **Convolution theorem**), input representations (`Exp 1 & 2` + 3-seed study), and **Decimation/Aliasing (`Exp 4`)** with both `test_only` and `retrain` protocols.

# %% [markdown]
# ## 4. Signal Processing Invariants: Parseval's Theorem, Class PSD & Convolution Theorem

# %%
xb_t = torch.from_numpy(np.asarray(X_mm[np.sort(te_i[:8])]).astype(np.float32))
z = ri_to_complex(xb_t).to(torch.complex128)
H_, W_ = z.shape[-2:]

# 4.1 Parseval's theorem (both unitary FFT and unnormalized FFT)
Z_ortho = torch.fft.fft2(z, dim=(-2, -1), norm="ortho")
Z_raw = torch.fft.fft2(z, dim=(-2, -1))
e_space = z.abs().pow(2).sum(dim=(-2, -1))
e_ortho = Z_ortho.abs().pow(2).sum(dim=(-2, -1))
e_raw = Z_raw.abs().pow(2).sum(dim=(-2, -1)) / (H_ * W_)
parseval_err_ortho = float(((e_space - e_ortho).abs() / e_space.clamp_min(1e-12)).max())
parseval_err_raw = float(((e_space - e_raw).abs() / e_space.clamp_min(1e-12)).max())
print(f"Parseval rel error | unitary={parseval_err_ortho:.2e} | 1/(HW) raw={parseval_err_raw:.2e}")
assert parseval_err_ortho < 1e-10 and parseval_err_raw < 1e-10

# 4.2 Convolution theorem check (5x5 Gaussian kernel)
ky, kx = torch.meshgrid(torch.arange(-2, 3), torch.arange(-2, 3), indexing="ij")
k_small = torch.exp(-(ky ** 2 + kx ** 2) / 2.0).to(torch.complex128)
k_small = k_small / k_small.sum()
z_spatial = torch.zeros_like(z)
h_pad = torch.zeros((H_, W_), dtype=torch.complex128)
for dy in range(-2, 3):
    for dx in range(-2, 3):
        z_spatial += k_small[dy + 2, dx + 2] * torch.roll(z, shifts=(dy, dx), dims=(-2, -1))
        h_pad[dy % H_, dx % W_] = k_small[dy + 2, dx + 2]
z_freq = torch.fft.ifft2(torch.fft.fft2(z, dim=(-2, -1)) * torch.fft.fft2(h_pad), dim=(-2, -1))
conv_err = float((z_spatial - z_freq).abs().max())
print(f"Convolution theorem max |spatial - IFFT(Z·H)| = {conv_err:.2e}")
assert conv_err < 1e-10

# 4.3 Parseval Radial Power Spectral Density (PSD) per Land-Cover Class
R_grid = radial_grid(H_, W_, device=DEVICE)
psd_edges = np.linspace(0.0, 1.45, 25)
psd_centres = 0.5 * (psd_edges[:-1] + psd_edges[1:])
bin_masks = torch.stack([((R_grid >= lo) & (R_grid < hi)).float() for lo, hi in zip(psd_edges[:-1], psd_edges[1:])])

class_psd = {c: np.zeros(len(psd_centres), dtype=np.float64) for c in range(NUM_CLASSES)}
class_cnt = np.zeros(NUM_CLASSES, dtype=np.int64)
with torch.no_grad():
    for xb, yb in dl_te:
        zb = ri_to_complex(xb.to(DEVICE))
        P = torch.fft.fftshift(torch.fft.fft2(zb, dim=(-2, -1), norm="ortho"), dim=(-2, -1)).abs().pow(2)
        tot_e = P.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        P_norm = (P / tot_e).mean(dim=1)                             # average HH+HV normalized PSD [B, H, W]
        ring_e = torch.einsum("bhw,khw->bk", P_norm, bin_masks).cpu().numpy()
        for c in range(NUM_CLASSES):
            m = (yb.numpy() == c)
            if m.any():
                class_psd[c] += ring_e[m].sum(axis=0)
                class_cnt[c] += int(m.sum())

for c in range(NUM_CLASSES):
    class_psd[c] /= max(class_cnt[c], 1)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
for c in SCATTER_ORDER:
    ci = CLASS_NAMES.index(c)
    axes[0].plot(psd_centres, class_psd[ci], marker="o", ms=3, label=c)
    axes[1].plot(psd_centres, np.cumsum(class_psd[ci]), marker="o", ms=3, label=c)
axes[0].set_title("Parseval Radial Energy Fraction by Class"); axes[0].set_xlabel("Radial freq (fraction of Nyquist)")
axes[0].set_ylabel("Energy fraction in ring"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
axes[1].set_title("Cumulative Spectral Energy (Parseval)"); axes[1].set_xlabel("Cutoff (fraction of Nyquist)")
axes[1].set_ylabel("Cumulative energy"); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_parseval_psd.png"), dpi=160); plt.show()

# %% [markdown]
# ## 5. Experiments 1 & 2: Complex Representations, Azimuth Sub-Apertures & Multi-Seed Study

# %%
def repr_magnitude_only(x):
    return ri_to_complex(x).abs()


def repr_phase_only(x, eps=1e-6):
    z_in = ri_to_complex(x)
    return complex_to_ri(z_in / (z_in.abs() + eps))


def subaperture_decompose(x, n_sub=3, overlap=0.5):
    z_in = ri_to_complex(x)
    H = z_in.shape[2]
    Z = torch.fft.fftshift(torch.fft.fft2(z_in, dim=(-2, -1)), dim=(-2, -1))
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


P2_CACHE = os.path.join(OUT_DIR, f"part2_pred_{'debug' if DEBUG_MODE else 'full'}.pkl")
p2_pred = pickle.load(open(P2_CACHE, "rb")) if os.path.exists(P2_CACHE) else {}


def _save_p2():
    with open(P2_CACHE, "wb") as f:
        pickle.dump(p2_pred, f)


reps_3seed = [
    ("Full Complex [Re, Im]", 4, None),
    ("Magnitude Only |z| (no phase)", 2, repr_magnitude_only),
    ("Phase Only z/|z| (no amplitude)", 4, repr_phase_only),
]
for name, ch, tfm in reps_3seed:
    for s in (SEED,) + tuple(EXTRA_SEEDS):
        key = f"rep_{name}_{s}"
        if key not in p2_pred:
            t1 = time.time()
            m_s = train_model(in_ch=ch, seed=s, batch_transform=tfm)
            p2_pred[key] = evaluate_many(m_s, {key: tfm})[key]
            del m_s
            if DEVICE == "cuda": torch.cuda.empty_cache()
            _save_p2()
            print(f"{key} in {time.time() - t1:.0f}s")

sub_key = f"rep_Complex + 3 Hamming Subapertures (FFT)_{SEED}"
if sub_key not in p2_pred:
    t1 = time.time()
    sub_tfm = lambda xb: subaperture_decompose(xb, 3)[0]
    m_sub = train_model(in_ch=12, seed=SEED, batch_transform=sub_tfm)
    p2_pred[sub_key] = evaluate_many(m_sub, {sub_key: sub_tfm})[sub_key]
    del m_sub
    if DEVICE == "cuda": torch.cuda.empty_cache()
    _save_p2()
    print(f"{sub_key} in {time.time() - t1:.0f}s")

seed_rows = []
for name, _, _ in reps_3seed:
    for s in (SEED,) + tuple(EXTRA_SEEDS):
        yt, yp = p2_pred[f"rep_{name}_{s}"]
        seed_rows.append({**sp_metrics(yt, yp), "representation": name, "seed": s})
df_seed = pd.DataFrame(seed_rows)
summ = df_seed.groupby("representation")[METRIC_KEYS].agg(["mean", "std"])
summ.to_csv(os.path.join(OUT_DIR, "exp7b_seed_study.csv"))
display(summ.round(4))

exp12_rows = []
for name in [n for n, _, _ in reps_3seed] + ["Complex + 3 Hamming Subapertures (FFT)"]:
    yt, yp = p2_pred[f"rep_{name}_{SEED}"]
    exp12_rows.append({**sp_metrics(yt, yp), "representation": name})
df_exp12 = pd.DataFrame(exp12_rows).set_index("representation")
df_exp12.to_csv(os.path.join(OUT_DIR, "exp12_representations_subaperture.csv"))
display(df_exp12.round(4))

yt, yp_mag = p2_pred[f"rep_Magnitude Only |z| (no phase)_{SEED}"]
_, yp_ph = p2_pred[f"rep_Phase Only z/|z| (no amplitude)_{SEED}"]
diff_stats = paired_delta_ci(yt, yp_mag, yp_ph)
pd.DataFrame([diff_stats]).to_csv(os.path.join(OUT_DIR, "exp7b_mag_vs_phase_diff.csv"), index=False)
print(f"Magnitude − Phase (seed={SEED}): ΔACC={diff_stats['ACC_d']:+.4f} "
      f"[{diff_stats['ACC_d_lo']:+.4f}, {diff_stats['ACC_d_hi']:+.4f}] ({diff_stats['ACC_verdict']})")

# %% [markdown]
# ## 6. Experiment 4: Decimation & Anti-Aliasing (`test_only` AND `retrain`)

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


# 6.1 Test-only probe using SP_EPOCHS baseline (fair budget match with retrained runs)
alias_base_key = "alias_base_full"
alias_tfms = {alias_base_key: None}
for factor in (2, 4):
    for aa in (True, False):
        for interp in ("nearest", "bilinear", "fft_sinc"):
            alias_tfms[f"alias_test_{factor}_{aa}_{interp}"] = (
                lambda xb, f=factor, a=aa, ip=interp: decimate_and_reconstruct(xb, f, a, ip))

if any(k not in p2_pred for k in alias_tfms):
    t1 = time.time()
    m_ab = train_model(in_ch=4, epochs=SP_EPOCHS, seed=SEED)
    p2_pred.update(evaluate_many(m_ab, alias_tfms))
    del m_ab
    if DEVICE == "cuda": torch.cuda.empty_cache()
    _save_p2()
    print(f"Exp 4 test_only baseline + 12 transforms in {time.time() - t1:.0f}s")

# 6.2 Retrained Decimation (2x/4x x {AA, Alias} with fft_sinc)
for factor in (2, 4):
    for aa in (True, False):
        rkey = f"alias_retrain_{factor}_{aa}_fft_sinc"
        if rkey not in p2_pred:
            t1 = time.time()
            rtfm = lambda xb, f=factor, a=aa: decimate_and_reconstruct(xb, f, a, "fft_sinc")
            m_ar = train_model(in_ch=4, epochs=SP_EPOCHS, seed=SEED, batch_transform=rtfm)
            p2_pred[rkey] = evaluate_many(m_ar, {rkey: rtfm})[rkey]
            del m_ar
            if DEVICE == "cuda": torch.cuda.empty_cache()
            _save_p2()
            print(f"Exp 4 {rkey} in {time.time() - t1:.0f}s")

yt_a, yp_abase = p2_pred[alias_base_key]
exp4_rows = [{**sp_metrics(yt_a, yp_abase), "protocol": "baseline", "factor": 1, "antialias": True, "interp": "original",
              "ACC_d": 0.0, "ACC_d_lo": 0.0, "ACC_d_hi": 0.0, "ACC_verdict": "baseline",
              "ECC_d": 0.0, "ECC_verdict": "baseline", "EMC_d": 0.0, "EMC_verdict": "baseline"}]
for factor in (2, 4):
    for aa in (True, False):
        for interp in ("nearest", "bilinear", "fft_sinc"):
            k = f"alias_test_{factor}_{aa}_{interp}"
            yt_k, yp_k = p2_pred[k]
            exp4_rows.append({**sp_metrics(yt_k, yp_k), **paired_delta_ci(yt_k, yp_k, yp_abase),
                              "protocol": "test_only", "factor": factor, "antialias": aa, "interp": interp})
        rk = f"alias_retrain_{factor}_{aa}_fft_sinc"
        yt_r, yp_r = p2_pred[rk]
        exp4_rows.append({**sp_metrics(yt_r, yp_r), **paired_delta_ci(yt_r, yp_r, yp_abase),
                          "protocol": "retrain", "factor": factor, "antialias": aa, "interp": "fft_sinc"})

df_exp4 = pd.DataFrame(exp4_rows)
df_exp4.to_csv(os.path.join(OUT_DIR, "exp4_sampling_aliasing.csv"), index=False)
display(df_exp4[["protocol", "factor", "antialias", "interp"] + METRIC_KEYS + ["ACC_d", "ACC_verdict", "EMC_d", "EMC_verdict"]].round(4))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
for ax, prot, title in [(axes[0], "test_only", "Test-only (un-retrained)"), (axes[1], "retrain", "Retrained (fft_sinc)")]:
    sub = df_exp4[df_exp4["protocol"] == prot].copy()
    sub["label"] = sub.apply(lambda r: f"{int(r['factor'])}x | {'AA' if r['antialias'] else 'Alias'} | {r['interp']}", axis=1)
    xp, wb = np.arange(len(sub)), 0.25
    for off, m in [(-wb, "ACC"), (0, "ECC"), (wb, "EMC")]:
        ax.bar(xp + off, sub[m], width=wb, label=m)
    ax.axhline(exp4_rows[0]["ACC"], color="k", ls="--", lw=1, label="Baseline ACC")
    ax.set_xticks(xp); ax.set_xticklabels(sub["label"], rotation=30, ha="right", fontsize=8)
    ax.set_title(title); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7)
axes[0].set_ylabel("Score")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_sampling_aliasing.png"), dpi=160); plt.show()

# %% [markdown]
# ## 7. Part 2 Success / Failure Checklist

# %%
MAJ_P2 = float(np.bincount(yt_a).max() / len(yt_a))
ph_acc = float(df_exp12.loc["Phase Only z/|z| (no amplitude)", "ACC"])
ret_2x_aa = float(df_exp4[(df_exp4["protocol"] == "retrain") & (df_exp4["factor"] == 2) & (df_exp4["antialias"])]["ACC"].iloc[0])
test_2x_aa = float(df_exp4[(df_exp4["protocol"] == "test_only") & (df_exp4["factor"] == 2) & (df_exp4["antialias"]) & (df_exp4["interp"] == "fft_sinc")]["ACC"].iloc[0])

p2_checks = [
    {"check": "Parseval's theorem holds to float64 precision (< 1e-10)",
     "observed": f"ortho={parseval_err_ortho:.2e}, raw={parseval_err_raw:.2e}",
     "status": "PASS" if max(parseval_err_ortho, parseval_err_raw) < 1e-10 else "FAIL"},
    {"check": "Convolution theorem holds to float64 precision (< 1e-10)",
     "observed": f"{conv_err:.2e}", "status": "PASS" if conv_err < 1e-10 else "FAIL"},
    {"check": "Phase alone carries real info (> majority class + 0.15) yet Mag beats Phase",
     "observed": f"Phase={ph_acc:.4f} vs Maj={MAJ_P2:.4f}; Mag−Phase={diff_stats['ACC_d']:+.4f} ({diff_stats['ACC_verdict']})",
     "status": "PASS" if (ph_acc > MAJ_P2 + 0.15 and diff_stats["ACC_verdict"] == "better") else "FAIL"},
    {"check": "Retraining rescues 2x anti-aliased multi-looking over test_only",
     "observed": f"retrain={ret_2x_aa:.4f} vs test_only={test_2x_aa:.4f} (Δ={ret_2x_aa - test_2x_aa:+.4f})",
     "status": "PASS" if ret_2x_aa > test_2x_aa + 0.05 else "FAIL"},
]
df_p2_v = pd.DataFrame(p2_checks)
df_p2_v.to_csv(os.path.join(OUT_DIR, "part2_verdicts.csv"), index=False)
display(df_p2_v)
if IS_COLAB:
    import shutil
    shutil.make_archive("/content/part2_outputs", "zip", OUT_DIR)
    print("Colab zip ready: /content/part2_outputs.zip")
print("Part 2 complete.")
