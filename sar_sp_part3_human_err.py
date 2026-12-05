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
# # Part 3: Connecting *"To Err Like Human"* (`ListMLE`, `FixMatch`, Graceful Degradation & Metric Validation)
#
# Tests directly whether Zhao et al. (NeurIPS 2024) works on Sentinel-1 SAR data:
# 1. **Exp 5 (`ListMLE`):** Does our scattering-order cost matrix `W` beat `Random` and `Reverse` orderings (`Ours > Random > Reverse`), and does `CE + α·ListMLE` preserve `EMC` under spectral/resolution degradation?
# 2. **Exp 6 (`FixMatch`):** With `E_CONST = 0.65` calibrated to SAR's `EMC` scale, does `FixMatch + EMC` improve over 5% supervised-only and fixed-threshold `FixMatch`?
# 3. **Metric Validation:** `EMC` vs. cross-regime error fraction ($R^2$) and 5-variant cost matrix sensitivity.

# %% [markdown]
# ## 4. Experiment 5: Order-Aware Training (`ListMLE`) & Graceful Degradation Probe

# %%
def rank_table(W_np, mode="ours", seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for y in range(len(W_np)):
        order = list(np.argsort(W_np[y], kind="stable"))
        rest = order[1:]
        if mode == "random":
            rng.shuffle(rest)
        elif mode == "reverse":
            rest = rest[::-1]
        rows.append([order[0]] + list(rest))
        assert rows[-1][0] == y
    return torch.tensor(rows, dtype=torch.long)


def listmle_loss(logits, y, ranks):
    perm = ranks.to(logits.device)[y]
    s = torch.gather(logits.float(), 1, perm)
    lse_suffix = torch.flip(torch.logcumsumexp(torch.flip(s, [1]), dim=1), [1])
    return (lse_suffix - s).sum(1).mean()


def decimate_aa_sinc(x, factor):
    B, _, H, Wd = x.shape
    x_in = apply_freq_filter(x, 1.0 / factor, "lpf", "ideal")
    x_dec = x_in[:, :, ::factor, ::factor]
    z_dec = ri_to_complex(x_dec)
    h_d, w_d = z_dec.shape[-2:]
    Z_dec = torch.fft.fftshift(torch.fft.fft2(z_dec, dim=(-2, -1)), dim=(-2, -1))
    Z_pad = torch.zeros((B, 2, H, Wd), dtype=Z_dec.dtype, device=x.device)
    y0, x0 = (H - h_d) // 2, (Wd - w_d) // 2
    Z_pad[:, :, y0:y0 + h_d, x0:x0 + w_d] = Z_dec * ((H * Wd) / (h_d * w_d))
    return complex_to_ri(torch.fft.ifft2(torch.fft.ifftshift(Z_pad, dim=(-2, -1)), dim=(-2, -1)))


R_ours = rank_table(W, "ours")
display(pd.DataFrame([[CLASS_NAMES[c] for c in row] for row in R_ours.numpy()],
                     index=[f"true {c}" for c in CLASS_NAMES],
                     columns=["1st (target)"] + [f"{k}th" for k in range(2, NUM_CLASSES + 1)]))

P3_CACHE = os.path.join(OUT_DIR, f"part3_pred_{'debug' if DEBUG_MODE else 'full'}.pkl")
p3_pred = pickle.load(open(P3_CACHE, "rb")) if os.path.exists(P3_CACHE) else {}


def _save_p3():
    with open(P3_CACHE, "wb") as f:
        pickle.dump(p3_pred, f)


PROBE_TFMS = {
    "clean": None,
    "lpf_0.70": lambda xb: apply_freq_filter(xb, 0.70, "lpf", "gaussian"),
    "lpf_0.50": lambda xb: apply_freq_filter(xb, 0.50, "lpf", "gaussian"),
    "lpf_0.35": lambda xb: apply_freq_filter(xb, 0.35, "lpf", "gaussian"),
    "aa_2x":    lambda xb: decimate_aa_sinc(xb, 2),
    "aa_4x":    lambda xb: decimate_aa_sinc(xb, 4),
}

exp5_specs = [
    ("listmle_a0.0", "CE (alpha=0.0)", None),
    ("listmle_a0.2", "CE + 0.2*ListMLE (ours)", lambda lg, yb: F.cross_entropy(lg, yb) + 0.2 * listmle_loss(lg, yb, R_ours)),
    ("listmle_a1.0", "CE + 1.0*ListMLE (ours)", lambda lg, yb: F.cross_entropy(lg, yb) + 1.0 * listmle_loss(lg, yb, R_ours)),
    ("listmle_reverse", "ListMLE Reverse (RE w/o R1)", lambda lg, yb, R=rank_table(W, "reverse"): F.cross_entropy(lg, yb) + 1.0 * listmle_loss(lg, yb, R)),
    ("listmle_random",  "ListMLE Random (RA w/o R1)",  lambda lg, yb, R=rank_table(W, "random"):  F.cross_entropy(lg, yb) + 1.0 * listmle_loss(lg, yb, R)),
]

for key, label, lfn in exp5_specs:
    need_probe = key in ("listmle_a0.0", "listmle_a0.2", "listmle_a1.0")
    tfms = {f"{key}__{pk}": pt for pk, pt in PROBE_TFMS.items()} if need_probe else {f"{key}__clean": None}
    if any(k not in p3_pred for k in tfms):
        t1 = time.time()
        m_e5 = train_model(in_ch=4, epochs=EPOCHS, seed=SEED, loss_fn=lfn)
        p3_pred.update(evaluate_many(m_e5, tfms))
        del m_e5
        if DEVICE == "cuda": torch.cuda.empty_cache()
        _save_p3()
        print(f"{label} trained + evaluated in {time.time() - t1:.0f}s")

yt5, yp_ce = p3_pred["listmle_a0.0__clean"]
exp5_rows = []
for key, label, _ in exp5_specs:
    yt_k, yp_k = p3_pred[f"{key}__clean"]
    dci = paired_delta_ci(yt_k, yp_k, yp_ce) if key != "listmle_a0.0" else {
        f"{m}_{s}": 0.0 for m in METRIC_KEYS for s in ("d", "d_lo", "d_hi")
    }
    if key == "listmle_a0.0":
        for m in METRIC_KEYS: dci[f"{m}_verdict"] = "baseline"
    exp5_rows.append({"setting": label, **sp_metrics(yt_k, yp_k), **dci})

df_exp5 = pd.DataFrame(exp5_rows).set_index("setting")
df_exp5.to_csv(os.path.join(OUT_DIR, "exp5_listmle_ablations.csv"))
display(df_exp5[METRIC_KEYS + ["ACC_d", "ACC_verdict", "ECC_d", "ECC_verdict", "EMC_d", "EMC_verdict", "BACC"]].round(4))

# Side-by-side W vs confusion matrix (alpha=0.2)
S_best = confusion_matrix(*p3_pred["listmle_a0.2__clean"])
S_norm = S_best / np.maximum(S_best.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
fig.colorbar(ax[0].imshow(W, cmap="viridis"), ax=ax[0], fraction=0.046); ax[0].set_title("Physical SAR scattering cost W")
fig.colorbar(ax[1].imshow(S_norm, cmap="Blues"), ax=ax[1], fraction=0.046); ax[1].set_title("Row-normalised confusion (α=0.2)")
for a in ax:
    a.set_xticks(range(NUM_CLASSES)); a.set_xticklabels(CLASS_NAMES)
    a.set_yticks(range(NUM_CLASSES)); a.set_yticklabels(CLASS_NAMES)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_cost_and_confusion.png"), dpi=160); plt.show()

# Degradation probe table & plot
deg_rows = []
for pk in PROBE_TFMS:
    _, yp_c0 = p3_pred[f"listmle_a0.0__{pk}"]
    for key, label in [("listmle_a0.0", "CE (alpha=0.0)"), ("listmle_a0.2", "CE + 0.2*ListMLE"), ("listmle_a1.0", "CE + 1.0*ListMLE")]:
        yt_p, yp_p = p3_pred[f"{key}__{pk}"]
        dci = paired_delta_ci(yt_p, yp_p, yp_c0) if key != "listmle_a0.0" else {"EMC_d": 0.0, "EMC_verdict": "baseline", "ACC_reg_d": 0.0}
        deg_rows.append({"condition": pk, "model": label, **sp_metrics(yt_p, yp_p),
                         "EMC_d_vs_CE": dci["EMC_d"], "EMC_verdict": dci["EMC_verdict"]})
df_deg = pd.DataFrame(deg_rows)
df_deg.to_csv(os.path.join(OUT_DIR, "exp5_degradation_probe.csv"), index=False)
display(df_deg[["condition", "model"] + METRIC_KEYS + ["EMC_d_vs_CE", "EMC_verdict"]].round(4))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, m in zip(axes, ["ACC", "ACC_reg", "EMC"]):
    for mod in ["CE (alpha=0.0)", "CE + 0.2*ListMLE", "CE + 1.0*ListMLE"]:
        sub = df_deg[df_deg["model"] == mod]
        ax.plot(range(len(sub)), sub[m], marker="o", label=mod)
    ax.set_xticks(range(len(PROBE_TFMS))); ax.set_xticklabels(list(PROBE_TFMS), rotation=25, ha="right", fontsize=8)
    ax.set_title(m); ax.grid(alpha=0.3)
axes[0].set_ylabel("Score"); axes[0].legend(fontsize=7.5)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_listmle_degradation.png"), dpi=160); plt.show()

# %% [markdown]
# ## 5. Experiment 6: Semi-Supervised Learning (`FixMatch` with Calibrated `EMC` Threshold)

# %%
def weak_aug(x):
    if random.random() < 0.5: x = torch.flip(x, [3])
    if random.random() < 0.5: x = torch.flip(x, [2])
    return x


def strong_aug(x):
    x = weak_aug(x)
    th = torch.rand(x.size(0), 1, 1, 1, device=x.device) * 2 * math.pi
    c, s = torch.cos(th), torch.sin(th)
    out = x.clone()
    for k in (0, 2):
        re, im = x[:, k:k + 1], x[:, k + 1:k + 2]
        out[:, k:k + 1] = re * c - im * s
        out[:, k + 1:k + 2] = re * s + im * c
    out = out * (1.0 + 0.1 * torch.randn_like(out))
    H, Wd = out.shape[-2:]
    ch = H // 4
    y0 = int(torch.randint(0, H - ch, (1,)).item())
    x0 = int(torch.randint(0, Wd - ch, (1,)).item())
    out[:, :, y0:y0 + ch, x0:x0 + ch] = 0
    return out


LABELED_FRAC, TAU0, E_CONST, LAM = 0.05, 0.95, 0.65, 1.0   # E_CONST=0.65 calibrated to SAR EMC ~ 0.65-0.75
rng = np.random.default_rng(SEED)
y_tr = Y_all[tr_i]
lab_local = np.concatenate([
    rng.choice(np.flatnonzero(y_tr == c), max(2, int(LABELED_FRAC * (y_tr == c).sum())), replace=False)
    for c in range(NUM_CLASSES)
])
unl_mask = np.ones(len(tr_i), dtype=bool)
unl_mask[lab_local] = False
lab_idx, unl_idx = tr_i[lab_local], tr_i[unl_mask]
print(f"5% Labeled: {len(lab_idx):,} | Unlabeled: {len(unl_idx):,}")

# 5.1 5%-Label Supervised-Only baseline
if "ssl_5pct_sup" not in p3_pred:
    t1 = time.time()
    seed_all(SEED)
    dl_ls = make_loader(lab_idx, shuffle=True, drop_last=(len(lab_idx) >= BATCH // 2), batch_size=min(BATCH // 2, len(lab_idx)))
    m_sup = SmallResNet(in_ch=4).to(DEVICE)
    opt = torch.optim.SGD(m_sup.parameters(), lr=0.02, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.05, total_steps=SSL_EPOCHS * len(dl_ls))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    for _ in range(SSL_EPOCHS):
        m_sup.train()
        for xl, yl in dl_ls:
            xl, yl = weak_aug(xl.to(DEVICE, non_blocking=True)), yl.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                loss = F.cross_entropy(m_sup(xl), yl)
            old_s = scaler.get_scale(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old_s: sched.step()
    p3_pred["ssl_5pct_sup"] = evaluate_many(m_sup, {"ssl_5pct_sup": None})["ssl_5pct_sup"]
    del m_sup
    if DEVICE == "cuda": torch.cuda.empty_cache()
    _save_p3()
    print(f"5% Supervised baseline in {time.time() - t1:.0f}s")

ssl_hists = {}
for key, name, adaptive in [("ssl_fixmatch_fixed", "FixMatch (fixed tau=0.95)", False),
                            ("ssl_fixmatch_emc",   "FixMatch + EMC threshold", True)]:
    hist_path = os.path.join(OUT_DIR, f"{key}_hist.csv")
    if key in p3_pred and os.path.exists(hist_path):
        ssl_hists[name] = pd.read_csv(hist_path)
        continue
    t1 = time.time()
    seed_all(SEED)
    dl_u = make_loader(unl_idx, shuffle=True, drop_last=(len(unl_idx) >= BATCH))
    dl_l = make_loader(lab_idx, shuffle=True, drop_last=(len(lab_idx) >= BATCH // 2), batch_size=BATCH // 2)
    it_l = iter(dl_l)
    m = SmallResNet(in_ch=4).to(DEVICE)
    opt = torch.optim.SGD(m.parameters(), lr=0.02, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.04, total_steps=SSL_EPOCHS * len(dl_u))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    tau, hist = TAU0, []

    for ep in range(SSL_EPOCHS):
        m.train()
        S_ep = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        kept = 0
        for xu, _ in dl_u:
            try: xl, yl = next(it_l)
            except StopIteration:
                it_l = iter(dl_l); xl, yl = next(it_l)
            xu, xl, yl = xu.to(DEVICE, non_blocking=True), xl.to(DEVICE, non_blocking=True), yl.to(DEVICE, non_blocking=True)
            xw, xs = weak_aug(xu), strong_aug(xu)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                logits = m(torch.cat([weak_aug(xl), xw, xs]))
                nl = xl.size(0)
                lx, lw, ls = logits[:nl], logits[nl:nl + len(xu)], logits[nl + len(xu):]
                with torch.no_grad():
                    conf, pl = lw.detach().float().softmax(1).max(1)
                    mask = (conf >= tau).float()
                loss = F.cross_entropy(lx, yl) + LAM * (F.cross_entropy(ls, pl, reduction="none") * mask).mean()
            old_s = scaler.get_scale(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= old_s: sched.step()
            kept += int(mask.sum().item())
            S_ep += confusion_matrix(pl.detach().cpu().numpy(), ls.detach().argmax(1).cpu().numpy())
        e_val = emc_from_cm(S_ep, W)
        hist.append(dict(ep=ep, tau=round(tau, 3), emc=None if math.isnan(e_val) else round(e_val, 3), kept=kept))
        if adaptive and not math.isnan(e_val):
            tau = float(np.clip(TAU0 * E_CONST / max(e_val, 1e-6), 0.70, 0.98))

    hist_df = pd.DataFrame(hist)
    hist_df.to_csv(hist_path, index=False)
    ssl_hists[name] = hist_df
    p3_pred[key] = evaluate_many(m, {key: None})[key]
    del m
    if DEVICE == "cuda": torch.cuda.empty_cache()
    _save_p3()
    print(f"{name} in {time.time() - t1:.0f}s")
    display(hist_df)

_, yp_sup5 = p3_pred["ssl_5pct_sup"]
_, yp_fxf = p3_pred["ssl_fixmatch_fixed"]
exp6_rows = []
for key, name in [("ssl_5pct_sup", "5% Supervised Only"),
                  ("ssl_fixmatch_fixed", "FixMatch (fixed tau=0.95)"),
                  ("ssl_fixmatch_emc", "FixMatch + EMC threshold")]:
    yt_s, yp_s = p3_pred[key]
    d_sup = paired_delta_ci(yt_s, yp_s, yp_sup5) if key != "ssl_5pct_sup" else {"ACC_d": 0.0, "ACC_verdict": "baseline", "EMC_d": 0.0, "EMC_verdict": "baseline"}
    d_fxf = paired_delta_ci(yt_s, yp_s, yp_fxf) if key == "ssl_fixmatch_emc" else {"ACC_d": 0.0, "ACC_verdict": "-", "EMC_d": 0.0, "EMC_verdict": "-"}
    exp6_rows.append({"method": name, **sp_metrics(yt_s, yp_s),
                      "ACC_d_vs_sup": d_sup["ACC_d"], "ACC_v_sup": d_sup["ACC_verdict"],
                      "ACC_d_vs_fixed": d_fxf["ACC_d"], "ACC_v_fixed": d_fxf["ACC_verdict"],
                      "EMC_d_vs_fixed": d_fxf["EMC_d"], "EMC_v_fixed": d_fxf["EMC_verdict"]})

df_exp6 = pd.DataFrame(exp6_rows).set_index("method")
df_exp6.to_csv(os.path.join(OUT_DIR, "exp6_fixmatch_ssl.csv"))
display(df_exp6.round(4))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for name, h in ssl_hists.items():
    axes[0].plot(h["ep"], h["tau"], marker="o", label=name)
    axes[1].plot(h["ep"], h["kept"], marker="s", label=name)
axes[0].set_title("Confidence threshold τ (calibrated e=0.65)"); axes[1].set_title("Pseudo-labels kept per epoch")
for a in axes: a.set_xlabel("Epoch"); a.grid(alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_fixmatch_ssl.png"), dpi=160); plt.show()

# %% [markdown]
# ## 6. Metric Validation: Cross-Regime Error $R^2$ & Cost Matrix $W$ Sensitivity

# %%
all_rows = [sp_metrics(*v) for v in p3_pred.values()]
allm = pd.DataFrame(all_rows)[METRIC_KEYS].dropna()
allm = allm[allm["ACC"] < 1.0].copy()
allm["cross_err_frac"] = ((1.0 - allm["ACC_reg"]) / (1.0 - allm["ACC"])).clip(0, 1)
allm.to_csv(os.path.join(OUT_DIR, "exp7c_metric_redundancy.csv"), index=False)

r_emc = np.corrcoef(allm["EMC"], allm["cross_err_frac"])[0, 1]
r2_emc = float(r_emc ** 2)
print(f"n = {len(allm)} Part-3 conditions | R² (EMC ~ cross-regime error fraction) = {r2_emc:.3f}")
display(allm.corr(method="spearman").round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].scatter(allm["ACC"], allm["cross_err_frac"], s=22, alpha=0.7); axes[0].set_xlabel("ACC")
axes[1].scatter(allm["EMC"], allm["cross_err_frac"], s=22, alpha=0.7, color="tab:red"); axes[1].set_xlabel("EMC")
for a in axes: a.set_ylabel("Fraction of errors crossing regimes"); a.grid(alpha=0.3)
axes[0].set_title("Accuracy does not explain it"); axes[1].set_title(f"EMC does (R² = {r2_emc:.3f})")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_metric_redundancy.png"), dpi=160); plt.show()

variants = {"base(C=5)": W, "C=3": build_cost_matrix("full", 3), "C=10": build_cost_matrix("full", 10),
            "flat": build_cost_matrix("flat", 5), "no-regime": build_cost_matrix("noregime")}
names = list(p3_pred)
tab = pd.DataFrame({v: [emc_from_cm(confusion_matrix(*p3_pred[k]), Wv) for k in names] for v, Wv in variants.items()}, index=names)
tab.to_csv(os.path.join(OUT_DIR, "exp7d_W_sensitivity_emc.csv"))
w_corr = tab.corr(method="spearman")
min_rho = float(w_corr.values.min())
print(f"Spearman rank correlation of EMC across {len(names)} conditions (min ρ = {min_rho:.3f}):")
display(w_corr.round(3))

# %% [markdown]
# ## 7. Part 3 Success / Failure Checklist ("To Err Like Human" Connection)

# %%
ours_emc = float(df_exp5.loc["CE + 1.0*ListMLE (ours)", "EMC"])
rand_emc = float(df_exp5.loc["ListMLE Random (RA w/o R1)", "EMC"])
rev_emc  = float(df_exp5.loc["ListMLE Reverse (RE w/o R1)", "EMC"])
ours_ecc = float(df_exp5.loc["CE + 1.0*ListMLE (ours)", "ECC"])
rand_ecc = float(df_exp5.loc["ListMLE Random (RA w/o R1)", "ECC"])
rev_ecc  = float(df_exp5.loc["ListMLE Reverse (RE w/o R1)", "ECC"])

a1_v = str(df_exp5.loc["CE + 1.0*ListMLE (ours)", "EMC_verdict"])
fx_v_sup = str(df_exp6.loc["FixMatch + EMC threshold", "ACC_v_sup"])
fx_v_fix = str(df_exp6.loc["FixMatch + EMC threshold", "ACC_v_fixed"])
deg_pass = bool((df_deg[df_deg["model"] == "CE + 1.0*ListMLE"]["EMC_verdict"] == "better").sum() >= 3)

p3_checks = [
    {"check": "Label-rank validity (Paper Table 3): Ours > Random > Reverse on ECC & EMC",
     "observed": f"EMC: {ours_emc:.4f} > {rand_emc:.4f} > {rev_emc:.4f} | ECC: {ours_ecc:.4f} > {rand_ecc:.4f} > {rev_ecc:.4f}",
     "status": "PASS" if (ours_emc > rand_emc > rev_emc and ours_ecc > rand_ecc > rev_ecc) else "FAIL"},
    {"check": "Order-aware training (CE + 1.0*ListMLE) improves EMC over CE baseline",
     "observed": f"ΔEMC={df_exp5.loc['CE + 1.0*ListMLE (ours)', 'EMC_d']:+.4f} ({a1_v})",
     "status": "PASS" if a1_v == "better" else "FAIL"},
    {"check": "Graceful degradation: CE+1.0*ListMLE keeps higher EMC than CE under LPF/decimation (>=3/6 conditions)",
     "observed": f"{int((df_deg[df_deg['model'] == 'CE + 1.0*ListMLE']['EMC_verdict'] == 'better').sum())}/6 conditions significantly better",
     "status": "PASS" if deg_pass else "FAIL"},
    {"check": "FixMatch + EMC beats 5% Supervised-Only baseline (ACC)",
     "observed": f"ΔACC={df_exp6.loc['FixMatch + EMC threshold', 'ACC_d_vs_sup']:+.4f} ({fx_v_sup})",
     "status": "PASS" if fx_v_sup == "better" else "FAIL"},
    {"check": "FixMatch + EMC beats FixMatch fixed tau=0.95 (ACC or EMC)",
     "observed": f"ΔACC={df_exp6.loc['FixMatch + EMC threshold', 'ACC_d_vs_fixed']:+.4f} ({fx_v_fix}), ΔEMC={df_exp6.loc['FixMatch + EMC threshold', 'EMC_d_vs_fixed']:+.4f} ({df_exp6.loc['FixMatch + EMC threshold', 'EMC_v_fixed']})",
     "status": "PASS" if (fx_v_fix == "better" or str(df_exp6.loc['FixMatch + EMC threshold', 'EMC_v_fixed']) == "better") else "FAIL"},
    {"check": "Metric validity: EMC explains cross-regime error fraction (R² > 0.90) & robust across W (min ρ > 0.85)",
     "observed": f"R²={r2_emc:.3f}, min ρ={min_rho:.3f}",
     "status": "PASS" if (r2_emc > 0.90 and min_rho > 0.85) else "FAIL"},
]
df_p3_v = pd.DataFrame(p3_checks)
df_p3_v.to_csv(os.path.join(OUT_DIR, "part3_verdicts.csv"), index=False)
display(df_p3_v)
if IS_COLAB:
    import shutil
    shutil.make_archive("/content/part3_outputs", "zip", OUT_DIR)
    print("Colab zip ready: /content/part3_outputs.zip")
print("Part 3 complete.")
