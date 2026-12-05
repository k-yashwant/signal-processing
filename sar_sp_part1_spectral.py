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
# # Part 1: Spectral Filtering (LPF / HPF) & Band-Pass Sweep (Test-Only vs. Gain-Matched vs. Retrain)
#
# Tests whether spectral drops are caused by **distribution shift** (`test_only`, `test_only_gain`) or **missing information** (`retrain`), with 3 training seeds and paired bootstrap CIs against the unfiltered baseline.

# %% [markdown]
# ## 4. Spectral Filter Grid & Multi-Seed Evaluation

# %%
SP_CUTOFFS = [0.10, 0.20, 0.35, 0.50, 0.70]
BAND_EDGES = [0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 1.00, 1.50]
RETRAIN_KINDS = ("ideal",)
SP_SEEDS = (SEED,) + tuple(EXTRA_SEEDS)
SP_CACHE = os.path.join(OUT_DIR, f"part1_sp_pred_{'debug' if DEBUG_MODE else 'full'}_e{SP_EPOCHS}.pkl")


@torch.no_grad()
def energy_fraction(tfm, n=1024):
    idx = np.sort(np.random.default_rng(SEED).choice(tr_i, min(n, len(tr_i)), replace=False))
    xb = torch.from_numpy(np.asarray(X_mm[idx]).astype(np.float32)).to(DEVICE)
    return float(tfm(xb).pow(2).sum() / xb.pow(2).sum())


CONDS = []
for kind in ("gaussian", "ideal"):
    for mode in ("lpf", "hpf"):
        for cf in SP_CUTOFFS:
            CONDS.append(dict(
                id=f"{kind}_{mode}_{cf}", family="radial", kind=kind, mode=mode, cutoff=cf,
                lo=np.nan, hi=np.nan, centre=cf, retrain=(kind in RETRAIN_KINDS),
                tfm=lambda xb, c=cf, m=mode, k=kind: apply_freq_filter(xb, c, m, k)))
for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
    CONDS.append(dict(
        id=f"band_{lo}-{hi}", family="band", kind="ideal", mode="bpf", cutoff=np.nan,
        lo=lo, hi=hi, centre=(lo + hi) / 2, retrain=True,
        tfm=lambda xb, l=lo, h=hi: apply_bandpass(xb, l, h)))
for c in CONDS:
    c["energy_frac"] = energy_fraction(c["tfm"])
    c["gain"] = 1.0 / math.sqrt(max(c["energy_frac"], 1e-12))

n_models = len(SP_SEEDS) * (1 + sum(c["retrain"] for c in CONDS))
print(f"{len(CONDS)} conditions | {len(SP_SEEDS)} seeds | {SP_EPOCHS} epochs/model | {n_models} models (resumable: {SP_CACHE})")

sp_pred = pickle.load(open(SP_CACHE, "rb")) if os.path.exists(SP_CACHE) else {}


def _save_p1():
    with open(SP_CACHE, "wb") as f:
        pickle.dump(sp_pred, f)


for s in SP_SEEDS:
    base_keys = [("baseline", "full_full", s)] + [(c["id"], p, s) for c in CONDS for p in ("test_only", "test_only_gain")]
    if any(k not in sp_pred for k in base_keys):
        t1 = time.time()
        base = train_model(in_ch=4, epochs=SP_EPOCHS, seed=s)
        tfms = {("baseline", "full_full", s): None}
        for c in CONDS:
            tfms[(c["id"], "test_only", s)] = c["tfm"]
            tfms[(c["id"], "test_only_gain", s)] = (lambda xb, t=c["tfm"], g=c["gain"]: t(xb) * g)
        sp_pred.update(evaluate_many(base, tfms))
        del base
        _save_p1()
        print(f"seed {s}: baseline + {len(CONDS)} test-only conditions in {time.time() - t1:.0f}s")

    for c in CONDS:
        key = (c["id"], "retrain", s)
        if not c["retrain"] or key in sp_pred:
            continue
        t1 = time.time()
        m = train_model(in_ch=4, epochs=SP_EPOCHS, seed=s, batch_transform=c["tfm"])
        sp_pred[key] = evaluate_many(m, {key: c["tfm"]})[key]
        del m
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        _save_p1()
        print(f"seed {s} | retrain {c['id']}: {time.time() - t1:.0f}s")

# %% [markdown]
# ## 5. Aggregation, Paired Bootstrap CIs & Figures

# %%
YT = sp_pred[("baseline", "full_full", SP_SEEDS[0])][0]
assert all(np.array_equal(v[0], YT) for v in sp_pred.values()), "Test label order mismatch"
MAJ = float(np.bincount(YT).max() / len(YT))

base_preds = [sp_pred[("baseline", "full_full", s)][1] for s in SP_SEEDS]
BASE_DRAWS = boot_metric_draws(YT, base_preds)
BASE_SEED_M = [sp_metrics(YT, p) for p in base_preds]


def summarise(cid, prot, meta):
    preds = [sp_pred[(cid, prot, s)][1] for s in SP_SEEDS]
    per_seed = [sp_metrics(YT, p) for p in preds]
    delta = np.nanmean(boot_metric_draws(YT, preds) - BASE_DRAWS, axis=1)
    row = {**meta, "protocol": prot, "n_seeds": len(preds),
           "BACC": float(np.mean([m["BACC"] for m in per_seed])),
           "top_pred_frac": float(np.mean([m["top_pred_frac"] for m in per_seed]))}
    for j, k in enumerate(METRIC_KEYS):
        vals = np.array([m[k] for m in per_seed])
        bvals = np.array([m[k] for m in BASE_SEED_M])
        lo, hi = np.nanpercentile(delta[:, j], [2.5, 97.5])
        row[k] = float(np.nanmean(vals))
        row[f"{k}_std"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
        row[f"{k}_d"] = float(np.nanmean(vals - bvals))
        row[f"{k}_d_lo"], row[f"{k}_d_hi"] = float(lo), float(hi)
        row[f"{k}_verdict"] = verdict(lo, hi, vals - bvals)
    return row


META_KEYS = ("family", "kind", "mode", "cutoff", "lo", "hi", "centre", "energy_frac")
rows = [summarise("baseline", "full_full", dict(
    cond="baseline", family="baseline", kind="none", mode="none", cutoff=np.nan, lo=np.nan, hi=np.nan,
    centre=np.nan, energy_frac=1.0))]
for c in CONDS:
    meta = {**{k: c[k] for k in META_KEYS}, "cond": c["id"]}
    for prot in ("test_only", "test_only_gain") + (("retrain",) if c["retrain"] else ()):
        rows.append(summarise(c["id"], prot, meta))

df_sp = pd.DataFrame(rows)
df_sp.to_csv(os.path.join(OUT_DIR, "exp3_exp7a_vs_baseline.csv"), index=False)
df_exp3 = df_sp[df_sp["family"] == "radial"].reset_index(drop=True)
df_band = df_sp[df_sp["family"] == "band"].reset_index(drop=True)
df_exp3.to_csv(os.path.join(OUT_DIR, "exp3_freq_filtering.csv"), index=False)
df_band.to_csv(os.path.join(OUT_DIR, "exp7a_bandpass_sweep.csv"), index=False)

BASE = df_sp[df_sp["family"] == "baseline"].iloc[0]
print(f"Baseline ({SP_EPOCHS} ep, {len(SP_SEEDS)} seeds): ACC={BASE['ACC']:.4f}±{BASE['ACC_std']:.4f} | "
      f"ECC={BASE['ECC']:.4f} | EMC={BASE['EMC']:.4f} | Majority={MAJ:.4f}")

STYLE = {"test_only": ("tab:red", "o", "test-only (no retrain)"),
         "test_only_gain": ("tab:orange", "s", "test-only + gain match"),
         "retrain": ("tab:blue", "^", "retrain on filtered")}


def sweep_plot(df, panels, xcol, xlabel, fname):
    ks = ["ACC", "ECC", "EMC"]
    fig, axes = plt.subplots(len(ks), len(panels), figsize=(4.0 * len(panels), 2.9 * len(ks)),
                             sharex="col", squeeze=False)
    for j, (title, mask) in enumerate(panels):
        d = df[mask]
        for i, k in enumerate(ks):
            ax = axes[i][j]
            ax.axhspan(BASE[k] - BASE[f"{k}_std"], BASE[k] + BASE[f"{k}_std"], color="k", alpha=0.10)
            ax.axhline(BASE[k], color="k", ls="--", lw=1, label="baseline (unfiltered)")
            if k == "ACC":
                ax.axhline(MAJ, color="gray", ls=":", lw=1, label="majority class")
            for prot, (col, mk, lab) in STYLE.items():
                dd = d[d["protocol"] == prot].sort_values(xcol)
                if len(dd):
                    ax.errorbar(dd[xcol], dd[k], yerr=dd[f"{k}_std"], color=col, marker=mk, capsize=2, label=lab)
            ax.grid(alpha=0.3)
            if j == 0: ax.set_ylabel(k)
            if i == 0: ax.set_title(title, fontsize=10)
            if i == len(ks) - 1: ax.set_xlabel(xlabel)
    axes[0][0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, fname), dpi=160); plt.show()


radial_panels = [(f"{k} {m.upper()}", (df_exp3["kind"] == k) & (df_exp3["mode"] == m))
                 for k, m in [("ideal", "lpf"), ("ideal", "hpf"), ("gaussian", "lpf"), ("gaussian", "hpf")]]
sweep_plot(df_exp3, radial_panels, "cutoff", "Cutoff (fraction of Nyquist)", "fig_freq_filtering_curves.png")
sweep_plot(df_band, [("Band-pass (ideal ring)", df_band["family"] == "band")], "centre",
           "Band centre (fraction of Nyquist)", "fig_bandpass_sweep.png")

d = df_sp[df_sp["family"] != "baseline"].reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 0.22 * len(d) + 1.5), sharey=True)
y = np.arange(len(d))
for ax, k in zip(axes, ["ACC", "ECC"]):
    for prot, (col, mk, lab) in STYLE.items():
        mm = (d["protocol"] == prot).to_numpy()
        ax.errorbar(d.loc[mm, f"{k}_d"], y[mm],
                    xerr=[d.loc[mm, f"{k}_d"] - d.loc[mm, f"{k}_d_lo"], d.loc[mm, f"{k}_d_hi"] - d.loc[mm, f"{k}_d"]],
                    fmt=mk, color=col, ms=3, capsize=2, label=lab)
    ax.axvline(0, color="k", lw=1); ax.set_xlabel(f"Δ{k} vs baseline (95% CI)"); ax.grid(alpha=0.3)
axes[0].set_yticks(y); axes[0].set_yticklabels(d["cond"], fontsize=6); axes[0].invert_yaxis()
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_sp_delta_vs_baseline.png"), dpi=160); plt.show()

# %% [markdown]
# ## 6. Part 1 Success / Failure Checklist

# %%
piv = df_sp[df_sp["protocol"].isin(["test_only", "retrain"])].pivot(index="cond", columns="protocol", values="ACC").dropna()
mean_recovery = float((piv["retrain"] - piv["test_only"]).mean())
band_ret = df_band[df_band["protocol"] == "retrain"]
min_band_acc = float(band_ret["ACC"].min())
max_band_acc = float(band_ret["ACC"].max())

p1_checks = [
    {"check": "Distribution shift dominates test-only drop (mean retrain − test_only ACC > 0.15)",
     "observed": round(mean_recovery, 4), "status": "PASS" if mean_recovery > 0.15 else "FAIL"},
    {"check": "Every single spectral ring carries class info above majority baseline after retrain",
     "observed": f"min={min_band_acc:.4f}, max={max_band_acc:.4f} (maj={MAJ:.4f})",
     "status": "PASS" if min_band_acc > MAJ + 0.20 else "FAIL"},
    {"check": "Gain matching alone does NOT cure test-only collapse (spectral shape matters)",
     "observed": round(float(df_sp[df_sp["protocol"] == "test_only_gain"]["ACC"].mean() - df_sp[df_sp["protocol"] == "test_only"]["ACC"].mean()), 4),
     "status": "INFO"},
]
df_p1_v = pd.DataFrame(p1_checks)
df_p1_v.to_csv(os.path.join(OUT_DIR, "part1_verdicts.csv"), index=False)
display(df_p1_v)
if IS_COLAB:
    import shutil
    shutil.make_archive("/content/part1_outputs", "zip", OUT_DIR)
    print("Colab zip ready: /content/part1_outputs.zip")
print("Part 1 complete.")
