"""Shared code for the DL experiments. Copied from the team's step 4 notebook
(notebook25ef8d235c / 04_train_ensemble.ipynb) so the setup is IDENTICAL; only the loss is switched.
Reads the original project files, never writes them."""
import os, re, glob, time, random, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, requests
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]   # repo root (works wherever you clone it)
EXP = ROOT / "9_dl_experiments"
DATA = EXP / "data" / "sen1floods11"
sys.path.insert(0, str(ROOT / "2_code_github_repo" / "cutoff-flood"))
from src import config
from src.preprocess import preprocess_sar, clean_label
from src.metrics import Counts, Reliability

ORIGINAL_MODELS = [ROOT / f"5_outputs/step4_trained_models/models/unet_seed{k}.pth" for k in range(5)]
EPOCHS, BATCH, LR, SEEDS = 50, 8, 3e-4, [0, 1, 2, 3, 4]
BASE = "https://storage.googleapis.com/sen1floods11/v1.1"
SPLITS = ["flood_train_data.csv", "flood_valid_data.csv", "flood_test_data.csv", "flood_bolivia_data.csv"]

def _fetch(job):
    url, dest = job
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=120); r.raise_for_status()
            open(dest, "wb").write(r.content); return
        except Exception as e:
            last = e; time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not download {url}: {last}")

def download():
    os.makedirs(DATA / "flood_handlabeled", exist_ok=True)
    for name in SPLITS:
        _fetch((f"{BASE}/splits/flood_handlabeled/{name}", str(DATA / "flood_handlabeled" / name)))
    chips = set()
    for name in SPLITS:
        for n in pd.read_csv(DATA / "flood_handlabeled" / name, header=None).iloc[:, 0].astype(str):
            chips.add(re.sub(r"_(S1Hand|LabelHand|S2Hand|S1Weak).*$", "", os.path.basename(n)))
    jobs = []
    for sub in ("S1Hand", "LabelHand"):
        os.makedirs(DATA / sub, exist_ok=True)
        jobs += [(f"{BASE}/data/flood_events/HandLabeled/{sub}/{c}_{sub}.tif", str(DATA / sub / f"{c}_{sub}.tif")) for c in sorted(chips)]
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(_fetch, jobs))
    print("S1 chips:", len(glob.glob(str(DATA / "S1Hand/*.tif"))), "labels:", len(glob.glob(str(DATA / "LabelHand/*.tif"))))

def chip_ids(word):
    files = [f for f in glob.glob(str(DATA / "flood_handlabeled/*.csv")) if word in os.path.basename(f).lower()]
    if word != "bolivia":
        files = [f for f in files if "bolivia" not in f.lower()]
    names = pd.read_csv(files[0], header=None).iloc[:, 0].astype(str)
    return [re.sub(r"_(S1Hand|LabelHand|S2Hand|S1Weak).*$", "", os.path.basename(n)) for n in names]

def load_split(ids):
    X = np.empty((len(ids), 2, config.TILE_SIZE, config.TILE_SIZE), dtype=np.float16)
    Y = np.empty((len(ids), config.TILE_SIZE, config.TILE_SIZE), dtype=np.int8)
    for i, cid in enumerate(ids):
        with rasterio.open(DATA / f"S1Hand/{cid}_S1Hand.tif") as f:
            X[i] = preprocess_sar(f.read())
        with rasterio.open(DATA / f"LabelHand/{cid}_LabelHand.tif") as f:
            Y[i] = clean_label(f.read())
    return X, Y

def load_all():
    return {s: load_split(chip_ids(s)) for s in ["train", "valid", "test", "bolivia"]}

# ---------------- model, losses, prediction (identical to step 4) ----------------
import torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
device = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = device == "cuda"

class Chips(Dataset):
    def __init__(self, X, Y, augment=False):
        self.X, self.Y, self.augment = X, Y, augment
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        x, y = self.X[i].astype(np.float32), self.Y[i].astype(np.int64)
        if self.augment:
            if np.random.rand() < 0.5: x, y = x[:, :, ::-1], y[:, ::-1]
            if np.random.rand() < 0.5: x, y = x[:, ::-1, :], y[::-1, :]
            k = np.random.randint(4); x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())

def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def _bce(logits, t, valid):
    return (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * valid).sum() / valid.sum().clamp(min=1)

def _dice(logits, t, valid):
    p = torch.sigmoid(logits) * valid
    return 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * valid).sum() + 1)

def make_loss(name):
    def loss(logits, y):
        logits = logits[:, 0].float(); valid = (y != -1).float(); t = y.clamp(min=0).float()
        if name == "bce":
            return _bce(logits, t, valid)
        if name == "dice":
            return _dice(logits, t, valid)
        if name == "bce_dice":                     # the team's loss (step 4)
            return _bce(logits, t, valid) + _dice(logits, t, valid)
        raise ValueError(name)
    return loss

def make_model(pretrained="imagenet"):
    return smp.Unet(config.ENCODER, encoder_weights=pretrained, in_channels=2, classes=1)

def load_model(path):
    m = make_model(None); m.load_state_dict(torch.load(path, map_location="cpu")); return m.to(device).eval()

@torch.no_grad()
def predict_probs(model, X, batch=8):
    model.eval()
    out = np.empty((len(X),) + X.shape[2:], dtype=np.float16)
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch].astype(np.float32)).to(device)
        with torch.autocast(device_type="cuda", enabled=USE_AMP):
            out[i:i + batch] = torch.sigmoid(model(xb)[:, 0].float()).cpu().numpy()
    return out

def score(probs, Y, thr=0.5):
    c, r = Counts(), Reliability()
    for p, y in zip(probs, Y):
        p = p.astype(np.float32); c.update(p > thr, y); r.update(p, y)
    return {**c.summary(), "ECE": round(r.ece(), 4)}
