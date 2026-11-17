import os, json, time, math, itertools
from pathlib import Path

import numpy as np
import cv2
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    precision_recall_fscore_support, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_ROOT = Path("/content/drive/MyDrive/CitriDistill")
except ImportError:                      # running outside Colab
    DRIVE_ROOT = Path(os.environ.get("CITRI_ROOT", "./CitriDistill"))

DATA_DIR = DRIVE_ROOT / "data"
PRIMARY_DIR = DATA_DIR / "primary"
SECONDARY_DIR = DATA_DIR / "secondary"

RUN_TAG = "v3_paper_protocol"            # new folders, so nothing from v2 (CLAHE, same-padding) is reused
MODELS_DIR = DRIVE_ROOT / "models" / "ro1_baseline" / RUN_TAG
RESULTS_DIR = DRIVE_ROOT / "results" / "ro1_baseline" / RUN_TAG
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- configuration ----------------
QUICK_RUN = False            # True = 2 epochs, 1 seed: dry-run everything end to end before the long run

CLASSES = ["blackspot", "canker", "dieback", "greening", "healthy"]   # per source, only folders that exist are used
TARGET_SIZE = (256, 256)     # paper input 256x256x3
SPLIT_SEED = 7               # data split seed (fixed so every run/model sees the same split)
IMBALANCE_THRESHOLD = 1.5

# paper training protocol (Table 7)
EPOCHS = 2 if QUICK_RUN else 150
BATCH_SIZE = 15
LR = 1e-3
PADDING = "valid"            # implied by the paper's FLOPs (section 5)
L5_FILTERS = [64, 128, 64, 64, 32]
L5_DROPS = [0.2, 0.2, 0.2, 0.2, 0.3]
HEAD_DROP = 0.3

# offline augmentation multiplier: each training image -> itself + (mult-1) augmented copies
# primary x9 reproduces 127 -> 1142 of Table 5. Secondary is not specified in the paper; x2 keeps RAM/time sane.
AUG_MULT = {"primary": 9, "secondary": 2}

# RO1 init seeds per source (split stays fixed). More seeds = tighter error bars.
RO1_SEEDS = {"primary": [1, 2, 3, 4, 5], "secondary": [1, 2]}
if QUICK_RUN:
    RO1_SEEDS = {k: v[:1] for k, v in RO1_SEEDS.items()}

RUN_LEAKY_DIAGNOSTIC = True  # section 10: augment-before-split experiment (primary only)
LEAKY_SEEDS = [1]

# numbers reported in the base paper [1]
PAPER = {
    "primary": {"acc": 92.59, "macro_p": 92.73, "macro_r": 90.97, "macro_f1": 90.99,
                "gap_final": 6.71, "gap_best": 6.45, "trainable_kb": 803.39, "flops": 3_163_458_264},
    "secondary": {"acc": 94.70},
}

np.random.seed(SPLIT_SEED)
tf.random.set_seed(SPLIT_SEED)
print("TF", tf.__version__, "| Keras", keras.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
print("Models  ->", MODELS_DIR)
print("Results ->", RESULTS_DIR)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_source(source_dir, classes, size=TARGET_SIZE):
    present = [c for c in classes
               if (source_dir / c).is_dir()
               and any(p.suffix.lower() in IMG_EXT for p in (source_dir / c).iterdir())]
    X, y, paths = [], [], []
    for label, cls in enumerate(present):
        for f in sorted((source_dir / cls).iterdir()):          # sorted -> reproducible split
            if f.suffix.lower() not in IMG_EXT or f.name.startswith("."):
                continue
            img = Image.open(f).convert("RGB").resize(size, Image.BILINEAR)
            X.append(np.asarray(img, dtype=np.uint8)); y.append(label); paths.append(str(f))
    return np.stack(X), np.array(y), present, np.array(paths)

PAPER_SPLIT_COUNTS = {   # Table 5 of the base paper
    "val":  {"blackspot": 9,  "canker": 10, "dieback": 4, "healthy": 4},
    "test": {"blackspot": 10, "canker": 11, "dieback": 5, "healthy": 4},
}

def split_by_counts(y, class_names, val_counts, test_counts, seed):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for i, c in enumerate(class_names):
        idx = rng.permutation(np.where(y == i)[0])
        nv, nt = val_counts[c], test_counts[c]
        assert len(idx) > nv + nt, f"class {c}: only {len(idx)} images for {nv} val + {nt} test"
        va += idx[:nv].tolist(); te += idx[nv:nv + nt].tolist(); tr += idx[nv + nt:].tolist()
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))

def split_stratified(y, seed):
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)

sources, raw_primary = {}, None
for name, dir_ in [("primary", PRIMARY_DIR), ("secondary", SECONDARY_DIR)]:
    if not dir_.exists():
        print(f"{name}: {dir_} not found -> skipped"); continue
    X, y, class_names, paths = load_source(dir_, CLASSES)
    if name == "primary" and set(class_names) == set(PAPER_SPLIT_COUNTS["val"]):
        tr, va, te = split_by_counts(y, class_names, PAPER_SPLIT_COUNTS["val"], PAPER_SPLIT_COUNTS["test"], SPLIT_SEED)
        how = "exact Table-5 counts"
    else:
        tr, va, te = split_stratified(y, SPLIT_SEED); how = "stratified 70/15/15"
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "split overlap"
    sources[name] = {"class_names": class_names,
                     "X_train": X[tr], "y_train": y[tr], "p_train": paths[tr],
                     "X_val": X[va], "y_val": y[va], "p_val": paths[va],
                     "X_test": X[te], "y_test": y[te], "p_test": paths[te]}
    if name == "primary":
        raw_primary = (X, y, class_names)      # kept for the leakage diagnostic in section 10
    del X
    cnt = lambda yy: {c: int((yy == i).sum()) for i, c in enumerate(class_names)}
    print(f"{name} ({how}): {len(y)} images, classes={class_names}")
    for sp in ["train", "val", "test"]:
        print(f"   {sp:5s} {len(sources[name]['y_' + sp]):4d}  {cnt(sources[name]['y_' + sp])}")

NEAR_DUP_HAMMING = 4

def dhash(img_u8, size=8):
    g = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())

def hamming_matrix(A, B):
    return np.unpackbits(np.bitwise_xor(A[:, None, :], B[None, :, :]), axis=2).sum(axis=2)

dup_report = {}
for name, s in sources.items():
    H = {sp: np.stack([dhash(im) for im in s["X_" + sp]]) for sp in ["train", "val", "test"]}
    dup_report[name] = {}
    for sp in ["val", "test"]:
        D = hamming_matrix(H[sp], H["train"])
        hits = np.where(D.min(axis=1) <= NEAR_DUP_HAMMING)[0]
        dup_report[name][sp] = [(int(i), int(D[i].argmin()), int(D[i].min())) for i in hits]
        print(f"{name}: {len(hits)}/{len(s['y_' + sp])} {sp} images have a near-duplicate in train")

# show up to 4 pairs
pairs = [(n, sp, *p) for n in dup_report for sp in dup_report[n] for p in dup_report[n][sp]][:4]
if pairs:
    fig, axes = plt.subplots(2, len(pairs), figsize=(3.2 * len(pairs), 6.4), squeeze=False)
    for j, (n, sp, i, k, d) in enumerate(pairs):
        axes[0, j].imshow(sources[n]["X_" + sp][i]); axes[0, j].set_title(f"{n} {sp} #{i}", fontsize=8)
        axes[1, j].imshow(sources[n]["X_train"][k]); axes[1, j].set_title(f"train #{k} (d={d})", fontsize=8)
        for a in axes[:, j]: a.axis("off")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "near_duplicates.png", dpi=120); plt.show()

def compute_imbalance_ratio(class_counts: dict) -> float:
    present = {k: v for k, v in class_counts.items() if v > 0}
    if len(present) < 2:
        raise ValueError("Need at least 2 present classes to compute a ratio.")
    return max(present.values()) / min(present.values())

def select_metrics(imbalance_ratio: float) -> dict:
    imbalanced = imbalance_ratio > IMBALANCE_THRESHOLD
    metric_set = (["accuracy", "macro_f1", "balanced_accuracy", "per_class_precision_recall_f1"]
                  if imbalanced else ["accuracy", "f1"])
    return {"imbalanced": imbalanced, "ratio": imbalance_ratio, "metrics": metric_set}

decisions = {}
for name, s in sources.items():
    counts = {cls: int((s["y_train"] == i).sum()) for i, cls in enumerate(s["class_names"])}
    ratio = compute_imbalance_ratio(counts)
    decisions[name] = select_metrics(ratio)
    print(f"{name}: train counts={counts}  ratio={ratio:.4f}  -> "
          f"{'IMBALANCED' if decisions[name]['imbalanced'] else 'BALANCED'}")

def paper_augment(img_u8, rng, rotation=40, shift=0.2, shear=0.2, zoom=0.2, hflip=True):
    h, w = img_u8.shape[:2]
    th = np.deg2rad(rng.uniform(-rotation, rotation))
    tx, ty = rng.uniform(-shift, shift) * w, rng.uniform(-shift, shift) * h
    sh = np.deg2rad(rng.uniform(-shear, shear))
    zx, zy = rng.uniform(1 - zoom, 1 + zoom, 2)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])
    S = np.array([[1, -np.sin(sh), 0], [0, np.cos(sh), 0], [0, 0, 1]])
    Z = np.array([[zx, 0, 0], [0, zy, 0], [0, 0, 1]])
    cx, cy = (w - 1) / 2, (h - 1) / 2
    C, Ci = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]]), np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    M = C @ T @ R @ S @ Z @ Ci                      # output pixel -> input pixel (like Keras)
    out = cv2.warpAffine(img_u8, M[:2], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    if hflip and rng.random() < 0.5:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)

def augment_offline(X, y, mult, seed):
    """Originals first, then (mult-1) augmented copies of every image. uint8 in, uint8 out."""
    rng = np.random.default_rng(seed)
    n = len(X)
    Xo = np.empty((n * mult, *X.shape[1:]), dtype=np.uint8)
    yo = np.empty(n * mult, dtype=y.dtype)
    src = np.empty(n * mult, dtype=np.int64)          # index of the original each image came from
    Xo[:n], yo[:n], src[:n] = X, y, np.arange(n)
    k = n
    for _ in range(mult - 1):
        for i in range(n):
            Xo[k], yo[k], src[k] = paper_augment(X[i], rng), y[i], i
            k += 1
    return Xo, yo, src

for name, s in sources.items():
    s["X_train_aug"], s["y_train_aug"], s["src_train_aug"] = augment_offline(
        s["X_train"], s["y_train"], AUG_MULT[name], seed=SPLIT_SEED)
    before = {c: int((s["y_train"] == i).sum()) for i, c in enumerate(s["class_names"])}
    after = {c: int((s["y_train_aug"] == i).sum()) for i, c in enumerate(s["class_names"])}
    print(f"{name}: x{AUG_MULT[name]}  before={before} ({len(s['y_train'])})  after={after} ({len(s['y_train_aug'])})"
          f"  RAM={s['X_train_aug'].nbytes / 2**20:.0f} MB")

# preview: one training image + 5 fresh augmentations of it (look for the "nearest" edge streaks seen in paper Fig. 2)
s = next(iter(sources.values())); prv = np.random.default_rng(0)
fig, axes = plt.subplots(1, 6, figsize=(15, 2.8))
for j, a in enumerate(axes):
    a.imshow(s["X_train"][0] if j == 0 else paper_augment(s["X_train"][0], prv))
    a.axis("off"); a.set_title("original" if j == 0 else f"aug {j}", fontsize=9)
plt.tight_layout(); plt.show()

_BaseSeq = getattr(keras.utils, "PyDataset", keras.utils.Sequence)

class Feeder(_BaseSeq):
    """Batches from in-memory uint8 arrays. y may be None, an array, or a dict of arrays."""
    def __init__(self, X, y=None, batch_size=BATCH_SIZE, shuffle=False, seed=0):
        super().__init__()
        self.X, self.y, self.bs, self.shuffle = X, y, batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(X)) if shuffle else np.arange(len(X))

    def __len__(self):
        return math.ceil(len(self.X) / self.bs)

    def __getitem__(self, i):
        idx = self.order[i * self.bs:(i + 1) * self.bs]
        xb = self.X[idx].astype(np.float32)
        if self.y is None:
            return xb
        yb = {k: v[idx] for k, v in self.y.items()} if isinstance(self.y, dict) else self.y[idx]
        return xb, yb

    def on_epoch_end(self):
        if self.shuffle:
            self.order = self.rng.permutation(len(self.X))

def predict_probs(model, X, batch=32):
    return model.predict(Feeder(X, None, batch), verbose=0)

from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

def conv_trunk(inputs, filters=L5_FILTERS, drops=L5_DROPS, padding=PADDING):
    x = layers.Rescaling(1.0 / 255, name="rescale")(inputs)
    for i, (f, d) in enumerate(zip(filters, drops), start=1):
        x = layers.Conv2D(f, 3, padding=padding, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
        x = layers.Dropout(d, name=f"drop{i}")(x)
    return layers.GlobalAveragePooling2D(name="gap")(x)

def build_agrivision_l5(input_shape=(256, 256, 3), num_classes=4, padding=PADDING):
    inp = keras.Input(shape=input_shape)
    gap = conv_trunk(inp, padding=padding)
    x = layers.Dropout(HEAD_DROP, name="drop_head")(gap)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)
    return keras.Model(inp, out, name="AgriVision_L5")

def trainable_kb(model):
    return sum(int(np.prod(w.shape)) for w in model.trainable_weights) * 4 / 1024

def count_flops(model, input_shape):
    try:
        fn = tf.function(lambda x: model(x, training=False))
        cf = fn.get_concrete_function(tf.TensorSpec([1, *input_shape], tf.float32))
        frozen = convert_variables_to_constants_v2(cf)
        with tf.Graph().as_default() as g:
            tf.graph_util.import_graph_def(frozen.graph.as_graph_def(), name="")
            opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            opts["output"] = "none"
            return int(tf.compat.v1.profiler.profile(g, options=opts).total_float_ops)
    except Exception as e:
        print("  FLOPs unavailable:", type(e).__name__, e)
        return None

arch_check = {}
for pad in ["valid", "same"]:
    m = build_agrivision_l5(num_classes=4, padding=pad)
    arch_check[pad] = {"params": m.count_params(), "trainable_kb": trainable_kb(m),
                       "flops": count_flops(m, (256, 256, 3))}
    del m
keras.backend.clear_session()

print(f"{'':8s} {'params':>9s} {'trainable KB':>13s} {'FLOPs':>15s} {'vs paper':>9s}")
for pad, r in arch_check.items():
    rel = f"{(r['flops'] / PAPER['primary']['flops'] - 1) * 100:+.1f}%" if r["flops"] else "n/a"
    print(f"{pad:8s} {r['params']:>9,} {r['trainable_kb']:>13.2f} {r['flops'] or 0:>15,} {rel:>9s}")
print(f"{'paper':8s} {'':>9s} {PAPER['primary']['trainable_kb']:>13.2f} {PAPER['primary']['flops']:>15,}")
assert abs(arch_check["valid"]["trainable_kb"] - PAPER["primary"]["trainable_kb"]) < 0.01
build_agrivision_l5(num_classes=4).summary()

class EveryN(keras.callbacks.Callback):
    def __init__(self, n=10): super().__init__(); self.n = n; self.t0 = time.time()
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.n == 0 or epoch == 0:
            l = logs or {}
            print(f"    epoch {epoch + 1:3d}  acc={l.get('accuracy', 0):.4f} loss={l.get('loss', 0):.4f}  "
                  f"val_acc={l.get('val_accuracy', 0):.4f} val_loss={l.get('val_loss', 0):.4f}  "
                  f"[{(time.time() - self.t0) / 60:.1f} min]")

def macro_metrics(y_true, y_pred, n_classes):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(n_classes),
                                                 average="macro", zero_division=0)
    return {"acc": 100 * accuracy_score(y_true, y_pred), "macro_p": 100 * p, "macro_r": 100 * r,
            "macro_f1": 100 * f, "bal_acc": 100 * balanced_accuracy_score(y_true, y_pred)}

def ro1_run(name, s, seed):
    tag = f"agrivision_l5_{name}_seed{seed}"
    js, final_w, best_w = RESULTS_DIR / f"{tag}.json", MODELS_DIR / f"{tag}_final.weights.h5", MODELS_DIR / f"{tag}_bestval.weights.h5"
    if js.exists() and final_w.exists() and best_w.exists() and not QUICK_RUN:
        print(f"  {tag}: cached"); return json.loads(js.read_text())
    nc = len(s["class_names"])
    keras.utils.set_random_seed(seed)
    model = build_agrivision_l5(input_shape=s["X_train"].shape[1:], num_classes=nc)
    model.compile(optimizer=keras.optimizers.Adam(LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    ckpt = keras.callbacks.ModelCheckpoint(str(best_w), monitor="val_accuracy", mode="max",
                                           save_best_only=True, save_weights_only=True)
    t0 = time.time()
    hist = model.fit(Feeder(s["X_train_aug"], s["y_train_aug"], BATCH_SIZE, shuffle=True, seed=seed),
                     validation_data=Feeder(s["X_val"], s["y_val"], 32),
                     epochs=EPOCHS, callbacks=[ckpt, EveryN(10)], verbose=0)
    train_min = (time.time() - t0) / 60
    model.save_weights(final_w)
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

    pred = {"val_final": predict_probs(model, s["X_val"]).argmax(1),
            "test_final": predict_probs(model, s["X_test"]).argmax(1)}
    model.load_weights(best_w)
    pred["val_best"] = predict_probs(model, s["X_val"]).argmax(1)
    pred["test_best"] = predict_probs(model, s["X_test"]).argmax(1)

    peak = int(np.argmax(h["val_accuracy"]))
    rec = {"source": name, "seed": seed, "train_min": train_min, "history": h,
           "final_train_acc": 100 * h["accuracy"][-1], "final_val_acc": 100 * h["val_accuracy"][-1],
           "peak_val_acc": 100 * h["val_accuracy"][peak], "peak_epoch": peak + 1,
           "gap_final": 100 * (h["accuracy"][-1] - h["val_accuracy"][-1]),
           "gap_best": 100 * (h["accuracy"][peak] - h["val_accuracy"][peak]),
           "pred": {k: v.tolist() for k, v in pred.items()}}
    for k, p in pred.items():
        split = "val" if k.startswith("val") else "test"
        rec[k] = macro_metrics(s["y_" + split], p, nc)
    js.write_text(json.dumps(rec))
    del model; keras.backend.clear_session()
    return rec

ro1_runs = {}
for name, s in sources.items():
    print(f"\n=== RO1 on {name}: {len(s['y_train_aug'])} train (aug), {len(s['y_val'])} val, {len(s['y_test'])} test ===")
    ro1_runs[name] = []
    for seed in RO1_SEEDS[name]:
        print(f"  seed {seed}")
        r = ro1_run(name, s, seed)
        ro1_runs[name].append(r)
        print(f"  -> final val {r['final_val_acc']:.2f}%  peak val {r['peak_val_acc']:.2f}% (ep {r['peak_epoch']})  "
              f"test@final {r['test_final']['acc']:.2f}%  test@best-val {r['test_best']['acc']:.2f}%  "
              f"gap {r['gap_final']:.2f}%")

rows = []
for name, runs in ro1_runs.items():
    for r in runs:
        rows.append({"source": name, "seed": r["seed"],
                     "val_acc_final (paper)": r["final_val_acc"], "val_acc_peak": r["peak_val_acc"],
                     "peak_epoch": r["peak_epoch"],
                     "val_macroP": r["val_final"]["macro_p"], "val_macroR": r["val_final"]["macro_r"],
                     "val_macroF1": r["val_final"]["macro_f1"],
                     "gap_final": r["gap_final"], "gap_at_peak": r["gap_best"],
                     "test_acc_final": r["test_final"]["acc"], "test_acc_bestval": r["test_best"]["acc"],
                     "test_macroF1_bestval": r["test_best"]["macro_f1"], "train_min": r["train_min"]})
ro1_df = pd.DataFrame(rows)
ro1_df.to_csv(RESULTS_DIR / "ro1_runs.csv", index=False)
pd.set_option("display.width", 250)
print(ro1_df.round(2).to_string(index=False))

summary = ro1_df.drop(columns=["seed"]).groupby("source").agg(["mean", "std"]).round(2)
print("\nmean / std over seeds")
print(summary.T.to_string())

# Training curves (paper Fig. 7 style) for every seed, with the paper's 92.59% line
for name, runs in ro1_runs.items():
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for r in runs:
        h = r["history"]; ep = np.arange(1, len(h["accuracy"]) + 1)
        axes[0].plot(ep, h["accuracy"], lw=1, alpha=.8, label=f"train s{r['seed']}")
        axes[0].plot(ep, h["val_accuracy"], lw=1, alpha=.8, ls="--", label=f"val s{r['seed']}")
        axes[1].plot(ep, h["loss"], lw=1, alpha=.8); axes[1].plot(ep, h["val_loss"], lw=1, alpha=.8, ls="--")
    if name in PAPER:
        axes[0].axhline(PAPER[name]["acc"] / 100, color="k", ls=":", label=f"paper {PAPER[name]['acc']}%")
    axes[0].set_title(f"{name}: training vs validation accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend(fontsize=7, ncol=2)
    axes[1].set_title(f"{name}: training vs validation loss (dashed = val)"); axes[1].set_xlabel("Epoch")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / f"ro1_curves_{name}.png", dpi=150); plt.show()

# Confusion matrices summed over seeds: validation @ final epoch (paper Fig. 4c) and test @ best-val checkpoint
for name, runs in ro1_runs.items():
    s, cn = sources[name], sources[name]["class_names"]
    nc = len(cn)
    cm_val = sum(confusion_matrix(s["y_val"], r["pred"]["val_final"], labels=range(nc)) for r in runs)
    cm_test = sum(confusion_matrix(s["y_test"], r["pred"]["test_best"], labels=range(nc)) for r in runs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, cm, t in [(axes[0], cm_val, "VAL, final epoch (paper protocol)"),
                      (axes[1], cm_test, "TEST, best-val checkpoint (strict)")]:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cn, yticklabels=cn, ax=ax, cbar=False)
        ax.set_title(f"{name}: {t}\nsummed over {len(runs)} seed(s)", fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / f"ro1_confusion_{name}.png", dpi=150); plt.show()

    # Table 8 analogue for the seed whose final val accuracy is the median
    r = sorted(runs, key=lambda r: r["final_val_acc"])[len(runs) // 2]
    print(f"{name} — classification report on VAL, final epoch, seed {r['seed']} (compare with paper Table 8)")
    print(classification_report(s["y_val"], r["pred"]["val_final"], labels=range(nc), target_names=cn, digits=2, zero_division=0))
    print(f"{name} — classification report on TEST, best-val checkpoint, seed {r['seed']}")
    print(classification_report(s["y_test"], r["pred"]["test_best"], labels=range(nc), target_names=cn, digits=2, zero_division=0))

def ms(vals):
    vals = np.asarray(vals, dtype=float)
    return f"{vals.mean():.2f} ± {vals.std(ddof=1) if len(vals) > 1 else 0:.2f}  [{vals.min():.2f}–{vals.max():.2f}]"

fid = []
for name, runs in ro1_runs.items():
    P = PAPER.get(name, {})
    items = [
        ("accuracy, val @ final epoch (paper protocol)", [r["final_val_acc"] for r in runs], P.get("acc")),
        ("accuracy, val @ peak epoch",                   [r["peak_val_acc"] for r in runs],  P.get("acc")),
        ("macro precision, val @ final",                 [r["val_final"]["macro_p"] for r in runs], P.get("macro_p")),
        ("macro recall, val @ final",                    [r["val_final"]["macro_r"] for r in runs], P.get("macro_r")),
        ("macro F1, val @ final",                        [r["val_final"]["macro_f1"] for r in runs], P.get("macro_f1")),
        ("generalisation gap @ final (%)",               [r["gap_final"] for r in runs], P.get("gap_final")),
        ("generalisation gap @ peak (%)",                [r["gap_best"] for r in runs], P.get("gap_best")),
        ("accuracy, TEST @ final (strict)",              [r["test_final"]["acc"] for r in runs], None),
        ("accuracy, TEST @ best-val ckpt (strict)",      [r["test_best"]["acc"] for r in runs], None),
        ("macro F1, TEST @ best-val ckpt (strict)",      [r["test_best"]["macro_f1"] for r in runs], None),
    ]
    for label, vals, rep in items:
        v = np.asarray(vals, float)
        inside = "" if rep is None else ("yes" if v.min() <= rep <= v.max() else "no")
        fid.append({"source": name, "metric": label, "paper": "—" if rep is None else f"{rep:.2f}",
                    "reproduced": ms(vals), "paper inside seed range": inside})
    if name == "primary":
        fid.append({"source": name, "metric": "trainable size (KB)", "paper": "803.39",
                    "reproduced": f"{arch_check['valid']['trainable_kb']:.2f}", "paper inside seed range": "exact"})
        f = arch_check["valid"]["flops"]
        fid.append({"source": name, "metric": "FLOPs", "paper": f"{PAPER['primary']['flops']:,}",
                    "reproduced": f"{f:,}" if f else "n/a", "paper inside seed range": "≈ (0.5%)"})
fid_df = pd.DataFrame(fid)
fid_df.to_csv(RESULTS_DIR / "ro1_fidelity.csv", index=False)
print(fid_df.to_string(index=False))

rng = np.random.default_rng(0)
for name, runs in ro1_runs.items():
    s = sources[name]
    for split, key in [("val", "val_final"), ("test", "test_best")]:
        y = s["y_" + split]
        los, his = [], []
        for r in runs:
            correct = (np.asarray(r["pred"][key]) == y).astype(float)
            boots = [correct[rng.integers(0, len(y), len(y))].mean() * 100 for _ in range(2000)]
            los.append(np.percentile(boots, 2.5)); his.append(np.percentile(boots, 97.5))
        print(f"{name:9s} {split:4s} (n={len(y):3d}): one image = {100 / len(y):.2f} pts;  "
              f"mean 95% bootstrap CI per run = [{np.mean(los):.1f}%, {np.mean(his):.1f}%]")

leaky = []
if RUN_LEAKY_DIAGNOSTIC and raw_primary is not None:
    Xp, yp, cn = raw_primary
    Xa, ya, src = augment_offline(Xp, yp, AUG_MULT["primary"], seed=SPLIT_SEED)
    tr, va, te = split_stratified(ya, SPLIT_SEED)
    sib = np.isin(src[va], src[tr]).mean() * 100
    print(f"pooled {len(ya)} images -> train {len(tr)} / val {len(va)} / test {len(te)};  "
          f"{sib:.1f}% of val images have an augmented sibling (same original fruit photo) in train")
    for seed in LEAKY_SEEDS:
        keras.utils.set_random_seed(seed)
        m = build_agrivision_l5(input_shape=Xp.shape[1:], num_classes=len(cn))
        m.compile(optimizer=keras.optimizers.Adam(LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        h = m.fit(Feeder(Xa[tr], ya[tr], BATCH_SIZE, shuffle=True, seed=seed),
                  validation_data=Feeder(Xa[va], ya[va], 32), epochs=EPOCHS, callbacks=[EveryN(25)], verbose=0).history
        leaky.append({"seed": seed, "val_final": 100 * h["val_accuracy"][-1], "val_peak": 100 * max(h["val_accuracy"]),
                      "gap_final": 100 * (h["accuracy"][-1] - h["val_accuracy"][-1])})
        del m; keras.backend.clear_session()
    del Xa
    ldf = pd.DataFrame(leaky)
    print(ldf.round(2).to_string(index=False))
    honest = ro1_df[ro1_df.source == "primary"]
    print(f"\nval acc @ final — leaky protocol: {ldf.val_final.mean():.2f}%   "
          f"leak-free (section 7): {honest['val_acc_final (paper)'].mean():.2f}%   paper: {PAPER['primary']['acc']}%")
    ldf.to_csv(RESULTS_DIR / "ro1_leaky_diagnostic.csv", index=False)
else:
    print("skipped")

from tensorflow.keras.applications import InceptionV3, MobileNetV2, VGG16
from tensorflow.keras.applications import inception_v3, mobilenet_v2, vgg16

RO2_MODELS_DIR = DRIVE_ROOT / "models" / "ro2_kd" / RUN_TAG
RO2_RESULTS_DIR = DRIVE_ROOT / "results" / "ro2_kd" / RUN_TAG
TEACHER_DIR = RO2_MODELS_DIR / "teachers"
for d in (RO2_MODELS_DIR, RO2_RESULTS_DIR, TEACHER_DIR):
    d.mkdir(parents=True, exist_ok=True)

TEACHER_SPECS = {
    "InceptionV3": (InceptionV3, inception_v3.preprocess_input),
    "MobileNetV2": (MobileNetV2, mobilenet_v2.preprocess_input),
    "VGG16":       (VGG16,       vgg16.preprocess_input),
}
TEACHER_NAMES = list(TEACHER_SPECS)
TEACHER_WEIGHTS = "imagenet"

# KD hyper-parameters
TEMP = 4.0
ALPHA = 0.5
GAMMA = 1.0
KD_SEEDS = [7] if QUICK_RUN else [7, 21, 99]
RO2_EPOCHS = EPOCHS
RO2_PATIENCE = 1 if QUICK_RUN else 40

# teacher fine-tuning
T_EPOCHS_HEAD, T_EPOCHS_FT, T_BATCH, T_PATIENCE = (1, 1, 16, 1) if QUICK_RUN else (8, 12, 16, 5)

SUBSETS = [c for k in range(len(TEACHER_NAMES) + 1) for c in itertools.combinations(TEACHER_NAMES, k)]
print(f"{len(SUBSETS)} teacher configurations x {len(KD_SEEDS)} seeds per source")

def build_teacher(name, num_classes, input_shape=(256, 256, 3), weights=None):
    ctor, prep = TEACHER_SPECS[name]
    base = ctor(include_top=False, weights=weights if weights is not None else TEACHER_WEIGHTS, input_shape=input_shape)
    inp = keras.Input(shape=input_shape)                 # raw 0..255 pixels
    x = layers.Lambda(prep, name="preprocess")(inp)
    x = base(x, training=False)
    feat = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3)(feat)
    logits = layers.Dense(num_classes, name="logits")(x)
    return keras.Model(inp, logits, name=f"teacher_{name}"), base

def compile_teacher(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])

def train_teacher(name, s, src_name):
    weights_path = TEACHER_DIR / f"{name}_{src_name}.weights.h5"
    model, base = build_teacher(name, len(s["class_names"]), input_shape=s["X_train"].shape[1:])
    if weights_path.exists() and not QUICK_RUN:
        model.load_weights(weights_path); print(f"  {name}: loaded cached weights"); return model
    stop = lambda: keras.callbacks.EarlyStopping(monitor="val_loss", patience=T_PATIENCE, restore_best_weights=True)
    tr = Feeder(s["X_train_aug"], s["y_train_aug"], T_BATCH, shuffle=True, seed=0)
    va = Feeder(s["X_val"], s["y_val"], 32)
    base.trainable = False
    compile_teacher(model, 1e-3)
    model.fit(tr, validation_data=va, epochs=T_EPOCHS_HEAD, callbacks=[stop()], verbose=0)
    base.trainable = True
    compile_teacher(model, 1e-5)
    h = model.fit(tr, validation_data=va, epochs=T_EPOCHS_FT, callbacks=[stop()], verbose=0)
    print(f"  {name}: fine-tuned, best val_acc={max(h.history['val_accuracy']):.3f}")
    model.save_weights(weights_path)
    return model

def teacher_outputs(model, X, batch=32):
    """Logits and pooled features, computed once and reused by every KD run."""
    ext = keras.Model(model.input, [model.get_layer("logits").output, model.get_layer("gap").output])
    logits, feat = ext.predict(Feeder(X, None, batch), verbose=0)
    return {"logits": logits.astype(np.float32), "feat": feat.astype(np.float32)}

def cpu_latency_ms(model, input_shape, warmup=5, runs=30):
    x = tf.random.uniform([1, *input_shape], 0, 255)
    with tf.device("/CPU:0"):
        for _ in range(warmup):
            model(x, training=False)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter(); model(x, training=False); ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)

def efficiency(model, input_shape=(256, 256, 3)):
    n = model.count_params()
    return {"params": n, "size_kb": n * 4 / 1024, "trainable_kb": trainable_kb(model),
            "flops": count_flops(model, input_shape), "cpu_ms": cpu_latency_ms(model, input_shape)}

def build_kd_student(input_shape, num_classes, feat_dim=None, temp=TEMP):
    """AgriVision-L5 (same trunk as RO1) + training-only aux heads.
    Returns (train_model, deploy_model); deploy_model shares weights and has no aux heads."""
    inputs = keras.Input(shape=input_shape)
    gap = conv_trunk(inputs)
    h = layers.Dropout(HEAD_DROP, name="drop_head")(gap)
    logits = layers.Dense(num_classes, name="logits")(h)
    cls = layers.Softmax(name="cls")(logits)
    deploy = keras.Model(inputs, cls, name="AgriVision_L5_student")
    if feat_dim is None:
        return deploy, deploy
    kd = layers.Softmax(name="kd")(layers.Rescaling(1.0 / temp)(logits))
    feat = layers.UnitNormalization(name="feat")(layers.Dense(feat_dim, name="feat_proj")(gap))
    train = keras.Model(inputs, {"cls": cls, "kd": kd, "feat": feat}, name="AgriVision_L5_kd_train")
    return train, deploy

def fuse_teacher_targets(outs, names, temp=TEMP):
    """outs[name] = {'logits','feat'}. Returns (soft labels [N,C], fused feature target [N,D])."""
    softs = []
    for n in names:
        z = outs[n]["logits"] / temp
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z); softs.append(p / p.sum(axis=1, keepdims=True))
    soft = np.mean(softs, axis=0).astype(np.float32)
    feats = [outs[n]["feat"] / (np.linalg.norm(outs[n]["feat"], axis=1, keepdims=True) + 1e-8) for n in names]
    fused = np.concatenate(feats, axis=1) / np.sqrt(len(names))
    return soft, fused.astype(np.float32)

def run_student(s, t_outs_train, t_outs_val, teachers, seed, input_shape=(256, 256, 3),
                epochs=None, batch=BATCH_SIZE, patience=None):
    epochs = RO2_EPOCHS if epochs is None else epochs
    patience = RO2_PATIENCE if patience is None else patience
    keras.utils.set_random_seed(seed)
    nc = len(s["class_names"])
    y_tr, y_va = s["y_train_aug"], s["y_val"]
    if not teachers:
        train_m, deploy = build_kd_student(input_shape, nc)
        train_m.compile(optimizer=keras.optimizers.Adam(LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        y_fit, y_val, monitor = y_tr, y_va, "val_loss"
    else:
        soft_tr, feat_tr = fuse_teacher_targets(t_outs_train, teachers)
        soft_va, feat_va = fuse_teacher_targets(t_outs_val, teachers)
        train_m, deploy = build_kd_student(input_shape, nc, feat_dim=feat_tr.shape[1])
        train_m.compile(
            optimizer=keras.optimizers.Adam(LR),
            loss={"cls": "sparse_categorical_crossentropy", "kd": keras.losses.KLDivergence(),
                  "feat": keras.losses.MeanSquaredError()},
            loss_weights={"cls": 1 - ALPHA, "kd": ALPHA * TEMP ** 2, "feat": GAMMA},
            metrics={"cls": "accuracy"})
        y_fit = {"cls": y_tr, "kd": soft_tr, "feat": feat_tr}
        y_val = {"cls": y_va, "kd": soft_va, "feat": feat_va}
        monitor = "val_cls_loss"
    stop = keras.callbacks.EarlyStopping(monitor=monitor, mode="min", patience=patience, restore_best_weights=True)
    hist = train_m.fit(Feeder(s["X_train_aug"], y_fit, batch, shuffle=True, seed=seed),
                       validation_data=Feeder(s["X_val"], y_val, 32),
                       epochs=epochs, callbacks=[stop], verbose=0)
    return deploy, hist

def score(model, X, y, class_names):
    """Works for the softmax student and logit-output teachers alike (argmax only)."""
    pred = predict_probs(model, X).argmax(axis=1)
    rec = precision_recall_fscore_support(y, pred, labels=range(len(class_names)), zero_division=0)[1]
    return {"acc": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "recall": dict(zip(class_names, rec.tolist())),
            "cm": confusion_matrix(y, pred, labels=range(len(class_names)))}

ro2 = {}
for name, s in sources.items():
    print(f"\n=== RO2 on {name} ===")
    input_shape = s["X_train"].shape[1:]
    rec = {"teacher_scores": {}, "teacher_eff": {}, "runs": []}
    outs_tr, outs_va = {}, {}
    for tname in TEACHER_NAMES:
        tm = train_teacher(tname, s, name)
        rec["teacher_scores"][tname] = score(tm, s["X_test"], s["y_test"], s["class_names"])
        rec["teacher_eff"][tname] = efficiency(tm, input_shape)
        outs_tr[tname] = teacher_outputs(tm, s["X_train_aug"])
        outs_va[tname] = teacher_outputs(tm, s["X_val"])
        print(f"  {tname}: test acc={rec['teacher_scores'][tname]['acc']:.4f}  params={rec['teacher_eff'][tname]['params']:,}")
        del tm; keras.backend.clear_session()

    rec["student_eff"] = efficiency(build_agrivision_l5(input_shape, len(s["class_names"])), input_shape)
    keras.backend.clear_session()

    runs_file = RO2_RESULTS_DIR / f"runs_{name}.json"
    done = [] if (QUICK_RUN or not runs_file.exists()) else json.loads(runs_file.read_text())
    for r in done:
        r["cm"] = np.array(r["cm"])
    rec["runs"] = done
    full_label = "+".join(TEACHER_NAMES)
    best_path = RO2_MODELS_DIR / f"citridistill_student_{name}.keras"
    best_val = max([r["val_acc"] for r in done if r["teachers"] == full_label] or [-1])

    for teachers in SUBSETS:
        label = "+".join(teachers) if teachers else "none (baseline)"
        for seed in KD_SEEDS:
            if any(r["teachers"] == label and r["seed"] == seed for r in rec["runs"]):
                continue
            student, hist = run_student(s, outs_tr, outs_va, teachers, seed, input_shape)
            te = score(student, s["X_test"], s["y_test"], s["class_names"])
            va = score(student, s["X_val"], s["y_val"], s["class_names"])
            rec["runs"].append({"teachers": label, "k": len(teachers), "seed": seed,
                                "val_acc": va["acc"], "test_acc": te["acc"], "test_macro_f1": te["macro_f1"],
                                "test_recall": te["recall"], "cm": te["cm"], "epochs_run": len(hist.history["loss"])})
            if label == full_label and va["acc"] > best_val:
                best_val = va["acc"]; student.save(best_path)
            print(f"  [{label:40s}] seed={seed} val_acc={va['acc']:.3f} test_acc={te['acc']:.3f} "
                  f"macroF1={te['macro_f1']:.3f} epochs={len(hist.history['loss'])}")
            runs_file.write_text(json.dumps([{**r, "cm": np.asarray(r["cm"]).tolist()} for r in rec["runs"]]))
            del student; keras.backend.clear_session()
    rec["best_path"] = best_path if best_path.exists() else None
    ro2[name] = rec
    print(f"3-teacher student (best val_acc={best_val:.3f}) -> {rec['best_path']}")

rows = []
for name, rec in ro2.items():
    for r in rec["runs"]:
        rows.append({"source": name, "teachers": r["teachers"], "k": r["k"], "seed": r["seed"],
                     "val_acc": r["val_acc"], "test_acc": r["test_acc"], "test_macro_f1": r["test_macro_f1"]})
df = pd.DataFrame(rows)
abl = (df.groupby(["source", "k", "teachers"])[["test_acc", "test_macro_f1"]]
         .agg(["mean", "std"]).round(4).reset_index())
abl.columns = ["source", "k", "teachers", "acc_mean", "acc_std", "f1_mean", "f1_std"]
abl.to_csv(RO2_RESULTS_DIR / "ro2_teacher_count_ablation.csv", index=False)
print(abl.to_string(index=False))

fig, axes = plt.subplots(1, len(ro2), figsize=(7 * len(ro2), 4.5), squeeze=False)
for ax, name in zip(axes[0], ro2):
    a = abl[abl.source == name]
    ax.bar(range(len(a)), a.acc_mean, yerr=a.acc_std.fillna(0), capsize=3)
    ax.set_xticks(range(len(a))); ax.set_xticklabels([t.replace("+", "+\n") for t in a.teachers], fontsize=7)
    ax.set_ylabel("test accuracy (mean ± std over seeds)"); ax.set_title(f"{name}: teacher-count ablation")
    ax.set_ylim(max(0, a.acc_mean.min() - 0.1), 1.0)
plt.tight_layout(); plt.savefig(RO2_RESULTS_DIR / "ro2_ablation.png", dpi=150); plt.show()

# Per-class recall: baseline (0 teachers) vs 3-teacher student (mean over seeds), plus each teacher
for name, rec in ro2.items():
    cn = sources[name]["class_names"]
    def mean_recall(label):
        rs = [r["test_recall"] for r in rec["runs"] if r["teachers"] == label]
        return {c: float(np.mean([x[c] for x in rs])) for c in cn}
    full = "+".join(TEACHER_NAMES)
    table = pd.DataFrame({"baseline (0 teachers)": mean_recall("none (baseline)"),
                          "student (3 teachers)": mean_recall(full),
                          **{t: rec["teacher_scores"][t]["recall"] for t in TEACHER_NAMES}}).round(3)
    table["delta (student-baseline)"] = (table["student (3 teachers)"] - table["baseline (0 teachers)"]).round(3)
    print(f"\n=== {name}: per-class recall (test) ===")
    print(table.to_string())
    table.to_csv(RO2_RESULTS_DIR / f"ro2_per_class_recall_{name}.csv")

# Size / FLOPs / CPU latency: student vs teachers (student == baseline at inference)
eff_rows = []
for name, rec in ro2.items():
    eff_rows.append({"source": name, "model": "AgriVision-L5 / KD student", **rec["student_eff"]})
    for t, e in rec["teacher_eff"].items():
        eff_rows.append({"source": name, "model": t, **e})
eff = pd.DataFrame(eff_rows)
eff["size_MB"] = (eff.size_kb / 1024).round(2)
eff["MFLOPs"] = (eff.flops / 1e6).round(1)
eff["cpu_ms"] = eff.cpu_ms.round(1)
print(eff[["source", "model", "params", "size_MB", "MFLOPs", "cpu_ms"]].to_string(index=False))
eff.to_csv(RO2_RESULTS_DIR / "ro2_efficiency.csv", index=False)
for name, rec in ro2.items():
    e = rec["student_eff"]
    print(f"{name}: student trainable {e['trainable_kb']:.2f} KB (paper 803.39 KB) -> "
          + ("[under 1MB]" if e["size_kb"] < 1024 else "[OVER 1MB]"))

summ = []
for name, rec in ro2.items():
    def agg(label):
        rs = [r for r in rec["runs"] if r["teachers"] == label]
        return (np.mean([r["test_acc"] for r in rs]), np.std([r["test_acc"] for r in rs]),
                np.mean([r["test_macro_f1"] for r in rs]))
    for label, disp in [("none (baseline)", "Baseline AgriVision-L5 (CE only)"),
                        ("+".join(TEACHER_NAMES), "KD student (3 teachers)")]:
        a, sd, f = agg(label); summ.append([name, disp, f"{a:.4f} ± {sd:.4f}", f"{f:.4f}"])
    for t in TEACHER_NAMES:
        sc = rec["teacher_scores"][t]; summ.append([name, f"Teacher {t}", f"{sc['acc']:.4f}", f"{sc['macro_f1']:.4f}"])
print(pd.DataFrame(summ, columns=["source", "model", "test accuracy", "macro-F1"]).to_string(index=False))

rng = np.random.default_rng(0)

print("TEST 1: architecture matches the paper's parameter budget")
m_test = build_agrivision_l5(input_shape=(256, 256, 3), num_classes=4)
assert m_test.count_params() == 206_372, m_test.count_params()
assert abs(trainable_kb(m_test) - 803.39) < 0.01
print(f"  params={m_test.count_params():,}  trainable={trainable_kb(m_test):.2f} KB (paper 803.39) -> PASS\n")

print("TEST 2: 'valid' padding gives the paper's spatial sizes (256->254->127 ... ->6)")
shapes = [m_test.get_layer(f"pool{i}").output.shape[1] for i in range(1, 6)]
assert shapes == [127, 62, 30, 14, 6], shapes
print(f"  pooled sizes {shapes} -> PASS\n")

print("TEST 3: paper_augment keeps shape/dtype, changes the image, is seed-deterministic")
img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
a1 = paper_augment(img, np.random.default_rng(5)); a2 = paper_augment(img, np.random.default_rng(5))
assert a1.shape == img.shape and a1.dtype == np.uint8 and np.array_equal(a1, a2) and not np.array_equal(a1, img)
print("  PASS\n")

print("TEST 4: offline augmentation multiplies every class by the same factor and keeps originals first")
y_s = np.array([0] * 42 + [1] * 48 + [2] * 22 + [3] * 16)
X_s = rng.integers(0, 256, (len(y_s), 32, 32, 3), dtype=np.uint8)
Xa_s, ya_s, src_s = augment_offline(X_s, y_s, 9, seed=0)
assert len(ya_s) == 9 * len(y_s) and np.array_equal(Xa_s[:len(y_s)], X_s)
assert all((ya_s == c).sum() == 9 * (y_s == c).sum() for c in range(4)) and np.array_equal(y_s[src_s], ya_s)
print(f"  {len(y_s)} -> {len(ya_s)} -> PASS\n")

print("TEST 5: Table-5 split gives exact val/test counts and no overlap")
cn_t = ["blackspot", "canker", "dieback", "healthy"]
y_t = np.array([0] * 61 + [1] * 69 + [2] * 31 + [3] * 24)
tr, va, te = split_by_counts(y_t, cn_t, PAPER_SPLIT_COUNTS["val"], PAPER_SPLIT_COUNTS["test"], 7)
assert [int((y_t[va] == i).sum()) for i in range(4)] == [9, 10, 4, 4]
assert [int((y_t[te] == i).sum()) for i in range(4)] == [10, 11, 5, 4]
assert [int((y_t[tr] == i).sum()) for i in range(4)] == [42, 48, 22, 16]
assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
print("  val 9/10/4/4, test 10/11/5/4, train 42/48/22/16 -> PASS\n")

print("TEST 6: Feeder keeps x and y aligned under shuffling (array and dict targets)")
Xf = np.arange(37, dtype=np.uint8).reshape(37, 1, 1, 1) * np.ones((1, 2, 2, 3), np.uint8)
yf = np.arange(37)
fd = Feeder(Xf, {"a": yf, "b": yf * 2}, batch_size=8, shuffle=True, seed=3)
for i in range(len(fd)):
    xb, yb = fd[i]
    assert np.array_equal(xb[:, 0, 0, 0].astype(int), yb["a"]) and np.array_equal(yb["b"], 2 * yb["a"])
assert sum(len(Feeder(Xf, yf, 8)[i][1]) for i in range(len(Feeder(Xf, yf, 8)))) == 37
print("  PASS\n")

print("TEST 7: dHash: identical image distance 0, different image far")
h1, h2 = dhash(img), dhash(img.copy()); h3 = dhash(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
assert hamming_matrix(h1[None], h2[None])[0, 0] == 0 and hamming_matrix(h1[None], h3[None])[0, 0] > 10
print("  PASS\n")

print("TEST 8: training + prediction runs end to end on a tiny model")
tiny = build_agrivision_l5(input_shape=(96, 96, 3), num_classes=4)
tiny.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
Xtr = rng.integers(0, 256, (30, 96, 96, 3), dtype=np.uint8); ytr = rng.integers(0, 4, 30)
tiny.fit(Feeder(Xtr, ytr, 8, shuffle=True), epochs=1, verbose=0)
pr = predict_probs(tiny, Xtr[:11]); assert pr.shape == (11, 4) and np.allclose(pr.sum(1), 1, atol=1e-4)
print("  PASS\n")
del m_test, tiny; keras.backend.clear_session()
print("ALL RO1 SELF-TESTS PASSED")

rng = np.random.default_rng(1)
print("RO2 TEST 1: student deploy model has exactly the baseline's parameter count")
base_n = build_agrivision_l5(input_shape=(256, 256, 3), num_classes=4).count_params()
_, dep = build_kd_student((256, 256, 3), 4, feat_dim=3840)
assert dep.count_params() == base_n, (dep.count_params(), base_n)
print(f"  baseline={base_n:,}  student(deploy)={dep.count_params():,} -> PASS\n")

print("RO2 TEST 2: fused soft labels are distributions; fused feature has unit norm")
fake = {n: {"logits": rng.normal(size=(10, 4)).astype(np.float32), "feat": rng.normal(size=(10, d)).astype(np.float32)}
        for n, d in [("InceptionV3", 20), ("MobileNetV2", 12), ("VGG16", 8)]}
soft, fused = fuse_teacher_targets(fake, TEACHER_NAMES)
assert np.allclose(soft.sum(axis=1), 1, atol=1e-5) and (soft >= 0).all()
assert fused.shape == (10, 40) and np.allclose(np.linalg.norm(fused, axis=1), 1, atol=1e-5)
soft1, fused1 = fuse_teacher_targets(fake, ["VGG16"])
assert fused1.shape == (10, 8) and np.allclose(np.linalg.norm(fused1, axis=1), 1, atol=1e-5)
print("  PASS\n")

print("RO2 TEST 3: higher temperature -> higher entropy")
lg = {"A": {"logits": np.array([[4.0, 1.0, 0.0, -1.0]], np.float32), "feat": np.ones((1, 3), np.float32)}}
ent = lambda p: float(-(p * np.log(p + 1e-12)).sum())
assert ent(fuse_teacher_targets(lg, ["A"], temp=8.0)[0]) > ent(fuse_teacher_targets(lg, ["A"], temp=1.0)[0])
print("  PASS\n")

print("RO2 TEST 4: ablation enumerates 1+3+3+1 configs")
assert [sum(1 for c in SUBSETS if len(c) == k) for k in range(4)] == [1, 3, 3, 1]
print("  PASS\n")

print("RO2 TEST 5: KD training step runs end to end (3 teachers and 0 teachers)")
n, nc = 24, 4
s_t = {"class_names": ["a", "b", "c", "d"],
       "X_train_aug": rng.integers(0, 256, (n, 96, 96, 3), dtype=np.uint8), "y_train_aug": rng.integers(0, nc, n),
       "X_val": rng.integers(0, 256, (8, 96, 96, 3), dtype=np.uint8), "y_val": rng.integers(0, nc, 8)}
mk = lambda m: {t: {"logits": rng.normal(size=(m, nc)).astype(np.float32), "feat": rng.normal(size=(m, d)).astype(np.float32)}
                for t, d in [("InceptionV3", 20), ("MobileNetV2", 12), ("VGG16", 8)]}
for tch in (tuple(TEACHER_NAMES), ()):
    m_, h_ = run_student(s_t, mk(n), mk(8), tch, seed=0, input_shape=(96, 96, 3), epochs=1, batch=8, patience=1)
    assert predict_probs(m_, s_t["X_val"]).shape == (8, nc)
keras.backend.clear_session()
print("  PASS\n")
print("ALL RO2 SELF-TESTS PASSED")
