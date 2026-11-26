"""Thesis 2, week 1 (v11): RO2 improvements on the Experiment 6 cross-validation folds (every field photo tested).

Built from notebooks/ro2_run_v8.py (Experiment 6). Unchanged: data, folds (5-fold CV x repetitions 101/202/303), seeds
11 and 23, student AgriVision-L5 (206,372 parameters at use time), 150 epochs, batch 15, learning rate 0.001, the paper's
augmentation, teacher recipe, T = 4. The three Experiment 6 teachers are re-used (weights read only). Setups, all trained
for every fold and seed in the same process, so every comparison is paired photo by photo:
  control   labels only                                          (reference)
  kd3       soft labels of InceptionV3, MobileNetV2, VGG16       (= Experiment 6 'soft labels only', reference)
  kd5       kd3 + EfficientNet-B0 + MobileNetV3-Small teachers   (Experiment 10: stronger teachers)
  kd3_dino  kd3 + a DINOv2-base linear-probe teacher             (Experiment 10: foundation-model teacher)
  dkd3      kd3 teachers, decoupled KD loss (DKD: CE + T^2 (1 TCKD + 8 NCKD), 20-epoch warm-up; paper defaults)  (Exp. 11)
  attn3     kd3 teachers fused per image by a learned gate (trained on training images only)              (Exp. 13)
Every run also keeps two checkpoint-free weight sets (Experiment 9): an exponential moving average of the weights
(decay 0.999 per step) and SWA, the mean of the end-of-epoch weights over the last 25 % of epochs.

Decision rules (fixed before any result of this script was seen). Unit = photo; per photo, correctness is averaged over
its runs (3 repetitions x 2 seeds); the per-photo difference is bootstrapped (10,000 resamples, 95 % percentile interval).
Main checkpoint: best validation loss (fixed since Experiment 7).
  E9  : kd3 - control gain has interval above 0 under BOTH weight averages (ema and swa).
  E10 : kd5 - kd3 > 0 ; kd3_dino - kd3 > 0 (interval above 0, best validation loss).
  E11 : dkd3 - kd3 > 0.   E13 : attn3 - kd3 > 0.
  Canker recall is reported for every comparison. The comparisons are not corrected for multiplicity (stated).
  Check (not a rule): the best distilled setup against MobileNetV3-Small / EfficientNet-B0 of Experiment 8
  (same folds, same seeds), non-inferiority margin 3 points as in Experiment 8.

Usage (from the project root, inside ~/citri_env):
  python notebooks/ro2_run_v11.py --selftest
  python notebooks/ro2_run_v11.py --quick --tag v11_dryrun --folds r101_f0
  python notebooks/ro2_run_v11.py --folds r101_f0          # real run, one fold per process (logs/run_v11.sh)
"""
import os, json, time, math, itertools, argparse, platform
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("MPLBACKEND", "Agg")

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="v3 QUICK_RUN: 2 epochs, 1 seed, 1+1 teacher epochs")
ap.add_argument("--tag", default="v11_thesis2_rq2", help="RUN_TAG (output sub-folder)")
ap.add_argument("--sources", default="primary,secondary", help="comma list: primary,secondary")
ap.add_argument("--selftest", action="store_true", help="run the notebook's self-tests only, then exit")
ap.add_argument("--folds", default="", help="Experiment 6: comma list of fold ids (e.g. r101_f0) to run in this process (default: all)")
ap.add_argument("--splits", default="", help="Experiment 4: comma list of split seeds to run in this process (default: all)")
args = ap.parse_args()

REAL_TAG = "v11_thesis2_rq2"
if args.quick and args.tag in (REAL_TAG, "v3_paper_protocol", "v4_same_checkpoint", "v5_weighted_fusion", "v6_repeated_splits", "v7_loss_ablation", "v8_cv_confirm", "v10_small_baselines"):
    raise SystemExit(f"Refusing: --quick with tag '{REAL_TAG}' would overwrite real cached files. Use --tag v3_dryrun.")

import numpy as np
import cv2
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DRIVE_ROOT = Path(os.environ.get("CITRI_ROOT", PROJECT_ROOT / "CitriDistill"))
LOG_DIR = PROJECT_ROOT / "logs"
DATA_DIR = DRIVE_ROOT / "data"
PRIMARY_DIR = DATA_DIR / "primary"
SECONDARY_DIR = DATA_DIR / "secondary"

RUN_TAG = args.tag

# ---------------- configuration (v3, unchanged) ----------------
QUICK_RUN = args.quick

CLASSES = ["blackspot", "canker", "dieback", "greening", "healthy"]   # per source, only folders that exist are used
TARGET_SIZE = (256, 256)
SPLIT_SEED = 7

EPOCHS = 2 if QUICK_RUN else 150
BATCH_SIZE = 15
LR = 1e-3
PADDING = "valid"
L5_FILTERS = [64, 128, 64, 64, 32]
L5_DROPS = [0.2, 0.2, 0.2, 0.2, 0.3]
HEAD_DROP = 0.3

AUG_MULT = {"primary": 9, "secondary": 2}

np.random.seed(SPLIT_SEED)
tf.random.set_seed(SPLIT_SEED)
GPUS = tf.config.list_physical_devices("GPU")
print("TF", tf.__version__, "| Keras", keras.__version__, "| GPU:", GPUS)
print("RUN_TAG", RUN_TAG, "| QUICK_RUN", QUICK_RUN, "| data", DATA_DIR)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ======================= data (notebook section 1) =======================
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


# ======================= near-duplicate check (section 2, report only) =======================
NEAR_DUP_HAMMING = 4


def dhash(img_u8, size=8):
    g = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def hamming_matrix(A, B):
    return np.unpackbits(np.bitwise_xor(A[:, None, :], B[None, :, :]), axis=2).sum(axis=2)


# ======================= augmentation (section 4) =======================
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
    M = C @ T @ R @ S @ Z @ Ci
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
    src = np.empty(n * mult, dtype=np.int64)
    Xo[:n], yo[:n], src[:n] = X, y, np.arange(n)
    k = n
    for _ in range(mult - 1):
        for i in range(n):
            Xo[k], yo[k], src[k] = paper_augment(X[i], rng), y[i], i
            k += 1
    return Xo, yo, src


# ======================= batch feeder =======================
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


# ======================= architecture + efficiency (section 5) =======================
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


# ======================= RO2 (sections 11-13) =======================
from tensorflow.keras.applications import InceptionV3, MobileNetV2, VGG16
from tensorflow.keras.applications import inception_v3, mobilenet_v2, vgg16

RO2_MODELS_DIR = DRIVE_ROOT / "models" / "ro2_kd" / RUN_TAG
RO2_RESULTS_DIR = DRIVE_ROOT / "results" / "ro2_kd" / RUN_TAG
TEACHER_DIR = RO2_MODELS_DIR / "teachers"
EXP1_TEACHER_DIR = DRIVE_ROOT / "models" / "ro2_kd" / "v3_paper_protocol" / "teachers"   # read only
EXP4_TEACHER_DIR = DRIVE_ROOT / "models" / "ro2_kd" / "v6_repeated_splits" / "teachers"  # read only (Experiment 5)
EXP4_RESULTS_DIR = DRIVE_ROOT / "results" / "ro2_kd" / "v6_repeated_splits"             # read only (Experiment 5)

TEACHER_SPECS = {
    "InceptionV3": (InceptionV3, inception_v3.preprocess_input),
    "MobileNetV2": (MobileNetV2, mobilenet_v2.preprocess_input),
    "VGG16":       (VGG16,       vgg16.preprocess_input),
}
TEACHER_NAMES = list(TEACHER_SPECS)
TEACHER_WEIGHTS = "imagenet"

TEMP = 4.0
ALPHA = 0.5
GAMMA = 1.0
KD_SEEDS = {"primary": [7], "secondary": [7]} if QUICK_RUN else \
           {"primary": [7, 21, 99, 123, 456], "secondary": [7, 21, 99]}
RO2_EPOCHS = EPOCHS
CKPTS = ("best_val_loss", "best_val_acc", "final", "ema", "swa")
SPLIT_SEEDS = [7] if QUICK_RUN else list(range(1, 11))          # Experiment 4: field splits
ALL_SPLIT_SEEDS = list(SPLIT_SEEDS)
if args.splits:                                                  # one process per split keeps memory flat
    SPLIT_SEEDS = [int(x) for x in args.splits.split(",")]
E4_SEEDS = [7] if QUICK_RUN else [7, 21, 99]
E4_SETUPS = [("control", ()), ("equal", None)]
TERMS = {"full": ("kd", "feat"), "kd_only": ("kd",), "feat_only": ("feat",)}   # Experiment 5
E5_SETUPS = ["kd_only", "feat_only"]
N_FOLDS = 5                                                     # Experiment 6
CV_REPEATS = [101] if QUICK_RUN else [101, 202, 303]
E6_SEEDS = [11] if QUICK_RUN else [11, 23]
E6_SETUPS = ["control", "kd_only"]

T_EPOCHS_HEAD, T_EPOCHS_FT, T_BATCH, T_PATIENCE = (1, 1, 16, 1) if QUICK_RUN else (8, 12, 16, 5)

SUBSETS = [c for k in range(len(TEACHER_NAMES) + 1) for c in itertools.combinations(TEACHER_NAMES, k)]


def build_teacher(name, num_classes, input_shape=(256, 256, 3), weights=None):
    ctor, prep = TEACHER_SPECS[name]
    base = ctor(include_top=False, weights=weights if weights is not None else TEACHER_WEIGHTS, input_shape=input_shape)
    inp = keras.Input(shape=input_shape)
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
    exp4_path = EXP4_TEACHER_DIR / f"{name}_{src_name}.weights.h5"
    if exp4_path.exists() and not QUICK_RUN:
        model.load_weights(exp4_path); print(f"  {name}: loaded Experiment 4 teacher weights (read only)"); return model, None
    exp1_path = EXP1_TEACHER_DIR / f"{name}_{src_name}.weights.h5"
    if exp1_path.exists() and not QUICK_RUN:
        model.load_weights(exp1_path); print(f"  {name}: loaded Experiment 1 teacher weights (read only)"); return model, None
    if weights_path.exists() and not QUICK_RUN:
        model.load_weights(weights_path); print(f"  {name}: loaded cached weights"); return model, None
    t0 = time.time()
    stop = lambda: keras.callbacks.EarlyStopping(monitor="val_loss", patience=T_PATIENCE, restore_best_weights=True)
    tr = Feeder(s["X_train_aug"], s["y_train_aug"], T_BATCH, shuffle=True, seed=0)
    va = Feeder(s["X_val"], s["y_val"], 32)
    base.trainable = False
    compile_teacher(model, 1e-3)
    model.fit(tr, validation_data=va, epochs=T_EPOCHS_HEAD, callbacks=[stop()], verbose=0)
    base.trainable = True
    compile_teacher(model, 1e-5)
    h = model.fit(tr, validation_data=va, epochs=T_EPOCHS_FT, callbacks=[stop()], verbose=0)
    print(f"  {name}: fine-tuned, best val_acc={max(h.history['val_accuracy']):.3f}  [{(time.time() - t0) / 60:.1f} min]")
    model.save_weights(weights_path)
    return model, time.time() - t0


def teacher_outputs(model, X, batch=32):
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
    softs = []
    for n in names:
        z = outs[n]["logits"] / temp
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z); softs.append(p / p.sum(axis=1, keepdims=True))
    soft = np.mean(softs, axis=0).astype(np.float32)
    feats = [outs[n]["feat"] / (np.linalg.norm(outs[n]["feat"], axis=1, keepdims=True) + 1e-8) for n in names]
    fused = np.concatenate(feats, axis=1) / np.sqrt(len(names))
    return soft, fused.astype(np.float32)


# ---------------- Experiment 3: weighted teacher fusion ----------------
FUSIONS = ("equal", "val_global", "conf_per_image")
SETUPS = [("control", ())] + [(f, None) for f in FUSIONS]        # None = all three teachers


def softmax_np(z):
    z = z - z.max(axis=1, keepdims=True); p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def true_class_prob(outs, names, y):
    """(n_images, n_teachers) probability each teacher gives to the true class (temperature 1)."""
    return np.stack([softmax_np(outs[n]["logits"])[np.arange(len(y)), y] for n in names], axis=1)


def global_val_weights(outs_val, names, y_val):
    """One weight per teacher: proportional to exp(mean log p_t(true class)) over the validation images."""
    ll = np.log(np.clip(true_class_prob(outs_val, names, y_val), 1e-12, 1.0)).mean(axis=0)
    w = np.exp(ll - ll.max())
    return w / w.sum()


def teacher_weights(fusion, outs, names, y, w_global=None):
    """(n_images, n_teachers) weights, rows sum to 1."""
    n, k = len(y), len(names)
    if fusion == "equal":
        return np.full((n, k), 1.0 / k)
    if fusion == "val_global":
        return np.tile(np.asarray(w_global, float), (n, 1))
    if fusion == "conf_per_image":
        p = np.clip(true_class_prob(outs, names, y), 1e-12, None)
        return p / p.sum(axis=1, keepdims=True)
    raise ValueError(fusion)


def fuse_weighted(outs, names, w, temp=TEMP):
    """Soft target = sum_t w_t softmax(z_t/T); feature target = concat_t sqrt(w_t) * unit feature_t."""
    soft = sum(w[:, [i]] * softmax_np(outs[n]["logits"] / temp) for i, n in enumerate(names))
    feats = [np.sqrt(w[:, [i]]) * outs[n]["feat"] / (np.linalg.norm(outs[n]["feat"], axis=1, keepdims=True) + 1e-8)
             for i, n in enumerate(names)]
    return soft.astype(np.float32), np.concatenate(feats, axis=1).astype(np.float32)


class CheckpointTracker(keras.callbacks.Callback):
    """Keeps in memory the weights of the epoch with the lowest validation classification loss and of the epoch
    with the highest validation accuracy (strict improvement, so the first best epoch wins, as Keras
    ModelCheckpoint(save_best_only=True) does in RO1). No early stopping."""
    def __init__(self, loss_key, acc_key):
        super().__init__()
        self.loss_key, self.acc_key = loss_key, acc_key
        self.best = {"best_val_loss": (np.inf, None, None), "best_val_acc": (-np.inf, None, None)}

    def on_epoch_end(self, epoch, logs=None):
        l, a = float(logs[self.loss_key]), float(logs[self.acc_key])
        if l < self.best["best_val_loss"][0]:
            self.best["best_val_loss"] = (l, epoch + 1, self.model.get_weights())
        if a > self.best["best_val_acc"][0]:
            self.best["best_val_acc"] = (a, epoch + 1, self.model.get_weights())


class WeightAverager(keras.callbacks.Callback):
    """Experiment 9: EMA of all weights (incl. batch-norm statistics) after every step, and SWA = mean of the
    end-of-epoch weights from epoch index `swa_start` (0-based) on."""
    def __init__(self, decay=0.999, swa_start=0):
        super().__init__()
        self.decay, self.swa_start = decay, swa_start

    def on_train_begin(self, logs=None):
        self.ema = [w.astype(np.float64) for w in self.model.get_weights()]; self.swa, self.n_swa = None, 0

    def on_train_batch_end(self, batch, logs=None):
        d = self.decay
        for e, w in zip(self.ema, self.model.get_weights()):
            e *= d; e += (1 - d) * w

    def on_epoch_end(self, epoch, logs=None):
        if epoch >= self.swa_start:
            ws = self.model.get_weights()
            self.swa = [w.astype(np.float64) for w in ws] if self.swa is None else [a + w for a, w in zip(self.swa, ws)]
            self.n_swa += 1

    def results(self):
        return [e.astype(np.float32) for e in self.ema], [a.astype(np.float32) / self.n_swa for a in self.swa]


DKD_ALPHA, DKD_BETA, DKD_WARMUP = 1.0, 8.0, 20          # Zhao et al. (2022) defaults; not tuned here


def make_dkd_loss(warm):
    """Decoupled KD on probabilities at temperature T. y_true = [teacher soft target (C) | one-hot label (C)],
    y_pred = student softmax(logits / T). Returns warm * (alpha TCKD + beta NCKD) per sample."""
    def dkd(y_true, y_pred):
        eps = 1e-7
        c = tf.shape(y_pred)[1]
        pt, gt = y_true[:, :c], y_true[:, c:]
        s_t, t_t = tf.reduce_sum(y_pred * gt, 1), tf.reduce_sum(pt * gt, 1)
        bs, bt = tf.stack([s_t, 1 - s_t], 1), tf.stack([t_t, 1 - t_t], 1)
        tckd = tf.reduce_sum(bt * (tf.math.log(bt + eps) - tf.math.log(bs + eps)), 1)
        ps = y_pred * (1 - gt); ps = ps / (tf.reduce_sum(ps, 1, keepdims=True) + eps)
        qt = pt * (1 - gt); qt = qt / (tf.reduce_sum(qt, 1, keepdims=True) + eps)
        nckd = tf.reduce_sum(qt * (tf.math.log(qt + eps) - tf.math.log(ps + eps)) * (1 - gt), 1)
        return warm * (DKD_ALPHA * tckd + DKD_BETA * nckd)
    return dkd


class Warmup(keras.callbacks.Callback):
    def __init__(self, var, epochs):
        super().__init__(); self.var, self.epochs = var, epochs

    def on_epoch_begin(self, epoch, logs=None):
        self.var.assign(min(1.0, (epoch + 1) / self.epochs))


def run_student(s, t_outs_train, t_outs_val, teachers, seed, input_shape=(256, 256, 3),
                epochs=None, batch=BATCH_SIZE, fusion="equal", w_global=None, terms=("kd", "feat"),
                loss_kind="kl", w_given=None):
    """Trains for the full number of epochs. Returns (train_model, deploy_model, history, checkpoints) where
    checkpoints maps 'best_val_loss' / 'best_val_acc' / 'final' -> (epoch, weights of train_model).
    `fusion` selects how the teachers are combined (Experiment 3); training targets use the training labels,
    validation targets the validation labels (they only enter the KD/feature validation losses, not the checkpoints)."""
    epochs = RO2_EPOCHS if epochs is None else epochs
    keras.utils.set_random_seed(seed)
    nc = len(s["class_names"])
    y_tr, y_va = s["y_train_aug"], s["y_val"]
    extra_cb = []
    if not teachers:
        train_m, deploy = build_kd_student(input_shape, nc)
        train_m.compile(optimizer=keras.optimizers.Adam(LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        y_fit, y_val, loss_key, acc_key = y_tr, y_va, "val_loss", "val_accuracy"
    else:
        if w_given is not None:                                       # Experiment 13: learned gate weights
            w_tr, w_va = w_given
        else:
            w_tr = teacher_weights(fusion, t_outs_train, teachers, y_tr, w_global)
            w_va = teacher_weights(fusion, t_outs_val, teachers, y_va, w_global)
        soft_tr, feat_tr = fuse_weighted(t_outs_train, teachers, w_tr)
        soft_va, feat_va = fuse_weighted(t_outs_val, teachers, w_va)
        train_m, deploy = build_kd_student(input_shape, nc, feat_dim=feat_tr.shape[1])
        if loss_kind == "dkd":                                        # Experiment 11
            warm = tf.Variable(0.0, trainable=False, dtype=tf.float32)
            extra_cb.append(Warmup(warm, DKD_WARMUP))
            oh = lambda yy: np.eye(nc, dtype=np.float32)[yy]
            train_m.compile(optimizer=keras.optimizers.Adam(LR),
                            loss={"cls": "sparse_categorical_crossentropy", "kd": make_dkd_loss(warm),
                                  "feat": keras.losses.MeanSquaredError()},
                            loss_weights={"cls": 1.0, "kd": TEMP ** 2, "feat": 0.0}, metrics={"cls": "accuracy"})
            soft_tr, soft_va = np.concatenate([soft_tr, oh(y_tr)], 1), np.concatenate([soft_va, oh(y_va)], 1)
        else:
            train_m.compile(
                optimizer=keras.optimizers.Adam(LR),
                loss={"cls": "sparse_categorical_crossentropy", "kd": keras.losses.KLDivergence(),
                      "feat": keras.losses.MeanSquaredError()},
                loss_weights={"cls": 1 - ALPHA, "kd": ALPHA * TEMP ** 2 if "kd" in terms else 0.0,
                              "feat": GAMMA if "feat" in terms else 0.0},             # Experiment 5: switch terms off
                metrics={"cls": "accuracy"})
        y_fit = {"cls": y_tr, "kd": soft_tr, "feat": feat_tr}
        y_val = {"cls": y_va, "kd": soft_va, "feat": feat_va}
        loss_key, acc_key = "val_cls_loss", "val_cls_accuracy"
    tracker = CheckpointTracker(loss_key, acc_key)
    avg = WeightAverager(swa_start=int(0.75 * epochs))
    hist = train_m.fit(Feeder(s["X_train_aug"], y_fit, batch, shuffle=True, seed=seed),
                       validation_data=Feeder(s["X_val"], y_val, 32),
                       epochs=epochs, callbacks=[tracker, avg] + extra_cb, verbose=0)
    ckpts = {k: (ep, w) for k, (_, ep, w) in tracker.best.items()}
    ckpts["final"] = (len(hist.history["loss"]), train_m.get_weights())
    ema_w, swa_w = avg.results()
    ckpts["ema"], ckpts["swa"] = (ckpts["final"][0], ema_w), (ckpts["final"][0], swa_w)
    curves = {"train_acc": hist.history.get("accuracy", hist.history.get("cls_accuracy")),
              "val_acc": hist.history[acc_key], "val_cls_loss": hist.history[loss_key]}
    curves = {k: [round(float(v), 5) for v in vals] for k, vals in curves.items() if vals is not None}
    return train_m, deploy, curves, ckpts


def score(model, X, y, class_names):
    pred = predict_probs(model, X).argmax(axis=1)
    rec = precision_recall_fscore_support(y, pred, labels=range(len(class_names)), zero_division=0)[1]
    return {"acc": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "recall": dict(zip(class_names, rec.tolist())),
            "cm": confusion_matrix(y, pred, labels=range(len(class_names))),
            "pred": pred.astype(int).tolist()}


def jsonable(sc):
    return {**sc, "cm": np.asarray(sc["cm"]).tolist()}


def sd1(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1)) if len(x) > 1 else float("nan")


# ======================= Experiment 4: analysis (also used by the notebook) =======================
def paired_ci(diffs, conf=0.95):
    """Mean, t-based CI and Wilcoxon p over per-split paired differences (in points)."""
    from scipy import stats
    d = np.asarray(diffs, float); n = len(d); m = float(d.mean())
    if n < 2:
        return {"n_splits": n, "mean": m, "ci_low": float("nan"), "ci_high": float("nan"), "wilcoxon_p": float("nan")}
    half = float(stats.t.ppf(0.5 + conf / 2, n - 1) * d.std(ddof=1) / np.sqrt(n))
    try:
        wp = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        wp = float("nan")
    return {"n_splits": n, "mean": m, "ci_low": m - half, "ci_high": m + half, "wilcoxon_p": wp}


def analyse_e4(runs, class_names):
    """Returns (per-run table, per-split table, decision table, per-class recall table)."""
    rows = [{"split": r["split"], "setup": r["setup"], "seed": r["seed"], "checkpoint": c,
             "test_acc": 100 * r["ckpt"][c]["test_acc"], "test_macro_f1": 100 * r["ckpt"][c]["test_macro_f1"],
             **{f"recall_{k}": v for k, v in r["ckpt"][c]["test_recall"].items()}}
            for r in runs for c in CKPTS]
    df = pd.DataFrame(rows)
    per_split = (df.groupby(["checkpoint", "split", "setup"]).mean(numeric_only=True)
                   .drop(columns="seed").reset_index())
    dec = []
    for c in CKPTS:
        w = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values="test_acc").dropna()
        res = paired_ci(w["equal"] - w["control"])
        dec.append({"checkpoint": c, "control_mean": round(w["control"].mean(), 2), "student_mean": round(w["equal"].mean(), 2),
                    "gain_mean": round(res["mean"], 2), "ci95_low": round(res["ci_low"], 2), "ci95_high": round(res["ci_high"], 2),
                    "wilcoxon_p": round(res["wilcoxon_p"], 4), "splits": res["n_splits"],
                    "splits_student_higher": int((w["equal"] > w["control"]).sum()),
                    "splits_control_higher": int((w["equal"] < w["control"]).sum()),
                    "ci_above_0": bool(res["ci_low"] > 0), "in_rule": c != "final"})
    rec = []
    for c in CKPTS:
        for cls in class_names:
            w = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values=f"recall_{cls}").dropna()
            res = paired_ci(100 * (w["equal"] - w["control"]))
            rec.append({"checkpoint": c, "class": cls, "control_recall": round(w["control"].mean(), 3),
                        "student_recall": round(w["equal"].mean(), 3), "gain_points": round(res["mean"], 2),
                        "ci95_low": round(res["ci_low"], 2), "ci95_high": round(res["ci_high"], 2)})
    return df, per_split, pd.DataFrame(dec), pd.DataFrame(rec)


# ======================= Experiment 5: analysis (also used by the notebook) =======================
E5_COMPARISONS = [("kd_only", "control"), ("feat_only", "control"), ("full", "control"),
                  ("full", "kd_only"), ("full", "feat_only"), ("kd_only", "feat_only")]


def combine_e5(runs_e5, runs_e4):
    """Experiment 5 runs plus the Experiment 4 reference runs ('equal' renamed 'full')."""
    ref = [dict(r, setup="full" if r["setup"] == "equal" else r["setup"]) for r in runs_e4 if r["setup"] in ("control", "equal")]
    return ref + list(runs_e5)


def analyse_e5(runs, class_names):
    """Returns (per-split table, comparisons table, per-class table) for all setups present in `runs`."""
    rows = [{"split": r["split"], "setup": r["setup"], "seed": r["seed"], "checkpoint": c,
             "test_acc": 100 * r["ckpt"][c]["test_acc"], "test_macro_f1": 100 * r["ckpt"][c]["test_macro_f1"],
             **{f"recall_{k}": v for k, v in r["ckpt"][c]["test_recall"].items()}}
            for r in runs for c in CKPTS]
    per_split = pd.DataFrame(rows).groupby(["checkpoint", "split", "setup"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    comp, rec = [], []
    for c in CKPTS:
        w = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values="test_acc")
        for a, b in E5_COMPARISONS:
            if a not in w or b not in w:
                continue
            ww = w[[a, b]].dropna(); res = paired_ci(ww[a] - ww[b])
            comp.append({"checkpoint": c, "comparison": f"{a} - {b}", "a_mean": round(ww[a].mean(), 2), "b_mean": round(ww[b].mean(), 2),
                         "gain_mean": round(res["mean"], 2), "ci95_low": round(res["ci_low"], 2), "ci95_high": round(res["ci_high"], 2),
                         "wilcoxon_p": round(res["wilcoxon_p"], 4), "splits": res["n_splits"],
                         "splits_a_higher": int((ww[a] > ww[b]).sum()), "ci_above_0": bool(res["ci_low"] > 0), "in_rule": c != "final"})
        for cls in class_names:
            wc = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values=f"recall_{cls}")
            for a in ("kd_only", "feat_only", "full"):
                if a in wc and "control" in wc:
                    ww = wc[[a, "control"]].dropna(); res = paired_ci(100 * (ww[a] - ww["control"]))
                    rec.append({"checkpoint": c, "class": cls, "setup": a, "control_recall": round(ww["control"].mean(), 3),
                                "setup_recall": round(ww[a].mean(), 3), "gain_points": round(res["mean"], 2),
                                "ci95_low": round(res["ci_low"], 2), "ci95_high": round(res["ci_high"], 2)})
    return per_split, pd.DataFrame(comp), pd.DataFrame(rec)


def decide_e5(comp):
    ok = lambda name: bool(comp[(comp.comparison == name) & comp.in_rule].ci_above_0.all()) and \
        int(((comp.comparison == name) & comp.in_rule).sum()) == 2
    return {"soft labels help on their own": ok("kd_only - control"),
            "features help on their own": ok("feat_only - control"),
            "full loss needs both terms": ok("full - kd_only") and ok("full - feat_only")}


# ======================= Experiment 6: cross-validation folds and image-level analysis =======================
def cv_folds(y, rep_seed, n_folds=N_FOLDS, n_val=27):
    """Stratified n-fold partition of all images (each image is a test image exactly once per repetition).
    Inside each fold, n_val stratified images of the remaining ones are the validation set; the rest is training."""
    from sklearn.model_selection import StratifiedKFold
    folds = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=rep_seed)
    for f, (rest, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        tr, va = train_test_split(rest, test_size=n_val, stratify=y[rest], random_state=rep_seed * 10 + f)
        folds.append({"fold": f, "id": f"r{rep_seed}_f{f}", "train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)})
    return folds


def image_level(runs, y_all, setups=("control", "kd_only"), ckpt="best_val_loss"):
    """Per image: share of runs (repetitions x seeds) in which it was classified correctly, for each setup."""
    acc = {s: np.zeros(len(y_all)) for s in setups}; cnt = {s: np.zeros(len(y_all)) for s in setups}
    for r in runs:
        if r["setup"] in acc:
            idx = np.asarray(r["test_idx"]); pred = np.asarray(r["ckpt"][ckpt]["test_pred"])
            acc[r["setup"]][idx] += (pred == y_all[idx]); cnt[r["setup"]][idx] += 1
    return {s: acc[s] / np.maximum(cnt[s], 1) for s in setups}, cnt


def bootstrap_mean_ci(d, n_boot=10000, seed=0, conf=0.95):
    """Mean of d and its percentile bootstrap interval, resampling the units (images) with replacement."""
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 50 * (1 - conf))), float(np.percentile(means, 50 * (1 + conf)))


def analyse_e6(runs, y_all, class_names):
    """Image-level paired bootstrap (pre-set rule) and fold-level corrected t-interval (check), per checkpoint."""
    from scipy import stats
    rows = []
    for c in CKPTS:
        per_img, cnt = image_level(runs, y_all, ckpt=c)
        d = 100 * (per_img["kd_only"] - per_img["control"])
        groups = [("all images", np.ones(len(y_all), bool))] + [(cls, y_all == i) for i, cls in enumerate(class_names)]
        for gname, mask in groups:
            m, lo, hi = bootstrap_mean_ci(d[mask])
            rows.append({"checkpoint": c, "outcome": "accuracy" if gname == "all images" else f"recall {gname}",
                         "images": int(mask.sum()), "control": round(100 * per_img["control"][mask].mean(), 2),
                         "soft_only": round(100 * per_img["kd_only"][mask].mean(), 2), "gain": round(m, 2),
                         "boot_ci_low": round(lo, 2), "boot_ci_high": round(hi, 2), "ci_above_0": bool(lo > 0),
                         "in_rule": c != "final" and gname in ("all images", "canker"),
                         "runs_per_image": f"{int(cnt['control'].min())}-{int(cnt['control'].max())}"})
    img = pd.DataFrame(rows)
    fold_rows = []
    df = pd.DataFrame([{"fold": r["fold_id"], "setup": r["setup"], "checkpoint": c, "acc": 100 * r["ckpt"][c]["test_acc"],
                        "n_train": r["n_train"], "n_test": r["n_test"]} for r in runs for c in CKPTS])
    for c in CKPTS:
        w = df[df.checkpoint == c].groupby(["fold", "setup"]).acc.mean().unstack().dropna()
        if {"control", "kd_only"} <= set(w.columns) and len(w) > 1:
            dd = (w["kd_only"] - w["control"]).values; n = len(dd)
            ratio = df.n_test.mean() / df.n_train.mean(); t = stats.t.ppf(0.975, n - 1)
            h = t * dd.std(ddof=1) * np.sqrt(1 / n + ratio)
            fold_rows.append({"checkpoint": c, "folds": n, "gain": round(dd.mean(), 2), "corrected_ci_low": round(dd.mean() - h, 2),
                              "corrected_ci_high": round(dd.mean() + h, 2), "folds_soft_only_higher": int((dd > 0).sum())})
    return img, pd.DataFrame(fold_rows)


def decide_e6(img):
    ok = lambda outcome: bool(img[(img.outcome == outcome) & img.in_rule].ci_above_0.all()) and \
        int(((img.outcome == outcome) & img.in_rule).sum()) == 2
    return {"accuracy improved (both checkpoints)": ok("accuracy"), "canker recall improved (both checkpoints)": ok("recall canker")}


# ======================= Thesis 2 week 1 (v11): extra teachers, DINOv2 probe, learned gate, analysis =======================
from tensorflow.keras.applications import MobileNetV3Small, EfficientNetB0
EXTRA_SPECS = {"EfficientNetB0": EfficientNetB0, "MobileNetV3Small": MobileNetV3Small}   # scale 0-255 inputs inside
E6_TEACHER_DIR = DRIVE_ROOT / "models" / "ro2_kd" / "v8_cv_confirm" / "teachers"      # read only (Experiment 6)
E8_RESULTS_DIR = DRIVE_ROOT / "results" / "ro2_kd" / "v10_small_baselines"            # read only (Experiment 8)
DINO_DIR = RO2_MODELS_DIR / "dino"
DINO_PY = Path.home() / "dino_env" / "bin" / "python"
V11_SETUPS = {   # name: (teachers, loss, fusion)
    "control":  ((), "kl", "equal"),
    "kd3":      (("InceptionV3", "MobileNetV2", "VGG16"), "kl", "equal"),
    "kd5":      (("InceptionV3", "MobileNetV2", "VGG16", "EfficientNetB0", "MobileNetV3Small"), "kl", "equal"),
    "kd3_dino": (("InceptionV3", "MobileNetV2", "VGG16", "DINOv2"), "kl", "equal"),
    "dkd3":     (("InceptionV3", "MobileNetV2", "VGG16"), "dkd", "equal"),
    "attn3":    (("InceptionV3", "MobileNetV2", "VGG16"), "kl", "learned"),
}
V11_COMPARISONS = [   # (experiment, a, b, checkpoints in the rule)
    ("E9",  "kd3", "control", ("ema", "swa")),
    ("E10", "kd5", "kd3", ("best_val_loss",)), ("E10", "kd3_dino", "kd3", ("best_val_loss",)),
    ("E11", "dkd3", "kd3", ("best_val_loss",)), ("E13", "attn3", "kd3", ("best_val_loss",)),
]
NONINF_MARGIN = 3.0


def build_extra_teacher(name, num_classes, input_shape=(256, 256, 3)):
    """ImageNet backbone + GAP ('gap') + dropout 0.3 + logits ('logits'): same head as the other teachers."""
    base = EXTRA_SPECS[name](include_top=False, weights=None if QUICK_RUN else "imagenet", input_shape=input_shape)
    inp = keras.Input(shape=input_shape)
    feat = layers.GlobalAveragePooling2D(name="gap")(base(inp, training=False))
    logits = layers.Dense(num_classes, name="logits")(layers.Dropout(0.3)(feat))
    return keras.Model(inp, logits, name=f"teacher_{name}"), base


def get_teacher(name, s, fold_id):
    """The three Experiment 6 teachers are loaded (read only); the extra teachers are fine-tuned with the same recipe
    (head 8 epochs lr 1e-3, then all layers 12 epochs lr 1e-5, early stopping patience 5) and cached."""
    nc, shp = len(s["class_names"]), s["X_train"].shape[1:]
    if name in TEACHER_SPECS:
        e6 = E6_TEACHER_DIR / f"{name}_primary_cv{fold_id}.weights.h5"
        if e6.exists() and not QUICK_RUN:
            m, _ = build_teacher(name, nc, shp); m.load_weights(e6); return m, "exp6"
        return train_teacher(name, s, f"primary_cv{fold_id}")[0], "trained"
    path = TEACHER_DIR / f"{name}_primary_cv{fold_id}.weights.h5"
    m, base = build_extra_teacher(name, nc, shp)
    if path.exists() and not QUICK_RUN:
        m.load_weights(path); return m, "cached"
    keras.utils.set_random_seed(0)
    stop = lambda: keras.callbacks.EarlyStopping(monitor="val_loss", patience=T_PATIENCE, restore_best_weights=True)
    tr = Feeder(s["X_train_aug"], s["y_train_aug"], T_BATCH, shuffle=True, seed=0); va = Feeder(s["X_val"], s["y_val"], 32)
    base.trainable = False; compile_teacher(m, 1e-3); m.fit(tr, validation_data=va, epochs=T_EPOCHS_HEAD, callbacks=[stop()], verbose=0)
    base.trainable = True; compile_teacher(m, 1e-5); m.fit(tr, validation_data=va, epochs=T_EPOCHS_FT, callbacks=[stop()], verbose=0)
    m.save_weights(path)
    return m, "trained"


def dino_feats(X, cache):
    """DINOv2-base features via the separate PyTorch environment (logs/dino_features.py); cached as .npy."""
    import subprocess
    cache = Path(cache)
    if cache.exists() and not QUICK_RUN:
        return np.load(cache)
    DINO_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".input.npy"); np.save(tmp, X)
    subprocess.run([str(DINO_PY), str(PROJECT_ROOT / "logs" / "dino_features.py"), str(tmp), str(cache)], check=True)
    tmp.unlink()
    return np.load(cache)


def dino_teacher(F_tr, y_tr, F_eval_list, C=1.0):
    """Linear probe (standardised features, multinomial logistic regression, C = 1, not tuned): returns logits."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(F_tr)
    clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(F_tr), y_tr)
    return [clf.decision_function(sc.transform(F)).astype(np.float32) for F in F_eval_list]


def learned_gate(outs_tr, outs_va, names, y_tr, seed=0, epochs=50):
    """Experiment 13: a small network maps the teachers' probabilities (T = 1) to one weight per teacher (softmax), trained
    on the training images so that the weighted mixture of teacher probabilities predicts the true label. No label is
    used to compute a weight. Returns (weights_train, weights_val)."""
    keras.utils.set_random_seed(seed)
    P = lambda outs: np.stack([softmax_np(outs[n]["logits"]) for n in names], axis=1).astype(np.float32)   # (n, k, C)
    Ptr, Pva = P(outs_tr), P(outs_va); k, c = Ptr.shape[1:]
    inp = keras.Input((k, c)); w = layers.Dense(k, activation="softmax")(layers.Dense(16, activation="relu")(layers.Flatten()(inp)))
    mix = layers.Lambda(lambda t: tf.reduce_sum(t[0][:, :, None] * t[1], axis=1))([w, inp])
    gate = keras.Model(inp, w); full = keras.Model(inp, mix)
    full.compile(optimizer=keras.optimizers.Adam(1e-3), loss=lambda yt, yp: keras.losses.sparse_categorical_crossentropy(yt, tf.clip_by_value(yp, 1e-7, 1.0)))
    full.fit(Ptr, y_tr, batch_size=64, epochs=epochs, verbose=0)
    return gate.predict(Ptr, verbose=0).astype(np.float64), gate.predict(Pva, verbose=0).astype(np.float64)


def per_photo(runs, y_all, setup, ckpt):
    acc, cnt = np.zeros(len(y_all)), np.zeros(len(y_all))
    for r in runs:
        if r["setup"] == setup:
            idx = np.asarray(r["test_idx"]); pred = np.asarray(r["ckpt"][ckpt]["test_pred"])
            acc[idx] += (pred == y_all[idx]); cnt[idx] += 1
    return acc / np.maximum(cnt, 1), cnt


def analyse_v11(runs, y_all, class_names):
    """Every pre-set comparison at every checkpoint: accuracy and per-class recall, paired per photo, bootstrap 95 % CI."""
    rows, setups = [], sorted({r["setup"] for r in runs})
    pairs = [(e, a, b, rule) for e, a, b, rule in V11_COMPARISONS] + [("E9-check", "kd3", "kd3_bvl_vs_ema", ())]
    for e, a, b, rule in V11_COMPARISONS:
        if a not in setups or b not in setups:
            continue
        for c in CKPTS:
            pa, ca = per_photo(runs, y_all, a, c); pb, cb = per_photo(runs, y_all, b, c)
            ok = (ca > 0) & (cb > 0)
            for g, mask in [("accuracy", ok)] + [(f"recall {k}", ok & (y_all == i)) for i, k in enumerate(class_names)]:
                m, lo, hi = bootstrap_mean_ci(100 * (pa - pb)[mask])
                rows.append({"experiment": e, "comparison": f"{a} - {b}", "checkpoint": c, "outcome": g, "photos": int(mask.sum()),
                             "a": round(100 * pa[mask].mean(), 2), "b": round(100 * pb[mask].mean(), 2), "gain": round(m, 2),
                             "ci_low": round(lo, 2), "ci_high": round(hi, 2), "ci_above_0": bool(lo > 0),
                             "in_rule": g == "accuracy" and c in rule})
    # E9 check: does the averaged model differ from the best-validation-loss checkpoint of the same runs?
    for st in [x for x in ("control", "kd3") if x in setups]:
        pb_, cb_ = per_photo(runs, y_all, st, "best_val_loss"); ok_ = cb_ > 0
        for c in ("ema", "swa"):
            pa_, _ = per_photo(runs, y_all, st, c); m, lo, hi = bootstrap_mean_ci(100 * (pa_ - pb_)[ok_])
            rows.append({"experiment": "E9-check", "comparison": f"{st}: {c} - best_val_loss", "checkpoint": c, "outcome": "accuracy",
                         "photos": int(ok_.sum()), "a": round(100 * pa_[ok_].mean(), 2), "b": round(100 * pb_[ok_].mean(), 2), "gain": round(m, 2),
                         "ci_low": round(lo, 2), "ci_high": round(hi, 2), "ci_above_0": bool(lo > 0), "in_rule": False})
    return pd.DataFrame(rows)


def decide_v11(tab):
    out = {}
    for e, a, b, rule in V11_COMPARISONS:
        sel = tab[(tab.comparison == f"{a} - {b}") & tab.in_rule]
        out[f"{e}: {a} better than {b}"] = bool(len(sel) == len(rule) and sel.ci_above_0.all())
    return out


def versus_e8(runs, y_all, setup, ckpt="best_val_loss"):
    """Check (not a rule): a distilled setup against the Experiment 8 baselines, per photo, margin 3 points."""
    f = E8_RESULTS_DIR / "runs_primary.json"
    if not f.exists():
        return pd.DataFrame()
    e8 = json.loads(f.read_text()); pa, _ = per_photo(runs, y_all, setup, ckpt); rows = []
    for name in sorted({r["model"] for r in e8}):
        acc, cnt = np.zeros(len(y_all)), np.zeros(len(y_all))
        for r in e8:
            if r["model"] == name:
                idx = np.asarray(r["test_idx"]); acc[idx] += (np.asarray(r["test_pred"]) == y_all[idx]); cnt[idx] += 1
        pb = acc / np.maximum(cnt, 1); m, lo, hi = bootstrap_mean_ci(100 * (pa - pb))
        rows.append({"setup": setup, "baseline": name, "setup_acc": round(100 * pa.mean(), 2), "baseline_acc": round(100 * pb.mean(), 2),
                     "diff": round(m, 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2), "as_good_as (low > -3)": bool(lo > -NONINF_MARGIN)})
    return pd.DataFrame(rows)


# ======================= self-tests (from the notebook) =======================
def self_tests():
    rng = np.random.default_rng(0)
    m_test = build_agrivision_l5(input_shape=(256, 256, 3), num_classes=4)
    assert m_test.count_params() == 206_372, m_test.count_params()
    assert abs(trainable_kb(m_test) - 803.39) < 0.01
    assert [m_test.get_layer(f"pool{i}").output.shape[1] for i in range(1, 6)] == [127, 62, 30, 14, 6]
    print("TEST arch: 206,372 params, 803.39 KB, valid padding sizes -> PASS")
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    a1 = paper_augment(img, np.random.default_rng(5)); a2 = paper_augment(img, np.random.default_rng(5))
    assert a1.shape == img.shape and a1.dtype == np.uint8 and np.array_equal(a1, a2) and not np.array_equal(a1, img)
    print("TEST augment -> PASS")
    cn_t = ["blackspot", "canker", "dieback", "healthy"]
    y_t = np.array([0] * 61 + [1] * 69 + [2] * 31 + [3] * 24)
    tr, va, te = split_by_counts(y_t, cn_t, PAPER_SPLIT_COUNTS["val"], PAPER_SPLIT_COUNTS["test"], 7)
    assert [int((y_t[va] == i).sum()) for i in range(4)] == [9, 10, 4, 4]
    assert [int((y_t[te] == i).sum()) for i in range(4)] == [10, 11, 5, 4]
    print("TEST Table-5 split -> PASS")
    Xf = np.arange(37, dtype=np.uint8).reshape(37, 1, 1, 1) * np.ones((1, 2, 2, 3), np.uint8)
    yf = np.arange(37)
    fd = Feeder(Xf, {"a": yf, "b": yf * 2}, batch_size=8, shuffle=True, seed=3)
    for i in range(len(fd)):
        xb, yb = fd[i]
        assert np.array_equal(xb[:, 0, 0, 0].astype(int), yb["a"]) and np.array_equal(yb["b"], 2 * yb["a"])
    print("TEST feeder -> PASS")
    keras.backend.clear_session()

    rng = np.random.default_rng(1)
    base_n = build_agrivision_l5(input_shape=(256, 256, 3), num_classes=4).count_params()
    _, dep = build_kd_student((256, 256, 3), 4, feat_dim=3840)
    assert dep.count_params() == base_n, (dep.count_params(), base_n)
    print(f"RO2 TEST 1: student deploy params {dep.count_params():,} == baseline -> PASS")
    fake = {n: {"logits": rng.normal(size=(10, 4)).astype(np.float32), "feat": rng.normal(size=(10, d)).astype(np.float32)}
            for n, d in [("InceptionV3", 20), ("MobileNetV2", 12), ("VGG16", 8)]}
    soft, fused = fuse_teacher_targets(fake, TEACHER_NAMES)
    assert np.allclose(soft.sum(axis=1), 1, atol=1e-5) and (soft >= 0).all()
    assert fused.shape == (10, 40) and np.allclose(np.linalg.norm(fused, axis=1), 1, atol=1e-5)
    print("RO2 TEST 2: fused targets -> PASS")
    lg = {"A": {"logits": np.array([[4.0, 1.0, 0.0, -1.0]], np.float32), "feat": np.ones((1, 3), np.float32)}}
    ent = lambda p: float(-(p * np.log(p + 1e-12)).sum())
    assert ent(fuse_teacher_targets(lg, ["A"], temp=8.0)[0]) > ent(fuse_teacher_targets(lg, ["A"], temp=1.0)[0])
    print("RO2 TEST 3: temperature -> PASS")
    assert [sum(1 for c in SUBSETS if len(c) == k) for k in range(4)] == [1, 3, 3, 1]
    print("RO2 TEST 4: 1+3+3+1 subsets -> PASS")
    n, nc = 24, 4
    s_t = {"class_names": ["a", "b", "c", "d"],
           "X_train_aug": rng.integers(0, 256, (n, 96, 96, 3), dtype=np.uint8), "y_train_aug": rng.integers(0, nc, n),
           "X_val": rng.integers(0, 256, (8, 96, 96, 3), dtype=np.uint8), "y_val": rng.integers(0, nc, 8)}
    mk = lambda m: {t: {"logits": rng.normal(size=(m, nc)).astype(np.float32), "feat": rng.normal(size=(m, d)).astype(np.float32)}
                    for t, d in [("InceptionV3", 20), ("MobileNetV2", 12), ("VGG16", 8)]}
    for tch in (tuple(TEACHER_NAMES), ()):
        tm_, m_, cv_, ck_ = run_student(s_t, mk(n), mk(8), tch, seed=0, input_shape=(96, 96, 3), epochs=3, batch=8)
        assert predict_probs(m_, s_t["X_val"]).shape == (8, nc)
        assert set(ck_) == set(CKPTS) and ck_["final"][0] == 3, ck_.keys()
        assert all(1 <= ck_[k][0] <= 3 for k in CKPTS) and len(cv_["val_acc"]) == 3
        tm_.set_weights(ck_["best_val_acc"][1])          # restoring a checkpoint changes the deploy model too
        assert np.allclose(m_.get_layer("logits").get_weights()[0], tm_.get_layer("logits").get_weights()[0])
    keras.backend.clear_session()
    print("RO2 TEST 5: KD step end to end, 3 epochs, three checkpoints tracked -> PASS")
    tr_ = CheckpointTracker("vl", "va"); tr_.set_model(m_)
    for e, (l, a) in enumerate([(1.0, .5), (0.8, .7), (0.9, .7), (0.7, .6)]):
        tr_.on_epoch_end(e, {"vl": l, "va": a})
    assert tr_.best["best_val_loss"][1] == 4 and tr_.best["best_val_acc"][1] == 2
    print("RO2 TEST 6: checkpoint rule (lowest loss; first highest acc) -> PASS")

    # ---- Experiment 3: weighted fusion ----
    rng = np.random.default_rng(3)
    o = {t: {"logits": rng.normal(size=(12, 4)).astype(np.float32), "feat": rng.normal(size=(12, d)).astype(np.float32)}
         for t, d in [("InceptionV3", 20), ("MobileNetV2", 12), ("VGG16", 8)]}
    yy = rng.integers(0, 4, 12)
    s_eq, f_eq = fuse_weighted(o, TEACHER_NAMES, teacher_weights("equal", o, TEACHER_NAMES, yy))
    s_old, f_old = fuse_teacher_targets(o, TEACHER_NAMES)
    assert np.allclose(s_eq, s_old, atol=1e-6) and np.allclose(f_eq, f_old, atol=1e-6)
    print("EXP3 TEST 7: equal weights reproduce the Experiment 2 targets exactly -> PASS")
    for fu in FUSIONS:
        w = teacher_weights(fu, o, TEACHER_NAMES, yy, global_val_weights(o, TEACHER_NAMES, yy))
        assert w.shape == (12, 3) and np.allclose(w.sum(axis=1), 1) and (w >= 0).all()
        sw, fw = fuse_weighted(o, TEACHER_NAMES, w)
        assert np.allclose(sw.sum(axis=1), 1, atol=1e-5) and np.allclose(np.linalg.norm(fw, axis=1), 1, atol=1e-5)
    print("EXP3 TEST 8: weights sum to 1; soft targets are probabilities; features stay unit length -> PASS")
    good = {"logits": np.eye(4, dtype=np.float32)[yy] * 6, "feat": np.ones((12, 3), np.float32)}   # confident & right
    bad = {"logits": np.zeros((12, 4), np.float32), "feat": np.ones((12, 3), np.float32)}           # uniform
    ob = {"A": good, "B": bad}
    wg = global_val_weights(ob, ["A", "B"], yy)
    wc = teacher_weights("conf_per_image", ob, ["A", "B"], yy)
    assert wg[0] > wg[1] and (wc[:, 0] > wc[:, 1]).all()
    print("EXP3 TEST 9: the better / more confident teacher gets the larger weight -> PASS")
    for fu in FUSIONS:
        wgl = global_val_weights(mk(8), TEACHER_NAMES, s_t["y_val"])
        tm_, m_, cv_, ck_ = run_student(s_t, mk(n), mk(8), tuple(TEACHER_NAMES), seed=0, input_shape=(96, 96, 3),
                                        epochs=1, batch=8, fusion=fu, w_global=wgl)
        assert predict_probs(m_, s_t["X_val"]).shape == (8, nc)
    keras.backend.clear_session()
    print("EXP3 TEST 10: one training epoch with each fusion -> PASS")

    # ---- Experiment 4: repeated splits and paired statistics ----
    sets = []
    for k in range(1, 11):
        tr_, va_, te_ = split_by_counts(y_t, cn_t, PAPER_SPLIT_COUNTS["val"], PAPER_SPLIT_COUNTS["test"], k)
        assert [int((y_t[te_] == i).sum()) for i in range(4)] == [10, 11, 5, 4] and len(tr_) == 128
        assert not (set(tr_) & set(te_) or set(va_) & set(te_) or set(tr_) & set(va_))
        sets.append(frozenset(te_.tolist()))
    assert len(set(sets)) == 10
    tr7, va7, te7 = split_by_counts(y_t, cn_t, PAPER_SPLIT_COUNTS["val"], PAPER_SPLIT_COUNTS["test"], 7)
    assert sets[6] == frozenset(te7.tolist())
    print("EXP4 TEST 11: 10 different splits, each with the Table-5 counts and no overlap; split 7 = original -> PASS")
    r = paired_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(r["mean"] - 3) < 1e-9 and r["ci_low"] < 3 < r["ci_high"] and abs((r["ci_high"] - 3) - 1.9632) < 1e-3
    assert paired_ci([0.5] * 4)["ci_low"] == 0.5
    print("EXP4 TEST 12: paired t interval matches a hand calculation -> PASS")
    fake = [{"split": k, "setup": st, "seed": sd, "ckpt": {c: {"test_acc": 0.8 + (0.05 if st == "equal" else 0) + 0.01 * k,
                                                                "test_macro_f1": 0.8, "test_recall": {"a": 0.5, "b": 1.0}}
                                                            for c in CKPTS}}
            for k in (1, 2, 3) for st in ("control", "equal") for sd in (7, 21)]
    _, ps, dc, rc = analyse_e4(fake, ["a", "b"])
    assert np.allclose(dc.gain_mean, 5.0) and dc.splits_student_higher.tolist() == [3] * len(CKPTS) and len(rc) == 2 * len(CKPTS)
    print("EXP4 TEST 13: paired analysis on synthetic runs -> PASS")

    # ---- Experiment 5: switching loss terms off ----
    rng = np.random.default_rng(5)
    n5 = 16
    s5 = {"class_names": ["a", "b", "c", "d"], "X_train_aug": rng.integers(0, 256, (n5, 96, 96, 3), dtype=np.uint8),
          "y_train_aug": rng.integers(0, 4, n5), "X_val": rng.integers(0, 256, (8, 96, 96, 3), dtype=np.uint8),
          "y_val": rng.integers(0, 4, 8)}
    mk5 = lambda m: {t: {"logits": rng.normal(size=(m, 4)).astype(np.float32), "feat": rng.normal(size=(m, d)).astype(np.float32)}
                     for t, d in [("InceptionV3", 20), ("MobileNetV2", 12), ("VGG16", 8)]}
    o_tr, o_va = mk5(n5), mk5(8)
    moved = {}
    for name_, terms_ in TERMS.items():
        tm_, _, _, _ = run_student(s5, o_tr, o_va, tuple(TEACHER_NAMES), seed=0, input_shape=(96, 96, 3), epochs=2, batch=8,
                                   terms=terms_)
        after = [w.copy() for w in tm_.get_layer("feat_proj").get_weights()]
        keras.utils.set_random_seed(0)
        fresh, _ = build_kd_student((96, 96, 3), 4, feat_dim=40)
        before = fresh.get_layer("feat_proj").get_weights()
        moved[name_] = any(not np.allclose(a_, b_) for a_, b_ in zip(after, before))
        keras.backend.clear_session()
    assert moved["full"] and moved["feat_only"] and not moved["kd_only"], moved
    print("EXP5 TEST 14: with the feature weight at 0 the feature head does not learn; with it on, it does -> PASS")
    fake5 = [{"split": k, "setup": st, "seed": sd, "ckpt": {c: {"test_acc": 0.8 + {"control": 0, "kd_only": .02, "feat_only": .01, "full": .03}[st]
                                                                 + 0.01 * k, "test_macro_f1": 0.8, "test_recall": {"a": .5}} for c in CKPTS}}
             for k in (1, 2, 3) for st in ("control", "kd_only", "feat_only", "full") for sd in (7, 21)]
    _, cp5, _ = analyse_e5(fake5, ["a"])
    g = cp5[cp5.checkpoint == "best_val_loss"].set_index("comparison").gain_mean
    assert np.isclose(g["kd_only - control"], 2) and np.isclose(g["full - feat_only"], 2) and np.isclose(g["kd_only - feat_only"], 1)
    r4 = [{"split": 1, "setup": "equal", "seed": 7}, {"split": 1, "setup": "control", "seed": 7}]
    assert sorted(x["setup"] for x in combine_e5([], r4)) == ["control", "full"]
    print("EXP5 TEST 15: ablation comparisons and Experiment 4 reference mapping on synthetic runs -> PASS")

    # ---- Experiment 6: cross-validation folds and image-level bootstrap ----
    for rep in (101, 202, 303):
        fl = cv_folds(y_t, rep)
        allte = np.concatenate([f["test"] for f in fl])
        assert sorted(allte.tolist()) == list(range(len(y_t))), "each image must be tested exactly once per repetition"
        for f in fl:
            assert not (set(f["train"]) & set(f["val"]) or set(f["train"]) & set(f["test"]) or set(f["val"]) & set(f["test"]))
            assert len(f["val"]) == 27 and len(f["train"]) + 27 + len(f["test"]) == 185
            assert 13 <= int((y_t[f["test"]] == 1).sum()) <= 14          # canker per fold
    assert [f["test"].tolist() for f in cv_folds(y_t, 101)] != [f["test"].tolist() for f in cv_folds(y_t, 202)]
    print("EXP6 TEST 16: 5-fold CV, every image tested once per repetition, validation 27, 13-14 canker per fold -> PASS")
    m_, lo_, hi_ = bootstrap_mean_ci(np.r_[np.ones(60), np.zeros(40)], n_boot=4000)
    assert abs(m_ - 0.6) < 1e-9 and lo_ < 0.6 < hi_ and 0.08 < hi_ - lo_ < 0.24
    yy6 = np.array([0, 1, 1, 2, 3, 1]); fake6 = []
    for st, pred in (("control", [0, 0, 1, 2, 3, 0]), ("kd_only", [0, 1, 1, 2, 3, 1])):
        for sd in (11, 23):
            fake6.append({"fold_id": "r1_f0", "setup": st, "seed": sd, "test_idx": list(range(6)), "n_train": 10, "n_test": 6,
                          "ckpt": {c: {"test_acc": float(np.mean(np.array(pred) == yy6)), "test_pred": pred} for c in CKPTS}})
    im6, _ = analyse_e6(fake6, yy6, ["a", "canker", "c", "d"])
    r6 = im6[(im6.checkpoint == "best_val_loss") & (im6.outcome == "recall canker")].iloc[0]
    assert abs(r6.control - 33.33) < 0.01 and abs(r6.soft_only - 100) < 1e-9 and abs(r6.gain - 66.67) < 0.01
    print("EXP6 TEST 17: bootstrap interval and image-level analysis on synthetic runs -> PASS")

    # ---- v11 ----
    rng = np.random.default_rng(11)
    s11 = {"class_names": ["a", "b", "c", "d"], "X_train_aug": rng.integers(0, 256, (24, 96, 96, 3), dtype=np.uint8),
           "y_train_aug": rng.integers(0, 4, 24), "X_val": rng.integers(0, 256, (8, 96, 96, 3), dtype=np.uint8), "y_val": rng.integers(0, 4, 8)}
    mk11 = lambda m: {t: {"logits": rng.normal(size=(m, 4)).astype(np.float32), "feat": rng.normal(size=(m, 6)).astype(np.float32)}
                      for t in TEACHER_NAMES}
    otr, ova = mk11(24), mk11(8)
    tm_, dep_, _, ck_ = run_student(s11, otr, ova, tuple(TEACHER_NAMES), seed=0, input_shape=(96, 96, 3), epochs=4, batch=8, terms=("kd",))
    assert {"ema", "swa"} <= set(ck_) and dep_.count_params() == build_agrivision_l5((96, 96, 3), 4).count_params()
    fin = ck_["final"][1]; ema = ck_["ema"][1]; swa = ck_["swa"][1]
    assert len(ema) == len(fin) and any(not np.allclose(a, b) for a, b in zip(ema, fin))
    print("V11 TEST 18: EMA and SWA weights tracked, deploy model unchanged in size -> PASS")
    wa = WeightAverager(decay=0.5, swa_start=1); wa.set_model(dep_)
    w0 = dep_.get_weights(); wa.on_train_begin()
    dep_.set_weights([w + 1 for w in w0]); wa.on_train_batch_end(0)
    assert np.allclose(wa.ema[0], w0[0] + 0.5)
    wa.on_epoch_end(0); assert wa.swa is None
    wa.on_epoch_end(1); dep_.set_weights([w + 3 for w in w0]); wa.on_epoch_end(2)
    assert np.allclose(wa.results()[1][0], w0[0] + 2)
    dep_.set_weights(w0)
    print("V11 TEST 19: EMA update and SWA mean match a hand calculation -> PASS")
    warm = tf.Variable(1.0); f = make_dkd_loss(warm)
    yt = np.array([[0.7, 0.2, 0.1, 0.0, 1, 0, 0, 0]], np.float32)
    assert float(np.mean(f(yt, yt[:, :4] + 0.0))) < 1e-5
    assert float(np.mean(f(yt, np.array([[0.25, 0.25, 0.25, 0.25]], np.float32)))) > 0.01
    p_same_target = np.array([[0.7, 0.1, 0.2, 0.0]], np.float32) + 1e-9
    nck_only = float(np.mean(f(yt, p_same_target)))
    warm.assign(0.0); assert float(np.mean(f(yt, p_same_target))) == 0.0
    assert nck_only > 0
    print("V11 TEST 20: DKD loss is 0 for identical distributions, >0 otherwise, warm-up 0 switches it off -> PASS")
    tm_, dep_, _, _ = run_student(s11, otr, ova, tuple(TEACHER_NAMES), seed=0, input_shape=(96, 96, 3), epochs=2, batch=8,
                                  terms=("kd",), loss_kind="dkd")
    assert predict_probs(dep_, s11["X_val"]).shape == (8, 4)
    print("V11 TEST 21: one DKD training run end to end -> PASS")
    wtr, wva = learned_gate(otr, ova, list(TEACHER_NAMES), s11["y_train_aug"], epochs=3)
    assert wtr.shape == (24, 3) and wva.shape == (8, 3) and np.allclose(wtr.sum(1), 1, atol=1e-5)
    run_student(s11, otr, ova, tuple(TEACHER_NAMES), seed=0, input_shape=(96, 96, 3), epochs=1, batch=8, terms=("kd",), w_given=(wtr, wva))
    print("V11 TEST 22: learned gate gives one weight per teacher summing to 1; gated run trains -> PASS")
    Ftr = np.r_[rng.normal(0, 1, (20, 5)) + 3 * np.eye(5)[[0] * 10 + [1] * 10][:, :5], ]
    ytr_ = np.array([0] * 10 + [1] * 10)
    lg = dino_teacher(Ftr, ytr_, [Ftr])[0]
    assert lg.shape == (20, 2) or lg.ndim == 1
    print("V11 TEST 23: DINOv2 linear probe returns logits -> PASS")
    keras.backend.clear_session()
    m_ = build_extra_teacher("MobileNetV3Small", 4, (96, 96, 3))[0]
    assert m_.get_layer("gap") is not None and m_.get_layer("logits").units == 4
    print("V11 TEST 24: extra teachers expose 'gap' and 'logits' -> PASS")
    keras.backend.clear_session()
    yy = np.array([0, 1, 1, 2, 3, 1])
    fk = []
    for st, pred in (("control", [0, 0, 1, 2, 3, 0]), ("kd3", [0, 1, 1, 2, 3, 1]), ("kd5", [0, 1, 1, 2, 3, 1])):
        for sd in (11, 23):
            fk.append({"setup": st, "seed": sd, "test_idx": list(range(6)),
                       "ckpt": {c: {"test_pred": pred} for c in CKPTS}})
    tab = analyse_v11(fk, yy, ["a", "canker", "c", "d"])
    r = tab[(tab.comparison == "kd3 - control") & (tab.checkpoint == "ema") & (tab.outcome == "accuracy")].iloc[0]
    assert abs(r.gain - 33.33) < 0.01 and r.in_rule
    assert tab[(tab.comparison == "kd5 - kd3") & (tab.outcome == "accuracy")].gain.abs().max() == 0
    d = decide_v11(tab); assert d["E10: kd5 better than kd3"] is False
    print("V11 TEST 25: paired per-photo comparisons and decisions on synthetic runs -> PASS")
    print("ALL SELF-TESTS PASSED")


if args.selftest:
    self_tests()
    raise SystemExit(0)


# ======================= main =======================
V11_SEEDS = [11] if QUICK_RUN else [11, 23]


def main():
    for d in (RO2_MODELS_DIR, RO2_RESULTS_DIR, TEACHER_DIR, LOG_DIR, DINO_DIR):
        d.mkdir(parents=True, exist_ok=True)
    gpu_name = "none"
    if GPUS:
        try:
            gpu_name = tf.config.experimental.get_device_details(GPUS[0]).get("device_name", "GPU")
        except Exception:
            gpu_name = "GPU"
    X, y, cn, paths = load_source(PRIMARY_DIR, CLASSES)
    assert set(cn) == set(PAPER_SPLIT_COUNTS["val"]), cn
    all_folds = [f for rep in CV_REPEATS for f in cv_folds(y, rep)]
    e6_folds = json.loads((DRIVE_ROOT / "results/ro2_kd/v8_cv_confirm/folds_primary.json").read_text())
    if not QUICK_RUN:                                                   # same folds as Experiment 6, checked
        assert [ff["test"] for ff in e6_folds["folds"]] == [f["test"].tolist() for f in all_folds]
    wanted = [x.strip() for x in args.folds.split(",") if x.strip()]
    todo_folds = [f for f in all_folds if not wanted or f["id"] in wanted]
    setups = list(V11_SETUPS) if not QUICK_RUN else ["control", "kd3", "dkd3", "attn3", "kd3_dino", "kd5"]
    print(f"v11: folds {[f['id'] for f in todo_folds]}; setups {setups}; seeds {V11_SEEDS}; {RO2_EPOCHS} epochs", flush=True)
    runs_file = RO2_RESULTS_DIR / "runs_primary.json"
    runs = [] if (QUICK_RUN or not runs_file.exists()) else json.loads(runs_file.read_text())
    F_all = dino_feats(X, DINO_DIR / "feat_all.npy")

    for f in todo_folds:
        tr, va, te = f["train"], f["val"], f["test"]
        s = {"class_names": cn, "X_train": X[tr], "y_train": y[tr], "X_val": X[va], "y_val": y[va], "X_test": X[te], "y_test": y[te]}
        todo = [(st, sd) for st in setups for sd in V11_SEEDS
                if not any(r["fold_id"] == f["id"] and r["setup"] == st and r["seed"] == sd for r in runs)]
        print(f"\n=== fold {f['id']}: train {len(tr)} / val {len(va)} / test {len(te)}; {len(todo)} runs to do ===", flush=True)
        if not todo:
            continue
        rep = int(f["id"].split("_")[0][1:])
        s["X_train_aug"], s["y_train_aug"], src_idx = augment_offline(s["X_train"], s["y_train"], AUG_MULT["primary"], seed=rep * 10 + f["fold"])
        outs_tr, outs_va, t_saved = {}, {}, {}
        needed = sorted({t for st in setups for t in V11_SETUPS[st][0]})
        if "DINOv2" in needed:                                          # before TensorFlow fills the GPU
            F_tr = dino_feats(s["X_train_aug"], DINO_DIR / f"feat_{f['id']}_train_aug.npy")
        for tname in [t for t in needed if t != "DINOv2"]:
            t0 = time.time(); tm, how = get_teacher(tname, s, f["id"])
            te_sc = score(tm, s["X_test"], s["y_test"], cn)
            outs_tr[tname] = teacher_outputs(tm, s["X_train_aug"]); outs_va[tname] = teacher_outputs(tm, s["X_val"])
            t_saved[tname] = {"test": jsonable(te_sc), "source": how, "sec": time.time() - t0}
            print(f"  {tname} ({how}): test acc={te_sc['acc']:.4f}  canker recall={te_sc['recall']['canker']:.3f}", flush=True)
            del tm; keras.backend.clear_session()
        if "DINOv2" in needed:
            lg_tr, lg_va, lg_te = dino_teacher(F_tr, s["y_train_aug"], [F_tr, F_all[va], F_all[te]])
            outs_tr["DINOv2"] = {"logits": lg_tr, "feat": F_tr}; outs_va["DINOv2"] = {"logits": lg_va, "feat": F_all[va]}
            pred = lg_te.argmax(1); rec = precision_recall_fscore_support(s["y_test"], pred, labels=range(len(cn)), zero_division=0)[1]
            t_saved["DINOv2"] = {"test": {"acc": float(accuracy_score(s["y_test"], pred)), "recall": dict(zip(cn, rec.tolist())),
                                          "pred": pred.astype(int).tolist()}, "source": "linear probe"}
            print(f"  DINOv2 probe: test acc={t_saved['DINOv2']['test']['acc']:.4f}  canker recall={t_saved['DINOv2']['test']['recall']['canker']:.3f}", flush=True)
        (RO2_RESULTS_DIR / f"teacher_scores_{f['id']}.json").write_text(json.dumps({"fold": f["id"], "teachers": t_saved}, indent=1))
        gate_w = None
        for setup, seed in todo:
            teachers, loss_kind, fusion = V11_SETUPS[setup]
            if fusion == "learned" and gate_w is None:
                gate_w = learned_gate(outs_tr, outs_va, list(teachers), s["y_train_aug"])
            t0 = time.time()
            train_m, student, curves, ckpts = run_student(s, outs_tr, outs_va, teachers, seed, s["X_train"].shape[1:], fusion="equal",
                                                          terms=("kd",), loss_kind=loss_kind,
                                                          w_given=gate_w if fusion == "learned" else None)
            train_sec = time.time() - t0
            res = {}
            for c in CKPTS:
                ep, w = ckpts[c]; train_m.set_weights(w)
                te_sc = jsonable(score(student, s["X_test"], s["y_test"], cn)); va_sc = score(student, s["X_val"], s["y_val"], cn)
                res[c] = {"epoch": ep, "val_acc": va_sc["acc"], "test_acc": te_sc["acc"], "test_macro_f1": te_sc["macro_f1"],
                          "test_recall": te_sc["recall"], "cm": te_sc["cm"], "test_pred": te_sc["pred"]}
            runs.append({"fold_id": f["id"], "rep": rep, "fold": f["fold"], "setup": setup, "seed": seed,
                         "test_idx": te.astype(int).tolist(), "n_train": int(len(tr)), "n_test": int(len(te)),
                         "epochs_run": ckpts["final"][0], "train_sec": train_sec, "ckpt": res, "curves": curves,
                         "gate_mean_weights": np.asarray(gate_w[0]).mean(0).round(4).tolist() if fusion == "learned" else None})
            runs_file.write_text(json.dumps(runs))
            msg = " ".join(f"{c}={res[c]['test_acc']:.3f}" for c in CKPTS)
            print(f"  [{f['id']} {setup:8s}] seed={seed} | {msg} [{train_sec / 60:.1f} min]", flush=True)
            with open(LOG_DIR / "timing.txt", "a") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{platform.node()}\t{gpu_name}\ttag={RUN_TAG}\t"
                         f"quick={QUICK_RUN}\tprimary_{f['id']}\t{setup}\tseed={seed}\tepochs={ckpts['final'][0]}\t"
                         f"sec={train_sec:.1f}\tsec_per_epoch={train_sec / max(ckpts['final'][0], 1):.2f}\n")
            del student, train_m; keras.backend.clear_session()

    tab = analyse_v11(runs, y, cn)
    tab.to_csv(RO2_RESULTS_DIR / "comparisons_primary.csv", index=False)
    dec = decide_v11(tab)
    (RO2_RESULTS_DIR / "decision_primary.json").write_text(json.dumps(dec, indent=1))
    chk = pd.concat([versus_e8(runs, y, st) for st in ("kd3", "kd5", "kd3_dino", "dkd3", "attn3") if any(r["setup"] == st for r in runs)]) \
        if not QUICK_RUN else pd.DataFrame()
    if len(chk):
        chk.to_csv(RO2_RESULTS_DIR / "versus_exp8_primary.csv", index=False)
    print("\n=== comparisons (accuracy) ===")
    print(tab[tab.outcome == "accuracy"].to_string(index=False))
    print("\n=== decision ===", dec)
    if len(chk):
        print("\n=== check: versus Experiment 8 baselines ===\n" + chk.to_string(index=False))
    print("DONE")


if __name__ == "__main__":
    main()
