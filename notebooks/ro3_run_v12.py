"""Thesis 2, week 1 (v12, RO3, Experiment 12): can a model trained on PUBLIC citrus photos work on FIELD photos?

Built from notebooks/ro3_run_v9.py (Experiment 7). Unchanged: the 3 shared classes (blackspot, canker, healthy), the public
split (stratified 70/15/15, seed 7) minus public near-copies of field photos, AgriVision-L5 (206,372 parameters at use
time), 150 epochs, batch 15, learning rate 0.001, public augmentation x2, checkpoint chosen on the PUBLIC validation split
(no field label is used for training or for choosing). Tested on all 154 field photos (and the public test split).
Setups (seeds 11, 23, 37, 41, 53; 5 seeds because there is only one public training set):
  control  the paper's geometric augmentation (= Experiment 7 public_only control)
  domaug   + photometric 'domain' augmentation on every augmented copy: brightness and contrast x U(0.6, 1.4), saturation
           x U(0.5, 1.5), hue shift U(-10, 10) degrees, gamma U(0.7, 1.5); with probability 0.5 a random crop of 60-100 %
           of the image (resized back), with probability 0.3 Gaussian blur (sigma U(0.5, 2)), with probability 0.5 JPEG
           quality U(30, 90). Values are common practice, chosen before any result and not tuned.
For every trained model and checkpoint two predictions on the field photos are stored: plain, and after test-time batch-norm
calibration (AdaBN, Li et al. 2018): each batch-norm layer's statistics are recomputed, in order, on the 154 field photos
WITHOUT their labels (transductive: the unlabeled test photos are used; this is stated wherever the result is reported).

Decision rules (fixed before any Experiment 12 result was seen). Unit = field photo; per photo correctness averaged over the
5 seeds; difference bootstrapped over photos (10,000 resamples, 95 % interval). Main checkpoint: best validation loss.
  R1 domain augmentation helps : domaug - control (plain), interval above 0.
  R2 AdaBN helps               : control+AdaBN - control (plain), interval above 0.
  R3 both                      : domaug+AdaBN - control (plain), interval above 0.
Canker recall and public test accuracy (must not collapse) are reported. Not corrected for multiplicity (stated).

Usage (from the project root, inside ~/citri_env):
  python notebooks/ro3_run_v12.py --selftest
  python notebooks/ro3_run_v12.py --quick --tag v12_dryrun
  python notebooks/ro3_run_v12.py                       # real run
"""
import os, json, time, math, itertools, argparse, platform
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("MPLBACKEND", "Agg")

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="v3 QUICK_RUN: 2 epochs, 1 seed, 1+1 teacher epochs")
ap.add_argument("--tag", default="v12_ro3_domain_aug", help="RUN_TAG (output sub-folder)")
ap.add_argument("--sources", default="primary,secondary", help="comma list: primary,secondary")
ap.add_argument("--selftest", action="store_true", help="run the notebook's self-tests only, then exit")
ap.add_argument("--units", default="", help="Experiment 7: comma list of units (public_only, field_f0.., mixed_f0..) for this process")
ap.add_argument("--folds", default="", help="Experiment 6: comma list of fold ids (e.g. r101_f0) to run in this process (default: all)")
ap.add_argument("--splits", default="", help="Experiment 4: comma list of split seeds to run in this process (default: all)")
args = ap.parse_args()

REAL_TAG = "v12_ro3_domain_aug"
if args.quick and args.tag in (REAL_TAG, "v3_paper_protocol", "v4_same_checkpoint", "v5_weighted_fusion", "v6_repeated_splits", "v7_loss_ablation", "v8_cv_confirm", "v9_ro3_domain"):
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
CKPTS = ("best_val_loss", "best_val_acc", "final")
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


def run_student(s, t_outs_train, t_outs_val, teachers, seed, input_shape=(256, 256, 3),
                epochs=None, batch=BATCH_SIZE, fusion="equal", w_global=None, terms=("kd", "feat")):
    """Trains for the full number of epochs. Returns (train_model, deploy_model, history, checkpoints) where
    checkpoints maps 'best_val_loss' / 'best_val_acc' / 'final' -> (epoch, weights of train_model).
    `fusion` selects how the teachers are combined (Experiment 3); training targets use the training labels,
    validation targets the validation labels (they only enter the KD/feature validation losses, not the checkpoints)."""
    epochs = RO2_EPOCHS if epochs is None else epochs
    keras.utils.set_random_seed(seed)
    nc = len(s["class_names"])
    y_tr, y_va = s["y_train_aug"], s["y_val"]
    if not teachers:
        train_m, deploy = build_kd_student(input_shape, nc)
        train_m.compile(optimizer=keras.optimizers.Adam(LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        y_fit, y_val, loss_key, acc_key = y_tr, y_va, "val_loss", "val_accuracy"
    else:
        w_tr = teacher_weights(fusion, t_outs_train, teachers, y_tr, w_global)
        w_va = teacher_weights(fusion, t_outs_val, teachers, y_va, w_global)
        soft_tr, feat_tr = fuse_weighted(t_outs_train, teachers, w_tr)
        soft_va, feat_va = fuse_weighted(t_outs_val, teachers, w_va)
        train_m, deploy = build_kd_student(input_shape, nc, feat_dim=feat_tr.shape[1])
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
    hist = train_m.fit(Feeder(s["X_train_aug"], y_fit, batch, shuffle=True, seed=seed),
                       validation_data=Feeder(s["X_val"], y_val, 32),
                       epochs=epochs, callbacks=[tracker], verbose=0)
    ckpts = {k: (ep, w) for k, (_, ep, w) in tracker.best.items()}
    ckpts["final"] = (len(hist.history["loss"]), train_m.get_weights())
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


# ======================= Experiment 7 (RO3): field versus public data =======================
SHARED = ["blackspot", "canker", "healthy"]                       # classes present in both datasets
E7_SEEDS = [11] if QUICK_RUN else [11, 23]
E7_SETUPS = ["control", "kd_only"]
E7_FIELD_FOLDS = 5
E7_REP = 101
E7_FIELD_VAL = 23                                                 # about 15 % of the 154 shared-class field photos


def e7_units():
    """The work units: one public-only unit, and per field fold one field-only and one mixed unit."""
    folds = range(1 if QUICK_RUN else E7_FIELD_FOLDS)
    return ["public_only"] + [f"field_f{k}" for k in folds] + [f"mixed_f{k}" for k in folds]


def cross_near_dups(Xa, Xb, thr=NEAR_DUP_HAMMING):
    """Indices of images in Xb that are near-duplicates (dHash Hamming <= thr) of any image in Xa."""
    Ha = np.stack([dhash(im) for im in Xa]); Hb = np.stack([dhash(im) for im in Xb])
    d = np.concatenate([hamming_matrix(Hb[i:i + 200], Ha).min(axis=1) for i in range(0, len(Hb), 200)])
    return np.where(d <= thr)[0], d


def e7_paired(runs, n_field, cond_a, cond_b, setup_a="control", setup_b="control", ckpt="best_val_loss", y=None, cls=None):
    """Per field image: share correct under (cond_a, setup_a) minus (cond_b, setup_b), over seeds; bootstrap over images."""
    def per_img(cond, setup):
        acc, cnt = np.zeros(n_field), np.zeros(n_field)
        for r in runs:
            if r["condition"] == cond and r["setup"] == setup:
                idx = np.asarray(r["field_idx"]); p = np.asarray(r["ckpt"][ckpt]["field_pred"])
                acc[idx] += (p == r_y[idx]); cnt[idx] += 1
        return acc / np.maximum(cnt, 1), cnt
    r_y = np.asarray(y)
    a, ca = per_img(cond_a, setup_a); b, cb = per_img(cond_b, setup_b)
    mask = (ca > 0) & (cb > 0)
    if cls is not None:
        mask &= r_y == cls
    m, lo, hi = bootstrap_mean_ci(100 * (a[mask] - b[mask]))
    return {"a_acc": 100 * a[mask].mean(), "b_acc": 100 * b[mask].mean(), "gain": m, "ci_low": lo, "ci_high": hi, "images": int(mask.sum())}


E7_QUESTIONS = [  # (name, cond_a, setup_a, cond_b, setup_b)
    ("Q1 domain gap: field-only minus public-only (control)", "field_only", "control", "public_only", "control"),
    ("Q2 distillation across domains: public-only, soft labels minus control", "public_only", "kd_only", "public_only", "control"),
    ("Q3 adding public data: mixed minus field-only (control)", "mixed", "control", "field_only", "control"),
    ("Q4 distillation when mixed: mixed, soft labels minus control", "mixed", "kd_only", "mixed", "control"),
    ("extra: distilled mixed minus distilled field-only", "mixed", "kd_only", "field_only", "kd_only"),
    ("extra: field-only, soft labels minus control", "field_only", "kd_only", "field_only", "control"),
]


def analyse_e7(runs, y_field, class_names):
    rows = []
    for c in CKPTS:
        for q, ca, sa, cb, sb in E7_QUESTIONS:
            for cls_name, cls in [("all", None)] + [(n, i) for i, n in enumerate(class_names)]:
                r = e7_paired(runs, len(y_field), ca, cb, sa, sb, ckpt=c, y=y_field, cls=cls)
                if r["images"] == 0:
                    continue
                rows.append({"checkpoint": c, "question": q, "class": cls_name, "images": r["images"],
                             "a": round(r["a_acc"], 2), "b": round(r["b_acc"], 2), "gain": round(r["gain"], 2),
                             "ci_low": round(r["ci_low"], 2), "ci_high": round(r["ci_high"], 2), "ci_above_0": bool(r["ci_low"] > 0)})
    pub = pd.DataFrame([{"condition": r["condition"], "setup": r["setup"], "seed": r["seed"], "checkpoint": c,
                         "public_test_acc": 100 * r["ckpt"][c]["public_acc"]} for r in runs for c in CKPTS])
    pub = pub.groupby(["checkpoint", "condition", "setup"]).public_test_acc.agg(["mean", "std", "size"]).round(2).reset_index()
    return pd.DataFrame(rows), pub


def decide_e7(tab):
    g = lambda q, cls="all": bool(tab[(tab.question.str.startswith(q)) & (tab["class"] == cls) & (tab.checkpoint == "best_val_loss")].ci_above_0.all())
    return {"Q1 domain gap exists (field-only better than public-only on field photos)": g("Q1"),
            "Q2 distillation helps across domains (public-only)": g("Q2"),
            "Q3 adding public data helps the field": g("Q3"),
            "Q3 adding public data helps field Canker": g("Q3", "canker"),
            "Q4 distillation helps when mixed": g("Q4")}


# ======================= Experiment 12: domain augmentation and test-time batch-norm calibration =======================
E12_SEEDS = [11] if QUICK_RUN else [11, 23, 37, 41, 53]
E12_SETUPS = ["control", "domaug"]


def domain_augment(img_u8, rng):
    """The paper's geometric augmentation, then photometric and acquisition changes (see the module docstring)."""
    out = paper_augment(img_u8, rng).astype(np.float32) / 255.0
    h, w = out.shape[:2]
    if rng.random() < 0.5:                                           # random crop 60-100 % of the area, resized back
        sc = rng.uniform(0.6, 1.0); ch, cw = int(h * np.sqrt(sc)), int(w * np.sqrt(sc))
        y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        out = cv2.resize(out[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    out = out * rng.uniform(0.6, 1.4)                                # brightness
    m = out.mean(); out = (out - m) * rng.uniform(0.6, 1.4) + m      # contrast
    hsv = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-10, 10)) % 360         # hue (OpenCV float HSV: hue in degrees)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.5, 1.5), 0, 1) # saturation
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    out = np.clip(out, 0, 1) ** rng.uniform(0.7, 1.5)                # gamma
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 2.0))
    out = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(30, 90))])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(out)


def augment_offline_domain(X, y, mult, seed):
    """Like augment_offline: originals first, then (mult-1) domain-augmented copies."""
    rng = np.random.default_rng(seed); n = len(X)
    Xo = np.empty((n * mult, *X.shape[1:]), dtype=np.uint8); yo = np.empty(n * mult, dtype=y.dtype)
    Xo[:n], yo[:n] = X, y; k = n
    for _ in range(mult - 1):
        for i in range(n):
            Xo[k], yo[k] = domain_augment(X[i], rng), y[i]; k += 1
    return Xo, yo


def adabn(model, X, batch=32):
    """Test-time batch-norm calibration: for bn1..bn5 in order, set the moving mean / variance to the statistics of that
    layer's inputs over X (no labels). Changes the model in place."""
    for i in range(1, 6):
        bn = model.get_layer(f"bn{i}")
        sub = keras.Model(model.input, bn.input)
        s1 = s2 = None; n = 0
        for xb in Feeder(X, None, batch):
            a = sub(xb, training=False).numpy().astype(np.float64)
            a = a.reshape(-1, a.shape[-1]); n += len(a)
            s1 = a.sum(0) if s1 is None else s1 + a.sum(0); s2 = (a ** 2).sum(0) if s2 is None else s2 + (a ** 2).sum(0)
        mean = s1 / n; var = np.maximum(s2 / n - mean ** 2, 0)
        bn.moving_mean.assign(mean.astype(np.float32)); bn.moving_variance.assign(var.astype(np.float32))


def e12_per_photo(runs, n_field, y, setup, ckpt, key):
    acc, cnt = np.zeros(n_field), np.zeros(n_field)
    for r in runs:
        if r["setup"] == setup:
            p = np.asarray(r["ckpt"][ckpt][key]); acc += (p == y); cnt += 1
    return acc / np.maximum(cnt, 1), cnt


E12_RULES = [("R1 domain augmentation", "domaug", "field_pred", "control", "field_pred"),
             ("R2 AdaBN", "control", "field_pred_adabn", "control", "field_pred"),
             ("R3 domain augmentation + AdaBN", "domaug", "field_pred_adabn", "control", "field_pred"),
             ("extra: AdaBN on the domain-augmented model", "domaug", "field_pred_adabn", "domaug", "field_pred")]


def analyse_e12(runs, y_field, class_names):
    y = np.asarray(y_field); rows = []
    for c in ("best_val_loss", "best_val_acc"):
        for name, sa, ka, sb, kb in E12_RULES:
            if not any(r["setup"] == sa for r in runs) or not any(r["setup"] == sb for r in runs):
                continue
            a, _ = e12_per_photo(runs, len(y), y, sa, c, ka); b, _ = e12_per_photo(runs, len(y), y, sb, c, kb)
            for g, mask in [("all", np.ones(len(y), bool))] + [(k, y == i) for i, k in enumerate(class_names)]:
                m, lo, hi = bootstrap_mean_ci(100 * (a - b)[mask])
                rows.append({"checkpoint": c, "comparison": name, "class": g, "photos": int(mask.sum()),
                             "a": round(100 * a[mask].mean(), 2), "b": round(100 * b[mask].mean(), 2), "gain": round(m, 2),
                             "ci_low": round(lo, 2), "ci_high": round(hi, 2), "ci_above_0": bool(lo > 0),
                             "in_rule": c == "best_val_loss" and g == "all" and name.startswith("R")})
    tab = pd.DataFrame(rows)
    pub = pd.DataFrame([{"checkpoint": c, "setup": st, "public_test_acc_mean": round(100 * np.mean([r["ckpt"][c]["public_acc"] for r in runs if r["setup"] == st]), 2),
                         "public_test_acc_sd": round(100 * sd1([r["ckpt"][c]["public_acc"] for r in runs if r["setup"] == st]), 2)}
                        for c in ("best_val_loss", "best_val_acc") for st in E12_SETUPS if any(r["setup"] == st for r in runs)])
    return tab, pub


def decide_e12(tab):
    return {name: bool(tab[(tab.comparison == name) & tab.in_rule].ci_above_0.all()) and int(((tab.comparison == name) & tab.in_rule).sum()) == 1
            for name, *_ in E12_RULES if name.startswith("R")}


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
    assert np.allclose(dc.gain_mean, 5.0) and dc.splits_student_higher.tolist() == [3, 3, 3] and len(rc) == 6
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

    # ---- Experiment 7: RO3 helpers ----
    yfe = np.array([0] * 61 + [1] * 69 + [2] * 24)
    ff = cv_folds(yfe, E7_REP, n_folds=E7_FIELD_FOLDS, n_val=E7_FIELD_VAL)
    assert sorted(np.concatenate([f["test"] for f in ff]).tolist()) == list(range(154)) and all(len(f["val"]) == 23 for f in ff)
    assert e7_units()[0] == "public_only" and len(e7_units()) in (3, 11)
    rng7 = np.random.default_rng(7)
    A = rng7.integers(0, 256, (4, 64, 64, 3), dtype=np.uint8); B = np.concatenate([A[:2], rng7.integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)])
    di, _ = cross_near_dups(A, B)
    assert set(di.tolist()) >= {0, 1} and not ({2, 3, 4} & set(di.tolist()))
    print("EXP7 TEST 18: shared-class CV folds (154 photos, 23 validation), units, cross-dataset near-copy check -> PASS")
    yy7 = np.array([0, 1, 1, 2]); runs7 = []
    for cond, setup, pred, idx in (("public_only", "control", [0, 0, 0, 2], [0, 1, 2, 3]), ("field_only", "control", [0, 1], [0, 1]),
                                   ("field_only", "control", [1, 2], [2, 3])):
        runs7.append({"condition": cond, "setup": setup, "seed": 11, "field_idx": idx,
                      "ckpt": {c: {"field_pred": pred, "public_acc": 0.9} for c in CKPTS}})
    r7 = e7_paired(runs7, 4, "field_only", "public_only", y=yy7)
    assert abs(r7["a_acc"] - 100) < 1e-9 and abs(r7["b_acc"] - 50) < 1e-9 and abs(r7["gain"] - 50) < 1e-9
    print("EXP7 TEST 19: paired field-photo comparison on synthetic runs -> PASS")

    # ---- Experiment 12 ----
    rng = np.random.default_rng(12)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    a1 = domain_augment(img, np.random.default_rng(1)); a2 = domain_augment(img, np.random.default_rng(1))
    assert a1.shape == img.shape and a1.dtype == np.uint8 and np.array_equal(a1, a2) and not np.array_equal(a1, img)
    Xd, yd = augment_offline_domain(np.stack([img] * 3), np.array([0, 1, 2]), 2, seed=0)
    assert len(Xd) == 6 and np.array_equal(Xd[:3], np.stack([img] * 3)) and yd.tolist() == [0, 1, 2, 0, 1, 2]
    print("EXP12 TEST A: domain augmentation is reproducible, keeps shape/type, originals first -> PASS")
    keras.backend.clear_session()
    m = build_agrivision_l5((128, 128, 3), 3)
    Xt = (rng.integers(0, 256, (20, 128, 128, 3)) * 0.5 + 60).astype(np.uint8)
    adabn(m, Xt, batch=8)
    sub = keras.Model(m.input, m.get_layer("bn1").input); acts = sub(Xt.astype(np.float32), training=False).numpy()
    assert np.allclose(m.get_layer("bn1").moving_mean.numpy(), acts.reshape(-1, acts.shape[-1]).mean(0), atol=1e-3)
    assert np.allclose(m.get_layer("bn1").moving_variance.numpy(), acts.reshape(-1, acts.shape[-1]).var(0), rtol=1e-3, atol=1e-6)
    sub5 = keras.Model(m.input, m.get_layer("bn5").input); a5 = sub5(Xt.astype(np.float32), training=False).numpy()
    assert np.allclose(m.get_layer("bn5").moving_mean.numpy(), a5.reshape(-1, a5.shape[-1]).mean(0), atol=1e-3)
    print("EXP12 TEST B: AdaBN sets each layer's statistics to the target images' statistics -> PASS")
    keras.backend.clear_session()
    yy = np.array([0, 1, 1, 2]); fk = []
    for st, p, pa in (("control", [0, 0, 1, 2], [0, 1, 1, 2]), ("domaug", [0, 1, 1, 2], [0, 1, 1, 2])):
        for sd in (11, 23):
            fk.append({"setup": st, "seed": sd, "ckpt": {c: {"field_pred": p, "field_pred_adabn": pa, "public_acc": 0.9} for c in CKPTS}})
    tab, pub = analyse_e12(fk, yy, ["blackspot", "canker", "healthy"])
    r1 = tab[(tab.comparison == "R1 domain augmentation") & (tab.checkpoint == "best_val_loss") & (tab["class"] == "all")].iloc[0]
    assert abs(r1.gain - 25) < 1e-9 and r1.in_rule and len(pub) == 4
    assert set(decide_e12(tab)) == {"R1 domain augmentation", "R2 AdaBN", "R3 domain augmentation + AdaBN"}
    print("EXP12 TEST C: paired per-photo analysis and decisions on synthetic runs -> PASS")
    print("ALL SELF-TESTS PASSED")


if args.selftest:
    self_tests()
    raise SystemExit(0)


# ======================= main =======================
def main():
    for d in (RO2_MODELS_DIR, RO2_RESULTS_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    gpu_name = "none"
    if GPUS:
        try:
            gpu_name = tf.config.experimental.get_device_details(GPUS[0]).get("device_name", "GPU")
        except Exception:
            gpu_name = "GPU"
    Xf, yf, cf, pf = load_source(PRIMARY_DIR, SHARED)
    Xp, yp, cp, pp = load_source(SECONDARY_DIR, SHARED)
    assert cf == cp == SHARED, (cf, cp)
    p_tr, p_va, p_te = split_stratified(yp, SPLIT_SEED)
    dup_idx, _ = cross_near_dups(Xf, Xp)
    p_tr_clean = np.array(sorted(set(p_tr) - set(dup_idx)))
    print(f"Experiment 12: field {len(yf)} photos {np.bincount(yf).tolist()}; public train {len(p_tr_clean)} (near-copies removed: "
          f"{len(p_tr) - len(p_tr_clean)}), val {len(p_va)}, test {len(p_te)}; setups {E12_SETUPS}; seeds {E12_SEEDS}", flush=True)
    runs_file = RO2_RESULTS_DIR / "runs.json"
    runs = [] if (QUICK_RUN or not runs_file.exists()) else json.loads(runs_file.read_text())
    (RO2_RESULTS_DIR / "design.json").write_text(json.dumps(
        {"classes": SHARED, "field_files": [str(Path(p).relative_to(DATA_DIR)) for p in pf], "y_field": yf.astype(int).tolist(),
         "public_train": p_tr_clean.tolist(), "public_val": p_va.tolist(), "public_test": p_te.tolist()}))
    Xtr, ytr = Xp[p_tr_clean], yp[p_tr_clean]
    data = {"control": augment_offline(Xtr, ytr, AUG_MULT["secondary"], seed=SPLIT_SEED)[:2],
            "domaug": augment_offline_domain(Xtr, ytr, AUG_MULT["secondary"], seed=SPLIT_SEED)}
    for setup in E12_SETUPS:
        for seed in E12_SEEDS:
            if any(r["setup"] == setup and r["seed"] == seed for r in runs):
                continue
            s = {"class_names": SHARED, "X_train": Xtr, "y_train": ytr, "X_train_aug": data[setup][0], "y_train_aug": data[setup][1],
                 "X_val": Xp[p_va], "y_val": yp[p_va]}
            t0 = time.time()
            train_m, student, curves, ckpts = run_student(s, {}, {}, (), seed, Xtr.shape[1:])
            train_sec = time.time() - t0
            res = {}
            for c in CKPTS:
                ep, w = ckpts[c]; train_m.set_weights(w)
                fsc = jsonable(score(student, Xf, yf, SHARED)); psc = jsonable(score(student, Xp[p_te], yp[p_te], SHARED))
                vacc = score(student, Xp[p_va], yp[p_va], SHARED)["acc"]
                adabn(student, Xf); fsa = jsonable(score(student, Xf, yf, SHARED))
                res[c] = {"epoch": ep, "val_acc": vacc, "field_acc": fsc["acc"], "field_recall": fsc["recall"], "field_pred": fsc["pred"],
                          "field_acc_adabn": fsa["acc"], "field_recall_adabn": fsa["recall"], "field_pred_adabn": fsa["pred"],
                          "public_acc": psc["acc"], "public_recall": psc["recall"]}
            runs.append({"setup": setup, "seed": seed, "n_train": int(len(ytr)), "epochs_run": ckpts["final"][0],
                         "train_sec": train_sec, "ckpt": res, "curves": curves})
            runs_file.write_text(json.dumps(runs))
            c = "best_val_loss"
            print(f"  [{setup:7s}] seed={seed} | {c}: ep{res[c]['epoch']} field={res[c]['field_acc']:.3f} field+AdaBN={res[c]['field_acc_adabn']:.3f} "
                  f"public={res[c]['public_acc']:.3f} [{train_sec / 60:.1f} min]", flush=True)
            with open(LOG_DIR / "timing.txt", "a") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{platform.node()}\t{gpu_name}\ttag={RUN_TAG}\tquick={QUICK_RUN}\t"
                         f"ro3_public_only\t{setup}\tseed={seed}\tepochs={ckpts['final'][0]}\tsec={train_sec:.1f}\n")
            del student, train_m; keras.backend.clear_session()
    tab, pub = analyse_e12(runs, yf, SHARED)
    tab.to_csv(RO2_RESULTS_DIR / "field_comparisons.csv", index=False)
    pub.to_csv(RO2_RESULTS_DIR / "public_test_accuracy.csv", index=False)
    dec = decide_e12(tab); (RO2_RESULTS_DIR / "decision.json").write_text(json.dumps(dec, indent=1))
    print("\n=== field photos, paired per photo ===")
    print(tab[(tab["class"].isin(["all", "canker"]))].to_string(index=False))
    print("\n=== public test accuracy ===\n" + pub.to_string(index=False))
    print("\n=== decision ===", dec)
    print("DONE")


if __name__ == "__main__":
    main()
