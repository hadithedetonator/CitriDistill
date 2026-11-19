"""RO2 only: multi-teacher knowledge distillation into AgriVision-L5.

Built from ro1_ro2_agrivision_l5_v3_supervisor.ipynb (v3). Training math, seeds, split and
hyper-parameters are copied unchanged. RO1 training, RO1 result cells and the leakage
diagnostic are left out (RO1 is final).

Differences from the notebook (run control and saved output only, no change to training):
  * command-line switches: --quick, --tag, --sources, --selftest
  * a quick run is refused under the real tag, so it cannot overwrite real files
  * teacher val/test scores are written to teacher_scores_<source>.json
  * each student run records its training time (train_sec); timing goes to logs/timing.txt
  * plots are saved, not shown

Usage (from the project root, inside ~/citri_env):
  python notebooks/ro2_run.py --selftest
  python notebooks/ro2_run.py --quick --tag v3_dryrun
  python notebooks/ro2_run.py --sources primary            # real run, tag v3_paper_protocol
"""
import os, json, time, math, itertools, argparse, platform
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("MPLBACKEND", "Agg")

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="v3 QUICK_RUN: 2 epochs, 1 seed, 1+1 teacher epochs")
ap.add_argument("--tag", default="v3_paper_protocol", help="RUN_TAG (output sub-folder)")
ap.add_argument("--sources", default="primary,secondary", help="comma list: primary,secondary")
ap.add_argument("--selftest", action="store_true", help="run the notebook's self-tests only, then exit")
args = ap.parse_args()

REAL_TAG = "v3_paper_protocol"
if args.quick and args.tag == REAL_TAG:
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
KD_SEEDS = [7] if QUICK_RUN else [7, 21, 99]
RO2_EPOCHS = EPOCHS
RO2_PATIENCE = 1 if QUICK_RUN else 40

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
    pred = predict_probs(model, X).argmax(axis=1)
    rec = precision_recall_fscore_support(y, pred, labels=range(len(class_names)), zero_division=0)[1]
    return {"acc": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "recall": dict(zip(class_names, rec.tolist())),
            "cm": confusion_matrix(y, pred, labels=range(len(class_names)))}


def jsonable(sc):
    return {**sc, "cm": np.asarray(sc["cm"]).tolist()}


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
        m_, _ = run_student(s_t, mk(n), mk(8), tch, seed=0, input_shape=(96, 96, 3), epochs=1, batch=8, patience=1)
        assert predict_probs(m_, s_t["X_val"]).shape == (8, nc)
    keras.backend.clear_session()
    print("RO2 TEST 5: KD step end to end -> PASS")
    print("ALL SELF-TESTS PASSED")


if args.selftest:
    self_tests()
    raise SystemExit(0)


# ======================= main =======================
def main():
    for d in (RO2_MODELS_DIR, RO2_RESULTS_DIR, TEACHER_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    print(f"{len(SUBSETS)} teacher configurations x {len(KD_SEEDS)} seeds per source")
    print("Models  ->", RO2_MODELS_DIR)
    print("Results ->", RO2_RESULTS_DIR)

    wanted = [x.strip() for x in args.sources.split(",") if x.strip()]
    sources = {}
    for name, dir_ in [("primary", PRIMARY_DIR), ("secondary", SECONDARY_DIR)]:
        if name not in wanted:
            continue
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
        del X
        cnt = lambda yy: {c: int((yy == i).sum()) for i, c in enumerate(class_names)}
        print(f"{name} ({how}): {len(y)} images, classes={class_names}")
        for sp in ["train", "val", "test"]:
            print(f"   {sp:5s} {len(sources[name]['y_' + sp]):4d}  {cnt(sources[name]['y_' + sp])}")

    for name, s in sources.items():
        H = {sp: np.stack([dhash(im) for im in s["X_" + sp]]) for sp in ["train", "val", "test"]}
        for sp in ["val", "test"]:
            D = hamming_matrix(H[sp], H["train"])
            hits = np.where(D.min(axis=1) <= NEAR_DUP_HAMMING)[0]
            print(f"{name}: {len(hits)}/{len(s['y_' + sp])} {sp} images have a near-duplicate in train")

    for name, s in sources.items():
        s["X_train_aug"], s["y_train_aug"], s["src_train_aug"] = augment_offline(
            s["X_train"], s["y_train"], AUG_MULT[name], seed=SPLIT_SEED)
        print(f"{name}: x{AUG_MULT[name]}  {len(s['y_train'])} -> {len(s['y_train_aug'])}"
              f"  RAM={s['X_train_aug'].nbytes / 2**20:.0f} MB")

    gpu_name = "none"
    if GPUS:
        try:
            gpu_name = tf.config.experimental.get_device_details(GPUS[0]).get("device_name", "GPU")
        except Exception:
            gpu_name = "GPU"

    ro2 = {}
    for name, s in sources.items():
        print(f"\n=== RO2 on {name} ===")
        input_shape = s["X_train"].shape[1:]
        rec = {"teacher_scores": {}, "teacher_eff": {}, "runs": []}
        outs_tr, outs_va = {}, {}
        t_saved = {}
        for tname in TEACHER_NAMES:
            tm, t_sec = train_teacher(tname, s, name)
            rec["teacher_scores"][tname] = score(tm, s["X_test"], s["y_test"], s["class_names"])
            val_sc = score(tm, s["X_val"], s["y_val"], s["class_names"])
            rec["teacher_eff"][tname] = efficiency(tm, input_shape)
            outs_tr[tname] = teacher_outputs(tm, s["X_train_aug"])
            outs_va[tname] = teacher_outputs(tm, s["X_val"])
            t_saved[tname] = {"test": jsonable(rec["teacher_scores"][tname]), "val": jsonable(val_sc),
                              "train_sec": t_sec, "eff": rec["teacher_eff"][tname]}
            print(f"  {tname}: val acc={val_sc['acc']:.4f}  test acc={rec['teacher_scores'][tname]['acc']:.4f}  "
                  f"params={rec['teacher_eff'][tname]['params']:,}")
            del tm; keras.backend.clear_session()
        (RO2_RESULTS_DIR / f"teacher_scores_{name}.json").write_text(json.dumps(
            {"source": name, "class_names": s["class_names"], "n_val": len(s["y_val"]), "n_test": len(s["y_test"]),
             "gpu": gpu_name, "quick_run": QUICK_RUN, "teachers": t_saved}, indent=1))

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
                t0 = time.time()
                student, hist = run_student(s, outs_tr, outs_va, teachers, seed, input_shape)
                train_sec = time.time() - t0
                te = score(student, s["X_test"], s["y_test"], s["class_names"])
                va = score(student, s["X_val"], s["y_val"], s["class_names"])
                n_ep = len(hist.history["loss"])
                rec["runs"].append({"teachers": label, "k": len(teachers), "seed": seed,
                                    "val_acc": va["acc"], "test_acc": te["acc"], "test_macro_f1": te["macro_f1"],
                                    "test_recall": te["recall"], "cm": te["cm"], "epochs_run": n_ep,
                                    "train_sec": train_sec})
                if label == full_label and va["acc"] > best_val:
                    best_val = va["acc"]; student.save(best_path)
                print(f"  [{label:40s}] seed={seed} val_acc={va['acc']:.3f} test_acc={te['acc']:.3f} "
                      f"macroF1={te['macro_f1']:.3f} epochs={n_ep} [{train_sec / 60:.1f} min]", flush=True)
                runs_file.write_text(json.dumps([{**r, "cm": np.asarray(r["cm"]).tolist()} for r in rec["runs"]]))
                with open(LOG_DIR / "timing.txt", "a") as fh:
                    fh.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{platform.node()}\t{gpu_name}\ttag={RUN_TAG}\t"
                             f"quick={QUICK_RUN}\t{name}\t{label}\tseed={seed}\tepochs={n_ep}\t"
                             f"sec={train_sec:.1f}\tsec_per_epoch={train_sec / max(n_ep, 1):.2f}\n")
                del student; keras.backend.clear_session()
        rec["best_path"] = best_path if best_path.exists() else None
        ro2[name] = rec
        print(f"3-teacher student (best val_acc={best_val:.3f}) -> {rec['best_path']}")

    # ---------------- section 15-16: results ----------------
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
    plt.tight_layout(); plt.savefig(RO2_RESULTS_DIR / "ro2_ablation.png", dpi=150); plt.close(fig)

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
    sdf = pd.DataFrame(summ, columns=["source", "model", "test accuracy", "macro-F1"])
    sdf.to_csv(RO2_RESULTS_DIR / "ro2_summary.csv", index=False)
    print(sdf.to_string(index=False))
    print("DONE")


if __name__ == "__main__":
    main()
