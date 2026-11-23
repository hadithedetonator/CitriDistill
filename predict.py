"""Try the distilled AgriVision-L5 model on this PC (runs on the CPU, so it does not disturb training on the GPU).

  1. Check accuracy on the held-out field test images (original split, 30 images the model never saw):
       ~/citri_env/bin/python predict.py --evaluate
  2. Predict your own photos (one or more files, or a folder):
       ~/citri_env/bin/python predict.py path/to/photo.jpg
       ~/citri_env/bin/python predict.py path/to/folder/
  Options: --model <file.keras>   --source primary|secondary (class names; default primary = field data)
           --baseline             also evaluate the RO1 baseline (labels only) on the same 30 images
Run from the project root.
"""
import os, sys, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # CPU only
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "CitriDistill" / "data"
DEFAULT_MODEL = ROOT / "CitriDistill/models/ro2_kd/v4_same_checkpoint/citridistill_student_primary_best_val_loss.keras"
CLASSES = {"primary": ["blackspot", "canker", "dieback", "healthy"], "secondary": ["blackspot", "canker", "greening", "healthy"]}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VAL = {"blackspot": 9, "canker": 10, "dieback": 4, "healthy": 4}       # base paper's split counts (field data)
TEST = {"blackspot": 10, "canker": 11, "dieback": 5, "healthy": 4}


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)


def field_test_split(split_seed=7):
    """The original field test split (same code and seed as all experiments): sorted files, per-class counts."""
    cn = CLASSES["primary"]; files, y = [], []
    for i, c in enumerate(cn):
        fs = sorted(f for f in (DATA / "primary" / c).iterdir() if f.suffix.lower() in IMG_EXT and not f.name.startswith("."))
        files += fs; y += [i] * len(fs)
    y = np.array(y); rng = np.random.default_rng(split_seed); te = []
    for i, c in enumerate(cn):
        idx = rng.permutation(np.where(y == i)[0]); te += idx[VAL[c]:VAL[c] + TEST[c]].tolist()
    te = sorted(te)
    return [files[i] for i in te], y[te]


def report(name, pred, y, cn):
    acc = (pred == y).mean() * 100
    print(f"\n{name}: test accuracy {acc:.2f} % ({int((pred == y).sum())} of {len(y)} images; one image = {100 / len(y):.1f} points)")
    for i, c in enumerate(cn):
        m = y == i
        print(f"  {c:10s} recall {(pred[m] == i).mean():.2f}  ({int((pred[m] == i).sum())}/{int(m.sum())})")
    cm = np.zeros((len(cn), len(cn)), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    print("  confusion matrix (rows = true, columns = predicted):")
    print("  " + " " * 11 + " ".join(f"{c[:9]:>9s}" for c in cn))
    for i, c in enumerate(cn):
        print(f"  {c:10s} " + " ".join(f"{v:9d}" for v in cm[i]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="image files or folders to predict")
    ap.add_argument("--evaluate", action="store_true", help="score the model on the 30 held-out field test images")
    ap.add_argument("--baseline", action="store_true", help="with --evaluate: also score the RO1 baseline (labels only)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--source", default="primary", choices=["primary", "secondary"])
    a = ap.parse_args()
    if not a.paths and not a.evaluate:
        ap.print_help(); return
    import keras
    model = keras.models.load_model(a.model)
    cn = CLASSES[a.source]
    print(f"model: {a.model}\nparameters: {model.count_params():,}  (classes: {', '.join(cn)})")

    if a.evaluate:
        files, y = field_test_split()
        X = np.stack([load_image(f) for f in files])
        report("Distilled student", model.predict(X, verbose=0).argmax(1), y, cn)
        if a.baseline:
            sys.path.insert(0, str(ROOT / "notebooks"))
            from keras import layers
            def build():
                inp = keras.Input((256, 256, 3)); x = layers.Rescaling(1 / 255)(inp)
                for f, d in zip([64, 128, 64, 64, 32], [0.2, 0.2, 0.2, 0.2, 0.3]):
                    x = layers.Conv2D(f, 3)(x); x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
                    x = layers.MaxPooling2D(2)(x); x = layers.Dropout(d)(x)
                x = layers.Dropout(0.3)(layers.GlobalAveragePooling2D()(x))
                return keras.Model(inp, layers.Dense(4, activation="softmax")(x))
            for seed in range(1, 6):
                w = ROOT / f"CitriDistill/models/ro1_baseline/local_v3/agrivision_l5_primary_seed{seed}_bestval.weights.h5"
                if w.exists():
                    b = build(); b.load_weights(w)
                    report(f"RO1 baseline, seed {seed} (labels only)", b.predict(X, verbose=0).argmax(1), y, cn)

    files = []
    for p in map(Path, a.paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    if files:
        probs = model.predict(np.stack([load_image(f) for f in files]), verbose=0)
        print()
        for f, pr in zip(files, probs):
            top = pr.argsort()[::-1]
            print(f"{f.name:30s} -> {cn[top[0]]:10s} ({100 * pr[top[0]]:.1f} %)   " +
                  "  ".join(f"{cn[i]} {100 * pr[i]:.1f}%" for i in top[1:]))


if __name__ == "__main__":
    main()
