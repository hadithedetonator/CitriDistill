"""Build notebooks from the code that actually ran.

  python make_exp1_nb.py ROOT exp1              -> notebooks/exp1_ro2_multiteacher_kd.ipynb, executed
  python make_exp1_nb.py ROOT full [--quick]    -> notebooks/citridistill_ro1_ro2.ipynb, NOT executed
     (RO1 code from notebooks/v3_code.py, RO2 code from notebooks/ro2_run.py; execute it with run_full_nb.sh)
"""
import sys, re
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(sys.argv[1])
MODE = sys.argv[2]
QUICK = "--quick" in sys.argv
SRC = (ROOT / "notebooks" / "ro2_run.py").read_text().split("\n")
V3 = (ROOT / "notebooks" / "v3_code.py").read_text().split("\n")
OUT = ROOT / "notebooks" / ("exp1_ro2_multiteacher_kd.ipynb" if MODE == "exp1" else
                            ("citridistill_ro1_ro2_dryrun.ipynb" if QUICK else "citridistill_ro1_ro2.ipynb"))


def lines3(a, b):
    """Source lines a..b (1-based, inclusive) of v3_code.py (the RO1 notebook's code)."""
    return "\n".join(V3[a - 1:b]).rstrip()


def lines(a, b):
    """Source lines a..b (1-based, inclusive) of ro2_run.py, trailing blank lines removed."""
    return "\n".join(SRC[a - 1:b]).rstrip()


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

# ------------------------------------------------------------------ title and summary
C.append(md(r"""Abdul Hadi i257817

# Experiment 1: Multi-teacher knowledge distillation into AgriVision-L5 (RO2, v3 settings)

**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026 (AgriVision-L5).

**Question (RQ2).** Can the small AgriVision-L5 model (206,372 parameters, about 0.8 MB) become more accurate,
especially on its weak classes Canker and Dieback, if it learns from three large pretrained models
(InceptionV3, MobileNetV2, VGG16), while keeping exactly the same size and speed?

**Words used in this notebook**

| Word | Meaning here |
|---|---|
| Teacher | A large ImageNet-pretrained network, fine-tuned on our images. Used only during training. |
| Student | AgriVision-L5. The only model that is deployed. |
| Knowledge distillation (KD) | The student copies the teachers' softened class probabilities and their image features, in addition to learning the true labels. |
| 0-teacher control | The same student, trained the same way, but with the true labels only (no teachers). This is the fair baseline. |
| Seed | The random start of one training run. Different seeds give different results; the spread over seeds shows how much is luck. |
| Primary (field) data | 185 field images, 4 classes (blackspot, canker, dieback, healthy). Test set: 30 images, so **one image = 3.3 points**. |
| Secondary (public) data | 1,722 public images, 4 classes (blackspot, canker, greening, healthy). Test set: 259 images, one image = 0.39 points. |

## Summary of results

All numbers are on the held-out **test** set, mean ± sample standard deviation over 3 seeds (7, 21, 99).
Every run, including the control, used early stopping on validation classification loss (patience 40, up to 150 epochs).

| | Primary (field) | Secondary (public) |
|---|---|---|
| 0-teacher control | 78.89 ± 8.39 % | 90.60 ± 0.45 % |
| 3-teacher student | 81.11 ± 6.94 % | 93.69 ± 0.59 % |
| Difference | +2.22 points (smaller than the seed spread) | +3.09 points (larger than the seed spread) |
| Canker recall, control → student | 0.70 → 0.67 | 0.76 → 0.88 |
| Dieback recall, control → student | 0.67 → 0.67 | (no dieback class) |
| Teachers, test accuracy (Inception / MobileNet / VGG) | 93.3 / 76.7 / 86.7 % | 95.8 / 95.8 / 96.1 % |
| Deployed student size | 206,372 parameters, identical to AgriVision-L5 | same |

**Findings**

* **Decision rule (fixed before the run):** the student counts as better only if its gain is larger than the seed spread
  **on both datasets**. It is met on the public data and **not met on the field data**, so in this experiment
  equal-weight multi-teacher distillation **did not give a reliable improvement** on the small field dataset.
* On the field data the student did not improve Canker or Dieback recall.
* On the field data, students taught by the strong teachers (InceptionV3, VGG16, or both) scored 85.6 to 87.8 % with a
  small spread (sd 1.9 to 3.9), while the four configurations that include the weakest teacher (MobileNetV2,
  76.7 % on test) scored 72.2 to 82.2 %. These configurations were compared after seeing test results, so this is an
  observation, not a claim.
* On the public data every teacher configuration (91.1 to 94.7 %) scored above the control.
* Training length was not equal: on the public data the control stopped after 73 epochs on average, the 3-teacher
  student after 124. Part of the public-data gain may come from this difference and not from the teachers.
* The public test set has 57 of 259 images that are near-duplicates of a training image (section 3), so public-data
  accuracy is likely optimistic for all models alike.

**How this notebook runs.** This is the same code as `notebooks/ro2_run.py`, which trained everything on the lab machine
(NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0, Keras 3.13.2) on 17 Nov 2026. When the notebook is executed:
teachers are **loaded** from their saved weights and scored again; student runs that are already in
`runs_<source>.json` are **read** from that file instead of being trained again. So the outputs below are the real
saved results, and a full re-execution takes minutes, not 10 hours. Delete the saved files to train from scratch.
"""))

# ------------------------------------------------------------------ 0. setup
C.append(md("""## 0. Setup

**What this cell does:** imports the libraries, sets the folders, and fixes the training settings.
The settings are the v3 settings of RO1 (150 epochs, batch 15, learning rate 0.001, 'valid' padding, the paper's
augmentation), so any difference from the baseline comes from distillation, not from data or training changes."""))
C.append(code(r'''import os, json, time, math, itertools, platform
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
''' + lines(36, 44) + r'''
import matplotlib.pyplot as plt
pd.set_option("display.precision", 4); pd.set_option("display.width", 180)

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DRIVE_ROOT = Path(os.environ.get("CITRI_ROOT", PROJECT_ROOT / "CitriDistill"))
DATA_DIR = DRIVE_ROOT / "data"
PRIMARY_DIR = DATA_DIR / "primary"
SECONDARY_DIR = DATA_DIR / "secondary"

RUN_TAG = "v3_paper_protocol"      # Experiment 1 output folder
QUICK_RUN = False

''' + lines(61, 81)))

# ------------------------------------------------------------------ 1. data
C.append(md("""## 1. Load the images and split them

**What this cell does:** defines how images are read (resized to 256 x 256, kept as 0-255 integers) and how they are
split. Files are sorted first, so the split is the same every time. The field data uses the base paper's exact
per-class counts (Table 5); the public data uses a stratified 70 / 15 / 15 split. The split is made **before** any
augmentation, so no test image (or a copy of it) can reach training."""))
C.append(code(lines(85, 120)))
C.append(md("""**What this cell does:** loads both datasets, makes the split with seed 7, checks that no image is in two splits,
and prints the number of images per class in each split."""))
C.append(code(r'''sources = {}
for name, dir_ in [("primary", PRIMARY_DIR), ("secondary", SECONDARY_DIR)]:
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
        print(f"   {sp:5s} {len(sources[name]['y_' + sp]):4d}  {cnt(sources[name]['y_' + sp])}")'''))

# ------------------------------------------------------------------ 2. near duplicates
C.append(md("""## 2. Near-duplicate check (report only)

**What this cell does:** gives every image a small fingerprint (dHash). Two images whose fingerprints differ in at most
4 bits look almost the same. The cell counts how many validation and test images have such a near-twin in the
training split. It only **reports**; nothing is removed."""))
C.append(code(lines(124, 134) + r'''


for name, s in sources.items():
    H = {sp: np.stack([dhash(im) for im in s["X_" + sp]]) for sp in ["train", "val", "test"]}
    for sp in ["val", "test"]:
        D = hamming_matrix(H[sp], H["train"])
        hits = np.where(D.min(axis=1) <= NEAR_DUP_HAMMING)[0]
        print(f"{name}: {len(hits)}/{len(s['y_' + sp])} {sp} images have a near-duplicate in train")'''))

# ------------------------------------------------------------------ 3. augmentation
C.append(md("""## 3. Augmentation (training split only)

**What this cell does:** makes extra training images with the base paper's settings (rotation up to 40 degrees, shift
20 %, shear 0.2, zoom 0.8 to 1.2, horizontal flip, edges filled by repeating the border). Field data: every training
image plus 8 changed copies (x9). Public data: x2. Validation and test images are never augmented."""))
C.append(code(lines(138, 171) + r'''


for name, s in sources.items():
    s["X_train_aug"], s["y_train_aug"], s["src_train_aug"] = augment_offline(
        s["X_train"], s["y_train"], AUG_MULT[name], seed=SPLIT_SEED)
    print(f"{name}: x{AUG_MULT[name]}  {len(s['y_train'])} -> {len(s['y_train_aug'])}"
          f"  RAM={s['X_train_aug'].nbytes / 2**20:.0f} MB")'''))

# ------------------------------------------------------------------ 4. feeder
C.append(md("""## 4. Batch feeder

**What this cell does:** hands the images to the model in small batches (15 images) straight from memory, shuffled
again every epoch. It can also hand over several targets at once (true label, teacher probabilities, teacher
features), which distillation needs."""))
C.append(code(lines(175, 203)))

# ------------------------------------------------------------------ 5. architecture
C.append(md("""## 5. The AgriVision-L5 architecture and size helpers

**What this cell does:** builds AgriVision-L5 exactly as in RO1 (5 blocks of convolution, batch-norm, ReLU, max-pool
and dropout with 64/128/64/64/32 filters, then global average pooling and a softmax layer). It also defines helpers
that count parameters, size and FLOPs, and checks that the model has 206,372 parameters."""))
C.append(code(lines(207, 245) + r'''


m = build_agrivision_l5(num_classes=4)
print(f"AgriVision-L5 (4 classes): {m.count_params():,} parameters, {trainable_kb(m):.2f} KB trainable")
assert m.count_params() == 206_372
del m; keras.backend.clear_session()'''))

# ------------------------------------------------------------------ 6. teachers
RO2_START = len(C)
C.append(md("""## 6. Teachers and distillation settings

**What this cell does:** lists the three teachers and the distillation settings.
`TEMP = 4` softens the teachers' probabilities so the student also learns which wrong classes look similar.
`ALPHA = 0.5` gives equal weight to the true labels and to the teachers. `GAMMA = 1` is the weight of the feature
loss. These values were fixed in advance and **not tuned**. `SUBSETS` lists all 8 teacher combinations
(none, each alone, each pair, all three)."""))
C.append(code(lines(249, 273) + r'''

print(f"{len(SUBSETS)} teacher configurations x {len(KD_SEEDS)} seeds per source")
for t in SUBSETS:
    print("  ", " + ".join(t) if t else "none (0-teacher control)")'''))
C.append(md("""**What this cell does:** builds a teacher (pretrained backbone, then average pooling, dropout and a new output
layer) and fine-tunes it in two stages: 8 epochs with the backbone frozen (learning rate 0.001), then 12 epochs with
all layers trainable (learning rate 0.00001), stopping early if validation loss stops improving for 5 epochs.
If saved weights exist, they are loaded instead. `teacher_outputs` returns a teacher's raw class scores and its
pooled image features, which become the student's extra targets."""))
C.append(code(lines(276, 316)))
C.append(md("""**What this cell does:** measures model size, FLOPs and the median time to classify one image on this machine's
CPU (after 5 warm-up runs, 30 timed runs). CPU time is only comparable between models measured here, not with a phone
or with the base paper."""))
C.append(code(lines(319, 333)))

# ------------------------------------------------------------------ 7. student
C.append(md("""## 7. The student and the distillation loss

**What this cell does:** builds the student. It is AgriVision-L5 with two **extra training-only outputs**:
a softened probability output (to copy the teachers' probabilities) and a feature output (to copy the teachers'
features). Both extras are dropped after training, so the deployed student is exactly AgriVision-L5.
`fuse_teacher_targets` combines the chosen teachers: their softened probabilities are **averaged with equal weight**,
and their features are scaled to unit length and joined end to end.

Loss = (1 - ALPHA) x cross-entropy + ALPHA x TEMP² x KL-divergence + GAMMA x mean-squared feature error."""))
C.append(code(lines(336, 362)))
C.append(md("""**What this cell does:** trains one student for one teacher combination and one seed. With no teachers it is plain
cross-entropy training (the control). Training stops when the validation classification loss has not improved for
40 epochs (at most 150 epochs), and the weights of the best-validation-loss epoch are kept. `score` computes test
accuracy, macro-F1, per-class recall and the confusion matrix."""))
C.append(code(lines(365, 406)))

# ------------------------------------------------------------------ 8. teacher results
C.append(md("""## 8. Teacher results

**What this cell does:** for each dataset, loads the three fine-tuned teachers, scores them on the validation and test
sets, and measures their size and CPU time. The fine-tuning time is read from the file saved during training.
Teacher outputs (needed only to train a student) are computed only if a student run is still missing."""))
C.append(code(r'''RO2_RESULTS_DIR.mkdir(parents=True, exist_ok=True); TEACHER_DIR.mkdir(parents=True, exist_ok=True)
gpu_name = "none"
if GPUS:
    try:
        gpu_name = tf.config.experimental.get_device_details(GPUS[0]).get("device_name", "GPU")
    except Exception:
        gpu_name = "GPU"
print("GPU:", gpu_name)

saved_runs = {}
for name in sources:
    f = RO2_RESULTS_DIR / f"runs_{name}.json"
    saved_runs[name] = json.loads(f.read_text()) if f.exists() else []

def saved_teacher_minutes(name, tname):
    for fn in (f"teacher_scores_{name}.json", f"teacher_scores_{name}.json.bak"):
        f = RO2_RESULTS_DIR / fn
        if f.exists():
            sec = json.loads(f.read_text())["teachers"].get(tname, {}).get("train_sec")
            if sec:
                return round(sec / 60, 1)
    return None

ro2, teacher_rows = {}, []
for name, s in sources.items():
    input_shape = s["X_train"].shape[1:]
    rec = {"teacher_scores": {}, "teacher_eff": {}, "outs_tr": {}, "outs_va": {}}
    done = {(r["teachers"], r["seed"]) for r in saved_runs[name]}
    missing = [t for t in SUBSETS if t and any(("+".join(t), sd) not in done for sd in KD_SEEDS)]
    for tname in TEACHER_NAMES:
        tm, t_sec = train_teacher(tname, s, name)
        te = score(tm, s["X_test"], s["y_test"], s["class_names"])
        va = score(tm, s["X_val"], s["y_val"], s["class_names"])
        rec["teacher_scores"][tname] = te
        rec["teacher_eff"][tname] = efficiency(tm, input_shape)
        if missing:
            rec["outs_tr"][tname] = teacher_outputs(tm, s["X_train_aug"])
            rec["outs_va"][tname] = teacher_outputs(tm, s["X_val"])
        teacher_rows.append({"source": name, "teacher": tname, "val acc": va["acc"], "test acc": te["acc"],
                             "test macro-F1": te["macro_f1"],
                             **{f"recall {c}": v for c, v in te["recall"].items()},
                             "params": rec["teacher_eff"][tname]["params"],
                             "fine-tune min": round(t_sec / 60, 1) if t_sec else saved_teacher_minutes(name, tname)})
        del tm; keras.backend.clear_session()
    rec["student_eff"] = efficiency(build_agrivision_l5(input_shape, len(s["class_names"])), input_shape)
    keras.backend.clear_session()
    ro2[name] = rec
pd.DataFrame(teacher_rows)'''))
C.append(md("""**Reading it:** on the field data InceptionV3 is the strongest teacher and MobileNetV2 the weakest
(Canker recall 0.45). On the public data the three teachers are almost equal (about 96 %)."""))

# ------------------------------------------------------------------ 9. student runs
C.append(md("""## 9. Student runs: 8 teacher combinations x 3 seeds x 2 datasets (48 runs)

**What this cell does:** goes through every teacher combination and seed. A run that is already saved in
`runs_<source>.json` is read from the file and printed; a missing run would be trained here and added to the file.
For every run it prints validation accuracy, test accuracy, macro-F1, number of epochs and training time."""))
C.append(code(r'''for name, s in sources.items():
    rec = ro2[name]; input_shape = s["X_train"].shape[1:]
    runs_file = RO2_RESULTS_DIR / f"runs_{name}.json"
    rec["runs"] = [dict(r, cm=np.array(r["cm"])) for r in saved_runs[name]]
    full_label = "+".join(TEACHER_NAMES)
    best_path = RO2_MODELS_DIR / f"citridistill_student_{name}.keras"
    best_val = max([r["val_acc"] for r in rec["runs"] if r["teachers"] == full_label] or [-1])
    print(f"=== {name} ===")
    for teachers in SUBSETS:
        label = "+".join(teachers) if teachers else "none (baseline)"
        for seed in KD_SEEDS:
            old = [r for r in rec["runs"] if r["teachers"] == label and r["seed"] == seed]
            if old:
                r, src = old[0], "saved"
            else:
                t0 = time.time()
                student, hist = run_student(s, rec["outs_tr"], rec["outs_va"], teachers, seed, input_shape)
                te = score(student, s["X_test"], s["y_test"], s["class_names"])
                va = score(student, s["X_val"], s["y_val"], s["class_names"])
                r = {"teachers": label, "k": len(teachers), "seed": seed, "val_acc": va["acc"], "test_acc": te["acc"],
                     "test_macro_f1": te["macro_f1"], "test_recall": te["recall"], "cm": te["cm"],
                     "epochs_run": len(hist.history["loss"]), "train_sec": time.time() - t0}
                rec["runs"].append(r); src = "trained now"
                if label == full_label and va["acc"] > best_val:
                    best_val = va["acc"]; student.save(best_path)
                runs_file.write_text(json.dumps([{**x, "cm": np.asarray(x["cm"]).tolist()} for x in rec["runs"]]))
                del student; keras.backend.clear_session()
            print(f"  [{label:30s}] seed={seed:2d} val_acc={r['val_acc']:.3f} test_acc={r['test_acc']:.3f} "
                  f"macroF1={r['test_macro_f1']:.3f} epochs={r['epochs_run']:3d} [{r['train_sec'] / 60:4.1f} min] ({src})")'''))

# ------------------------------------------------------------------ 10. results
C.append(md("""## 10. Results

### 10.1 All teacher combinations (mean ± sd over 3 seeds)

**What this cell does:** groups the 24 runs of each dataset by teacher combination and reports mean ± sample standard
deviation of test accuracy and macro-F1, and the mean number of epochs before early stopping. The tables are also
saved as CSV files in `results/ro2_kd/v3_paper_protocol/exp1_notebook/`."""))
C.append(code(r'''OUT_DIR = RO2_RESULTS_DIR / "exp1_notebook"; OUT_DIR.mkdir(exist_ok=True)

def sd1(x):
    x = np.asarray(x, float); return float(x.std(ddof=1)) if len(x) > 1 else float("nan")
pm = lambda x: f"{100 * np.mean(x):.2f} ± {100 * sd1(x):.2f}"

df = pd.DataFrame([{"source": n, "teachers": r["teachers"], "k": r["k"], "seed": r["seed"], "val_acc": r["val_acc"],
                    "test_acc": r["test_acc"], "test_macro_f1": r["test_macro_f1"], "epochs": r["epochs_run"],
                    "train_min": r["train_sec"] / 60, **{f"recall {c}": v for c, v in r["test_recall"].items()}}
                   for n in ro2 for r in ro2[n]["runs"]])
df.to_csv(OUT_DIR / "all_runs.csv", index=False)

abl = (df.groupby(["source", "k", "teachers"], sort=False)
         .agg(seeds=("seed", "size"), test_acc=("test_acc", pm), test_macro_f1=("test_macro_f1", pm),
              mean_epochs=("epochs", "mean"))
         .reset_index().sort_values(["source", "k"], kind="stable").reset_index(drop=True))
abl.to_csv(OUT_DIR / "ablation.csv", index=False)
abl'''))
C.append(md("""**What this cell does:** draws one dot per seed and a black square for the mean ± sd of each teacher
combination. The dashed line is the 0-teacher control's mean."""))
C.append(code(r'''fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, name in zip(axes, ro2):
    g = df[df.source == name]; order = list(dict.fromkeys(g.teachers))
    for i, t in enumerate(order):
        y = 100 * g[g.teachers == t].test_acc.values
        ax.scatter(np.full(len(y), i), y, color="tab:blue", alpha=.55)
        ax.errorbar(i, y.mean(), yerr=sd1(y), fmt="s", color="k", capsize=4)
    ax.axhline(100 * g[g.k == 0].test_acc.mean(), ls="--", color="gray", label="0-teacher control (mean)")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o.replace("none (baseline)", "none").replace("+", "+\n") for o in order], fontsize=8)
    ax.set_ylabel("test accuracy (%)"); ax.set_title(f"{name}: test accuracy per teacher combination"); ax.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "ablation.png", dpi=150); plt.show()'''))

C.append(md("""### 10.2 3-teacher student versus 0-teacher control (the decision rule)

**What this cell does:** applies the rule written down before the run: the student counts as better only if its mean
gain is larger than the larger seed standard deviation, on both datasets."""))
C.append(code(r'''dec = []
for name in ro2:
    g = df[df.source == name]; b, st = g[g.k == 0].test_acc, g[g.k == 3].test_acc
    gain, spread = 100 * (st.mean() - b.mean()), 100 * max(sd1(b), sd1(st))
    dec.append({"source": name, "test images": len(sources[name]["y_test"]), "0-teacher control %": pm(b),
                "3-teacher student %": pm(st), "gain (points)": round(gain, 2),
                "larger sd (points)": round(spread, 2), "gain > sd": gain > spread,
                "mean epochs control / student": f"{g[g.k == 0].epochs.mean():.0f} / {g[g.k == 3].epochs.mean():.0f}"})
dec = pd.DataFrame(dec); dec.to_csv(OUT_DIR / "decision.csv", index=False); display(dec)
print("Rule met on both datasets:", bool(dec["gain > sd"].all()))'''))

C.append(md("""### 10.3 Per-class test recall

**What this cell does:** shows, for each class, the share of test images found by the control and by the 3-teacher
student (mean over seeds), and by each teacher. Canker and Dieback are the weak field classes from RO1. Field test
images per class: blackspot 10, canker 11, dieback 5, healthy 4, so one dieback image = 0.2 recall."""))
C.append(code(r'''for name in ro2:
    g = df[df.source == name]; cn = sources[name]["class_names"]; rc = [f"recall {c}" for c in cn]
    t = pd.DataFrame({"0-teacher control": g[g.k == 0][rc].mean().values,
                      "3-teacher student": g[g.k == 3][rc].mean().values}, index=cn)
    for tn in TEACHER_NAMES:
        t[tn] = [ro2[name]["teacher_scores"][tn]["recall"][c] for c in cn]
    t["student - control"] = t["3-teacher student"] - t["0-teacher control"]
    t["test images"] = [int((sources[name]["y_test"] == i).sum()) for i in range(len(cn))]
    t.round(3).to_csv(OUT_DIR / f"per_class_recall_{name}.csv")
    print(f"--- {name}"); display(t.round(3))'''))

C.append(md("""### 10.4 Confusion matrices (test set, the 3 seeds added together)

**What this cell does:** rows are the true class, columns the predicted class. Numbers on the diagonal are correct
answers. With 3 seeds each field test image is counted 3 times (90 predictions in total)."""))
C.append(code(r'''for name in ro2:
    cn = sources[name]["class_names"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, k, title in zip(axes, (0, 3), ("0-teacher control", "3-teacher student")):
        cm = sum(np.asarray(r["cm"]) for r in ro2[name]["runs"] if r["k"] == k)
        ax.imshow(cm, cmap="Blues")
        for i in range(len(cn)):
            for j in range(len(cn)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(len(cn))); ax.set_xticklabels(cn, rotation=30); ax.set_yticks(range(len(cn))); ax.set_yticklabels(cn)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{name}: {title}")
    plt.tight_layout(); plt.savefig(OUT_DIR / f"confusion_{name}.png", dpi=150); plt.show()'''))

C.append(md("""### 10.5 Size, FLOPs and CPU time

**What this cell does:** compares the deployed student with the teachers. The student's parameters must equal
AgriVision-L5's 206,372. CPU time is measured again each time the notebook runs, so it changes a little between runs
(this machine gave 34.5 ms and 47.3 ms for the student during training on 17 Nov 2026)."""))
C.append(code(r'''eff = pd.DataFrame([{"source": n, "model": "AgriVision-L5 / KD student (deployed)", **ro2[n]["student_eff"]} for n in ro2] +
                   [{"source": n, "model": t, **e} for n in ro2 for t, e in ro2[n]["teacher_eff"].items()])
eff["size MB"] = (eff.size_kb / 1024).round(2); eff["GFLOPs"] = (eff.flops / 1e9).round(2); eff["CPU ms"] = eff.cpu_ms.round(1)
eff = eff[["source", "model", "params", "size MB", "GFLOPs", "CPU ms"]]
eff.to_csv(OUT_DIR / "efficiency.csv", index=False)
assert (eff[eff.model.str.contains("student")].params == 206_372).all()
print("Deployed student has 206,372 parameters on both datasets: True")
eff'''))

C.append(md("""### 10.6 Training time (lab machine, NVIDIA RTX 4000 Ada Generation)

**What this cell does:** summarises the time per student run as recorded during training."""))
C.append(code(r'''df.groupby("source").agg(runs=("train_min", "size"), mean_min=("train_min", "mean"), min_min=("train_min", "min"),
                         max_min=("train_min", "max"), total_hours=("train_min", lambda x: x.sum() / 60)).round(1)'''))

C.append(md("""### 10.7 Summary table

**What this cell does:** puts the control, the 3-teacher student and the three teachers side by side for each dataset
(test accuracy and macro-F1). Teachers are single models, so they have no standard deviation."""))
C.append(code(r'''rows = []
for name in ro2:
    g = df[df.source == name]
    for k, lab in ((0, "0-teacher control (AgriVision-L5, labels only)"), (3, "3-teacher KD student")):
        rows.append({"source": name, "model": lab, "test acc %": pm(g[g.k == k].test_acc),
                     "macro-F1 %": pm(g[g.k == k].test_macro_f1), "params": 206_372})
    for tn in TEACHER_NAMES:
        sc = ro2[name]["teacher_scores"][tn]
        rows.append({"source": name, "model": f"Teacher {tn}", "test acc %": f"{100 * sc['acc']:.2f}",
                     "macro-F1 %": f"{100 * sc['macro_f1']:.2f}", "params": ro2[name]["teacher_eff"][tn]["params"]})
summary = pd.DataFrame(rows); summary.to_csv(OUT_DIR / "summary.csv", index=False); summary'''))

# ------------------------------------------------------------------ appendix
C.append(md("""## Appendix: self-tests

**What this cell does:** quick checks that need no real data: the architecture size, that augmentation is repeatable,
the exact Table-5 split counts, the batch feeder, that the deployed student has the baseline's size, that the fused
teacher targets are valid probabilities and unit-length features, that a higher temperature softens the targets, the
8 teacher combinations, and one tiny end-to-end distillation step."""))
C.append(code(lines(410, 464) + "\n\n\nself_tests()"))

def save(cells, execute):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    if execute:
        ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    nbf.write(nb, OUT)
    print("wrote", OUT)


if MODE == "exp1":
    save(C, execute=True)
    raise SystemExit(0)

# ====================================================================== full RO1 + RO2 notebook
F = []
F.append(md(r"""Abdul Hadi i257817

# CitriDistill: RO1 and RO2 on the lab GPU

**Lightweight Citrus Disease Classification Under Data Scarcity and Domain Shift.**
**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026, which introduces AgriVision-L5
(a 5-block CNN, 206,372 parameters, about 0.8 MB).

This notebook runs both objectives end to end on one machine (NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0,
Keras 3.13.2):

* **RO1:** rebuild AgriVision-L5 with a leak-free protocol, reproduce the paper's number under the paper's own
  reporting protocol, and measure the same models on held-out test images.
* **RO2 (Experiment 1):** train the same small model with help from three large pretrained teachers
  (knowledge distillation) and test whether it becomes more accurate, especially on Canker and Dieback,
  while keeping exactly the same size.

**Words used in this notebook**

| Word | Meaning here |
|---|---|
| Primary (field) data | 185 field images: blackspot 61, canker 69, dieback 31, healthy 24. Test set 30 images, so **one test image = 3.3 points**. |
| Secondary (public) data | 1,722 public images: blackspot 355, canker 342, greening 557, healthy 468. Test set 259 images (one image = 0.39 points). |
| Validation set | Images used to choose the best epoch. The base paper's 92.59 % is measured on its 27 field validation images. |
| Test set | Images never used for training or choosing anything. The fair measure of accuracy. |
| Paper protocol | Validation accuracy at the final epoch and at the best epoch, as the base paper reports it. |
| Strict protocol | Test accuracy of the checkpoint chosen on validation data. |
| Seed | The random start of one training run. Results are given as mean ± standard deviation over seeds. |
| Teacher / student | Large pretrained network used only in training / the small AgriVision-L5 that is deployed. |
| 0-teacher control | The RO2 student trained with true labels only, under exactly the RO2 rules. The fair RO2 baseline. |

**How it runs.** Every training run saves its result. When a result file already exists, the notebook reads it
instead of training again, so the outputs below are the saved results of the runs made on this machine.
RO1 results are in `CitriDistill/results/ro1_baseline/local_v3/`, RO2 results in
`CitriDistill/results/ro2_kd/v3_paper_protocol/`.
"""))
F.append(md("SUMMARY_PLACEHOLDER"))

F.append(md("""# Part A. Data and model (shared by RO1 and RO2)

## A0. Setup

**What this cell does:** imports the libraries, sets the folders and fixes all settings. These are the base paper's
training settings (Table 7): 150 epochs, batch 15, Adam with learning rate 0.001, no early stopping, 'valid' padding.
RO1 uses 5 seeds on the field data and 2 on the public data. The paper's own numbers are stored in `PAPER` for comparison."""))
setup = (lines3(1, 17) + "\nimport platform\npd.set_option('display.width', 200)\n\n"
         "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "DRIVE_ROOT = Path(os.environ.get('CITRI_ROOT', PROJECT_ROOT / 'CitriDistill'))\n" + lines3(26, 78))
setup = setup.replace('RUN_TAG = "v3_paper_protocol"            # new folders, so nothing from v2 (CLAHE, same-padding) is reused',
                      f'RUN_TAG = "{"local_dryrun" if QUICK else "local_v3"}"   # RO1 output folder for the runs on this machine')
setup = setup.replace("QUICK_RUN = False            # True", f"QUICK_RUN = {QUICK}            # True")
assert "local_" in setup and f"QUICK_RUN = {QUICK}" in setup
F.append(code(setup))

F.append(md("""## A1. Load the images and split them

**What this cell does:** reads every image, resizes it to 256 x 256 and keeps it as 0-255 integers. Files are sorted
first, so the split is identical every time. Field data: the base paper's exact per-class counts (Table 5),
128 / 27 / 30. Public data: stratified 70 / 15 / 15. The split is made **before** augmentation, so no test image
or copy of it can reach training. It prints the class counts of every split."""))
F.append(code(lines3(80, 135)))
F.append(md("""## A2. Near-duplicate check (report only)

**What this cell does:** gives each image a small fingerprint (dHash) and counts validation and test images that have
an almost identical image in the training split (fingerprints differ in at most 4 of 64 bits). It shows up to four
such pairs. Nothing is removed; the count tells us how optimistic test accuracy may be."""))
F.append(code(lines3(137, 165)))
F.append(md("""## A3. Class balance check

**What this cell does:** compares the largest and smallest class in each training split. If the ratio is above 1.5
the data is called imbalanced, and macro-F1 and per-class recall must be reported next to accuracy."""))
F.append(code(lines3(167, 185)))
F.append(md("""## A4. Augmentation (training split only)

**What this cell does:** makes extra training images with the base paper's settings (rotation up to 40 degrees,
shift 20 %, shear 0.2, zoom 0.8 to 1.2, horizontal flip, border repeated). Field: x9 (128 -> 1,152).
Public: x2 (1,205 -> 2,410). The last part shows one image and five augmented versions of it."""))
F.append(code(lines3(187, 235)))
F.append(md("""## A5. Batch feeder

**What this cell does:** gives the model batches of 15 images straight from memory and reshuffles them every epoch.
It can also carry several targets at once, which RO2 needs."""))
F.append(code(lines3(237, 263)))
F.append(md("""## A6. AgriVision-L5 and its size

**What this cell does:** builds AgriVision-L5 (5 blocks of convolution, batch-norm, ReLU, max-pool and dropout with
64/128/64/64/32 filters, then global average pooling and softmax) and checks it against the paper: parameters,
trainable size (paper 803.39 KB) and FLOPs, for 'valid' and 'same' padding. Only 'valid' matches the paper's FLOPs."""))
F.append(code(lines3(265, 315)))

F.append(md("""# Part B. RO1: AgriVision-L5 baseline, paper protocol versus strict protocol

## B1. Training function

**What this cell does:** trains one AgriVision-L5 for 150 epochs with one seed. During training it keeps the
weights of the epoch with the best **validation accuracy** (checkpoint) and, at the end, the final-epoch weights.
It then predicts the validation and test images with both, and saves everything (history, predictions, metrics)
to a JSON file, so a finished run is never trained again. `EveryN` prints progress every 10 epochs."""))
F.append(code(lines3(317, 369)))
F.append(md("""## B2. Run RO1 (field: 5 seeds, public: 2 seeds)

**What this cell does:** runs the function above for every seed. After each run it prints validation accuracy at the
final and the best epoch (paper protocol), test accuracy at the final epoch and at the best-validation checkpoint
(strict protocol), and the generalisation gap (training minus validation accuracy at the final epoch)."""))
F.append(code(lines3(371, 381)))
F.append(md("""## B3. RO1 results per run, and mean / std over seeds

**What this cell does:** puts every run in one table (also saved as `ro1_runs.csv`) and prints the mean and standard
deviation over seeds for each column."""))
F.append(code(lines3(383, 401)))
F.append(md("""## B4. Training curves

**What this cell does:** plots training (solid) and validation (dashed) accuracy and loss for every seed, with the
paper's reported accuracy as a dotted line. On the field data the validation curve jumps a lot because one
validation image is 3.7 points."""))
F.append(code(lines3(403, 415)))
F.append(md("""## B5. Confusion matrices and classification reports

**What this cell does:** adds up the predictions of all seeds. Left: validation set at the final epoch (as in the
paper's Fig. 4c). Right: test set at the best-validation checkpoint (strict). Rows are true classes, columns are
predictions. It then prints the per-class report of the median seed, to compare with the paper's Table 8."""))
F.append(code(lines3(417, 436)))
F.append(md("""## B6. Reproduction fidelity table

**What this cell does:** puts each paper number next to our mean ± std [min to max] over seeds, and says whether the
paper's number falls inside our seed range. Saved as `ro1_fidelity.csv`."""))
F.append(code(lines3(438, 470)))
F.append(md("""## B7. How much is luck? (bootstrap)

**What this cell does:** resamples the validation and test images 2,000 times for each run and reports the average 95 %
interval. A wide interval means a single run's accuracy can move a lot just by which images happen to be in the set."""))
F.append(code(lines3(472, 483)))
F.append(md("""## B8. Leakage diagnostic: augmenting before splitting (field data, one run)

**What this cell does:** repeats the wrong order that the paper's Discussion describes: augment all 185 field images
first, then split. It counts how many validation images have an augmented copy of the same photo in training,
trains one model (seed 1) and compares its validation accuracy with the leak-free runs above."""))
F.append(code(lines3(485, 510)))

F.append(md("""# Part C. RO2 (Experiment 1): multi-teacher knowledge distillation

**Setup.** Same split and same augmented training set as RO1, so any difference comes from distillation only.
The student is AgriVision-L5 with two training-only outputs that are removed after training, so the deployed student
has exactly 206,372 parameters. Teachers: InceptionV3, MobileNetV2, VGG16 (ImageNet weights, fine-tuned here).
All 8 teacher combinations x 3 seeds (7, 21, 99) x 2 datasets = 48 student runs.

**Rule used by every RO2 run, including the 0-teacher control:** early stopping on validation classification loss
(patience 40, at most 150 epochs), keeping the best-validation-loss weights. This rule differs from RO1 (best
validation accuracy, 150 epochs), so **RO2 students are compared with the RO2 0-teacher control only, not with the
RO1 numbers above.**

**What this cell does:** points RO2 to its own result folder (the Experiment 1 runs made on this GPU) and the
teacher weights saved there."""))
F.append(code('RO2_TAG = "v3_paper_protocol"   # RO2 Experiment 1 output folder\nRO2_QUICK = False               '
              '# RO2 always reads the saved Experiment 1 runs\nGPUS = tf.config.list_physical_devices("GPU")\n'
              'print("RO2 results from:", DRIVE_ROOT / "results" / "ro2_kd" / RO2_TAG)'))
sec = {"6": "C1", "7": "C2", "8": "C3", "9": "C4", "10": "C5"}
for cell in C[RO2_START:]:
    s = cell.source.replace("QUICK_RUN", "RO2_QUICK").replace("RUN_TAG", "RO2_TAG")
    if cell.cell_type == "markdown":
        s = re.sub(r"^## (\d+)\. ", lambda m: f"## {sec[m.group(1)]}. ", s, flags=re.M)
        s = re.sub(r"^### (\d+)\.(\d+) ", lambda m: f"### {sec[m.group(1)]}.{m.group(2)} ", s, flags=re.M)
        s = s.replace("## Appendix: self-tests", "# Appendix: self-tests")
        new = md(s)
    else:
        new = code(s)
    F.append(new)
save(F, execute=False)
