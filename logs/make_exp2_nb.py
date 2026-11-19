"""Build and execute notebooks/exp2_ro2_same_checkpoint.ipynb from notebooks/ro2_run_v4.py (the code that ran).
Saved runs are read from runs_<source>.json; nothing is retrained unless a run is missing.
    ~/citri_env/bin/python logs/make_exp2_nb.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "notebooks" / "ro2_run_v4.py").read_text().split("\n")
RES = ROOT / "CitriDistill/results/ro2_kd/v4_same_checkpoint"
OUT = ROOT / "notebooks" / "exp2_ro2_same_checkpoint.ipynb"


def lines(a, b):
    return "\n".join(SRC[a - 1:b]).rstrip()


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

# ---------------- summary numbers, read from the result files ----------------
dec = {s: pd.read_csv(RES / f"decision_{s}.csv").set_index("checkpoint") for s in ("primary", "secondary")}
abl = {s: pd.read_csv(RES / f"ablation_{s}.csv") for s in ("primary", "secondary")}


def cell(s, c):
    d = dec[s].loc[c]
    verdict = (f"**{'met' if d.gain_gt_sd else 'not met'}**" if c != "final"
               else f"gain > sd: {'yes' if d.gain_gt_sd else 'no'}")
    return (f"{d.baseline_mean:.2f} ± {d.baseline_sd:.2f} → {d.student_mean:.2f} ± {d.student_sd:.2f} "
            f"({d.gain_points:+.2f} vs sd {d.larger_sd_points:.2f}: {verdict})")


def rec(s, c, k, cls):
    a = abl[s]; r = a[(a.checkpoint == c) & (a.k == k)].iloc[0]
    return r[f"recall_{cls}"]


rule_ok = all(bool(dec[s].loc[c].gain_gt_sd) for s in dec for c in ("best_val_loss", "best_val_acc"))
summary = f"""## Summary of results

Test set, mean ± sample standard deviation over seeds. Field: 5 seeds (7, 21, 99, 123, 456), 30 test images, so
**one image = 3.3 points**. Public: 3 seeds (7, 21, 99), 259 test images.
Cells read: 0-teacher control → 3-teacher student (gain vs the larger seed sd).

| Checkpoint | Field (primary) | Public (secondary) |
|---|---|---|
| Best validation loss | {cell('primary', 'best_val_loss')} | {cell('secondary', 'best_val_loss')} |
| Best validation accuracy | {cell('primary', 'best_val_acc')} | {cell('secondary', 'best_val_acc')} |
| Final epoch (not part of the rule) | {cell('primary', 'final')} | {cell('secondary', 'final')} |

| Per-class test recall (mean over seeds), control → student | Best validation loss | Best validation accuracy |
|---|---|---|
| Field Canker | {rec('primary','best_val_loss',0,'canker'):.2f} → {rec('primary','best_val_loss',3,'canker'):.2f} | {rec('primary','best_val_acc',0,'canker'):.2f} → {rec('primary','best_val_acc',3,'canker'):.2f} |
| Field Dieback | {rec('primary','best_val_loss',0,'dieback'):.2f} → {rec('primary','best_val_loss',3,'dieback'):.2f} | {rec('primary','best_val_acc',0,'dieback'):.2f} → {rec('primary','best_val_acc',3,'dieback'):.2f} |
| Public Canker | {rec('secondary','best_val_loss',0,'canker'):.2f} → {rec('secondary','best_val_loss',3,'canker'):.2f} | {rec('secondary','best_val_acc',0,'canker'):.2f} → {rec('secondary','best_val_acc',3,'canker'):.2f} |

**Findings**

* **Decision rule (fixed before the run): {'met' if rule_ok else 'not met'}.** It needs a gain larger than the seed
  spread on both datasets under both checkpoint rules. On the public data it is met under both. On the field data
  the student's mean is higher under both, but the gain is smaller than the seed spread, so it is not a reliable
  improvement on 30 test images.
* With every run trained for the same 150 epochs, the public-data gain remains, so it does not come from the control
  stopping earlier (the concern raised by Experiment 1).
* Field Canker recall does not improve. Field Dieback recall rises by about 0.12 (5 test images per seed, so about
  3 more correct out of 25 pooled predictions).
* At the final epoch (not part of the rule) the field control falls to {dec['primary'].loc['final'].baseline_mean:.2f} %
  with a large spread, while the 3-teacher student stays at {dec['primary'].loc['final'].student_mean:.2f} %
  (section 10.4 shows the curves). This was not a pre-defined test, so it is an observation only.
* Teachers are the Experiment 1 teachers, unchanged. The deployed student has 206,372 parameters, identical to AgriVision-L5.
"""

C = []
C.append(md(r"""Abdul Hadi i257817

# Experiment 2: Multi-teacher knowledge distillation with one checkpoint rule for every run (RO2, v4)

**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026 (AgriVision-L5).

**Question (RQ2).** Does AgriVision-L5 become more accurate, especially on Canker and Dieback, when it learns from
three large pretrained teachers (InceptionV3, MobileNetV2, VGG16), with exactly the same size and speed?

**What changed from Experiment 1** (loss, temperature, learning rate, batch size, epochs, augmentation, split and
teachers are all unchanged):

| | Experiment 1 | Experiment 2 (this notebook) |
|---|---|---|
| Training length | early stopping on validation loss (patience 40, up to 150 epochs) | every run trains the full 150 epochs |
| Checkpoint scored on test | best validation loss only | best validation loss, best validation accuracy, and final epoch, for every run |
| Seeds | 3 per dataset | field 5 (7, 21, 99, 123, 456), public 3 (7, 21, 99) |
| Saved per run | scores | scores, per-image test predictions, training curves |
| Teachers | fine-tuned | the same Experiment 1 teachers, loaded read-only |

In Experiment 1 the control and the students stopped at different epochs. Here every run gets the same training
length and the same checkpoint rules, so the comparison is like for like.

**Decision rule (fixed before any Experiment 2 result was seen):** the 3-teacher student counts as better only if its
mean test gain is larger than the larger of the two seed standard deviations, on **both** datasets, under **both** the
best-validation-loss and the best-validation-accuracy checkpoint.

| Word | Meaning here |
|---|---|
| Teacher / student | Large pretrained network used only in training / AgriVision-L5, the only model that is deployed. |
| 0-teacher control | The same student and training, with the true labels only. The fair baseline. |
| Checkpoint | The saved weights of one epoch. Chosen with validation data only, never with test data. |
| Seed | The random start of one run. The spread over seeds shows how much of a result is luck. |
"""))
C.append(md(summary + r"""
**How this notebook runs.** This is the code of `notebooks/ro2_run_v4.py`, which trained all 64 runs on the lab machine
(NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0, Keras 3.13.2) on 18 to 19 Nov 2026. When executed, teachers are
loaded and re-scored, and student runs already in `runs_<source>.json` are read from that file, so the outputs below
are the saved results and a full re-execution takes minutes.
"""))

C.append(md("""## 0. Setup

**What this cell does:** imports the libraries, sets the folders and fixes the training settings (150 epochs, batch 15,
learning rate 0.001, 'valid' padding, the paper's augmentation). They are the same as RO1 and Experiment 1."""))
C.append(code("import os, json, time, math, itertools, platform\nfrom pathlib import Path\n\n"
              'os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")\n' + lines(43, 51) +
              "\nimport matplotlib.pyplot as plt\npd.set_option('display.precision', 4); pd.set_option('display.width', 200)\n\n"
              "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n" + lines(57, 62) +
              '\n\nRUN_TAG = "v4_same_checkpoint"     # Experiment 2 output folder\nQUICK_RUN = False\n\n' + lines(68, 88)))

C.append(md("""## 1. Load the images and split them

**What this cell does:** defines how images are read (256 x 256, kept as 0-255 integers) and split. Files are sorted
first, so the split is identical to RO1 and Experiment 1. Field: the base paper's exact per-class counts; public:
stratified 70 / 15 / 15. The split is made before augmentation."""))
C.append(code(lines(92, 127)))
C.append(md("**What this cell does:** loads both datasets, splits them with seed 7, checks that no image is in two splits, and prints the counts per class."))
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

C.append(md("""## 2. Near-duplicate check (report only)

**What this cell does:** counts validation and test images that have an almost identical image in the training split
(dHash fingerprints differing in at most 4 bits). Nothing is removed."""))
C.append(code(lines(131, 142) + r'''


for name, s in sources.items():
    H = {sp: np.stack([dhash(im) for im in s["X_" + sp]]) for sp in ["train", "val", "test"]}
    for sp in ["val", "test"]:
        D = hamming_matrix(H[sp], H["train"])
        hits = np.where(D.min(axis=1) <= NEAR_DUP_HAMMING)[0]
        print(f"{name}: {len(hits)}/{len(s['y_' + sp])} {sp} images have a near-duplicate in train")'''))

C.append(md("""## 3. Augmentation (training split only)

**What this cell does:** makes extra training images with the base paper's settings (rotation up to 40 degrees, shift
20 %, shear 0.2, zoom 0.8 to 1.2, horizontal flip). Field x9, public x2. Validation and test images are never changed."""))
C.append(code(lines(145, 179) + r'''


for name, s in sources.items():
    s["X_train_aug"], s["y_train_aug"], s["src_train_aug"] = augment_offline(
        s["X_train"], s["y_train"], AUG_MULT[name], seed=SPLIT_SEED)
    print(f"{name}: x{AUG_MULT[name]}  {len(s['y_train'])} -> {len(s['y_train_aug'])}"
          f"  RAM={s['X_train_aug'].nbytes / 2**20:.0f} MB")'''))

C.append(md("""## 4. Batch feeder

**What this cell does:** hands batches of 15 images to the model from memory, reshuffled every epoch. It can carry
several targets at once (true label, teacher probabilities, teacher features)."""))
C.append(code(lines(182, 211)))

C.append(md("""## 5. AgriVision-L5 and size helpers

**What this cell does:** builds AgriVision-L5 (5 blocks: convolution, batch-norm, ReLU, max-pool, dropout; filters
64/128/64/64/32; then average pooling and softmax), defines the size and FLOPs helpers, and checks the 206,372 parameters."""))
C.append(code(lines(214, 252) + r'''


m = build_agrivision_l5(num_classes=4)
print(f"AgriVision-L5 (4 classes): {m.count_params():,} parameters, {trainable_kb(m):.2f} KB trainable")
assert m.count_params() == 206_372
del m; keras.backend.clear_session()'''))

C.append(md("""## 6. Teachers and distillation settings

**What this cell does:** lists the teachers and the fixed distillation settings (`TEMP = 4`, `ALPHA = 0.5`,
`GAMMA = 1`, not tuned), the seeds per dataset, the three checkpoints scored for every run, and the 8 teacher
combinations. `EXP1_TEACHER_DIR` points to the Experiment 1 teacher weights, which are only read."""))
C.append(code(lines(256, 282) + r'''

print(f"seeds: {KD_SEEDS}; checkpoints: {CKPTS}; {RO2_EPOCHS} epochs, no early stopping")
for t in SUBSETS:
    print("  ", " + ".join(t) if t else "none (0-teacher control)")'''))
C.append(md("""**What this cell does:** builds a teacher (pretrained backbone, average pooling, dropout, new output layer).
`train_teacher` loads the Experiment 1 weights when they exist (they do), so the teachers are exactly those of
Experiment 1. `teacher_outputs` gives a teacher's class scores and image features, the student's extra targets."""))
C.append(code(lines(285, 328)))
C.append(md("**What this cell does:** measures parameters, size, FLOPs and the median CPU time for one image on this machine (5 warm-up runs, 30 timed runs)."))
C.append(code(lines(331, 346)))

C.append(md("""## 7. The student, the loss and the checkpoint rule

**What this cell does:** builds the student: AgriVision-L5 plus two training-only outputs (softened probabilities and
image features) that are removed after training. `fuse_teacher_targets` averages the chosen teachers' softened
probabilities with equal weight and joins their unit-length features.

Loss = (1 - ALPHA) x cross-entropy + ALPHA x TEMP² x KL-divergence + GAMMA x mean-squared feature error."""))
C.append(code(lines(348, 375)))
C.append(md("""**What this cell does:** this is the change of Experiment 2. `CheckpointTracker` watches every epoch and keeps the
weights of (a) the epoch with the lowest validation classification loss and (b) the first epoch with the highest
validation accuracy. There is **no early stopping**: every run, control or student, trains 150 epochs. `run_student`
returns the three checkpoints (best loss, best accuracy, final) and the training curves."""))
C.append(code(lines(377, 429)))
C.append(md("**What this cell does:** `score` gives test accuracy, macro-F1, per-class recall, the confusion matrix and the prediction for every test image. `sd1` is the sample standard deviation."))
C.append(code(lines(431, 448)))

C.append(md("""## 8. Teacher results

**What this cell does:** loads the three teachers for each dataset and scores them on validation and test images.
Their scores must equal Experiment 1 (same weights). Teacher outputs are computed only if a student run is missing."""))
C.append(code(r'''RO2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
saved_runs = {n: (json.loads((RO2_RESULTS_DIR / f"runs_{n}.json").read_text())
                  if (RO2_RESULTS_DIR / f"runs_{n}.json").exists() else []) for n in sources}
ro2, rows = {}, []
for name, s in sources.items():
    input_shape = s["X_train"].shape[1:]
    rec = {"teacher_scores": {}, "teacher_eff": {}, "outs_tr": {}, "outs_va": {}}
    done = {(r["teachers"], r["seed"]) for r in saved_runs[name]}
    missing = any(("+".join(t), sd) not in done for t in SUBSETS if t for sd in KD_SEEDS[name])
    for tname in TEACHER_NAMES:
        tm, _ = train_teacher(tname, s, name)
        te = score(tm, s["X_test"], s["y_test"], s["class_names"])
        va = score(tm, s["X_val"], s["y_val"], s["class_names"])
        rec["teacher_scores"][tname] = te
        rec["teacher_eff"][tname] = efficiency(tm, input_shape)
        if missing:
            rec["outs_tr"][tname] = teacher_outputs(tm, s["X_train_aug"])
            rec["outs_va"][tname] = teacher_outputs(tm, s["X_val"])
        rows.append({"source": name, "teacher": tname, "val acc": va["acc"], "test acc": te["acc"],
                     "test macro-F1": te["macro_f1"], **{f"recall {c}": v for c, v in te["recall"].items()},
                     "params": rec["teacher_eff"][tname]["params"]})
        del tm; keras.backend.clear_session()
    rec["student_eff"] = efficiency(build_agrivision_l5(input_shape, len(s["class_names"])), input_shape)
    keras.backend.clear_session()
    ro2[name] = rec
pd.DataFrame(rows)'''))

C.append(md("""## 9. Student runs: 8 teacher combinations x seeds x 2 datasets (64 runs)

**What this cell does:** goes through every teacher combination and seed. A run already in `runs_<source>.json` is read
and printed; a missing run would be trained here and added to the file. Each line shows the epoch and test accuracy of
the three checkpoints."""))
C.append(code(r'''for name, s in sources.items():
    rec = ro2[name]; input_shape = s["X_train"].shape[1:]
    runs_file = RO2_RESULTS_DIR / f"runs_{name}.json"
    rec["runs"] = list(saved_runs[name])
    print(f"=== {name} ===")
    for teachers in SUBSETS:
        label = "+".join(teachers) if teachers else "none (baseline)"
        for seed in KD_SEEDS[name]:
            old = [r for r in rec["runs"] if r["teachers"] == label and r["seed"] == seed]
            if old:
                r, src = old[0], "saved"
            else:
                t0 = time.time()
                train_m, student, curves, ckpts = run_student(s, rec["outs_tr"], rec["outs_va"], teachers, seed, input_shape)
                res = {}
                for c in CKPTS:
                    ep, w = ckpts[c]; train_m.set_weights(w)
                    te = jsonable(score(student, s["X_test"], s["y_test"], s["class_names"]))
                    va = score(student, s["X_val"], s["y_val"], s["class_names"])
                    res[c] = {"epoch": ep, "val_acc": va["acc"], "test_acc": te["acc"], "test_macro_f1": te["macro_f1"],
                              "test_recall": te["recall"], "cm": te["cm"], "test_pred": te["pred"]}
                r = {"teachers": label, "k": len(teachers), "seed": seed, "epochs_run": ckpts["final"][0],
                     "train_sec": time.time() - t0, "ckpt": res, "curves": curves}
                rec["runs"].append(r); src = "trained now"
                runs_file.write_text(json.dumps(rec["runs"]))
                del student, train_m; keras.backend.clear_session()
            msg = " | ".join(f"{c}: ep{r['ckpt'][c]['epoch']:3d} test={r['ckpt'][c]['test_acc']:.3f}" for c in CKPTS)
            print(f"  [{label:30s}] seed={seed:3d} | {msg} [{r['train_sec'] / 60:4.1f} min] ({src})")'''))

C.append(md("""## 10. Results

### 10.1 The decision rule

**What this cell does:** compares the 3-teacher student with the 0-teacher control at each checkpoint, on each
dataset, and applies the rule fixed before the run (gain larger than the larger seed sd, both datasets, both the
best-loss and best-accuracy checkpoints). Tables are also saved in `results/ro2_kd/v4_same_checkpoint/exp2_notebook/`."""))
C.append(code(r'''OUT_DIR = RO2_RESULTS_DIR / "exp2_notebook"; OUT_DIR.mkdir(exist_ok=True)
pm = lambda x: f"{100 * np.mean(x):.2f} ± {100 * sd1(x):.2f}"
df = pd.DataFrame([{"source": n, "teachers": r["teachers"], "k": r["k"], "seed": r["seed"], "checkpoint": c,
                    "epoch": r["ckpt"][c]["epoch"], "val_acc": r["ckpt"][c]["val_acc"], "test_acc": r["ckpt"][c]["test_acc"],
                    "test_macro_f1": r["ckpt"][c]["test_macro_f1"], "train_min": r["train_sec"] / 60,
                    **{f"recall {k}": v for k, v in r["ckpt"][c]["test_recall"].items()}}
                   for n in ro2 for r in ro2[n]["runs"] for c in CKPTS])
df.to_csv(OUT_DIR / "all_runs.csv", index=False)
dec = []
for name in ro2:
    for c in CKPTS:
        g = df[(df.source == name) & (df.checkpoint == c)]; b, st = g[g.k == 0].test_acc, g[g.k == 3].test_acc
        gain, spread = 100 * (st.mean() - b.mean()), 100 * max(sd1(b), sd1(st))
        dec.append({"source": name, "checkpoint": c, "seeds": len(b), "test images": len(sources[name]["y_test"]),
                    "0-teacher control %": pm(b), "3-teacher student %": pm(st), "gain (points)": round(gain, 2),
                    "larger sd (points)": round(spread, 2), "gain > sd": gain > spread,
                    "in rule": c != "final"})
dec = pd.DataFrame(dec); dec.to_csv(OUT_DIR / "decision.csv", index=False); display(dec)
print("Decision rule met (both datasets, best_val_loss and best_val_acc):", bool(dec[dec["in rule"]]["gain > sd"].all()))'''))

C.append(md("""### 10.2 All teacher combinations

**What this cell does:** mean ± sd of test accuracy for every teacher combination, one column per checkpoint, and a
plot (one dot per seed, black square = mean ± sd, dashed line = control mean) for the two checkpoints in the rule."""))
C.append(code(r'''abl = (df.groupby(["source", "k", "teachers", "checkpoint"], sort=False)["test_acc"].apply(pm)
         .unstack("checkpoint")[list(CKPTS)].reset_index())
abl.to_csv(OUT_DIR / "ablation.csv", index=False); display(abl)

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for row, name in enumerate(ro2):
    for col, c in enumerate(CKPTS[:2]):
        ax = axes[row, col]; g = df[(df.source == name) & (df.checkpoint == c)]; order = list(dict.fromkeys(g.teachers))
        for i, t in enumerate(order):
            y = 100 * g[g.teachers == t].test_acc.values
            ax.scatter(np.full(len(y), i), y, color="tab:blue", alpha=.5)
            ax.errorbar(i, y.mean(), yerr=sd1(y), fmt="s", color="k", capsize=4)
        ax.axhline(100 * g[g.k == 0].test_acc.mean(), ls="--", color="gray")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([o.replace("none (baseline)", "none").replace("+", "+\n") for o in order], fontsize=7)
        ax.set_ylabel("test accuracy (%)"); ax.set_title(f"{name}, checkpoint: {c}")
plt.tight_layout(); plt.savefig(OUT_DIR / "ablation.png", dpi=150); plt.show()'''))

C.append(md("""### 10.3 Per-class test recall

**What this cell does:** for each class, the share of test images found by the control and by the 3-teacher student
(mean over seeds) at the two rule checkpoints, and by each teacher. Field test images per class: blackspot 10,
canker 11, dieback 5, healthy 4."""))
C.append(code(r'''for name in ro2:
    cn = sources[name]["class_names"]; rc = [f"recall {c}" for c in cn]; t = pd.DataFrame(index=cn)
    for c in CKPTS[:2]:
        g = df[(df.source == name) & (df.checkpoint == c)]
        t[f"control ({c})"] = g[g.k == 0][rc].mean().values
        t[f"student ({c})"] = g[g.k == 3][rc].mean().values
    for tn in TEACHER_NAMES:
        t[tn] = [ro2[name]["teacher_scores"][tn]["recall"][c] for c in cn]
    t["test images"] = [int((sources[name]["y_test"] == i).sum()) for i in range(len(cn))]
    t.round(3).to_csv(OUT_DIR / f"per_class_recall_{name}.csv"); print(f"--- {name}"); display(t.round(3))'''))

C.append(md("""### 10.4 Training curves: control versus 3-teacher student

**What this cell does:** plots validation accuracy per epoch, averaged over seeds (shaded = ± sd), for the control and
the 3-teacher student. It shows how stable each is late in training, which explains the final-epoch row of 10.1."""))
C.append(code(r'''fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, name in zip(axes, ro2):
    for k, lab, col in ((0, "0-teacher control", "tab:gray"), (3, "3-teacher student", "tab:blue")):
        V = 100 * np.array([r["curves"]["val_acc"] for r in ro2[name]["runs"] if r["k"] == k])
        ep = np.arange(1, V.shape[1] + 1); mu, sdv = V.mean(0), V.std(0, ddof=1)
        ax.plot(ep, mu, color=col, label=lab); ax.fill_between(ep, mu - sdv, mu + sdv, color=col, alpha=.2)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy (%)"); ax.set_title(f"{name}: validation accuracy, mean ± sd over seeds")
    ax.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "curves.png", dpi=150); plt.show()'''))

C.append(md("""### 10.5 Per-image comparison (descriptive)

**What this cell does:** uses the saved prediction for every test image. For each seed it counts images the student
gets right and the control gets wrong, and the reverse, then adds the seeds together. It is descriptive only: seeds
share the same test images, so the counts are not independent and no p-value is given."""))
C.append(code(r'''rows = []
for name in ro2:
    y = np.asarray(json.loads((RO2_RESULTS_DIR / f"test_labels_{name}.json").read_text())["y_test"])
    assert np.array_equal(y, sources[name]["y_test"])
    for c in CKPTS[:2]:
        only_s = only_b = 0
        for sd_ in KD_SEEDS[name]:
            b = np.asarray([r for r in ro2[name]["runs"] if r["k"] == 0 and r["seed"] == sd_][0]["ckpt"][c]["test_pred"])
            st = np.asarray([r for r in ro2[name]["runs"] if r["k"] == 3 and r["seed"] == sd_][0]["ckpt"][c]["test_pred"])
            only_s += int(((st == y) & (b != y)).sum()); only_b += int(((b == y) & (st != y)).sum())
        rows.append({"source": name, "checkpoint": c, "seeds": len(KD_SEEDS[name]),
                     "student right, control wrong": only_s, "control right, student wrong": only_b})
pd.DataFrame(rows)'''))

C.append(md("""### 10.6 Confusion matrices (test set, all seeds added, best-validation-loss checkpoint)

**What this cell does:** rows are the true class, columns the prediction; the diagonal counts correct answers."""))
C.append(code(r'''for name in ro2:
    cn = sources[name]["class_names"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, k, title in zip(axes, (0, 3), ("0-teacher control", "3-teacher student")):
        cm = sum(np.asarray(r["ckpt"]["best_val_loss"]["cm"]) for r in ro2[name]["runs"] if r["k"] == k)
        ax.imshow(cm, cmap="Blues")
        for i in range(len(cn)):
            for j in range(len(cn)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(len(cn))); ax.set_xticklabels(cn, rotation=30); ax.set_yticks(range(len(cn))); ax.set_yticklabels(cn)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{name}: {title}")
    plt.tight_layout(); plt.savefig(OUT_DIR / f"confusion_{name}.png", dpi=150); plt.show()'''))

C.append(md("""### 10.7 Size, FLOPs and CPU time

**What this cell does:** compares the deployed student with the teachers. CPU time is measured again on each
execution, so it changes a little between runs; it is only comparable within this table."""))
C.append(code(r'''eff = pd.DataFrame([{"source": n, "model": "AgriVision-L5 / KD student (deployed)", **ro2[n]["student_eff"]} for n in ro2] +
                   [{"source": n, "model": t, **e} for n in ro2 for t, e in ro2[n]["teacher_eff"].items()])
eff["size MB"] = (eff.size_kb / 1024).round(2); eff["GFLOPs"] = (eff.flops / 1e9).round(2); eff["CPU ms"] = eff.cpu_ms.round(1)
eff = eff[["source", "model", "params", "size MB", "GFLOPs", "CPU ms"]]; eff.to_csv(OUT_DIR / "efficiency.csv", index=False)
assert (eff[eff.model.str.contains("student")].params == 206_372).all()
print("Deployed student has 206,372 parameters on both datasets: True"); eff'''))

C.append(md("""### 10.8 Training time (lab machine, NVIDIA RTX 4000 Ada Generation)

**What this cell does:** summarises the recorded time per student run."""))
C.append(code(r'''t = df[df.checkpoint == "final"].groupby("source").train_min
pd.DataFrame({"runs": t.size(), "mean min": t.mean(), "min min": t.min(), "max min": t.max(), "total hours": t.sum() / 60}).round(1)'''))

C.append(md("""## Appendix: self-tests

**What this cell does:** checks without real data: architecture size, repeatable augmentation, the Table-5 split,
the feeder, that the deployed student has the baseline's size, the fused targets, the temperature, the 8 teacher
combinations, a tiny end-to-end distillation run that tracks all three checkpoints, and the checkpoint rule itself
(lowest loss; first highest accuracy)."""))
C.append(code(lines(451, 515) + "\n\n\nself_tests()"))

nb = nbf.v4.new_notebook(cells=C)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
NOISE = ("WARNING:tensorflow", "Instructions for updating", "This API was designed for TensorFlow v1")
for c in nb.cells:
    if c.cell_type == "code":
        c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
        for o in c.outputs:
            if o.output_type == "stream":
                o.text = "\n".join(l for l in o.text.split("\n") if not l.startswith(NOISE))
        c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and not o.text.strip())]
nbf.write(nb, OUT)
print("wrote", OUT)
