"""Build and execute notebooks/exp3_ro2_weighted_fusion.ipynb from notebooks/ro2_run_v5.py (the code that ran).
Saved runs are read from runs_<source>.json; nothing is retrained unless a run is missing.
    ~/citri_env/bin/python logs/make_exp3_nb.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "notebooks" / "ro2_run_v5.py").read_text().split("\n")
RES = ROOT / "CitriDistill/results/ro2_kd/v5_weighted_fusion"
OUT = ROOT / "notebooks" / "exp3_ro2_weighted_fusion.ipynb"


def lines(a, b):
    return "\n".join(SRC[a - 1:b]).rstrip()


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

# ---------------- summary numbers, read from the result files ----------------
dec = {s: pd.read_csv(RES / f"decision_{s}.csv") for s in ("primary", "secondary")}
sup = {s: pd.read_csv(RES / f"setups_{s}.csv") for s in ("primary", "secondary")}
wts = {s: json.loads((RES / f"teacher_weights_{s}.json").read_text()) for s in ("primary", "secondary")}


def d(s, c, ref, cand):
    return dec[s][(dec[s].checkpoint == c) & (dec[s].reference == ref) & (dec[s].candidate == cand)].iloc[0]


def acc(s, c, setup):
    r = sup[s][(sup[s].checkpoint == c) & (sup[s].setup == setup)].iloc[0]
    return f"{100 * r.acc_mean:.2f} ± {100 * r.acc_sd:.2f}"


def rec(s, c, setup, cls):
    return sup[s][(sup[s].checkpoint == c) & (sup[s].setup == setup)].iloc[0][f"recall_{cls}"]


def g(s, c, ref, cand):
    x = d(s, c, ref, cand)
    return f"{x.gain_points:+.2f} vs {x.larger_sd_points:.2f}: {'yes' if x.gain_gt_sd else 'no'}"


RULE = [(s, c, f) for s in dec for c in ("best_val_loss", "best_val_acc") for f in ("val_global", "conf_per_image")]
passed = {f: all(bool(d(s, c, "equal", f).gain_gt_sd) for s, c, ff in RULE if ff == f) for f in ("val_global", "conf_per_image")}
wp = wts["primary"]["val_global"]; wpc = wts["primary"]["conf_per_image_mean_by_class"]["canker"]
summary = f"""## Summary of results

Test set, mean ± sample standard deviation over seeds. Field: 5 seeds (7, 21, 99, 123, 456), 30 test images, so
**one image = 3.3 points**. Public: 3 seeds (7, 21, 99), 259 test images. All four setups were trained in the same job.

**Test accuracy (%)**

| Setup | Field, best val loss | Field, best val acc | Public, best val loss | Public, best val acc |
|---|---|---|---|---|
| 0-teacher control | {acc('primary','best_val_loss','control')} | {acc('primary','best_val_acc','control')} | {acc('secondary','best_val_loss','control')} | {acc('secondary','best_val_acc','control')} |
| Equal weights (Experiment 2 targets) | {acc('primary','best_val_loss','equal')} | {acc('primary','best_val_acc','equal')} | {acc('secondary','best_val_loss','equal')} | {acc('secondary','best_val_acc','equal')} |
| Validation-weighted (one weight per teacher) | {acc('primary','best_val_loss','val_global')} | {acc('primary','best_val_acc','val_global')} | {acc('secondary','best_val_loss','val_global')} | {acc('secondary','best_val_acc','val_global')} |
| Per-image confidence-weighted | {acc('primary','best_val_loss','conf_per_image')} | {acc('primary','best_val_acc','conf_per_image')} | {acc('secondary','best_val_loss','conf_per_image')} | {acc('secondary','best_val_acc','conf_per_image')} |

**Decision rule: weighted versus equal weights** (gain in points vs the larger seed sd: larger?)

| Comparison | Field, best val loss | Field, best val acc | Public, best val loss | Public, best val acc |
|---|---|---|---|---|
| Validation-weighted − equal | {g('primary','best_val_loss','equal','val_global')} | {g('primary','best_val_acc','equal','val_global')} | {g('secondary','best_val_loss','equal','val_global')} | {g('secondary','best_val_acc','equal','val_global')} |
| Per-image − equal | {g('primary','best_val_loss','equal','conf_per_image')} | {g('primary','best_val_acc','equal','conf_per_image')} | {g('secondary','best_val_loss','equal','conf_per_image')} | {g('secondary','best_val_acc','equal','conf_per_image')} |

| Field recall (mean over seeds), best val loss | Control | Equal | Validation-weighted | Per-image |
|---|---|---|---|---|
| Canker (11 test images) | {rec('primary','best_val_loss','control','canker'):.2f} | {rec('primary','best_val_loss','equal','canker'):.2f} | {rec('primary','best_val_loss','val_global','canker'):.2f} | {rec('primary','best_val_loss','conf_per_image','canker'):.2f} |
| Dieback (5 test images) | {rec('primary','best_val_loss','control','dieback'):.2f} | {rec('primary','best_val_loss','equal','dieback'):.2f} | {rec('primary','best_val_loss','val_global','dieback'):.2f} | {rec('primary','best_val_loss','conf_per_image','dieback'):.2f} |

**Findings**

* **Decision rule (fixed before the run): not met** by either weighted version
  (validation-weighted: {'met' if passed['val_global'] else 'not met'}; per-image: {'met' if passed['conf_per_image'] else 'not met'}).
  Weighting the teachers did not change accuracy beyond seed noise compared with simple equal weights, on either dataset.
* The weights did move in the expected direction. On the field data the validation-based weights were
  InceptionV3 {wp['InceptionV3']:.2f}, MobileNetV2 {wp['MobileNetV2']:.2f}, VGG16 {wp['VGG16']:.2f}; on canker training images the
  per-image weights were {wpc['InceptionV3']:.2f} / {wpc['MobileNetV2']:.2f} / {wpc['VGG16']:.2f}. So the weak teacher was down-weighted,
  but this did not translate into higher test accuracy or higher Canker recall.
* As in Experiment 2, every 3-teacher setup has a higher mean than the control, and the gain is clearer on the public
  data than on the 30-image field test set.
* The control and the equal-weight setup repeat Experiment 2 with the same code and seeds. Their means differ a little
  from Experiment 2 (field control, best val loss: 82.00 here, 80.00 in Experiment 2) because GPU training is not
  bit-identical between runs. This gives a direct sense of run-to-run noise.
* Teachers are the Experiment 1 teachers, unchanged. The deployed student has 206,372 parameters in every setup.
"""

C = []
C.append(md(r"""Abdul Hadi i257817

# Experiment 3: Weighted teacher fusion for multi-teacher knowledge distillation (RO2, v5)

**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026 (AgriVision-L5).

**Question.** In Experiments 1 and 2 the three teachers were averaged with equal weight, although they are not equally
good (on the field data MobileNetV2 reached 76.7 % test accuracy, InceptionV3 93.3 %). Does the student learn better if
weaker teachers count less?

**What changed from Experiment 2:** only how the teachers are combined. Loss, temperature, learning rate, batch size,
150 epochs, the three checkpoints, augmentation, split, seeds and the teachers themselves are unchanged.

| Setup | How the three teachers are combined |
|---|---|
| 0-teacher control | no teachers, true labels only |
| Equal weights | each teacher 1/3 (exactly the Experiment 2 targets) |
| Validation-weighted | one weight per teacher, from how much probability it gives the correct class on the **validation** images (geometric mean); a weaker teacher gets a smaller weight |
| Per-image confidence-weighted | one weight per teacher **per training image**, proportional to the probability it gives the correct class of that image |

Neither weighting has a setting to tune, and test images are never used to set weights.

**Decision rule (fixed before any Experiment 3 result was seen):** a weighted student counts as better than the
equal-weight student only if its mean test gain over the equal-weight student is larger than the larger of the two seed
standard deviations, on **both** datasets, under **both** the best-validation-loss and the best-validation-accuracy checkpoint.

| Word | Meaning here |
|---|---|
| Teacher / student | Large pretrained network used only in training / AgriVision-L5, the only model that is deployed. |
| 0-teacher control | The same student and training, with the true labels only. |
| Checkpoint | The saved weights of one epoch, chosen with validation data only. |
| Seed | The random start of one run. The spread over seeds shows how much of a result is luck. |
"""))
C.append(md(summary + r"""
**How this notebook runs.** This is the code of `notebooks/ro2_run_v5.py`, which trained all 32 runs on the lab machine
(NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0, Keras 3.13.2) on 19 Nov 2026. When executed, teachers are
loaded and re-scored, and student runs already in `runs_<source>.json` are read from that file, so the outputs below
are the saved results and a full re-execution takes minutes.
"""))

C.append(md("""## 0. Setup

**What this cell does:** imports the libraries, sets the folders and fixes the training settings (150 epochs, batch 15,
learning rate 0.001, 'valid' padding, the paper's augmentation). They are the same as RO1 and Experiment 1."""))
C.append(code("import os, json, time, math, itertools, platform\nfrom pathlib import Path\n\n"
              'os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")\n' + lines(47, 55) +
              "\nimport matplotlib.pyplot as plt\npd.set_option('display.precision', 4); pd.set_option('display.width', 200)\n\n"
              "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n" + lines(61, 65) +
              '\n\nRUN_TAG = "v5_weighted_fusion"     # Experiment 3 output folder\nQUICK_RUN = False\n\n' + lines(72, 92)))

C.append(md("""## 1. Load the images and split them

**What this cell does:** defines how images are read (256 x 256, kept as 0-255 integers) and split. Files are sorted
first, so the split is identical to RO1 and Experiment 1. Field: the base paper's exact per-class counts; public:
stratified 70 / 15 / 15. The split is made before augmentation."""))
C.append(code(lines(96, 131)))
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
C.append(code(lines(135, 146) + r'''


for name, s in sources.items():
    H = {sp: np.stack([dhash(im) for im in s["X_" + sp]]) for sp in ["train", "val", "test"]}
    for sp in ["val", "test"]:
        D = hamming_matrix(H[sp], H["train"])
        hits = np.where(D.min(axis=1) <= NEAR_DUP_HAMMING)[0]
        print(f"{name}: {len(hits)}/{len(s['y_' + sp])} {sp} images have a near-duplicate in train")'''))

C.append(md("""## 3. Augmentation (training split only)

**What this cell does:** makes extra training images with the base paper's settings (rotation up to 40 degrees, shift
20 %, shear 0.2, zoom 0.8 to 1.2, horizontal flip). Field x9, public x2. Validation and test images are never changed."""))
C.append(code(lines(149, 183) + r'''


for name, s in sources.items():
    s["X_train_aug"], s["y_train_aug"], s["src_train_aug"] = augment_offline(
        s["X_train"], s["y_train"], AUG_MULT[name], seed=SPLIT_SEED)
    print(f"{name}: x{AUG_MULT[name]}  {len(s['y_train'])} -> {len(s['y_train_aug'])}"
          f"  RAM={s['X_train_aug'].nbytes / 2**20:.0f} MB")'''))

C.append(md("""## 4. Batch feeder

**What this cell does:** hands batches of 15 images to the model from memory, reshuffled every epoch. It can carry
several targets at once (true label, teacher probabilities, teacher features)."""))
C.append(code(lines(186, 215)))

C.append(md("""## 5. AgriVision-L5 and size helpers

**What this cell does:** builds AgriVision-L5 (5 blocks: convolution, batch-norm, ReLU, max-pool, dropout; filters
64/128/64/64/32; then average pooling and softmax), defines the size and FLOPs helpers, and checks the 206,372 parameters."""))
C.append(code(lines(218, 256) + r'''


m = build_agrivision_l5(num_classes=4)
print(f"AgriVision-L5 (4 classes): {m.count_params():,} parameters, {trainable_kb(m):.2f} KB trainable")
assert m.count_params() == 206_372
del m; keras.backend.clear_session()'''))

C.append(md("""## 6. Teachers and distillation settings

**What this cell does:** lists the teachers and the fixed distillation settings (`TEMP = 4`, `ALPHA = 0.5`,
`GAMMA = 1`, not tuned), the seeds per dataset and the three checkpoints scored for every run. (`SUBSETS` is kept from Experiment 2 but not used
here: Experiment 3 trains the 4 setups defined in section 7.) `EXP1_TEACHER_DIR` points to the Experiment 1 teacher weights, which are only read."""))
C.append(code(lines(260, 286) + r'''

print(f"seeds: {KD_SEEDS}; checkpoints: {CKPTS}; {RO2_EPOCHS} epochs, no early stopping")'''))
C.append(md("""**What this cell does:** builds a teacher (pretrained backbone, average pooling, dropout, new output layer).
`train_teacher` loads the Experiment 1 weights when they exist (they do), so the teachers are exactly those of
Experiment 1. `teacher_outputs` gives a teacher's class scores and image features, the student's extra targets."""))
C.append(code(lines(289, 332)))
C.append(md("**What this cell does:** measures parameters, size, FLOPs and the median CPU time for one image on this machine (5 warm-up runs, 30 timed runs)."))
C.append(code(lines(335, 350)))

C.append(md("""## 7. The student, the loss and the checkpoint rule

**What this cell does:** builds the student: AgriVision-L5 plus two training-only outputs (softened probabilities and
image features) that are removed after training. `fuse_teacher_targets` averages the chosen teachers' softened
probabilities with equal weight and joins their unit-length features.

Loss = (1 - ALPHA) x cross-entropy + ALPHA x TEMP² x KL-divergence + GAMMA x mean-squared feature error."""))
C.append(code(lines(352, 379)))
C.append(md("""**What this cell does:** this is the change of Experiment 3. `true_class_prob` gives the probability each teacher
assigns to the correct class. `global_val_weights` turns the teachers' validation results into one weight per teacher
(geometric-mean probability of the correct class, normalised to sum to 1). `teacher_weights` returns, for every image,
the weights of the chosen setup: equal (1/3 each), validation-based (the same for all images) or per-image confidence
(proportional to each teacher's probability of that image's correct class). `fuse_weighted` builds the targets:
the weighted sum of the teachers' softened probabilities, and the teachers' unit features scaled by the square root of
their weight, so the joined feature stays unit length. With equal weights this gives exactly the Experiment 2 targets."""))
C.append(code(lines(381, 422)))
C.append(md("""**What this cell does:** this is the change of Experiment 2. `CheckpointTracker` watches every epoch and keeps the
weights of (a) the epoch with the lowest validation classification loss and (b) the first epoch with the highest
validation accuracy. There is **no early stopping**: every run, control or student, trains 150 epochs. `run_student`
returns the three checkpoints (best loss, best accuracy, final) and the training curves."""))
C.append(code(lines(424, 480)))
C.append(md("**What this cell does:** `score` gives test accuracy, macro-F1, per-class recall, the confusion matrix and the prediction for every test image. `sd1` is the sample standard deviation."))
C.append(code(lines(482, 499)))

C.append(md("""## 8. Teacher results and teacher weights

**What this cell does:** loads the three teachers for each dataset (the Experiment 1 weights), scores them on validation
and test images, computes the validation-based weight of each teacher, and the per-image weights averaged over the
training images of each class. Teacher outputs on the training images are needed for the per-image weights."""))
C.append(code(r'''RO2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
saved_runs = {n: (json.loads((RO2_RESULTS_DIR / f"runs_{n}.json").read_text())
                  if (RO2_RESULTS_DIR / f"runs_{n}.json").exists() else []) for n in sources}
ro2, rows, wrows = {}, [], []
all3 = tuple(TEACHER_NAMES)
for name, s in sources.items():
    input_shape = s["X_train"].shape[1:]
    rec = {"teacher_scores": {}, "teacher_eff": {}, "outs_tr": {}, "outs_va": {}}
    for tname in TEACHER_NAMES:
        tm, _ = train_teacher(tname, s, name)
        te = score(tm, s["X_test"], s["y_test"], s["class_names"])
        va = score(tm, s["X_val"], s["y_val"], s["class_names"])
        rec["teacher_scores"][tname] = te
        rec["teacher_eff"][tname] = efficiency(tm, input_shape)
        rec["outs_tr"][tname] = teacher_outputs(tm, s["X_train_aug"])
        rec["outs_va"][tname] = teacher_outputs(tm, s["X_val"])
        rows.append({"source": name, "teacher": tname, "val acc": va["acc"], "test acc": te["acc"],
                     "test macro-F1": te["macro_f1"], **{f"recall {c}": v for c, v in te["recall"].items()},
                     "params": rec["teacher_eff"][tname]["params"]})
        del tm; keras.backend.clear_session()
    rec["w_global"] = global_val_weights(rec["outs_va"], all3, s["y_val"])
    w_img = teacher_weights("conf_per_image", rec["outs_tr"], all3, s["y_train_aug"])
    wrows.append({"source": name, "weights": "validation-based (one per teacher)", **dict(zip(all3, rec["w_global"]))})
    for i, c in enumerate(s["class_names"]):
        wrows.append({"source": name, "weights": f"per-image, mean over '{c}' training images",
                      **dict(zip(all3, w_img[s["y_train_aug"] == i].mean(axis=0)))})
    rec["student_eff"] = efficiency(build_agrivision_l5(input_shape, len(s["class_names"])), input_shape)
    keras.backend.clear_session()
    ro2[name] = rec
display(pd.DataFrame(rows))
pd.DataFrame(wrows).round(3)'''))
C.append(md("""**Reading it:** equal weights would be 0.333 each. On the field data the validation-based weights favour
InceptionV3 and VGG16 and lower MobileNetV2, the weakest teacher; per image, MobileNetV2 is lowered mainly on canker
images, the class where its own recall is lowest. On the public data, where the teachers are almost equally good,
the weights stay close to equal."""))

C.append(md("""## 9. Student runs: 4 setups x seeds x 2 datasets (32 runs)

**What this cell does:** goes through every setup and seed. A run already in `runs_<source>.json` is read and printed;
a missing run would be trained here and added to the file. Each line shows the epoch and test accuracy of the three
checkpoints."""))
C.append(code(r'''for name, s in sources.items():
    rec = ro2[name]; input_shape = s["X_train"].shape[1:]
    runs_file = RO2_RESULTS_DIR / f"runs_{name}.json"
    rec["runs"] = list(saved_runs[name])
    print(f"=== {name} ===")
    for setup, teachers in SETUPS:
        teachers = all3 if teachers is None else teachers
        for seed in KD_SEEDS[name]:
            old = [r for r in rec["runs"] if r["setup"] == setup and r["seed"] == seed]
            if old:
                r, src = old[0], "saved"
            else:
                t0 = time.time()
                train_m, student, curves, ckpts = run_student(s, rec["outs_tr"], rec["outs_va"], teachers, seed, input_shape,
                                                              fusion=setup if teachers else "equal", w_global=rec["w_global"])
                res = {}
                for c in CKPTS:
                    ep, w = ckpts[c]; train_m.set_weights(w)
                    te = jsonable(score(student, s["X_test"], s["y_test"], s["class_names"]))
                    va = score(student, s["X_val"], s["y_val"], s["class_names"])
                    res[c] = {"epoch": ep, "val_acc": va["acc"], "test_acc": te["acc"], "test_macro_f1": te["macro_f1"],
                              "test_recall": te["recall"], "cm": te["cm"], "test_pred": te["pred"]}
                r = {"setup": setup, "teachers": "+".join(teachers) or "none", "k": len(teachers), "seed": seed,
                     "epochs_run": ckpts["final"][0], "train_sec": time.time() - t0, "ckpt": res, "curves": curves}
                rec["runs"].append(r); src = "trained now"
                runs_file.write_text(json.dumps(rec["runs"]))
                del student, train_m; keras.backend.clear_session()
            msg = " | ".join(f"{c}: ep{r['ckpt'][c]['epoch']:3d} test={r['ckpt'][c]['test_acc']:.3f}" for c in CKPTS)
            print(f"  [{setup:15s}] seed={seed:3d} | {msg} [{r['train_sec'] / 60:4.1f} min] ({src})")'''))

C.append(md("""## 10. Results

### 10.1 Test accuracy of every setup

**What this cell does:** mean ± sd of test accuracy (and macro-F1) for each setup at each checkpoint, and a plot with
one dot per seed and a black square for mean ± sd. Tables are also saved in
`results/ro2_kd/v5_weighted_fusion/exp3_notebook/`."""))
C.append(code(r'''OUT_DIR = RO2_RESULTS_DIR / "exp3_notebook"; OUT_DIR.mkdir(exist_ok=True)
pm = lambda x: f"{100 * np.mean(x):.2f} ± {100 * sd1(x):.2f}"
ORDER = [x for x, _ in SETUPS]
df = pd.DataFrame([{"source": n, "setup": r["setup"], "seed": r["seed"], "checkpoint": c,
                    "epoch": r["ckpt"][c]["epoch"], "val_acc": r["ckpt"][c]["val_acc"], "test_acc": r["ckpt"][c]["test_acc"],
                    "test_macro_f1": r["ckpt"][c]["test_macro_f1"], "train_min": r["train_sec"] / 60,
                    **{f"recall {k}": v for k, v in r["ckpt"][c]["test_recall"].items()}}
                   for n in ro2 for r in ro2[n]["runs"] for c in CKPTS])
df.to_csv(OUT_DIR / "all_runs.csv", index=False)
tab = (df.groupby(["source", "setup", "checkpoint"], sort=False)["test_acc"].apply(pm).unstack("checkpoint")[list(CKPTS)]
         .reindex(ORDER, level="setup").reset_index())
tab.to_csv(OUT_DIR / "setups_accuracy.csv", index=False); display(tab)

fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
for row, name in enumerate(ro2):
    for col, c in enumerate(CKPTS[:2]):
        ax = axes[row, col]; g = df[(df.source == name) & (df.checkpoint == c)]
        for i, st in enumerate(ORDER):
            y = 100 * g[g.setup == st].test_acc.values
            ax.scatter(np.full(len(y), i), y, color="tab:blue", alpha=.5)
            ax.errorbar(i, y.mean(), yerr=sd1(y), fmt="s", color="k", capsize=4)
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(["control", "equal", "validation-\nweighted", "per-image\nweighted"])
        ax.set_ylabel("test accuracy (%)"); ax.set_title(f"{name}, checkpoint: {c}")
plt.tight_layout(); plt.savefig(OUT_DIR / "setups.png", dpi=150); plt.show()'''))

C.append(md("""### 10.2 The decision rule and the comparisons with the control

**What this cell does:** for each checkpoint and dataset, compares each weighted student with the equal-weight student
(the decision rule) and every 3-teacher setup with the control (the Experiment 2 question)."""))
C.append(code(r'''dec = []
for name in ro2:
    for c in CKPTS:
        g = df[(df.source == name) & (df.checkpoint == c)]
        for ref, cand in [("equal", "val_global"), ("equal", "conf_per_image"),
                          ("control", "equal"), ("control", "val_global"), ("control", "conf_per_image")]:
            b, st = g[g.setup == ref].test_acc, g[g.setup == cand].test_acc
            gain, spread = 100 * (st.mean() - b.mean()), 100 * max(sd1(b), sd1(st))
            dec.append({"source": name, "checkpoint": c, "comparison": f"{cand} − {ref}", "seeds": len(b),
                        f"reference %": pm(b), "candidate %": pm(st), "gain (points)": round(gain, 2),
                        "larger sd (points)": round(spread, 2), "gain > sd": gain > spread,
                        "decision rule": ref == "equal" and c != "final"})
dec = pd.DataFrame(dec); dec.to_csv(OUT_DIR / "comparisons.csv", index=False)
display(dec[dec["decision rule"]].drop(columns="decision rule"))
for f in ("val_global", "conf_per_image"):
    ok = bool(dec[dec["decision rule"] & (dec.comparison == f"{f} − equal")]["gain > sd"].all())
    print(f"Decision rule met for {f}: {ok}")
print("\nEach 3-teacher setup versus the 0-teacher control:")
display(dec[(dec.comparison.str.endswith("control")) & (dec.checkpoint != "final")].drop(columns="decision rule"))'''))

C.append(md("""### 10.3 Per-class test recall

**What this cell does:** for each class, the share of test images found by each setup (mean over seeds) at the
best-validation-loss and best-validation-accuracy checkpoints. Field test images per class: blackspot 10, canker 11,
dieback 5, healthy 4."""))
C.append(code(r'''for name in ro2:
    cn = sources[name]["class_names"]; rc = [f"recall {c}" for c in cn]
    for c in CKPTS[:2]:
        g = df[(df.source == name) & (df.checkpoint == c)]
        t = pd.DataFrame({st: g[g.setup == st][rc].mean().values for st in ORDER}, index=cn)
        t["test images"] = [int((sources[name]["y_test"] == i).sum()) for i in range(len(cn))]
        t.round(3).to_csv(OUT_DIR / f"per_class_recall_{name}_{c}.csv"); print(f"--- {name}, checkpoint {c}"); display(t.round(3))'''))

C.append(md("""### 10.4 Per-image comparison with the equal-weight student (descriptive)

**What this cell does:** with the saved prediction for every test image, counts per seed the images a weighted student
gets right and the equal-weight student gets wrong, and the reverse, then adds the seeds. Descriptive only: seeds
share the same test images, so no p-value is given."""))
C.append(code(r'''rows = []
for name in ro2:
    y = np.asarray(json.loads((RO2_RESULTS_DIR / f"test_labels_{name}.json").read_text())["y_test"])
    assert np.array_equal(y, sources[name]["y_test"])
    pred = lambda st, sd_, c: np.asarray([r for r in ro2[name]["runs"] if r["setup"] == st and r["seed"] == sd_][0]["ckpt"][c]["test_pred"])
    for c in CKPTS[:2]:
        for f in ("val_global", "conf_per_image"):
            a = b = 0
            for sd_ in KD_SEEDS[name]:
                pw, pe = pred(f, sd_, c), pred("equal", sd_, c)
                a += int(((pw == y) & (pe != y)).sum()); b += int(((pe == y) & (pw != y)).sum())
            rows.append({"source": name, "checkpoint": c, "weighted": f, "weighted right, equal wrong": a,
                         "equal right, weighted wrong": b})
pd.DataFrame(rows)'''))

C.append(md("""### 10.5 Training curves

**What this cell does:** validation accuracy per epoch, mean over seeds (shaded ± sd), for every setup."""))
C.append(code(r'''fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, name in zip(axes, ro2):
    for st, col in zip(ORDER, ("tab:gray", "tab:blue", "tab:green", "tab:orange")):
        V = 100 * np.array([r["curves"]["val_acc"] for r in ro2[name]["runs"] if r["setup"] == st])
        ep = np.arange(1, V.shape[1] + 1); mu, sdv = V.mean(0), V.std(0, ddof=1)
        ax.plot(ep, mu, color=col, label=st, lw=1.2); ax.fill_between(ep, mu - sdv, mu + sdv, color=col, alpha=.12)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy (%)"); ax.set_title(f"{name}: validation accuracy, mean ± sd"); ax.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "curves.png", dpi=150); plt.show()'''))

C.append(md("""### 10.6 Size, FLOPs and CPU time

**What this cell does:** compares the deployed student with the teachers. All four setups deploy the same
AgriVision-L5 (206,372 parameters). CPU time is re-measured on each execution and is only comparable within this table."""))
C.append(code(r'''eff = pd.DataFrame([{"source": n, "model": "AgriVision-L5 / KD student (deployed)", **ro2[n]["student_eff"]} for n in ro2] +
                   [{"source": n, "model": t, **e} for n in ro2 for t, e in ro2[n]["teacher_eff"].items()])
eff["size MB"] = (eff.size_kb / 1024).round(2); eff["GFLOPs"] = (eff.flops / 1e9).round(2); eff["CPU ms"] = eff.cpu_ms.round(1)
eff = eff[["source", "model", "params", "size MB", "GFLOPs", "CPU ms"]]; eff.to_csv(OUT_DIR / "efficiency.csv", index=False)
assert (eff[eff.model.str.contains("student")].params == 206_372).all()
print("Deployed student has 206,372 parameters on both datasets: True"); eff'''))

C.append(md("""### 10.7 Training time (lab machine, NVIDIA RTX 4000 Ada Generation)

**What this cell does:** summarises the recorded time per student run."""))
C.append(code(r'''t = df[df.checkpoint == "final"].groupby("source").train_min
pd.DataFrame({"runs": t.size(), "mean min": t.mean(), "min min": t.min(), "max min": t.max(), "total hours": t.sum() / 60}).round(1)'''))

C.append(md("""## Appendix: self-tests

**What this cell does:** checks without real data: architecture size, repeatable augmentation, the Table-5 split,
the feeder, that the deployed student has the baseline's size, the fused targets, the temperature, the 8 teacher
combinations, a tiny end-to-end distillation run that tracks all three checkpoints, the checkpoint rule itself
(lowest loss; first highest accuracy), and for Experiment 3: equal weights reproduce the Experiment 2 targets exactly,
weights sum to 1 and features stay unit length, the better teacher gets the larger weight, and one training epoch with
each fusion."""))
C.append(code(lines(502, 596) + "\n\n\nself_tests()"))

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
