"""Build and execute notebooks/exp6_ro2_cv_confirmation.ipynb from notebooks/ro2_run_v8.py (the code that ran).
Saved runs are read from runs_<source>.json; nothing is retrained unless a run is missing.
    ~/citri_env/bin/python logs/make_exp6_nb.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "notebooks" / "ro2_run_v8.py").read_text().split("\n")
RES = ROOT / "CitriDistill/results/ro2_kd/v8_cv_confirm"
OUT = ROOT / "notebooks" / "exp6_ro2_cv_confirmation.ipynb"


def lines(a, b):
    return "\n".join(SRC[a - 1:b]).rstrip()


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

from scipy import stats

# ---------------- summary numbers, read from the saved result files ----------------
img = pd.read_csv(RES / "image_level_primary.csv"); fold = pd.read_csv(RES / "fold_level_primary.csv")
decision = json.loads((RES / "decision_primary.json").read_text())
_runs = json.loads((RES / "runs_primary.json").read_text())
_ep = pd.DataFrame([{"setup": x["setup"], "ckpt": c, "epoch": x["ckpt"][c]["epoch"], "val": x["ckpt"][c]["val_acc"], "test": x["ckpt"][c]["test_acc"]}
                    for x in _runs for c in ("best_val_loss", "best_val_acc")]).groupby(["ckpt", "setup"]).mean()


def cell(outcome, c):
    r = img[(img.outcome == outcome) & (img.checkpoint == c)].iloc[0]
    return (f"{r.control:.2f} → {r.soft_only:.2f} ({r.gain:+.2f}, CI {r.boot_ci_low:.2f} to {r.boot_ci_high:.2f}) "
            f"{'**above 0**' if r.ci_above_0 else 'includes 0'}")


def fcell(c):
    r = fold[fold.checkpoint == c].iloc[0]
    return f"{r.gain:+.2f} (corrected CI {r.corrected_ci_low:.2f} to {r.corrected_ci_high:.2f}); soft-only higher on {r.folds_soft_only_higher} of {r.folds} folds"


summary = f"""## Summary of results

Field data, 5-fold cross-validation repeated 3 times: every one of the 185 photos is a test image 3 times, and with 2 seeds
each photo is classified 6 times per setup. Per-image correctness is averaged and the difference (soft labels only minus
control) is bootstrapped over images.

| Outcome (control → soft labels only) | Best validation loss | Best validation accuracy |
|---|---|---|
| **Accuracy** (185 photos) | {cell('accuracy','best_val_loss')} | {cell('accuracy','best_val_acc')} |
| **Canker recall** (69 photos) | {cell('recall canker','best_val_loss')} | {cell('recall canker','best_val_acc')} |
| Dieback recall (31 photos) | {cell('recall dieback','best_val_loss')} | {cell('recall dieback','best_val_acc')} |
| Blackspot recall (61 photos) | {cell('recall blackspot','best_val_loss')} | {cell('recall blackspot','best_val_acc')} |
| Healthy recall (24 photos) | {cell('recall healthy','best_val_loss')} | {cell('recall healthy','best_val_acc')} |
| Fold-level check (15 folds) | {fcell('best_val_loss')} | {fcell('best_val_acc')} |

**Decision rule (fixed before the run): accuracy improved at both checkpoints: {'yes' if decision['accuracy improved (both checkpoints)'] else 'no'};
Canker recall improved at both checkpoints: {'yes' if decision['canker recall improved (both checkpoints)'] else 'no'}.**

**Findings**

* With the **best-validation-loss** checkpoint, the gain of the distilled student is confirmed on new data partitions and new
  seeds: +4.41 points over all 185 photos, interval above zero, higher on 14 of 15 folds (also with the interval corrected
  for overlapping training sets).
* With the **best-validation-accuracy** checkpoint there is no measurable gain (+0.81). The rule therefore is **not met**.
* Why the two rules differ (descriptive): the 27-image validation set gives ties at the best accuracy for about 5 epochs,
  and the rule takes the first one (mean epoch {_ep.loc[('best_val_acc','control'),'epoch']:.0f} control, {_ep.loc[('best_val_acc','kd_only'),'epoch']:.0f} soft-only), while
  the loss rule picks later epochs ({_ep.loc[('best_val_loss','control'),'epoch']:.0f} and {_ep.loc[('best_val_loss','kd_only'),'epoch']:.0f}). At the accuracy checkpoint the student's
  validation accuracy is higher ({100*_ep.loc[('best_val_acc','kd_only'),'val']:.1f} % vs {100*_ep.loc[('best_val_acc','control'),'val']:.1f} %) but its test accuracy is not
  ({100*_ep.loc[('best_val_acc','kd_only'),'test']:.1f} % vs {100*_ep.loc[('best_val_acc','control'),'test']:.1f} %): choosing the epoch by accuracy on 27 images over-fits the validation set.
* **Canker** is not confirmed: +2.90 points at best validation loss with the interval just touching zero, and -2.17 at
  best validation accuracy.
* The deployed model is unchanged AgriVision-L5 (206,372 parameters).
"""

C = []
C.append(md(r"""Abdul Hadi i257817

# Experiment 6: Confirming the distillation gain with repeated cross-validation (RO2, v8)

**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026 (AgriVision-L5).

**Why this experiment.** Experiments 4 and 5 found a field gain from distillation, mainly from the teachers' soft labels,
and a Canker gain that could not be confirmed. Two problems remained: (1) "soft labels only" was the best of several options
in Experiment 5, so its result may be optimistic; (2) each random split had only 11 Canker test images, and re-splitting
the same photos cannot make a Canker result more precise. This experiment re-tests the claim on **new data partitions and new
seeds**, in a design where **every photo is tested**.

| | Experiments 4 and 5 | Experiment 6 (this notebook) |
|---|---|---|
| Splits | 10 random splits, 30 test images each | 5-fold cross-validation x 3 repetitions: every photo tested once per repetition |
| Setups | control, full, soft-only, features-only | control and soft labels only |
| Seeds | 7, 21, 99 | 11, 23 (new) |
| Teachers | fine-tuned per split | fine-tuned again per fold (15 folds) |
| Analysis unit | split | **image** (bootstrap over the 185 photos, 69 Canker) |

**Decision rule (fixed before any Experiment 6 result was seen):** the 95 % bootstrap interval of the per-image gain must
lie above 0 at **both** the best-validation-loss and the best-validation-accuracy checkpoint, for (1) accuracy and (2) Canker recall.
"""))
C.append(md(summary + r"""
**How this notebook runs.** This is the code of `notebooks/ro2_run_v8.py`, which trained the 60 runs on the lab machine
(NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0, Keras 3.13.2) on 23 to 24 Nov 2026, one process per fold. When executed,
every fold is rebuilt and checked, and the runs are read from `runs_primary.json`; teachers are only fine-tuned for a fold
whose runs are missing, so a full re-execution takes minutes.
"""))
C.append(md("""## 0. Setup

**What this cell does:** imports the libraries, sets the folders and the training settings (150 epochs, batch 15,
learning rate 0.001, 'valid' padding, the paper's augmentation), the same as RO1 and Experiments 1 to 3."""))
C.append(code("import os, json, time, math, itertools, platform\nfrom pathlib import Path\n\n"
              'os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")\n' + lines(44, 52) +
              "\nimport matplotlib.pyplot as plt\npd.set_option('display.precision', 4); pd.set_option('display.width', 200)\n\n"
              "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n" + lines(58, 62) +
              '\n\nRUN_TAG = "v8_cv_confirm"     # Experiment 6 output folder\nQUICK_RUN = False\n\n' + lines(69, 89)))

C.append(md("""## 1. Image loading and the split function

**What this cell does:** defines how images are read (256 x 256, kept as 0-255 integers, files sorted) and
`split_by_counts`, which draws validation and test images per class with the base paper's counts
(validation 9/10/4/4, test 10/11/5/4; the remaining 128 images are for training). A different split seed gives a
different random split with the same counts."""))
C.append(code(lines(93, 128)))
C.append(md("**What this cell does:** loads the 185 field images once and checks the classes."))
C.append(code('X, y, cn, paths = load_source(PRIMARY_DIR, CLASSES)\nassert set(cn) == set(PAPER_SPLIT_COUNTS["val"])\n'
              'print(f"primary: {len(y)} images, classes={cn}, per class {[int((y == i).sum()) for i in range(len(cn))]}")'))

C.append(md("""## 2. Near-duplicate check, augmentation, batch feeder

**What this cell does:** the near-duplicate fingerprint (dHash), the paper's augmentation (applied to each split's
training images only) and the batch feeder, all unchanged from Experiments 1 to 3."""))
C.append(code(lines(132, 143) + "\n\n\n" + lines(146, 180)))
C.append(code(lines(183, 212)))

C.append(md("""## 3. AgriVision-L5 and size helpers

**What this cell does:** builds AgriVision-L5 and checks its 206,372 parameters. The deployed student is exactly this model."""))
C.append(code(lines(215, 253) + r'''


m = build_agrivision_l5(num_classes=4)
print(f"AgriVision-L5 (4 classes): {m.count_params():,} parameters, {trainable_kb(m):.2f} KB trainable")
assert m.count_params() == 206_372
del m; keras.backend.clear_session()'''))

C.append(md("""## 4. Teachers, student, loss and checkpoint rule

**What this cell does:** the teacher and distillation settings (unchanged, not tuned) and the Experiment 6 design:
5 folds, 3 repetitions (partition seeds 101, 202, 303), the two setups (control and `kd_only` = soft labels only) and the new seeds 11 and 23."""))
C.append(code(lines(257, 282) + "\n" + lines(286, 297) + r'''

print(f"CV: {N_FOLDS} folds x repetitions {CV_REPEATS}; setups: {E6_SETUPS}; seeds: {E6_SEEDS}; {RO2_EPOCHS} epochs")'''))
C.append(md("""**What this cell does:** builds and fine-tunes a teacher (8 epochs with the backbone frozen, then 12 epochs
fully trainable, early stopping on validation loss). In this experiment each teacher is saved per split
(`<teacher>_primary_split<k>.weights.h5`); in this experiment the
teachers are fine-tuned again on every fold (`<teacher>_primary_cvr<rep>_f<fold>.weights.h5`). `teacher_outputs` gives the class scores and image features the student copies."""))
C.append(code(lines(300, 346)))
C.append(code(lines(349, 364)))
C.append(md("""**What this cell does:** the student (AgriVision-L5 plus two training-only outputs, removed after training) and the
teacher fusion. This experiment uses equal weights (the Experiment 2 targets); the weighted options of Experiment 3
are defined but not used."""))
C.append(code(lines(366, 436)))
C.append(md("""**What this cell does:** the checkpoint tracker (best validation loss, first best validation accuracy, final epoch;
no early stopping) and `run_student`, which trains one student for 150 epochs. Its `terms` option (from Experiment 5)
switches the feature term off for the soft-labels-only student."""))
C.append(code(lines(438, 495)))
C.append(code(lines(497, 514)))
C.append(md("""**What this cell does:** the analysis functions. `cv_folds` makes the stratified 5-fold partition of a repetition
(validation 27 images inside each fold). `image_level` averages, for every image, whether it was classified correctly over all
runs that tested it; `bootstrap_mean_ci` resamples images to get the 95 % interval; `analyse_e6` builds the image-level and
fold-level tables and `decide_e6` applies the decision rule. (The Experiment 4 and 5 functions are kept unchanged.)"""))
C.append(code(lines(517, 674)))

C.append(md("""## 5. The 15 folds and all student runs

**What this cell does:** rebuilds the 15 folds (3 repetitions x 5 folds), checks that every photo is tested exactly once per
repetition and that the folds equal the saved ones, and prints every saved run (test accuracy at the three checkpoints).
A missing run would be trained here."""))
C.append(code(r'''RO2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
runs = json.loads((RO2_RESULTS_DIR / "runs_primary.json").read_text())
saved = {f["id"]: f for f in json.loads((RO2_RESULTS_DIR / "folds_primary.json").read_text())["folds"]}
all_folds = [f for rep in CV_REPEATS for f in cv_folds(y, rep)]
for rep in CV_REPEATS:
    assert sorted(np.concatenate([f["test"] for f in all_folds if f["id"].startswith(f"r{rep}_")]).tolist()) == list(range(len(y)))
all3 = tuple(TEACHER_NAMES); rows = []
for f in all_folds:
    assert f["test"].tolist() == saved[f["id"]]["test"], f"fold {f['id']} differs from the saved fold"
    todo = [(st, sd) for st in E6_SETUPS for sd in E6_SEEDS if not any(r["fold_id"] == f["id"] and r["setup"] == st and r["seed"] == sd for r in runs)]
    if todo:
        tr, va, te = f["train"], f["val"], f["test"]; rep = int(f["id"].split("_")[0][1:])
        s = {"class_names": cn, "X_train": X[tr], "y_train": y[tr], "X_val": X[va], "y_val": y[va], "X_test": X[te], "y_test": y[te]}
        s["X_train_aug"], s["y_train_aug"], _ = augment_offline(s["X_train"], s["y_train"], AUG_MULT["primary"], seed=rep * 10 + f["fold"])
        outs_tr, outs_va = {}, {}
        for tname in TEACHER_NAMES:
            tm, _ = train_teacher(tname, s, f"primary_cv{f['id']}")
            outs_tr[tname] = teacher_outputs(tm, s["X_train_aug"]); outs_va[tname] = teacher_outputs(tm, s["X_val"])
            del tm; keras.backend.clear_session()
        for setup, seed in todo:
            t0 = time.time()
            train_m, student, curves, ckpts = run_student(s, outs_tr, outs_va, all3 if setup != "control" else (), seed,
                                                          s["X_train"].shape[1:], fusion="equal", terms=TERMS.get(setup, ("kd", "feat")))
            res = {}
            for c in CKPTS:
                ep, w = ckpts[c]; train_m.set_weights(w)
                te_sc = jsonable(score(student, s["X_test"], s["y_test"], cn)); va_sc = score(student, s["X_val"], s["y_val"], cn)
                res[c] = {"epoch": ep, "val_acc": va_sc["acc"], "test_acc": te_sc["acc"], "test_macro_f1": te_sc["macro_f1"],
                          "test_recall": te_sc["recall"], "cm": te_sc["cm"], "test_pred": te_sc["pred"]}
            runs.append({"fold_id": f["id"], "rep": rep, "fold": f["fold"], "setup": setup, "seed": seed, "test_idx": te.astype(int).tolist(),
                         "n_train": int(len(tr)), "n_test": int(len(te)), "epochs_run": ckpts["final"][0],
                         "train_sec": time.time() - t0, "ckpt": res, "curves": curves})
            (RO2_RESULTS_DIR / "runs_primary.json").write_text(json.dumps(runs))
            del student, train_m; keras.backend.clear_session()
    for r in sorted([r for r in runs if r["fold_id"] == f["id"]], key=lambda r: (r["setup"], r["seed"])):
        rows.append({"fold": f["id"], "setup": r["setup"], "seed": r["seed"], "test images": r["n_test"],
                     **{c: round(100 * r["ckpt"][c]["test_acc"], 1) for c in CKPTS}, "min": round(r["train_sec"] / 60, 1)})
print(f"{len(runs)} runs; every photo tested once per repetition; folds equal the saved ones")
pd.DataFrame(rows)'''))

C.append(md("""## 6. Results

### 6.1 Image-level gains and the decision rule

**What this cell does:** for every photo, the share of runs in which it was classified correctly (6 per setup); the
difference soft-only minus control is bootstrapped over photos (10,000 resamples). Shown for accuracy and every class,
at both checkpoints, with the decision. Tables are also saved in `results/ro2_kd/v8_cv_confirm/exp6_notebook/`."""))
C.append(code(r'''OUT_DIR = RO2_RESULTS_DIR / "exp6_notebook"; OUT_DIR.mkdir(exist_ok=True)
img, fold_tab = analyse_e6(runs, y, cn)
img.to_csv(OUT_DIR / "image_level.csv", index=False); fold_tab.to_csv(OUT_DIR / "fold_level.csv", index=False)
display(img[img.checkpoint != "final"].drop(columns=["in_rule"]))
print("Decision:", decide_e6(img))'''))

C.append(md("""### 6.2 Gain per fold

**What this cell does:** soft-only minus control test accuracy on each of the 15 folds (mean of 2 seeds), for both checkpoints,
and the fold-level interval corrected for overlapping training sets (a check, not the rule)."""))
C.append(code(r'''df = pd.DataFrame([{"fold": r["fold_id"], "setup": r["setup"], "ckpt": c, "acc": 100 * r["ckpt"][c]["test_acc"]} for r in runs for c in CKPTS[:2]])
fig, ax = plt.subplots(figsize=(11, 4))
for i, c in enumerate(CKPTS[:2]):
    w = df[df.ckpt == c].groupby(["fold", "setup"]).acc.mean().unstack(); d = (w["kd_only"] - w["control"]).sort_index()
    ax.bar(np.arange(len(d)) + (i - .5) * .4, d.values, width=.4, label=c)
ax.axhline(0, color="gray", lw=1); ax.set_xticks(range(len(d))); ax.set_xticklabels(d.index, rotation=60, fontsize=8)
ax.set_ylabel("soft-only − control (points)"); ax.set_title("gain on each fold (mean of 2 seeds)"); ax.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "fold_gains.png", dpi=150); plt.show()
fold_tab'''))

C.append(md("""### 6.3 Why the two checkpoint rules differ

**What this cell does:** for each setup and checkpoint rule, the mean chosen epoch, validation accuracy and test accuracy,
and how many epochs share the best validation accuracy (ties). With 27 validation images one image is 3.7 points, so many
epochs tie, and the accuracy rule takes the first of them."""))
C.append(code(r'''ep = pd.DataFrame([{"setup": r["setup"], "checkpoint": c, "epoch": r["ckpt"][c]["epoch"], "val acc %": 100 * r["ckpt"][c]["val_acc"],
                    "test acc %": 100 * r["ckpt"][c]["test_acc"]} for r in runs for c in CKPTS[:2]])
display(ep.groupby(["checkpoint", "setup"]).mean().round(2))
ties = pd.DataFrame([{"setup": r["setup"], "epochs tied at best val acc": int(np.isclose(r["curves"]["val_acc"], max(r["curves"]["val_acc"])).sum())} for r in runs])
ties.groupby("setup").mean().round(2)'''))

C.append(md("""### 6.4 Pooled confusion matrices (all 30 runs per setup, best-validation-loss checkpoint)

**What this cell does:** adds up all test predictions of each setup (every photo appears 6 times). Rows are true classes."""))
C.append(code(r'''fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
for ax, st, title in zip(axes, ("control", "kd_only"), ("control", "soft labels only")):
    cm = sum(np.asarray(r["ckpt"]["best_val_loss"]["cm"]) for r in runs if r["setup"] == st)
    ax.imshow(cm, cmap="Blues")
    for i in range(len(cn)):
        for j in range(len(cn)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(cn))); ax.set_xticklabels(cn, rotation=30); ax.set_yticks(range(len(cn))); ax.set_yticklabels(cn)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
plt.tight_layout(); plt.savefig(OUT_DIR / "confusion.png", dpi=150); plt.show()'''))

C.append(md("""### 6.5 Training time (lab machine, NVIDIA RTX 4000 Ada Generation)

**What this cell does:** summarises the recorded time per student run."""))
C.append(code(r'''t = pd.Series([r["train_sec"] / 60 for r in runs])
pd.DataFrame({"runs": [len(t)], "mean min": [t.mean()], "min min": [t.min()], "max min": [t.max()], "total hours": [t.sum() / 60]}).round(1)'''))

C.append(md("""## Appendix: self-tests

**What this cell does:** all checks from Experiments 1 to 5, plus for Experiment 6: each repetition tests every photo exactly
once, each fold has 27 validation and 13 to 14 Canker test photos, and the bootstrap and image-level analysis are right on
synthetic runs."""))
C.append(code(lines(677, 847) + "\n\n\nself_tests()"))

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
