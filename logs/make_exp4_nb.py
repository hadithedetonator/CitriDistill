"""Build and execute notebooks/exp4_ro2_repeated_splits.ipynb from notebooks/ro2_run_v6.py (the code that ran).
Saved runs are read from runs_<source>.json; nothing is retrained unless a run is missing.
    ~/citri_env/bin/python logs/make_exp4_nb.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "notebooks" / "ro2_run_v6.py").read_text().split("\n")
RES = ROOT / "CitriDistill/results/ro2_kd/v6_repeated_splits"
OUT = ROOT / "notebooks" / "exp4_ro2_repeated_splits.ipynb"


def lines(a, b):
    return "\n".join(SRC[a - 1:b]).rstrip()


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

from scipy import stats

# ---------------- summary numbers, read from the result files ----------------
dec = pd.read_csv(RES / "decision_primary.csv").set_index("checkpoint")
pcl = pd.read_csv(RES / "per_class_primary.csv")
_runs = json.loads((RES / "runs_primary.json").read_text())
psp = (pd.DataFrame([{"split": r["split"], "setup": r["setup"], "checkpoint": c, "test_acc": 100 * r["ckpt"][c]["test_acc"]}
                     for r in _runs for c in ("best_val_loss", "best_val_acc", "final")])
         .groupby(["checkpoint", "split", "setup"]).test_acc.mean().reset_index())   # exact, as in the notebook


def corrected(c):
    w = psp[psp.checkpoint == c].pivot(index="split", columns="setup", values="test_acc")
    d = (w["equal"] - w["control"]).values; n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) * np.sqrt(1 / n + 30 / 128)
    return d.mean() - half, d.mean() + half


def row(c):
    r = dec.loc[c]; lo, hi = corrected(c)
    return (f"| {c.replace('_', ' ')} | {r.control_mean:.2f} | {r.student_mean:.2f} | **{r.gain_mean:+.2f}** | "
            f"[{r.ci95_low:.2f}, {r.ci95_high:.2f}] | {r.splits_student_higher} of {r.splits} | {r.wilcoxon_p:.3f} | "
            f"[{lo:.2f}, {hi:.2f}] |")


def pc(c, cls):
    r = pcl[(pcl.checkpoint == c) & (pcl["class"] == cls)].iloc[0]
    return f"{r.control_recall:.2f} → {r.student_recall:.2f} ({r.gain_points:+.2f} pts, CI [{r.ci95_low:.2f}, {r.ci95_high:.2f}])"


rule_ok = bool(dec.loc["best_val_loss"].ci_above_0 and dec.loc["best_val_acc"].ci_above_0)
lo_acc, _ = corrected("best_val_acc"); lo_loss, _ = corrected("best_val_loss")
summary = f"""## Summary of results

Field data only. 10 random splits (each 128 train / 27 validation / 30 test images, the base paper's per-class counts),
3 seeds per setup per split. For each split the 3 seeds are averaged, then student minus control is taken per split
(paired), so every number below is over **10 splits** (30 test images each, 300 test images in total).

| Checkpoint | Control mean % | Student mean % | Paired gain (points) | 95 % CI (pre-set rule) | Splits where student is higher | Wilcoxon p | 95 % CI, corrected for overlapping splits (check) |
|---|---|---|---|---|---|---|---|
{row('best_val_loss')}
{row('best_val_acc')}
{row('final')}

| Per-class test recall, control → student (paired over splits) | Best validation loss | Best validation accuracy |
|---|---|---|
| Canker | {pc('best_val_loss','canker')} | {pc('best_val_acc','canker')} |
| Dieback | {pc('best_val_loss','dieback')} | {pc('best_val_acc','dieback')} |
| Blackspot | {pc('best_val_loss','blackspot')} | {pc('best_val_acc','blackspot')} |
| Healthy | {pc('best_val_loss','healthy')} | {pc('best_val_acc','healthy')} |

**Findings**

* **Decision rule (fixed before the run): {'met' if rule_ok else 'not met'}.** Under both checkpoint rules the 95 % interval of the
  paired gain over the 10 splits lies above zero. At the best-validation-loss checkpoint the student is higher on
  **{dec.loc['best_val_loss'].splits_student_higher} of 10 splits** (mean +{dec.loc['best_val_loss'].gain_mean:.2f} points); at the best-validation-accuracy
  checkpoint on {dec.loc['best_val_acc'].splits_student_higher} of 10 (mean +{dec.loc['best_val_acc'].gain_mean:.2f} points).
* **Check for overlapping splits (not part of the pre-set rule).** The 10 splits share most of their training images, so
  the plain interval is optimistic. With the standard correction for repeated random splits (variance factor
  1/10 + 30/128) the best-validation-loss interval stays above zero (lower end {lo_loss:+.2f}), while the
  best-validation-accuracy interval just reaches below zero (lower end {lo_acc:+.2f}). The best-validation-loss result is
  the robust one.
* **Per class:** Dieback recall rises under both checkpoints with intervals above zero. Canker rises by about 3 to 4
  points, but its interval includes zero, so a Canker improvement is not shown.
* With one fixed split (Experiments 1 to 3) the same 3 to 5 point gain could not be separated from noise; repeating the
  split 10 times makes it measurable. The control's mean over 10 splits ({dec.loc['best_val_loss'].control_mean:.2f} % at best validation loss) is
  higher than on the original split alone, so the original split is a harder-than-average test set.
* The deployed student is unchanged AgriVision-L5: 206,372 parameters, same size and speed.
"""

C = []
C.append(md(r"""Abdul Hadi i257817

# Experiment 4: Multi-teacher distillation over 10 random field splits (RO2, v6)

**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026 (AgriVision-L5).

**Why this experiment.** In Experiments 1 to 3 the 3-teacher student always had a higher mean than the control on the
field data, but the field test set has only 30 images (one image = 3.3 points), so a gain of 3 to 5 points could not be
told apart from luck. Here the field data is split **10 times at random** and the whole comparison is repeated on every
split, which gives a much more reliable answer.

**What changed from Experiment 2** (training is unchanged: loss, temperature, learning rate, batch 15, 150 epochs, the
three checkpoints, the paper's augmentation, equal teacher weights):

| | Experiments 1 to 3 | Experiment 4 (this notebook) |
|---|---|---|
| Field split | one split (split seed 7) | 10 splits (split seeds 1 to 10, including the original 7), each with the paper's per-class counts |
| Teachers | fine-tuned once | fine-tuned again on every split, so no teacher has seen that split's test images |
| Setups | up to 8 teacher combinations | 0-teacher control and equal-weight 3-teacher student |
| Seeds | 3 or 5 | 3 per split (7, 21, 99): 60 student runs, 30 teacher fine-tunes |
| Comparison | gain versus seed spread | paired per split, 95 % confidence interval over the 10 splits |

**Decision rule (fixed before any Experiment 4 result was seen):** average student minus control over the 3 seeds of
each split; the student counts as better only if the 95 % confidence interval (t distribution) of the mean paired
gain over the 10 splits lies entirely above 0, under **both** the best-validation-loss and the best-validation-accuracy
checkpoint. A Wilcoxon signed-rank test is reported alongside.

| Word | Meaning here |
|---|---|
| Split | One random division of the 185 field images into train, validation and test images. |
| Paired gain | Student minus control on the same split, so differences between easy and hard splits cancel out. |
| 95 % confidence interval | The range in which the true average gain lies with 95 % confidence; if it is entirely above 0, the gain is not luck. |
| Teacher / student / control | As in Experiments 1 to 3. |
"""))
C.append(md(summary + r"""
**How this notebook runs.** This is the code of `notebooks/ro2_run_v6.py`, which trained all runs on the lab machine
(NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0, Keras 3.13.2) on 19 to 20 Nov 2026. When executed, every split is
rebuilt and checked, and the student runs are read from `runs_primary.json`; teachers are only re-trained for a split
whose runs are missing, so a full re-execution takes minutes.
"""))

C.append(md("""## 0. Setup

**What this cell does:** imports the libraries, sets the folders and the training settings (150 epochs, batch 15,
learning rate 0.001, 'valid' padding, the paper's augmentation), the same as RO1 and Experiments 1 to 3."""))
C.append(code("import os, json, time, math, itertools, platform\nfrom pathlib import Path\n\n"
              'os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")\n' + lines(43, 51) +
              "\nimport matplotlib.pyplot as plt\npd.set_option('display.precision', 4); pd.set_option('display.width', 200)\n\n"
              "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n" + lines(57, 61) +
              '\n\nRUN_TAG = "v6_repeated_splits"     # Experiment 4 output folder\nQUICK_RUN = False\n\n' + lines(68, 88)))

C.append(md("""## 1. Image loading and the split function

**What this cell does:** defines how images are read (256 x 256, kept as 0-255 integers, files sorted) and
`split_by_counts`, which draws validation and test images per class with the base paper's counts
(validation 9/10/4/4, test 10/11/5/4; the remaining 128 images are for training). A different split seed gives a
different random split with the same counts."""))
C.append(code(lines(92, 127)))
C.append(md("**What this cell does:** loads the 185 field images once and checks the classes."))
C.append(code('X, y, cn, paths = load_source(PRIMARY_DIR, CLASSES)\nassert set(cn) == set(PAPER_SPLIT_COUNTS["val"])\n'
              'print(f"primary: {len(y)} images, classes={cn}, per class {[int((y == i).sum()) for i in range(len(cn))]}")'))

C.append(md("""## 2. Near-duplicate check, augmentation, batch feeder

**What this cell does:** the near-duplicate fingerprint (dHash), the paper's augmentation (applied to each split's
training images only) and the batch feeder, all unchanged from Experiments 1 to 3."""))
C.append(code(lines(131, 142) + "\n\n\n" + lines(145, 179)))
C.append(code(lines(182, 211)))

C.append(md("""## 3. AgriVision-L5 and size helpers

**What this cell does:** builds AgriVision-L5 and checks its 206,372 parameters. The deployed student is exactly this model."""))
C.append(code(lines(214, 252) + r'''


m = build_agrivision_l5(num_classes=4)
print(f"AgriVision-L5 (4 classes): {m.count_params():,} parameters, {trainable_kb(m):.2f} KB trainable")
assert m.count_params() == 206_372
del m; keras.backend.clear_session()'''))

C.append(md("""## 4. Teachers, student, loss and checkpoint rule

**What this cell does:** the teacher and distillation settings (unchanged, not tuned), the 10 split seeds, the seeds
and the two setups of this experiment."""))
C.append(code(lines(256, 279) + "\n" + lines(283, 288) + r'''

print(f"split seeds: {SPLIT_SEEDS}; seeds per split: {E4_SEEDS}; setups: {[x for x, _ in E4_SETUPS]}; {RO2_EPOCHS} epochs")'''))
C.append(md("""**What this cell does:** builds and fine-tunes a teacher (8 epochs with the backbone frozen, then 12 epochs
fully trainable, early stopping on validation loss). In this experiment each teacher is saved per split
(`<teacher>_primary_split<k>.weights.h5`). `teacher_outputs` gives the class scores and image features the student copies."""))
C.append(code(lines(291, 334)))
C.append(code(lines(337, 352)))
C.append(md("""**What this cell does:** the student (AgriVision-L5 plus two training-only outputs, removed after training) and the
teacher fusion. This experiment uses equal weights (the Experiment 2 targets); the weighted options of Experiment 3
are defined but not used."""))
C.append(code(lines(354, 424)))
C.append(md("""**What this cell does:** the checkpoint tracker (best validation loss, first best validation accuracy, final epoch;
no early stopping) and `run_student`, which trains one student for 150 epochs."""))
C.append(code(lines(426, 482)))
C.append(code(lines(484, 501)))
C.append(md("""**What this cell does:** the paired analysis. `paired_ci` gives the mean of the per-split gains, its 95 % interval
(t distribution) and a Wilcoxon signed-rank p-value. `analyse_e4` builds the per-run and per-split tables, the decision
table and the per-class recall table. The same functions produced the saved result files."""))
C.append(code(lines(504, 546)))

C.append(md("""## 5. The 10 splits and all student runs

**What this cell does:** for every split seed it rebuilds the split, checks that no image is in two parts, counts
near-duplicates, and prints every saved run (test accuracy at the three checkpoints). If a run were missing, the cell
would augment that split, fine-tune its three teachers and train the missing runs. Teacher scores per split are read
from `teacher_scores_primary_split<k>.json`."""))
C.append(code(r'''RO2_RESULTS_DIR.mkdir(parents=True, exist_ok=True); TEACHER_DIR.mkdir(parents=True, exist_ok=True)
runs = json.loads((RO2_RESULTS_DIR / "runs_primary.json").read_text()) if (RO2_RESULTS_DIR / "runs_primary.json").exists() else []
all3 = tuple(TEACHER_NAMES); split_rows, teacher_rows = [], []
for k in SPLIT_SEEDS:
    tr, va, te = split_by_counts(y, cn, PAPER_SPLIT_COUNTS["val"], PAPER_SPLIT_COUNTS["test"], k)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "split overlap"
    s = {"class_names": cn, "X_train": X[tr], "y_train": y[tr], "X_val": X[va], "y_val": y[va], "X_test": X[te], "y_test": y[te]}
    H = {sp: np.stack([dhash(im) for im in s["X_" + sp]]) for sp in ["train", "val", "test"]}
    nd = {sp: int((hamming_matrix(H[sp], H["train"]).min(axis=1) <= NEAR_DUP_HAMMING).sum()) for sp in ["val", "test"]}
    split_rows.append({"split": k, "train": len(tr), "val": len(va), "test": len(te),
                       "near-duplicates val": nd["val"], "near-duplicates test": nd["test"]})
    todo = [(st, t, sd) for st, t in E4_SETUPS for sd in E4_SEEDS
            if not any(r["split"] == k and r["setup"] == st and r["seed"] == sd for r in runs)]
    if todo:
        s["X_train_aug"], s["y_train_aug"], _ = augment_offline(s["X_train"], s["y_train"], AUG_MULT["primary"], seed=k)
        outs_tr, outs_va = {}, {}
        for tname in TEACHER_NAMES:
            tm, _ = train_teacher(tname, s, f"primary_split{k}")
            outs_tr[tname] = teacher_outputs(tm, s["X_train_aug"]); outs_va[tname] = teacher_outputs(tm, s["X_val"])
            del tm; keras.backend.clear_session()
        for setup, teachers, seed in todo:
            teachers = all3 if teachers is None else teachers
            t0 = time.time()
            train_m, student, curves, ckpts = run_student(s, outs_tr, outs_va, teachers, seed, s["X_train"].shape[1:], fusion="equal")
            res = {}
            for c in CKPTS:
                ep, w = ckpts[c]; train_m.set_weights(w)
                te_sc = jsonable(score(student, s["X_test"], s["y_test"], cn)); va_sc = score(student, s["X_val"], s["y_val"], cn)
                res[c] = {"epoch": ep, "val_acc": va_sc["acc"], "test_acc": te_sc["acc"], "test_macro_f1": te_sc["macro_f1"],
                          "test_recall": te_sc["recall"], "cm": te_sc["cm"], "test_pred": te_sc["pred"]}
            runs.append({"split": k, "setup": setup, "k": len(teachers), "seed": seed, "epochs_run": ckpts["final"][0],
                         "train_sec": time.time() - t0, "ckpt": res, "curves": curves})
            (RO2_RESULTS_DIR / "runs_primary.json").write_text(json.dumps(runs))
            del student, train_m; keras.backend.clear_session()
    ts = json.loads((RO2_RESULTS_DIR / f"teacher_scores_primary_split{k}.json").read_text())["teachers"]
    teacher_rows.append({"split": k, **{f"{t} test acc": ts[t]["test"]["acc"] for t in TEACHER_NAMES},
                         **{f"{t} canker recall": ts[t]["test"]["recall"]["canker"] for t in TEACHER_NAMES}})
    for r in sorted([r for r in runs if r["split"] == k], key=lambda r: (r["setup"] != "control", r["seed"])):
        msg = " | ".join(f"{c}: ep{r['ckpt'][c]['epoch']:3d} test={r['ckpt'][c]['test_acc']:.3f}" for c in CKPTS)
        print(f"  [split {k:2d} {r['setup']:8s}] seed={r['seed']:2d} | {msg} [{r['train_sec'] / 60:4.1f} min] ({'trained now' if todo else 'saved'})")
display(pd.DataFrame(split_rows))
pd.DataFrame(teacher_rows).round(3)'''))
C.append(md("""**Reading it:** every split has 128 / 27 / 30 images. The teacher table shows that teacher quality also varies
from split to split (the second table: test accuracy and Canker recall of each teacher on each split)."""))

C.append(md("""## 6. Results

### 6.1 The decision rule

**What this cell does:** runs the paired analysis on all 60 runs and shows the decision table: control and student
means over the 10 splits, the mean paired gain, its 95 % interval, how many splits favour each setup, and the Wilcoxon
p-value. Tables are also saved in `results/ro2_kd/v6_repeated_splits/exp4_notebook/`."""))
C.append(code(r'''OUT_DIR = RO2_RESULTS_DIR / "exp4_notebook"; OUT_DIR.mkdir(exist_ok=True)
df, per_split, dec, rec = analyse_e4(runs, cn)
per_split.round(3).to_csv(OUT_DIR / "per_split.csv", index=False); dec.to_csv(OUT_DIR / "decision.csv", index=False)
rec.to_csv(OUT_DIR / "per_class.csv", index=False)
display(dec)
print("Decision rule met (95% CI above 0 at best_val_loss and best_val_acc):",
      bool(dec[dec.in_rule].ci_above_0.all()))'''))

C.append(md("""### 6.2 Gain on every split

**What this cell does:** plots, for each split, the control and student test accuracy (mean of 3 seeds) joined by a
line, and the per-split gain with its mean and 95 % interval. Lines going up mean the student was better on that split."""))
C.append(code(r'''fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, c in zip(axes[:2], CKPTS[:2]):
    w = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values="test_acc")
    for k_, r in w.iterrows():
        ax.plot([0, 1], [r["control"], r["equal"]], color="tab:green" if r["equal"] > r["control"] else "tab:red", alpha=.7)
        ax.text(1.03, r["equal"], str(k_), fontsize=7, va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["0-teacher control", "3-teacher student"]); ax.set_xlim(-.2, 1.2)
    ax.set_ylabel("test accuracy (%), mean of 3 seeds"); ax.set_title(f"per split, checkpoint: {c}")
ax = axes[2]
for i, c in enumerate(CKPTS[:2]):
    w = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values="test_acc"); d = w["equal"] - w["control"]
    r = dec[dec.checkpoint == c].iloc[0]
    ax.scatter(np.full(len(d), i) + np.linspace(-.12, .12, len(d)), d, alpha=.6)
    ax.errorbar(i, r.gain_mean, yerr=[[r.gain_mean - r.ci95_low], [r.ci95_high - r.gain_mean]], fmt="s", color="k", capsize=5)
ax.axhline(0, color="gray", ls="--"); ax.set_xticks([0, 1]); ax.set_xticklabels(list(CKPTS[:2]))
ax.set_ylabel("student − control (points)"); ax.set_title("paired gain per split, mean and 95 % interval")
plt.tight_layout(); plt.savefig(OUT_DIR / "paired_gain.png", dpi=150); plt.show()'''))

C.append(md("""### 6.3 Check: interval corrected for overlapping splits (not part of the pre-set rule)

**What this cell does:** the 10 random splits share most of their training images, so the per-split gains are not fully
independent and the plain interval is somewhat too narrow. A standard correction for repeated random splits multiplies
the variance by (1/n + n_test/n_train) instead of 1/n. This cell shows both intervals."""))
C.append(code(r'''from scipy import stats
rows = []
for c in CKPTS[:2]:
    w = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values="test_acc"); d = (w["equal"] - w["control"]).values
    n = len(d); t = stats.t.ppf(0.975, n - 1); sd = d.std(ddof=1)
    for name_, f in (("plain (pre-set rule)", 1 / n), ("corrected for overlapping splits", 1 / n + 30 / 128)):
        h = t * sd * np.sqrt(f)
        rows.append({"checkpoint": c, "interval": name_, "mean gain": round(d.mean(), 2), "ci95 low": round(d.mean() - h, 2),
                     "ci95 high": round(d.mean() + h, 2), "above 0": d.mean() - h > 0})
pd.DataFrame(rows)'''))

C.append(md("""### 6.4 Per-class test recall

**What this cell does:** for each class, control and student recall averaged over splits and seeds, and the paired
gain with its 95 % interval. Each split has 10 blackspot, 11 canker, 5 dieback and 4 healthy test images."""))
C.append(code(r'''rec[rec.checkpoint != "final"]'''))

C.append(md("""### 6.5 Pooled confusion matrices (all splits and seeds, best-validation-loss checkpoint)

**What this cell does:** adds up the test predictions of all 30 runs of each setup (10 splits x 3 seeds, 900
predictions). Rows are true classes, columns predictions."""))
C.append(code(r'''fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
for ax, st, title in zip(axes, ("control", "equal"), ("0-teacher control", "3-teacher student")):
    cm = sum(np.asarray(r["ckpt"]["best_val_loss"]["cm"]) for r in runs if r["setup"] == st)
    ax.imshow(cm, cmap="Blues")
    for i in range(len(cn)):
        for j in range(len(cn)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(cn))); ax.set_xticklabels(cn, rotation=30); ax.set_yticks(range(len(cn))); ax.set_yticklabels(cn)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{title} (30 runs)")
plt.tight_layout(); plt.savefig(OUT_DIR / "confusion.png", dpi=150); plt.show()'''))

C.append(md("""### 6.6 Training time (lab machine, NVIDIA RTX 4000 Ada Generation)

**What this cell does:** summarises the recorded time per student run."""))
C.append(code(r'''t = pd.Series([r["train_sec"] / 60 for r in runs])
pd.DataFrame({"runs": [len(t)], "mean min": [t.mean()], "min min": [t.min()], "max min": [t.max()], "total hours": [t.sum() / 60]}).round(1)'''))

C.append(md("""## Appendix: self-tests

**What this cell does:** the checks from Experiments 1 to 3 (architecture size, augmentation, split counts, feeder,
deployed student size, fused targets, temperature, checkpoint rule, weighted fusion) plus the Experiment 4 checks:
the 10 splits are all different, each keeps the Table-5 counts with no overlap and split 7 equals the original split;
the paired interval matches a hand calculation; and the paired analysis is right on synthetic runs."""))
C.append(code(lines(549, 665) + "\n\n\nself_tests()"))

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
