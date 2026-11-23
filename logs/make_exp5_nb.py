"""Build and execute notebooks/exp5_ro2_loss_ablation.ipynb from notebooks/ro2_run_v7.py (the code that ran).
Saved runs are read from runs_<source>.json; nothing is retrained unless a run is missing.
    ~/citri_env/bin/python logs/make_exp5_nb.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "notebooks" / "ro2_run_v7.py").read_text().split("\n")
RES = ROOT / "CitriDistill/results/ro2_kd/v7_loss_ablation"
OUT = ROOT / "notebooks" / "exp5_ro2_loss_ablation.ipynb"


def lines(a, b):
    return "\n".join(SRC[a - 1:b]).rstrip()


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

from scipy import stats

from scipy import stats

# ---------------- summary numbers, computed exactly from the saved runs ----------------
_e5 = json.loads((RES / "runs_primary.json").read_text())
_e4 = json.loads((ROOT / "CitriDistill/results/ro2_kd/v6_repeated_splits/runs_primary.json").read_text())
_all = [dict(r, setup="full" if r["setup"] == "equal" else r["setup"]) for r in _e4 if r["setup"] in ("control", "equal")] + _e5
psp = (pd.DataFrame([{"split": r["split"], "setup": r["setup"], "checkpoint": c, "test_acc": 100 * r["ckpt"][c]["test_acc"]}
                     for r in _all for c in ("best_val_loss", "best_val_acc")])
         .groupby(["checkpoint", "split", "setup"]).test_acc.mean().reset_index())
comp = pd.read_csv(RES / "comparisons_primary.csv"); pcl = pd.read_csv(RES / "per_class_primary.csv")
decision = json.loads((RES / "decision_primary.json").read_text())


def cmp(name, c):
    r = comp[(comp.comparison == name) & (comp.checkpoint == c)].iloc[0]
    w = psp[psp.checkpoint == c].pivot(index="split", columns="setup", values="test_acc"); a, b = name.split(" - ")
    d = (w[a] - w[b]).values; h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) * np.sqrt(1 / len(d) + 30 / 128)
    return (f"{r.gain_mean:+.2f} [{r.ci95_low:.2f}, {r.ci95_high:.2f}] {'**above 0**' if r.ci_above_0 else 'includes 0'}; "
            f"{r.splits_a_higher}/10 splits; corrected [{d.mean() - h:.2f}, {d.mean() + h:.2f}]")


def mean(setup, c):
    w = psp[psp.checkpoint == c].pivot(index="split", columns="setup", values="test_acc")
    return f"{w[setup].mean():.2f}"


def rc(cls, setup, c):
    r = pcl[(pcl.checkpoint == c) & (pcl["class"] == cls) & (pcl.setup == setup)].iloc[0]
    return f"{r.control_recall:.2f} → {r.setup_recall:.2f} ({r.gain_points:+.2f}, CI [{r.ci95_low:.2f}, {r.ci95_high:.2f}])"


summary = f"""## Summary of results

Field data, the same 10 random splits as Experiment 4 (each 30 test images), 3 seeds per setup per split; seeds averaged
within a split, then compared per split (paired). Control and full student are the Experiment 4 runs; soft-labels-only
and features-only were trained here with the same teachers.

**Mean test accuracy over the 10 splits (%)**

| Setup | Loss | Best val loss | Best val acc |
|---|---|---|---|
| Control | labels only | {mean('control','best_val_loss')} | {mean('control','best_val_acc')} |
| Soft labels only | labels + teachers' soft labels | {mean('kd_only','best_val_loss')} | {mean('kd_only','best_val_acc')} |
| Features only | labels + teachers' features | {mean('feat_only','best_val_loss')} | {mean('feat_only','best_val_acc')} |
| Full (Experiment 4) | labels + soft labels + features | {mean('full','best_val_loss')} | {mean('full','best_val_acc')} |

**Paired gains (points): mean, 95 % interval (pre-set rule), splits where the first is higher, interval corrected for overlapping splits (check)**

| Comparison | Best val loss | Best val acc |
|---|---|---|
| Soft labels only − control | {cmp('kd_only - control','best_val_loss')} | {cmp('kd_only - control','best_val_acc')} |
| Features only − control | {cmp('feat_only - control','best_val_loss')} | {cmp('feat_only - control','best_val_acc')} |
| Full − soft labels only | {cmp('full - kd_only','best_val_loss')} | {cmp('full - kd_only','best_val_acc')} |
| Full − features only | {cmp('full - feat_only','best_val_loss')} | {cmp('full - feat_only','best_val_acc')} |

**Per-class recall, control → setup (gain in points, 95 % interval)**

| Class, setup | Best val loss | Best val acc |
|---|---|---|
| Canker, soft labels only | {rc('canker','kd_only','best_val_loss')} | {rc('canker','kd_only','best_val_acc')} |
| Canker, full | {rc('canker','full','best_val_loss')} | {rc('canker','full','best_val_acc')} |
| Dieback, soft labels only | {rc('dieback','kd_only','best_val_loss')} | {rc('dieback','kd_only','best_val_acc')} |
| Dieback, full | {rc('dieback','full','best_val_loss')} | {rc('dieback','full','best_val_acc')} |

**Findings (decision rule fixed before the run)**

* **Soft labels help on their own: {'yes' if decision['soft labels help on their own'] else 'no'}.** Learning from the teachers' softened
  probabilities alone beats the control at both checkpoints (best val loss {mean('kd_only','best_val_loss')} % vs {mean('control','best_val_loss')} %).
* **Features help on their own: {'yes' if decision['features help on their own'] else 'no'}.** Copying the teachers' features alone gives no
  measurable gain over the control.
* **The full loss needs both terms: {'yes' if decision['full loss needs both terms'] else 'no'}.** The full loss beats features-only, but it
  does not beat soft-labels-only; at the best-validation-loss checkpoint soft-labels-only even has the higher mean, though that
  difference is within noise. So the gain of the distilled student comes from the soft labels; the feature term adds nothing measurable.
* **Canker:** with soft labels only, Canker recall rises at the best-validation-loss checkpoint with an interval above zero, but not
  at the best-validation-accuracy checkpoint, so a Canker improvement is still not shown under both rules. **Dieback** rises with
  intervals above zero for soft-labels-only and full, at both checkpoints.
* Six comparisons are made, without correction for multiple comparisons. With the interval corrected for overlapping splits, the
  soft-labels-only gain stays above zero at the best-validation-loss checkpoint only.
* All setups deploy the same AgriVision-L5 (206,372 parameters): size and speed are unchanged.
"""

C = []
C.append(md(r"""Abdul Hadi i257817

# Experiment 5: Which part of the distillation helps? Loss ablation over 10 field splits (RO2, v7)

**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026 (AgriVision-L5).

**Why this experiment.** Experiment 4 showed that the 3-teacher student beats the control on the field data
(+3.67 points over 10 splits). The student learns from the teachers in two ways at once, so this experiment asks which of
the two causes the gain.

The full distillation loss has three terms:

| Term | What the student learns | Weight |
|---|---|---|
| Cross-entropy | the true labels | 1 − ALPHA = 0.5 |
| Soft labels (KL) | the teachers' softened class probabilities | ALPHA x T² = 8 |
| Features (MSE) | the teachers' pooled image features | GAMMA = 1 |

**Setups.** Two new setups switch one term off by giving it weight 0; nothing else changes (same model, same other weights,
same 10 splits, same seeds 7 / 21 / 99, 150 epochs, the same teachers loaded read-only from Experiment 4):

| Setup | Terms | Source |
|---|---|---|
| Control | cross-entropy | Experiment 4 runs (re-used) |
| Soft labels only | cross-entropy + soft labels | trained here (30 runs) |
| Features only | cross-entropy + features | trained here (30 runs) |
| Full | all three | Experiment 4 runs ('equal', re-used) |

**Decision rule (fixed before any Experiment 5 result was seen):** paired gain per split (mean over the 3 seeds), 95 % interval
over the 10 splits, at both the best-validation-loss and the best-validation-accuracy checkpoint. A term **helps on its own** if
(that term only − control) is above zero at both checkpoints. The full loss **needs both terms** if (full − soft labels only) and
(full − features only) are both above zero at both checkpoints. Several comparisons are made; this is stated, not corrected.
"""))
C.append(md(summary + r"""
**How this notebook runs.** This is the code of `notebooks/ro2_run_v7.py`, which trained the 60 new runs on the lab machine
(NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0, Keras 3.13.2) on 20 Nov 2026, one process per split. When executed, every
split is rebuilt and checked against the Experiment 4 split, and the runs are read from `runs_primary.json`; teachers are only
loaded for a split whose runs are missing, so a full re-execution takes minutes.
"""))
C.append(md("""## 0. Setup

**What this cell does:** imports the libraries, sets the folders and the training settings (150 epochs, batch 15,
learning rate 0.001, 'valid' padding, the paper's augmentation), the same as RO1 and Experiments 1 to 3."""))
C.append(code("import os, json, time, math, itertools, platform\nfrom pathlib import Path\n\n"
              'os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")\n' + lines(45, 53) +
              "\nimport matplotlib.pyplot as plt\npd.set_option('display.precision', 4); pd.set_option('display.width', 200)\n\n"
              "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n" + lines(59, 63) +
              '\n\nRUN_TAG = "v7_loss_ablation"     # Experiment 5 output folder\nQUICK_RUN = False\n\n' + lines(70, 90)))

C.append(md("""## 1. Image loading and the split function

**What this cell does:** defines how images are read (256 x 256, kept as 0-255 integers, files sorted) and
`split_by_counts`, which draws validation and test images per class with the base paper's counts
(validation 9/10/4/4, test 10/11/5/4; the remaining 128 images are for training). A different split seed gives a
different random split with the same counts."""))
C.append(code(lines(94, 129)))
C.append(md("**What this cell does:** loads the 185 field images once and checks the classes."))
C.append(code('X, y, cn, paths = load_source(PRIMARY_DIR, CLASSES)\nassert set(cn) == set(PAPER_SPLIT_COUNTS["val"])\n'
              'print(f"primary: {len(y)} images, classes={cn}, per class {[int((y == i).sum()) for i in range(len(cn))]}")'))

C.append(md("""## 2. Near-duplicate check, augmentation, batch feeder

**What this cell does:** the near-duplicate fingerprint (dHash), the paper's augmentation (applied to each split's
training images only) and the batch feeder, all unchanged from Experiments 1 to 3."""))
C.append(code(lines(133, 144) + "\n\n\n" + lines(147, 181)))
C.append(code(lines(184, 213)))

C.append(md("""## 3. AgriVision-L5 and size helpers

**What this cell does:** builds AgriVision-L5 and checks its 206,372 parameters. The deployed student is exactly this model."""))
C.append(code(lines(216, 254) + r'''


m = build_agrivision_l5(num_classes=4)
print(f"AgriVision-L5 (4 classes): {m.count_params():,} parameters, {trainable_kb(m):.2f} KB trainable")
assert m.count_params() == 206_372
del m; keras.backend.clear_session()'''))

C.append(md("""## 4. Teachers, student, loss and checkpoint rule

**What this cell does:** the teacher and distillation settings (unchanged, not tuned), the 10 split seeds, the seeds,
and the loss terms of each setup (`TERMS`): `full` uses both terms, `kd_only` only the soft labels, `feat_only` only the features."""))
C.append(code(lines(258, 283) + "\n" + lines(287, 294) + r'''

print(f"split seeds: {SPLIT_SEEDS}; seeds per split: {E4_SEEDS}; new setups: {E5_SETUPS}; loss terms: {TERMS}; {RO2_EPOCHS} epochs")'''))
C.append(md("""**What this cell does:** builds and fine-tunes a teacher (8 epochs with the backbone frozen, then 12 epochs
fully trainable, early stopping on validation loss). In this experiment each teacher is saved per split
(`<teacher>_primary_split<k>.weights.h5`); in this experiment the
Experiment 4 teachers of each split are loaded read-only, so every student of a split learns from the same teachers. `teacher_outputs` gives the class scores and image features the student copies."""))
C.append(code(lines(297, 343)))
C.append(code(lines(346, 361)))
C.append(md("""**What this cell does:** the student (AgriVision-L5 plus two training-only outputs, removed after training) and the
teacher fusion. This experiment uses equal weights (the Experiment 2 targets); the weighted options of Experiment 3
are defined but not used."""))
C.append(code(lines(363, 433)))
C.append(md("""**What this cell does:** the checkpoint tracker (best validation loss, first best validation accuracy, final epoch;
no early stopping) and `run_student`, which trains one student for 150 epochs. Its `terms` option is the change of
Experiment 5: a switched-off term gets loss weight 0, while the model and the other weights stay exactly the same."""))
C.append(code(lines(435, 492)))
C.append(code(lines(494, 511)))
C.append(md("""**What this cell does:** the paired analysis. `paired_ci` gives the mean of the per-split gains, its 95 % interval
(t distribution) and a Wilcoxon signed-rank p-value. `combine_e5` adds the Experiment 4 reference runs (control, and
the full loss, which Experiment 4 called 'equal'); `analyse_e5` builds the per-split table, all comparisons and the
per-class table; `decide_e5` applies the decision rule. The same functions produced the saved result files."""))
C.append(code(lines(514, 604)))

C.append(md("""## 5. The 10 splits and all student runs

**What this cell does:** for every split it rebuilds the split, checks that its test images are exactly those of Experiment 4,
and prints every saved run of the two new setups (test accuracy at the three checkpoints). A missing run would be trained here
with the Experiment 4 teachers of that split."""))
C.append(code(r'''RO2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
runs = json.loads((RO2_RESULTS_DIR / "runs_primary.json").read_text()) if (RO2_RESULTS_DIR / "runs_primary.json").exists() else []
e4_splits = json.loads((EXP4_RESULTS_DIR / "splits_primary.json").read_text())
all3 = tuple(TEACHER_NAMES)
for k in SPLIT_SEEDS:
    tr, va, te = split_by_counts(y, cn, PAPER_SPLIT_COUNTS["val"], PAPER_SPLIT_COUNTS["test"], k)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "split overlap"
    assert [str(Path(p).relative_to(DATA_DIR)) for p in paths[te]] == e4_splits[str(k)]["test_files"], f"split {k} differs from Experiment 4"
    todo = [(st, sd) for st in E5_SETUPS for sd in E4_SEEDS if not any(r["split"] == k and r["setup"] == st and r["seed"] == sd for r in runs)]
    if todo:
        s = {"class_names": cn, "X_train": X[tr], "y_train": y[tr], "X_val": X[va], "y_val": y[va], "X_test": X[te], "y_test": y[te]}
        s["X_train_aug"], s["y_train_aug"], _ = augment_offline(s["X_train"], s["y_train"], AUG_MULT["primary"], seed=k)
        outs_tr, outs_va = {}, {}
        for tname in TEACHER_NAMES:
            tm, _ = train_teacher(tname, s, f"primary_split{k}")
            outs_tr[tname] = teacher_outputs(tm, s["X_train_aug"]); outs_va[tname] = teacher_outputs(tm, s["X_val"])
            del tm; keras.backend.clear_session()
        for setup, seed in todo:
            t0 = time.time()
            train_m, student, curves, ckpts = run_student(s, outs_tr, outs_va, all3, seed, s["X_train"].shape[1:], fusion="equal", terms=TERMS[setup])
            res = {}
            for c in CKPTS:
                ep, w = ckpts[c]; train_m.set_weights(w)
                te_sc = jsonable(score(student, s["X_test"], s["y_test"], cn)); va_sc = score(student, s["X_val"], s["y_val"], cn)
                res[c] = {"epoch": ep, "val_acc": va_sc["acc"], "test_acc": te_sc["acc"], "test_macro_f1": te_sc["macro_f1"],
                          "test_recall": te_sc["recall"], "cm": te_sc["cm"], "test_pred": te_sc["pred"]}
            runs.append({"split": k, "setup": setup, "terms": list(TERMS[setup]), "k": 3, "seed": seed, "epochs_run": ckpts["final"][0],
                         "train_sec": time.time() - t0, "ckpt": res, "curves": curves})
            (RO2_RESULTS_DIR / "runs_primary.json").write_text(json.dumps(runs))
            del student, train_m; keras.backend.clear_session()
    for r in sorted([r for r in runs if r["split"] == k], key=lambda r: (r["setup"], r["seed"])):
        msg = " | ".join(f"{c}: ep{r['ckpt'][c]['epoch']:3d} test={r['ckpt'][c]['test_acc']:.3f}" for c in CKPTS)
        print(f"  [split {k:2d} {r['setup']:9s}] seed={r['seed']:2d} | {msg} [{r['train_sec'] / 60:4.1f} min] ({'trained now' if todo else 'saved'})")
print(f"Experiment 5 runs: {len(runs)}; all 10 splits match Experiment 4")'''))

C.append(md("""## 6. Results

### 6.1 Mean accuracy of the four setups and the decision rule

**What this cell does:** joins the new runs with the Experiment 4 reference runs (paired by split and seed), shows the mean
test accuracy of each setup, all comparisons with their 95 % intervals, and the decision. Tables are also saved in
`results/ro2_kd/v7_loss_ablation/exp5_notebook/`."""))
C.append(code(r'''OUT_DIR = RO2_RESULTS_DIR / "exp5_notebook"; OUT_DIR.mkdir(exist_ok=True)
e4_runs = json.loads((EXP4_RESULTS_DIR / "runs_primary.json").read_text())
allr = combine_e5(runs, e4_runs)
per_split, comp, rec = analyse_e5(allr, cn)
ORDER = ["control", "kd_only", "feat_only", "full"]
means = per_split[per_split.checkpoint != "final"].groupby(["checkpoint", "setup"]).test_acc.mean().unstack("checkpoint").reindex(ORDER).round(2)
display(means)
per_split.round(3).to_csv(OUT_DIR / "per_split.csv", index=False); comp.to_csv(OUT_DIR / "comparisons.csv", index=False); rec.to_csv(OUT_DIR / "per_class.csv", index=False)
display(comp[comp.in_rule].drop(columns="in_rule"))
print("Decision:", decide_e5(comp))'''))

C.append(md("""### 6.2 Gain over the control on every split

**What this cell does:** for each setup, the paired gain over the control on each of the 10 splits (dots), with the mean and
95 % interval (black). A setup whose black bar stays above the dashed zero line helps."""))
C.append(code(r'''fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, c in zip(axes, CKPTS[:2]):
    w = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values="test_acc")
    for i, st in enumerate(["kd_only", "feat_only", "full"]):
        d = w[st] - w["control"]; r = paired_ci(d)
        ax.scatter(np.full(len(d), i) + np.linspace(-.12, .12, len(d)), d, alpha=.55)
        ax.errorbar(i, r["mean"], yerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]], fmt="s", color="k", capsize=5)
    ax.axhline(0, color="gray", ls="--"); ax.set_xticks(range(3)); ax.set_xticklabels(["soft labels only", "features only", "full"])
    ax.set_ylabel("gain over control (points)"); ax.set_title(f"checkpoint: {c}")
plt.tight_layout(); plt.savefig(OUT_DIR / "gains.png", dpi=150); plt.show()'''))

C.append(md("""### 6.3 Check: intervals corrected for overlapping splits (not part of the pre-set rule)

**What this cell does:** the 10 splits share most of their training images, so the plain intervals are somewhat too narrow.
This cell recomputes the main comparisons with the standard correction for repeated random splits (variance factor
1/n + n_test/n_train)."""))
C.append(code(r'''from scipy import stats
rows = []
for c in CKPTS[:2]:
    w = per_split[per_split.checkpoint == c].pivot(index="split", columns="setup", values="test_acc")
    for a, b in E5_COMPARISONS:
        d = (w[a] - w[b]).values; n = len(d); t = stats.t.ppf(0.975, n - 1); sd = d.std(ddof=1)
        for kind, f in (("plain (pre-set rule)", 1 / n), ("corrected", 1 / n + 30 / 128)):
            h = t * sd * np.sqrt(f)
            rows.append({"checkpoint": c, "comparison": f"{a} - {b}", "interval": kind, "mean": round(d.mean(), 2),
                         "low": round(d.mean() - h, 2), "high": round(d.mean() + h, 2), "above 0": d.mean() - h > 0})
pd.DataFrame(rows).pivot_table(index=["checkpoint", "comparison"], columns="interval", values=["low", "high", "above 0"], aggfunc="first")'''))

C.append(md("""### 6.4 Per-class test recall

**What this cell does:** for each class and setup, recall averaged over splits and seeds, and the paired gain over the control
with its 95 % interval. Each split has 10 blackspot, 11 canker, 5 dieback and 4 healthy test images."""))
C.append(code(r'''rec[rec.checkpoint != "final"]'''))

C.append(md("""### 6.5 Training curves

**What this cell does:** validation accuracy per epoch for each setup, averaged over all splits and seeds (shaded ± sd)."""))
C.append(code(r'''fig, ax = plt.subplots(figsize=(8, 4.5))
for st, col in zip(ORDER, ("tab:gray", "tab:blue", "tab:orange", "tab:green")):
    V = 100 * np.array([r["curves"]["val_acc"] for r in allr if r["setup"] == st])
    ep = np.arange(1, V.shape[1] + 1); mu, sdv = V.mean(0), V.std(0, ddof=1)
    ax.plot(ep, mu, color=col, label=st, lw=1.2); ax.fill_between(ep, mu - sdv, mu + sdv, color=col, alpha=.1)
ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy (%)"); ax.set_title("validation accuracy, mean ± sd over 30 runs"); ax.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "curves.png", dpi=150); plt.show()'''))

C.append(md("""### 6.6 Training time (lab machine, NVIDIA RTX 4000 Ada Generation)

**What this cell does:** summarises the recorded time per new student run."""))
C.append(code(r'''t = pd.Series([r["train_sec"] / 60 for r in runs])
pd.DataFrame({"runs": [len(t)], "mean min": [t.mean()], "min min": [t.min()], "max min": [t.max()], "total hours": [t.sum() / 60]}).round(1)'''))

C.append(md("""## Appendix: self-tests

**What this cell does:** all checks from Experiments 1 to 4, plus for Experiment 5: with the feature weight at 0 the feature head
does not learn while with it on it does, and the comparisons and the mapping of the Experiment 4 reference runs are right on
synthetic runs."""))
C.append(code(lines(607, 754) + "\n\n\nself_tests()"))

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
