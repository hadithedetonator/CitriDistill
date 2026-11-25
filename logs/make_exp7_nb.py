"""Build and execute notebooks/exp7_ro3_field_vs_public.ipynb from notebooks/ro3_run_v9.py (the code that ran).
Saved runs are read from runs_<source>.json; nothing is retrained unless a run is missing.
    ~/citri_env/bin/python logs/make_exp7_nb.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "notebooks" / "ro3_run_v9.py").read_text().split("\n")
RES = ROOT / "CitriDistill/results/ro2_kd/v9_ro3_domain"
OUT = ROOT / "notebooks" / "exp7_ro3_field_vs_public.ipynb"


def lines(a, b):
    return "\n".join(SRC[a - 1:b]).rstrip()


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

from scipy import stats

# ---------------- summary numbers, read from the saved result files ----------------
tab = pd.read_csv(RES / "field_comparisons.csv"); pub = pd.read_csv(RES / "public_test_accuracy.csv")
decision = json.loads((RES / "decision.json").read_text())


def q(prefix, c, cls="all"):
    r = tab[tab.question.str.startswith(prefix) & (tab.checkpoint == c) & (tab["class"] == cls)].iloc[0]
    return f"{r.b:.1f} → {r.a:.1f} ({r.gain:+.2f}, CI {r.ci_low:.2f} to {r.ci_high:.2f}) {'**above 0**' if r.ci_above_0 else 'includes 0'}"


def pacc(cond, setup):
    r = pub[(pub.checkpoint == "best_val_loss") & (pub.condition == cond) & (pub.setup == setup)].iloc[0]
    return f"{r['mean']:.1f} ± {r['std']:.1f}"


summary = f"""## Summary of results

Only the three classes found in both datasets: blackspot, canker, healthy (field 154 photos, public 1,165 photos). No public
photo is a near-copy of a field photo. Main checkpoint: best validation loss (fixed before the run). Field results are per
field photo, averaged over seeds, compared photo by photo (bootstrap 95 % interval). Chance level with 3 classes is 33 %.

**Test accuracy on the 154 field photos (best validation loss), b → a (gain)**

| Question | All field photos | Canker field photos (69) |
|---|---|---|
| Q1 domain gap: public-only → field-only (labels only) | {q('Q1','best_val_loss')} | {q('Q1','best_val_loss','canker')} |
| Q2 public-only: control → soft labels | {q('Q2','best_val_loss')} | {q('Q2','best_val_loss','canker')} |
| Q3 field-only → mixed (labels only) | {q('Q3','best_val_loss')} | {q('Q3','best_val_loss','canker')} |
| Q4 mixed: control → soft labels | {q('Q4','best_val_loss')} | {q('Q4','best_val_loss','canker')} |

**Test accuracy on the public test photos (175), mean ± sd over runs:** public-only {pacc('public_only','control')} %,
field-only {pacc('field_only','control')} %, mixed {pacc('mixed','control')} % (labels only); mixed with soft labels {pacc('mixed','kd_only')} %.

**Findings (decision rules fixed before the run)**

* **Q1 there is a very large domain gap: {'yes' if decision['Q1 domain gap exists (field-only better than public-only on field photos)'] else 'no'}.** A model trained on the public photos reaches only
  about 38 % on field photos, close to chance; a model trained on field photos reaches about 92 %. The opposite direction is just
  as bad: field-only models reach about 34 % on public photos. The worst case is field **blackspot**, which the public-only
  model calls "healthy" in most cases (section 6.3).
* **Q2 distillation does not bridge the gap: {'yes' if decision['Q2 distillation helps across domains (public-only)'] else 'no'}.** Teachers trained on public photos pass on public knowledge;
  with soft labels the public-only student is not better on field photos (and worse at the best-validation-accuracy checkpoint).
* **Q3 adding the public photos does not help the field: {'yes' if decision['Q3 adding public data helps the field'] else 'no'}** (Canker: {'yes' if decision['Q3 adding public data helps field Canker'] else 'no'}). The 342 public Canker photos
  do not improve field Canker recall.
* **Q4 distillation in the mixed setting: {'yes' if decision['Q4 distillation helps when mixed'] else 'no'}** at the main checkpoint (it helps at the best-validation-accuracy
  checkpoint, section 6.1, which is not the main rule).
* Observation, not a pre-set question: a single mixed model works on **both** domains (about 93 % on field and 95 % on public
  photos), while each single-domain model fails on the other domain.
* The two datasets look very different to the model. Why (for example different photo types or backgrounds) is not
  measured here; it should be checked by looking at the photos.
"""

C = []
C.append(md(r"""Abdul Hadi i257817

# Experiment 7 (RO3): Field versus public data, with and without distillation

**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026 (AgriVision-L5), which reports 94.70 % on the public data
and uses it as a second dataset.

**Question (RQ3).** Does a model trained on one dataset work on the other (domain shift)? Does distillation help it transfer?
Does adding the large public dataset help the small field dataset, especially Canker?

**Design.** Only the classes present in both datasets: blackspot, canker, healthy (field 154 photos, public 1,165).

| Condition | Trained on | Epoch chosen on | Tested on |
|---|---|---|---|
| Public only | public training split (815 photos) | public validation | all 154 field photos, and the public test split (175) |
| Field only | field fold (5-fold CV, about 100 photos) | field validation (23) | the fold's field test photos, and the public test split |
| Mixed | public training split + field fold | field validation | the fold's field test photos, and the public test split |

Each condition: labels only (control) and soft labels from three teachers trained on the same data; seeds 11 and 23.
Public photos that are near-copies of field photos would be removed from training (there were none).

**Decision rules (fixed before the run).** Main checkpoint: best validation loss (Experiment 6 showed the accuracy rule
over-fits small validation sets). Q1 domain gap, Q2 distillation across domains, Q3 public data helps the field (also Canker),
Q4 distillation in the mixed setting: each answered "yes" only if the per-photo 95 % interval is above 0.
"""))
C.append(md(summary + r"""
**How this notebook runs.** This is the code of `notebooks/ro3_run_v9.py`, which trained the 44 runs on the lab machine
(NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0, Keras 3.13.2) on 24 to 25 Nov 2026, one process per unit. When executed,
the design is rebuilt and checked against the saved one and the runs are read from `runs.json`; nothing is retrained.
"""))
C.append(md("""## 0. Setup

**What this cell does:** imports the libraries, sets the folders and the training settings (150 epochs, batch 15,
learning rate 0.001, 'valid' padding, the paper's augmentation), the same as RO1 and Experiments 1 to 3."""))
C.append(code("import os, json, time, math, itertools, platform\nfrom pathlib import Path\n\n"
              'os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")\n' + lines(50, 58) +
              "\nimport matplotlib.pyplot as plt\npd.set_option('display.precision', 4); pd.set_option('display.width', 200)\n\n"
              "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n" + lines(64, 68) +
              '\n\nRUN_TAG = "v9_ro3_domain"     # Experiment 7 output folder\nQUICK_RUN = False\n\n' + lines(75, 95)))

C.append(md("""## 1. Image loading and the split function

**What this cell does:** defines how images are read (256 x 256, kept as 0-255 integers, files sorted) and
`split_by_counts`, which draws validation and test images per class with the base paper's counts
(validation 9/10/4/4, test 10/11/5/4; the remaining 128 images are for training). A different split seed gives a
different random split with the same counts."""))
C.append(code(lines(99, 134)))
C.append(md("**What this cell does:** loads the photos of the three classes found in both datasets (blackspot, canker, healthy) from the field and the public data."))
C.append(code('Xf, yf, cf, pf = load_source(PRIMARY_DIR, ["blackspot", "canker", "healthy"])\n'
              'Xp, yp, cp, pp = load_source(SECONDARY_DIR, ["blackspot", "canker", "healthy"])\n'
              'print(f"field: {len(yf)} photos {np.bincount(yf).tolist()}; public: {len(yp)} photos {np.bincount(yp).tolist()}; classes {cf}")'))

C.append(md("""## 2. Near-duplicate check, augmentation, batch feeder

**What this cell does:** the near-duplicate fingerprint (dHash), the paper's augmentation (applied to each split's
training images only) and the batch feeder, all unchanged from Experiments 1 to 3."""))
C.append(code(lines(138, 149) + "\n\n\n" + lines(152, 186)))
C.append(code(lines(189, 218)))

C.append(md("""## 3. AgriVision-L5 and size helpers

**What this cell does:** builds AgriVision-L5 and checks its 206,372 parameters. The deployed student is exactly this model."""))
C.append(code(lines(221, 259) + r'''


m = build_agrivision_l5(num_classes=4)
print(f"AgriVision-L5 (4 classes): {m.count_params():,} parameters, {trainable_kb(m):.2f} KB trainable")
assert m.count_params() == 206_372
del m; keras.backend.clear_session()'''))

C.append(md("""## 4. Teachers, student, loss and checkpoint rule

**What this cell does:** the teacher and distillation settings (unchanged, not tuned). The Experiment 7 design is defined
with the analysis functions below."""))
C.append(code(lines(263, 288) + "\n" + lines(292, 303) + r'''

print(f"{RO2_EPOCHS} epochs; checkpoints: {CKPTS}")'''))
C.append(md("""**What this cell does:** builds and fine-tunes a teacher (8 epochs with the backbone frozen, then 12 epochs
fully trainable, early stopping on validation loss). In this experiment each teacher is saved per split
(`<teacher>_primary_split<k>.weights.h5`); in this experiment the
teachers are fine-tuned again on every fold (here per unit: `<teacher>_ro3_<unit>.weights.h5`). `teacher_outputs` gives the class scores and image features the student copies."""))
C.append(code(lines(306, 352)))
C.append(code(lines(355, 370)))
C.append(md("""**What this cell does:** the student (AgriVision-L5 plus two training-only outputs, removed after training) and the
teacher fusion. This experiment uses equal weights (the Experiment 2 targets); the weighted options of Experiment 3
are defined but not used."""))
C.append(code(lines(372, 442)))
C.append(md("""**What this cell does:** the checkpoint tracker (best validation loss, first best validation accuracy, final epoch;
no early stopping) and `run_student`, which trains one student for 150 epochs. Its `terms` option (from Experiment 5)
switches the feature term off for the soft-labels-only student."""))
C.append(code(lines(444, 501)))
C.append(code(lines(503, 520)))
C.append(md("""**What this cell does:** the analysis functions of Experiments 4 to 7. For Experiment 7: `SHARED` are the three
shared classes, `e7_units` lists the work units, `cross_near_dups` finds public photos that are near-copies of field photos,
`e7_paired` compares two conditions photo by photo (bootstrap over field photos), `E7_QUESTIONS` lists the questions,
`analyse_e7` builds the tables and `decide_e7` applies the decision rules."""))
C.append(code(lines(523, 756)))

C.append(md("""## 5. Design check and all runs

**What this cell does:** rebuilds the public split and the 5 field folds, checks them against the saved design, repeats the
check for public photos that are near-copies of field photos, and lists every saved run with its field and public test accuracy."""))
C.append(code(r'''RO2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
design = json.loads((RO2_RESULTS_DIR / "design.json").read_text()); runs = json.loads((RO2_RESULTS_DIR / "runs.json").read_text())
p_tr, p_va, p_te = split_stratified(yp, SPLIT_SEED)
assert [str(Path(pp[i]).relative_to(DATA_DIR)) for i in p_te] == design["public_test_files"]
ff = cv_folds(yf, E7_REP, n_folds=E7_FIELD_FOLDS, n_val=E7_FIELD_VAL)
assert [f["test"].tolist() for f in ff] == [f["test"] for f in design["field_folds"]]
dup_idx, dist = cross_near_dups(Xf, Xp)
print(f"public split {len(p_tr)}/{len(p_va)}/{len(p_te)}; field folds as saved; public near-copies of field photos: {len(dup_idx)} "
      f"(smallest fingerprint distance {int(dist.min())}, threshold {NEAR_DUP_HAMMING})")
rows = [{"unit": r["unit"], "condition": r["condition"], "setup": r["setup"], "seed": r["seed"], "train photos": r["n_train"],
         "field test photos": len(r["field_idx"]), **{f"field acc ({c})": round(100 * r["ckpt"][c]["field_acc"], 1) for c in CKPTS[:2]},
         **{f"public acc ({c})": round(100 * r["ckpt"][c]["public_acc"], 1) for c in CKPTS[:2]}, "min": round(r["train_sec"] / 60, 1)} for r in runs]
print(len(runs), "runs"); pd.DataFrame(rows)'''))

C.append(md("""## 6. Results

### 6.1 The four questions (field photos, per-photo comparison)

**What this cell does:** for every question and checkpoint, the accuracy of the two compared models on the same field photos,
the gain, its 95 % bootstrap interval, and the decision. Tables are also saved in `results/ro2_kd/v9_ro3_domain/exp7_notebook/`."""))
C.append(code(r'''OUT_DIR = RO2_RESULTS_DIR / "exp7_notebook"; OUT_DIR.mkdir(exist_ok=True)
tab, pub = analyse_e7(runs, yf, SHARED)
tab.to_csv(OUT_DIR / "field_comparisons.csv", index=False); pub.to_csv(OUT_DIR / "public_test_accuracy.csv", index=False)
display(tab[(tab["class"] == "all") & (tab.checkpoint != "final")])
print("Decision (best validation loss):", decide_e7(tab))'''))

C.append(md("""### 6.2 Accuracy on each domain

**What this cell does:** bar chart of mean test accuracy of every condition on field photos and on public photos (labels only
and soft labels, best-validation-loss checkpoint). The dashed line is chance level (33 %)."""))
C.append(code(r'''rows = []
for cond in ("public_only", "field_only", "mixed"):
    for setup in ("control", "kd_only"):
        rr = [r for r in runs if r["condition"] == cond and r["setup"] == setup]
        n_ok = sum(int((np.asarray(r["ckpt"]["best_val_loss"]["field_pred"]) == yf[np.asarray(r["field_idx"])]).sum()) for r in rr)
        n_all = sum(len(r["field_idx"]) for r in rr)
        rows.append({"condition": cond, "setup": setup, "field photos %": 100 * n_ok / n_all,
                     "public test photos %": 100 * np.mean([r["ckpt"]["best_val_loss"]["public_acc"] for r in rr])})
acc = pd.DataFrame(rows); display(acc.round(1))
fig, ax = plt.subplots(figsize=(9, 4)); w = .2; xs = np.arange(3)
for i, (setup, dom) in enumerate([("control", "field photos %"), ("kd_only", "field photos %"), ("control", "public test photos %"), ("kd_only", "public test photos %")]):
    v = [acc[(acc.condition == c) & (acc.setup == setup)][dom].iloc[0] for c in ("public_only", "field_only", "mixed")]
    ax.bar(xs + (i - 1.5) * w, v, w, label=f"{dom.split(' %')[0]}, {'soft labels' if setup == 'kd_only' else 'labels only'}")
ax.axhline(100 / 3, ls="--", color="gray"); ax.set_xticks(xs); ax.set_xticklabels(["trained on public", "trained on field", "trained on both"])
ax.set_ylabel("test accuracy %"); ax.set_ylim(0, 100); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT_DIR / "domains.png", dpi=150); plt.show()'''))

C.append(md("""### 6.3 What the cross-domain models get wrong

**What this cell does:** confusion matrices (all runs, labels only, best-validation-loss checkpoint): the public-only model on
field photos, and the field-only model on public photos. Rows are true classes, columns predictions."""))
C.append(code(r'''yt = np.asarray(design["y_public_test"])
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (cond, title) in zip(axes, [("public_only", "trained on public, tested on FIELD"), ("field_only", "trained on field, tested on PUBLIC")]):
    cm = np.zeros((3, 3), int)
    for r in runs:
        if r["condition"] == cond and r["setup"] == "control":
            truth = yf[np.asarray(r["field_idx"])] if cond == "public_only" else yt
            pred = r["ckpt"]["best_val_loss"]["field_pred" if cond == "public_only" else "public_pred"]
            for t_, p_ in zip(truth, pred): cm[t_, p_] += 1
    ax.imshow(cm, cmap="Oranges")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(SHARED); ax.set_yticks(range(3)); ax.set_yticklabels(SHARED)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR / "cross_domain_confusion.png", dpi=150); plt.show()'''))

C.append(md("""### 6.4 Per-class results for the four questions

**What this cell does:** the same comparisons per class (best-validation-loss checkpoint)."""))
C.append(code(r'''tab[(tab.checkpoint == "best_val_loss") & (tab["class"] != "all")]'''))

C.append(md("""### 6.5 Teachers

**What this cell does:** test accuracy of the three teachers of each unit on field and public test photos. Teachers trained on
one domain fail on the other as well."""))
C.append(code(r'''trow = []
for f in sorted((RO2_RESULTS_DIR).glob("teacher_scores_*.json")):
    d = json.loads(f.read_text())
    for t, v in d["teachers"].items():
        trow.append({"unit": d["unit"], "teacher": t, "field test %": 100 * v["field_test"]["acc"], "public test %": 100 * v["public_test"]["acc"]})
pd.DataFrame(trow).round(1)'''))

C.append(md("""### 6.6 Training time (lab machine, NVIDIA RTX 4000 Ada Generation)

**What this cell does:** summarises the recorded time per student run for each condition."""))
C.append(code(r'''pd.DataFrame([{"condition": r["condition"], "min": r["train_sec"] / 60} for r in runs]).groupby("condition")["min"].agg(["size", "mean", "sum"]).round(1)'''))

C.append(md("""## Appendix: self-tests

**What this cell does:** all checks from Experiments 1 to 6, plus for Experiment 7: the shared-class folds (154 photos, 23
validation photos per fold), the work units, the near-copy check between datasets, and the paired field-photo comparison."""))
C.append(code(lines(759, 948) + "\n\n\nself_tests()"))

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
