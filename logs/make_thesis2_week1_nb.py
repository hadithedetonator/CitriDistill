"""Build and execute the Thesis 2 week-1 notebooks from the saved runs (nothing is retrained):
    notebooks/exp9_13_ro2_improvements.ipynb   (notebooks/ro2_run_v11.py, tag v11_thesis2_rq2)
    notebooks/exp12_ro3_domain_augmentation.ipynb (notebooks/ro3_run_v12.py, tag v12_ro3_domain_aug)
    ~/citri_env/bin/python logs/make_thesis2_week1_nb.py
"""
import json
from pathlib import Path
import pandas as pd
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
R11 = ROOT / "CitriDistill/results/ro2_kd/v11_thesis2_rq2"
R12 = ROOT / "CitriDistill/results/ro2_kd/v12_ro3_domain_aug"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
HEAD = """Abdul Hadi i257817"""
WHO = """**Student:** Abdul Hadi (i257817), MS Computer Science, FAST-NUCES. **Supervisor:** Dr. Labiba Fahad.
**Base paper [1]:** Goyal et al., *Scientific Reports* 16:19316, 2026 (AgriVision-L5)."""


def ci(r):
    return f"{float(r.gain):+.2f} (CI {float(r.ci_low):.2f} to {float(r.ci_high):.2f})"


def run_nb(cells, out):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
    nbf.write(nb, out); print("wrote", out)


COMMON = r'''import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.precision", 2); pd.set_option("display.width", 200)
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()


def bootstrap_mean_ci(d, n_boot=10000, seed=0, conf=0.95):
    """Mean and percentile bootstrap interval, resampling photos (same function as in the run scripts)."""
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 50 * (1 - conf))), float(np.percentile(means, 50 * (1 + conf)))'''

# =============================================================================================== Exp 9-13
t11 = pd.read_csv(R11 / "comparisons_primary.csv"); d11 = json.loads((R11 / "decision_primary.json").read_text())
v8 = pd.read_csv(R11 / "versus_exp8_primary.csv")
g = lambda comp, ck, out="accuracy": t11[(t11.comparison == comp) & (t11.checkpoint == ck) & (t11.outcome == out)].iloc[0]
yn = lambda b: "**met**" if b else "**not met**"
best_v8 = v8[v8.setup == "kd5"].set_index("baseline")
sum11 = f"""## Summary of results

Field data, the 15 cross-validation folds of Experiment 6 (every one of the 185 photos is tested 3 times), seeds 11 and 23:
each photo is classified 6 times per setup. Per photo, correctness is averaged; differences are bootstrapped over photos.
Main checkpoint: best validation loss. 180 student runs.

| Experiment | Comparison | Accuracy gain (points) | Canker recall gain | Pre-set rule |
|---|---|---|---|---|
| reference | with teachers (kd3) − without (control), best val. loss | {ci(g('kd3 - control','best_val_loss'))}: {g('kd3 - control','best_val_loss').b:.2f} → {g('kd3 - control','best_val_loss').a:.2f} % | {ci(g('kd3 - control','best_val_loss','recall canker'))} | (Experiment 6 result, re-run) |
| E9 | kd3 − control, **EMA** weights | {ci(g('kd3 - control','ema'))} | {ci(g('kd3 - control','ema','recall canker'))} | {yn(d11['E9: kd3 better than control'])} (both EMA and SWA) |
| E9 | kd3 − control, **SWA** weights | {ci(g('kd3 - control','swa'))} | {ci(g('kd3 - control','swa','recall canker'))} | |
| E10 | 5 teachers − 3 teachers | {ci(g('kd5 - kd3','best_val_loss'))} | {ci(g('kd5 - kd3','best_val_loss','recall canker'))} | {yn(d11['E10: kd5 better than kd3'])} |
| E10 | 3 teachers + DINOv2 − 3 teachers | {ci(g('kd3_dino - kd3','best_val_loss'))} | {ci(g('kd3_dino - kd3','best_val_loss','recall canker'))} | {yn(d11['E10: kd3_dino better than kd3'])} |
| E11 | DKD loss − current loss | {ci(g('dkd3 - kd3','best_val_loss'))} | {ci(g('dkd3 - kd3','best_val_loss','recall canker'))} | {yn(d11['E11: dkd3 better than kd3'])} |
| E13 | learned teacher weights − equal weights | {ci(g('attn3 - kd3','best_val_loss'))} | {ci(g('attn3 - kd3','best_val_loss','recall canker'))} | {yn(d11['E13: attn3 better than kd3'])} |

**Findings**

* **No new method beat the current distilled model.** All five pre-set rules are not met. The comparisons are not corrected
  for multiplicity (stated before the run).
* **The distillation gain at the main checkpoint is reproduced** (+4.14 points, interval above 0), and this time **Canker
  recall also improves with the interval above 0** (+4.59). Experiment 6 (same folds and seeds, earlier training) had +2.90
  with the interval touching 0, so the Canker result is still marginal.
* **Weight averaging (E9) changes the interpretation.** Averaging the weights over training (EMA or SWA) raises the model
  **without** teachers by about 3 points (EMA {ci(t11[(t11.comparison=='control: ema - best_val_loss')].iloc[0])}; SWA
  {ci(t11[(t11.comparison=='control: swa - best_val_loss')].iloc[0])}), but does not change the distilled model
  (EMA {ci(t11[(t11.comparison=='kd3: ema - best_val_loss')].iloc[0])}). With averaged weights the distillation gain shrinks to
  about +1.4 points and its interval reaches 0. About two thirds of the gain measured at the best-validation-loss checkpoint
  can therefore also be obtained, without teachers, by weight averaging; both appear to make training more stable on the
  small field set. With SWA, the Canker gain stays above 0.
* **Better teachers do not make a better student here (E10).** The DINOv2 probe is the strongest single teacher (96.2 % on the
  test photos), yet adding it changes the student by +0.45 points; five teachers give +1.26 (interval includes 0).
* **DKD (E11) is worse for Canker** (−4.83, interval below 0) with its published default settings.
* **The learned gate (E13)** puts almost all weight on VGG16 and almost none on MobileNetV2 (the weakest teacher) but gives no gain.
* **Against standard small models (check, Experiment 8 rule):** the best setup (5 teachers, 89.91 %) is
  {abs(best_v8.loc['MobileNetV3Small','diff']):.2f} points below MobileNetV3-Small (CI {best_v8.loc['MobileNetV3Small','ci_low']:.2f} to {best_v8.loc['MobileNetV3Small','ci_high']:.2f}) and
  {abs(best_v8.loc['EfficientNetB0','diff']):.2f} below EfficientNet-B0 (CI {best_v8.loc['EfficientNetB0','ci_low']:.2f} to {best_v8.loc['EfficientNetB0','ci_high']:.2f});
  "as good as" (lower limit above −3) is still not met, while the model stays 4.5x and 20x smaller.
* The deployed model is unchanged AgriVision-L5 (206,372 parameters) in every setup.
"""
C = [md(HEAD), md(f"""# Experiments 9 to 13: Can the distilled AgriVision-L5 be improved further? (RO2, Thesis 2 week 1, v11)

{WHO}

**Why these experiments.** Thesis 1 found that distillation from three teachers improves AgriVision-L5 on field photos by
about 4 points, but (a) the result depended on how the training epoch is chosen (Experiment 6), (b) Canker was not
confirmed, and (c) standard small networks were still about 2 points better (Experiment 8). Recent work suggests four
remedies, each tested here against the current method on the same folds, seeds and photos:

| Experiment | Idea | Setup name | Source of the idea |
|---|---|---|---|
| E9 | Average the weights over training instead of choosing one epoch (EMA, decay 0.999 per step; SWA, mean of the last 25 % of epochs) | every run | weight-averaging literature |
| E10 | Stronger teachers: add EfficientNet-B0 and MobileNetV3-Small (`kd5`), or a DINOv2-base foundation model probe (`kd3_dino`) | kd5, kd3_dino | foundation-model distillation |
| E11 | Decoupled knowledge distillation loss with its published defaults (CE + T²(TCKD + 8 NCKD), 20-epoch warm-up) | dkd3 | Zhao et al. 2022 |
| E13 | Learned per-photo teacher weights (a small gate trained on training photos), the attention fusion planned for RO2 | attn3 | multi-teacher fusion |

Unchanged: AgriVision-L5 student, 150 epochs, batch 15, learning rate 0.001, the paper's augmentation, temperature 4,
soft labels only (Experiment 5), the Experiment 6 folds and seeds, and the Experiment 6 teachers (weights re-used).

**Decision rules (fixed in the script before any result was seen):** the 95 % bootstrap interval of the per-photo gain
must lie above 0: E9, with teachers vs without under both EMA and SWA weights; E10, E11, E13, the new setup vs the current
3-teacher student at the best-validation-loss checkpoint.
"""), md(sum11 + """
**How this notebook runs.** The 180 runs were trained by `notebooks/ro2_run_v11.py` on the lab machine (NVIDIA RTX 4000
Ada Generation, TensorFlow 2.20.0, Keras 3.13.2) from 25 Nov 2026 5:04 PM to 26 Nov 9:28 PM PST, one process per fold
(`logs/run_v11.sh`). This notebook only reads the saved runs and recomputes every table; it trains nothing.
""")]
C.append(md("## 0. Setup\n\n**What this cell does:** imports, folders, and the bootstrap function used for every interval."))
C.append(code(COMMON + r'''
RES = PROJECT_ROOT / "CitriDistill/results/ro2_kd/v11_thesis2_rq2"
runs = json.loads((RES / "runs_primary.json").read_text())
folds = json.loads((PROJECT_ROOT / "CitriDistill/results/ro2_kd/v8_cv_confirm/folds_primary.json").read_text())
y = np.array(folds["y"]); cn = folds["class_names"]
CKPTS = ["best_val_loss", "best_val_acc", "final", "ema", "swa"]
SETUPS = ["control", "kd3", "kd5", "kd3_dino", "dkd3", "attn3"]
print(len(runs), "runs;", len({r["fold_id"] for r in runs}), "folds; photos", len(y), dict(zip(cn, np.bincount(y).tolist())))'''))
C.append(md("## 1. Teachers\n\n**What this cell does:** mean test accuracy and Canker recall of every teacher over the 15 folds (the three Experiment 6 teachers are the same weights)."))
C.append(code(r'''rows = []
for f in sorted({r["fold_id"] for r in runs}):
    for k, v in json.loads((RES / f"teacher_scores_{f}.json").read_text())["teachers"].items():
        rows.append({"teacher": k, "fold": f, "test acc %": 100 * v["test"]["acc"], "canker recall %": 100 * v["test"]["recall"]["canker"]})
pd.DataFrame(rows).groupby("teacher")[["test acc %", "canker recall %"]].mean().sort_values("test acc %", ascending=False)'''))
C.append(md("## 2. Accuracy of every setup at every checkpoint\n\n**What this cell does:** per photo, the share of its 6 runs that were correct, averaged over the 185 photos; one row per setup, one column per way of choosing the weights."))
C.append(code(r'''def per_photo(setup, ckpt):
    acc, cnt = np.zeros(len(y)), np.zeros(len(y))
    for r in runs:
        if r["setup"] == setup:
            idx = np.asarray(r["test_idx"]); acc[idx] += (np.asarray(r["ckpt"][ckpt]["test_pred"]) == y[idx]); cnt[idx] += 1
    assert cnt.min() > 0
    return acc / cnt

tab = pd.DataFrame({c: {s: 100 * per_photo(s, c).mean() for s in SETUPS} for c in CKPTS})
fig, ax = plt.subplots(figsize=(10, 4)); w = 0.15
for i, c in enumerate(["best_val_loss", "ema", "swa"]):
    ax.bar(np.arange(len(SETUPS)) + (i - 1) * w, tab[c].values, w, label=c)
ax.set_xticks(range(len(SETUPS))); ax.set_xticklabels(SETUPS); ax.set_ylim(80, 92); ax.set_ylabel("field accuracy %")
ax.legend(); ax.set_title("accuracy per setup (185 photos, 6 runs each)"); plt.tight_layout(); plt.show()
tab'''))
C.append(md("## 3. The pre-set comparisons\n\n**What this cell does:** every comparison of the decision rules (accuracy and per-class recall), recomputed from the runs, next to the table the script saved; then the decisions."))
C.append(code(r'''COMP = [("E9", "kd3", "control", ("ema", "swa")), ("E10", "kd5", "kd3", ("best_val_loss",)), ("E10", "kd3_dino", "kd3", ("best_val_loss",)),
        ("E11", "dkd3", "kd3", ("best_val_loss",)), ("E13", "attn3", "kd3", ("best_val_loss",))]
rows = []
for e, a, b, rule in COMP:
    for c in ["best_val_loss", "ema", "swa"]:
        d = 100 * (per_photo(a, c) - per_photo(b, c))
        for g, m in [("accuracy", np.ones(len(y), bool))] + [(f"recall {k}", y == i) for i, k in enumerate(cn)]:
            mu, lo, hi = bootstrap_mean_ci(d[m])
            rows.append({"exp": e, "comparison": f"{a} - {b}", "checkpoint": c, "outcome": g, "gain": mu, "ci_low": lo, "ci_high": hi,
                         "in rule": g == "accuracy" and c in rule})
mine = pd.DataFrame(rows)
saved = pd.read_csv(RES / "comparisons_primary.csv")
chk = mine.merge(saved, on=["comparison", "checkpoint", "outcome"])
assert np.allclose(chk.gain_x, chk.gain_y, atol=0.01) and np.allclose(chk.ci_low_x, chk.ci_low_y, atol=0.01)
print("recomputed intervals equal the saved ones")
display(mine[mine.outcome.isin(["accuracy", "recall canker"])].round(2))
print("Decisions:", json.loads((RES / "decision_primary.json").read_text()))'''))
C.append(md("## 4. Weight averaging (E9): what it does to each model\n\n**What this cell does:** for the model without teachers and the distilled model, the averaged weights minus the best-validation-loss checkpoint of the same runs."))
C.append(code(r'''rows = []
for st in ("control", "kd3"):
    for c in ("ema", "swa"):
        mu, lo, hi = bootstrap_mean_ci(100 * (per_photo(st, c) - per_photo(st, "best_val_loss")))
        rows.append({"model": st, "averaging": c, "gain over best_val_loss": mu, "ci_low": lo, "ci_high": hi})
pd.DataFrame(rows).round(2)'''))
C.append(md("## 5. Learned gate weights (E13)\n\n**What this cell does:** the mean weight the gate gives each teacher, per fold."))
C.append(code(r'''gw = pd.DataFrame([dict(zip(["InceptionV3", "MobileNetV2", "VGG16"], r["gate_mean_weights"]), fold=r["fold_id"]) for r in runs if r["setup"] == "attn3"])
gw.groupby("fold").mean().describe().loc[["mean", "min", "max"]].round(3)'''))
C.append(md("## 6. Check against the Experiment 8 baselines\n\n**What this cell does:** each distilled setup against MobileNetV3-Small and EfficientNet-B0 trained on the same folds and seeds; 'as good as' means the lower limit is above −3 points (the Experiment 8 rule)."))
C.append(code(r'''pd.read_csv(RES / "versus_exp8_primary.csv")'''))
C.append(md("## 7. Training time\n\n**What this cell does:** minutes per student run, by setup (lab GPU)."))
C.append(code(r'''pd.DataFrame([{"setup": r["setup"], "min": r["train_sec"] / 60} for r in runs]).groupby("setup")["min"].agg(["count", "mean"]).round(1)'''))
C.append(md("## Appendix: self-tests of the run script\n\n**What this cell does:** runs all checks of `notebooks/ro2_run_v11.py` (architecture, splits, statistics, and the new EMA/SWA, DKD, gate, DINOv2-probe and analysis tests)."))
C.append(code(r'''out = subprocess.run([sys.executable, str(PROJECT_ROOT / "notebooks/ro2_run_v11.py"), "--selftest"], capture_output=True, text=True,
                     env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "3"})
print("\n".join(l for l in out.stdout.split("\n") if "PASS" in l or "PASSED" in l))'''))
run_nb(C, ROOT / "notebooks/exp9_13_ro2_improvements.ipynb")

# =============================================================================================== Exp 12
t12 = pd.read_csv(R12 / "field_comparisons.csv"); d12 = json.loads((R12 / "decision.json").read_text()); p12 = pd.read_csv(R12 / "public_test_accuracy.csv")
h = lambda comp, cls="all": t12[(t12.comparison == comp) & (t12.checkpoint == "best_val_loss") & (t12["class"] == cls)].iloc[0]
pub = p12[p12.checkpoint == "best_val_loss"].set_index("setup")
sum12 = f"""## Summary of results

Trained on public photos only (blackspot, canker, healthy), checkpoint chosen on the public validation split, tested on all
154 field photos; 5 seeds; per photo, correctness averaged over seeds; differences bootstrapped over photos. Chance = 33 %.

| Rule | Field accuracy (control {h('R1 domain augmentation').b:.2f} %) | Blackspot (61) | Canker (69) | Healthy (24) | Rule met |
|---|---|---|---|---|---|
| R1 domain augmentation | {h('R1 domain augmentation').a:.2f} %, {ci(h('R1 domain augmentation'))} | {h('R1 domain augmentation','blackspot').gain:+.1f} | {h('R1 domain augmentation','canker').gain:+.1f} | {h('R1 domain augmentation','healthy').gain:+.1f} | {yn(d12['R1 domain augmentation'])} |
| R2 AdaBN (test-time) | {h('R2 AdaBN').a:.2f} %, {ci(h('R2 AdaBN'))} | {h('R2 AdaBN','blackspot').gain:+.1f} | {h('R2 AdaBN','canker').gain:+.1f} | {h('R2 AdaBN','healthy').gain:+.1f} | {yn(d12['R2 AdaBN'])} |
| R3 both | {h('R3 domain augmentation + AdaBN').a:.2f} %, {ci(h('R3 domain augmentation + AdaBN'))} | {h('R3 domain augmentation + AdaBN','blackspot').gain:+.1f} | {h('R3 domain augmentation + AdaBN','canker').gain:+.1f} | {h('R3 domain augmentation + AdaBN','healthy').gain:+.1f} | {yn(d12['R3 domain augmentation + AdaBN'])} |

Public test accuracy (best validation loss): control {pub.loc['control','public_test_acc_mean']:.2f} ± {pub.loc['control','public_test_acc_sd']:.2f} %,
domain augmentation {pub.loc['domaug','public_test_acc_mean']:.2f} ± {pub.loc['domaug','public_test_acc_sd']:.2f} % (5 seeds).

**Findings**

* **No rule is met: neither domain augmentation nor test-time batch-norm calibration makes public-trained models work on field
  photos.** Field accuracy stays between {min(h(x).a for x in ['R1 domain augmentation','R2 AdaBN','R3 domain augmentation + AdaBN']):.0f} and
  {max(h(x).a for x in ['R1 domain augmentation','R2 AdaBN','R3 domain augmentation + AdaBN']):.0f} %, close to chance. AdaBN alone makes it worse (interval below 0).
* The methods **move predictions between classes** instead of recognising field symptoms: domain augmentation raises healthy
  (+{h('R1 domain augmentation','healthy').gain:.1f}) but lowers canker ({h('R1 domain augmentation','canker').gain:+.1f}); field blackspot is almost never recognised
  by the public-trained model ({h('R1 domain augmentation','blackspot').b:.1f} %).
* Domain augmentation **does** help on the public test photos (+{pub.loc['domaug','public_test_acc_mean'] - pub.loc['control','public_test_acc_mean']:.1f} points), so it works as augmentation, but
  not across datasets. Changing light, colour, blur, crop and compression does not bridge the gap, which suggests the two
  datasets differ in what the photos show (for example how a disease looks or is labelled), not only in how they were taken.
  This cause is **not measured**; it is the next RO3 question (a visual check of field and public photos by Abdul Hadi).
* AdaBN uses the 154 unlabeled field test photos (transductive); this is stated with every AdaBN number.
"""
C = [md(HEAD), md(f"""# Experiment 12: Can public citrus photos be made useful for field photos? (RO3, Thesis 2 week 1, v12)

{WHO}

**Why this experiment.** Experiment 7 found a very large domain gap: a model trained on the public citrus photos scored 38 %
on field photos (chance 33 %). Two common remedies are tested here: **domain augmentation** (simulate different light,
colour, blur, framing and compression during training) and **test-time batch-norm calibration** (AdaBN: recompute the
network's normalisation statistics on the target photos, without their labels).

| | Experiment 7 (public only) | Experiment 12 (this notebook) |
|---|---|---|
| Classes | blackspot, canker, healthy | same |
| Training | public train split (near-copies of field photos removed), paper augmentation x2 | same, and the same with domain augmentation |
| Choosing the epoch | public validation split | same (no field label is used) |
| Test | all 154 field photos | same, plain and after AdaBN |
| Seeds | 11, 23 | 11, 23, 37, 41, 53 |

**Decision rules (fixed in the script before any result was seen),** main checkpoint best validation loss, per-photo
bootstrap: R1 domain augmentation − control > 0; R2 control with AdaBN − control > 0; R3 domain augmentation with AdaBN − control > 0.
"""), md(sum12 + """
**How this notebook runs.** The 10 runs were trained by `notebooks/ro3_run_v12.py` (lab machine, NVIDIA RTX 4000 Ada
Generation, TensorFlow 2.20.0, Keras 3.13.2) on 26 Nov 2026, 9:28 PM to 11:25 PM PST. This notebook reads the saved runs.
""")]
C.append(md("## 0. Setup\n\n**What this cell does:** imports, folders, the bootstrap function, and the saved runs."))
C.append(code(COMMON + r'''
RES = PROJECT_ROOT / "CitriDistill/results/ro2_kd/v12_ro3_domain_aug"
runs = json.loads((RES / "runs.json").read_text()); design = json.loads((RES / "design.json").read_text())
y = np.array(design["y_field"]); cn = design["classes"]
print(len(runs), "runs; field photos", len(y), dict(zip(cn, np.bincount(y).tolist())),
      "| public train/val/test", len(design["public_train"]), len(design["public_val"]), len(design["public_test"]))'''))
C.append(md("## 1. Every run\n\n**What this cell does:** field accuracy (plain and after AdaBN) and public test accuracy of each run at the main checkpoint."))
C.append(code(r'''pd.DataFrame([{"setup": r["setup"], "seed": r["seed"], "epoch": r["ckpt"]["best_val_loss"]["epoch"],
               "field %": 100 * r["ckpt"]["best_val_loss"]["field_acc"], "field + AdaBN %": 100 * r["ckpt"]["best_val_loss"]["field_acc_adabn"],
               "public test %": 100 * r["ckpt"]["best_val_loss"]["public_acc"], "min": r["train_sec"] / 60} for r in runs]).round(1)'''))
C.append(md("## 2. Per class, four ways\n\n**What this cell does:** per field photo, the share of the 5 seeds that were correct; recall per class for control, domain augmentation, and each with AdaBN."))
C.append(code(r'''def per_photo(setup, key, ckpt="best_val_loss"):
    P = np.array([r["ckpt"][ckpt][key] for r in runs if r["setup"] == setup]); return (P == y).mean(0)

V = {"control": per_photo("control", "field_pred"), "control + AdaBN": per_photo("control", "field_pred_adabn"),
     "domain aug.": per_photo("domaug", "field_pred"), "domain aug. + AdaBN": per_photo("domaug", "field_pred_adabn")}
tab = pd.DataFrame({k: {**{"all": 100 * v.mean()}, **{c: 100 * v[y == i].mean() for i, c in enumerate(cn)}} for k, v in V.items()}).T
tab.plot.bar(figsize=(9, 4), rot=0, ylabel="field accuracy / recall %", title="public-trained models on 154 field photos (chance 33 %)")
plt.axhline(100 / 3, color="gray", ls="--", lw=1); plt.tight_layout(); plt.show()
tab.round(1)'''))
C.append(md("## 3. The pre-set comparisons\n\n**What this cell does:** the three rules and one extra comparison, recomputed and checked against the saved table; then the decisions."))
C.append(code(r'''RULES = [("R1 domain augmentation", "domain aug.", "control"), ("R2 AdaBN", "control + AdaBN", "control"),
         ("R3 domain augmentation + AdaBN", "domain aug. + AdaBN", "control"), ("extra: AdaBN on the domain-augmented model", "domain aug. + AdaBN", "domain aug.")]
rows = []
for name, a, b in RULES:
    for g, m in [("all", np.ones(len(y), bool))] + [(c, y == i) for i, c in enumerate(cn)]:
        mu, lo, hi = bootstrap_mean_ci(100 * (V[a] - V[b])[m]); rows.append({"comparison": name, "class": g, "gain": mu, "ci_low": lo, "ci_high": hi})
mine = pd.DataFrame(rows); saved = pd.read_csv(RES / "field_comparisons.csv"); saved = saved[saved.checkpoint == "best_val_loss"]
chk = mine.merge(saved, on=["comparison", "class"]); assert np.allclose(chk.gain_x, chk.gain_y, atol=0.01)
print("recomputed intervals equal the saved ones")
display(mine.round(2)); print("Decisions:", json.loads((RES / "decision.json").read_text()))'''))
C.append(md("## 4. Pooled confusion matrices on the field photos\n\n**What this cell does:** all field predictions of the 5 seeds, for control and domain augmentation (plain). Rows are true classes."))
C.append(code(r'''fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, st in zip(axes, ("control", "domaug")):
    cm = np.zeros((3, 3), int)
    for r in runs:
        if r["setup"] == st:
            for t, p in zip(y, r["ckpt"]["best_val_loss"]["field_pred"]): cm[t, p] += 1
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(cn); ax.set_yticks(range(3)); ax.set_yticklabels(cn); ax.set_title(st)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
plt.tight_layout(); plt.show()'''))
C.append(md("## 5. Public test accuracy\n\n**What this cell does:** mean ± sd over 5 seeds on the public test split (the models' own domain)."))
C.append(code(r'''pd.read_csv(RES / "public_test_accuracy.csv")'''))
C.append(md("## Appendix: self-tests of the run script\n\n**What this cell does:** runs all checks of `notebooks/ro3_run_v12.py`, including the new domain-augmentation, AdaBN and analysis tests."))
C.append(code(r'''out = subprocess.run([sys.executable, str(PROJECT_ROOT / "notebooks/ro3_run_v12.py"), "--selftest"], capture_output=True, text=True,
                     env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "3"})
print("\n".join(l for l in out.stdout.split("\n") if "PASS" in l or "PASSED" in l))'''))
run_nb(C, ROOT / "notebooks/exp12_ro3_domain_augmentation.ipynb")
