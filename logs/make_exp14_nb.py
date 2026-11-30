"""Build and execute notebooks/exp14_ro2_confirmation.ipynb from the saved runs of notebooks/ro2_run_v13.py (nothing is
retrained).
    ~/citri_env/bin/python logs/make_exp14_nb.py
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


R = ROOT / "CitriDistill/results/ro2_kd/v13_ro2_confirm"
t = pd.read_csv(R / "comparisons_primary.csv"); dec = json.loads((R / "decision_primary.json").read_text())
g = lambda comp, ck, out="accuracy": t[(t.comparison == comp) & (t.checkpoint == ck) & (t.outcome == out)].iloc[0]
yn = lambda b: "**met**" if b else "**not met**"
P = dec["primary: accuracy gain above 0 under ema AND swa"]; S = dec["secondary: canker recall gain above 0 under swa"]
summary = f"""## Summary of results

New data partitions (5-fold cross-validation, repetitions 404, 505, 606) and new seeds (31, 47): every one of the 185 field
photos is tested 6 times per setup. Per-photo paired bootstrap (10,000 resamples).

| Weights used | Without teachers | With 3 teachers | Gain (points) | Canker recall gain |
|---|---|---|---|---|
| best validation loss (one epoch) | {g('kd3 - control','best_val_loss').b:.2f} % | {g('kd3 - control','best_val_loss').a:.2f} % | {ci(g('kd3 - control','best_val_loss'))} | {ci(g('kd3 - control','best_val_loss','recall canker'))} |
| **EMA** (average over training) | {g('kd3 - control','ema').b:.2f} % | {g('kd3 - control','ema').a:.2f} % | {ci(g('kd3 - control','ema'))} | {ci(g('kd3 - control','ema','recall canker'))} |
| **SWA** (average of the last 25 % of epochs) | {g('kd3 - control','swa').b:.2f} % | {g('kd3 - control','swa').a:.2f} % | {ci(g('kd3 - control','swa'))} | {ci(g('kd3 - control','swa','recall canker'))} |

**Decision rules (fixed before the run):** primary, accuracy gain above 0 under both EMA and SWA: {yn(P)}; secondary, Canker
recall gain above 0 under SWA: {yn(S)}.

**Findings**

* **The distillation gain is not confirmed once both models use weight averaging** ({ci(g('kd3 - control','ema'))} with EMA,
  {ci(g('kd3 - control','swa'))} with SWA). This repeats Experiment 9 on new partitions and new seeds.
* **Weight averaging alone improves AgriVision-L5** without any teacher: EMA {ci(t[t.comparison=='control: ema - best_val_loss'].iloc[0])},
  SWA {ci(t[t.comparison=='control: swa - best_val_loss'].iloc[0])} over the best-validation-loss checkpoint. The model without
  teachers plus EMA ({g('kd3 - control','ema').b:.2f} %) is more accurate than the distilled model at the best-validation-loss
  checkpoint ({g('kd3 - control','best_val_loss').a:.2f} %).
* At the best-validation-loss checkpoint the distillation gain is smaller than in Experiments 6 and 9 ({ci(g('kd3 - control','best_val_loss'))}).
* Canker is not confirmed under any weights.
* Interpretation: on 185 field photos, most of the earlier distillation gain comes from more stable training (the soft
  labels smooth training in a similar way to averaging the weights), not from extra knowledge passed by the teachers.
  The deployed model is unchanged in every setup (206,372 parameters, same speed).
"""
C = [md(HEAD), md(f"""# Experiment 14: Does distillation still help when both models average their weights? (RO2 confirmation, v13)

{WHO}

**Why this experiment.** Experiment 9 (Thesis 2 week 1) found that averaging the weights during training (EMA or SWA) raised
the model without teachers by about 3 points and left the distilled model unchanged, so the distillation gain shrank to
about 1.4 points with an interval reaching 0. This experiment re-tests that on **new data partitions and new seeds**.

| | Experiment 9 | Experiment 14 (this notebook) |
|---|---|---|
| Partitions | 5-fold CV, repetitions 101, 202, 303 (Experiment 6) | 5-fold CV, repetitions **404, 505, 606** (new) |
| Seeds | 11, 23 | **31, 47** (new) |
| Teachers | Experiment 6 weights re-used | fine-tuned again on every new fold |
| Setups | control and kd3 (and four others) | control and kd3 |

Unchanged: AgriVision-L5, 150 epochs, batch 15, learning rate 0.001, the paper's augmentation, soft labels only (T = 4),
EMA (decay 0.999 per step) and SWA (mean of the last 25 % of epochs) kept in every run.
"""), md(summary + """
**How this notebook runs.** The 60 runs were trained by `notebooks/ro2_run_v13.py` on the lab machine (NVIDIA RTX 4000 Ada
Generation, TensorFlow 2.20.0, Keras 3.13.2) on 30 Nov 2026, 9:45 AM to 8:22 PM PST, one process per fold
(`logs/run_v13.sh`). This notebook reads the saved runs and recomputes every table; it trains nothing.
""")]
C.append(md("## 0. Setup\n\n**What this cell does:** imports, folders, the bootstrap function, the saved runs and folds."))
C.append(code(COMMON + """
RES = PROJECT_ROOT / "CitriDistill/results/ro2_kd/v13_ro2_confirm"
runs = json.loads((RES / "runs_primary.json").read_text()); folds = json.loads((RES / "folds_primary.json").read_text())
y = np.array(folds["y"]); cn = folds["class_names"]
for rep in ("r404", "r505", "r606"):
    assert sorted(sum([f["test"] for f in folds["folds"] if f["id"].startswith(rep)], [])) == list(range(len(y)))
print(len(runs), "runs;", len(folds["folds"]), "folds; every photo tested once per repetition")"""))
C.append(md("## 1. Teachers\n\n**What this cell does:** mean test accuracy and Canker recall of each teacher over the 15 new folds."))
C.append(code("""rows = [{"teacher": k, "test acc %": 100 * v["test"]["acc"], "canker recall %": 100 * v["test"]["recall"]["canker"]}
        for f in folds["folds"] for k, v in json.loads((RES / f"teacher_scores_{f['id']}.json").read_text())["teachers"].items()]
pd.DataFrame(rows).groupby("teacher").mean()"""))
C.append(md("## 2. Accuracy with each way of choosing the weights\n\n**What this cell does:** per photo, the share of its 6 runs that were correct, averaged over the 185 photos."))
C.append(code("""def per_photo(setup, ckpt):
    acc, cnt = np.zeros(len(y)), np.zeros(len(y))
    for r in runs:
        if r["setup"] == setup:
            idx = np.asarray(r["test_idx"]); acc[idx] += (np.asarray(r["ckpt"][ckpt]["test_pred"]) == y[idx]); cnt[idx] += 1
    assert cnt.min() > 0
    return acc / cnt

CK = ["best_val_loss", "best_val_acc", "final", "ema", "swa"]
tab = pd.DataFrame({c: {s: 100 * per_photo(s, c).mean() for s in ("control", "kd3")} for c in CK})
tab.T.plot.bar(figsize=(8, 3.8), rot=0, ylim=(80, 93), ylabel="field accuracy %", title="without (control) vs with teachers (kd3)")
plt.tight_layout(); plt.show(); tab"""))
C.append(md("## 3. The pre-set comparisons\n\n**What this cell does:** kd3 - control for accuracy and every class at each checkpoint, recomputed and checked against the saved table; then the decisions."))
C.append(code("""rows = []
for c in ["best_val_loss", "ema", "swa"]:
    d = 100 * (per_photo("kd3", c) - per_photo("control", c))
    for gname, m in [("accuracy", np.ones(len(y), bool))] + [(f"recall {k}", y == i) for i, k in enumerate(cn)]:
        mu, lo, hi = bootstrap_mean_ci(d[m]); rows.append({"checkpoint": c, "outcome": gname, "gain": mu, "ci_low": lo, "ci_high": hi})
mine = pd.DataFrame(rows); saved = pd.read_csv(RES / "comparisons_primary.csv"); saved = saved[saved.comparison == "kd3 - control"]
chk = mine.merge(saved, on=["checkpoint", "outcome"]); assert np.allclose(chk.gain_x, chk.gain_y, atol=0.01)
print("recomputed intervals equal the saved ones"); display(mine.round(2))
print("Decisions:", json.loads((RES / "decision_primary.json").read_text()))"""))
C.append(md("## 4. What weight averaging does to each model\n\n**What this cell does:** averaged weights minus the best-validation-loss checkpoint of the same runs."))
C.append(code("""rows = []
for st in ("control", "kd3"):
    for c in ("ema", "swa"):
        mu, lo, hi = bootstrap_mean_ci(100 * (per_photo(st, c) - per_photo(st, "best_val_loss")))
        rows.append({"model": st, "averaging": c, "gain over best_val_loss": mu, "ci_low": lo, "ci_high": hi})
pd.DataFrame(rows).round(2)"""))
C.append(md("## 5. Training time\n\n**What this cell does:** minutes per student run (lab GPU)."))
C.append(code("""pd.DataFrame([{"setup": r["setup"], "min": r["train_sec"] / 60} for r in runs]).groupby("setup")["min"].agg(["count", "mean"]).round(1)"""))
C.append(md("## Appendix: self-tests of the run script\n\n**What this cell does:** runs all checks of `notebooks/ro2_run_v13.py`."))
C.append(code("""out = subprocess.run([sys.executable, str(PROJECT_ROOT / "notebooks/ro2_run_v13.py"), "--selftest"], capture_output=True, text=True,
                     env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "3"})
print("\\n".join(l for l in out.stdout.split("\\n") if "PASS" in l or "PASSED" in l))"""))
run_nb(C, ROOT / "notebooks/exp14_ro2_confirmation.ipynb")
