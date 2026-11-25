"""Build and execute notebooks/ro2_checkpoint_understanding.ipynb: a short RO2 progress notebook for the supervisor.
It only reads saved result files (no training), so it runs in seconds. Code cells are collapsed.
    ~/citri_env/bin/python logs/make_supervisor_nb.py
"""
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "ro2_checkpoint_understanding.ipynb"
md = nbf.v4.new_markdown_cell


def code(src):
    c = nbf.v4.new_code_cell(src)
    c.metadata["jupyter"] = {"source_hidden": True}
    return c


C = [md(r"""# RO2 checkpoint: understanding the distillation results

**Abdul Hadi (i257817)** · Supervisor: Dr. Labiba Fahad · FAST-NUCES

**Goal (RO2):** make the small AgriVision-L5 model more accurate by letting it learn from three large models
(InceptionV3, MobileNetV2, VGG16), **without changing its size or speed**.

**Main results so far**
1. The base paper's 92.59 % is a best-epoch validation score on 27 images; on held-out test images the same model scores about 76 to 79 %.
2. One 30-image test set is too small (1 image = 3.3 points), so the main test is repeated on **10 random field splits**.
3. Over 10 splits the distilled model is **+3.67 points** better on field data, better on **10 of 10** splits.
4. The gain comes from the teachers' **soft predictions**; copying their features adds nothing.
5. Size and speed are unchanged: 206,372 parameters, 0.79 MB.
6. A confirmation run with cross-validation (every photo tested, new seeds) confirms the gain (+4.41 points) with the
   best-validation-loss rule, but not with the best-validation-accuracy rule; Canker is still not confirmed.

*Code is hidden; click a cell's left bar to show it. All numbers are read from the result files in `CitriDistill/results/`.*"""),
     code(r'''import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
pd.set_option("display.precision", 2)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
R = ROOT / "CitriDistill/results"
rd = lambda p: json.loads((R / p).read_text())
CN = ["blackspot", "canker", "dieback", "healthy"]
def pm(x): x = np.asarray(x, float); return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}"
def ci(d):
    d = np.asarray(d, float); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return d.mean(), d.mean() - h, d.mean() + h
e4 = rd("ro2_kd/v6_repeated_splits/runs_primary.json"); e5 = rd("ro2_kd/v7_loss_ablation/runs_primary.json")
SPL = [dict(r, setup="full" if r["setup"] == "equal" else r["setup"]) for r in e4] + e5     # 10-split runs, all setups
NAMES = {"control": "Control (labels only)", "kd_only": "Soft predictions only", "feat_only": "Features only", "full": "Full distillation"}
print("loaded:", len(e4), "Experiment 4 runs,", len(e5), "Experiment 5 runs")'''),

     md(r"""## 1. Evaluation metrics used

| Metric | Meaning |
|---|---|
| **Test accuracy** | % of held-out test images classified correctly (never used for training or model choice) |
| **Macro-F1** | average of the per-class F1 scores; every class counts equally, important because classes are unequal in size |
| **Per-class recall** | % of a class's test images found, e.g. how many Canker images are called Canker |
| **Confusion matrix** | which class is mistaken for which |
| **Mean ± sd over seeds** | each setting is trained several times with different random starts; sd shows the spread |
| **Paired gain over 10 splits** | student minus control on the same split, averaged over 10 random splits |
| **95 % confidence interval** | if it is entirely above 0, the gain is unlikely to be luck |
| **Wilcoxon p** | a second, distribution-free test of the paired gains |
| **Parameters, size, FLOPs, CPU time** | model size and speed (CPU time measured on the lab PC) |
| **Two checkpoint rules** | the epoch with the best validation loss, and the epoch with the best validation accuracy; results are given for both |"""),

     md("## 2. Starting point: the baseline (RO1)"),
     code(r'''r1 = pd.read_csv(R / "ro1_baseline/local_v3/ro1_runs.csv"); p = r1[r1.source == "primary"]
pd.DataFrame({"": ["Base paper (reported)", "Our rebuild, validation, best epoch (paper's way)", "Our rebuild, held-out test (5 seeds)"],
              "Field accuracy %": ["92.59 (27 validation images)", pm(p.val_acc_peak), pm(p.test_acc_bestval)]}).set_index("")'''),
     md("The paper's way of reporting gives about 94 %; honest testing on unseen images gives about 76 %. This gap is RO1's finding."),

     md("## 3. The teachers (field data, original split, 30 test images)"),
     code(r'''t = rd("ro2_kd/v3_paper_protocol/teacher_scores_primary.json")["teachers"]
pd.DataFrame({k: {"test accuracy %": 100 * v["test"]["acc"], "macro-F1 %": 100 * v["test"]["macro_f1"],
                  "Canker recall": v["test"]["recall"]["canker"], "parameters (M)": v["eff"]["params"] / 1e6}
              for k, v in t.items()}).T'''),

     md("## 4. Main result: distilled student vs control over 10 field splits"),
     code(r'''def per_split(setup, c, key="test_acc"):
    return pd.Series({k: np.mean([100 * r["ckpt"][c][key] for r in SPL if r["split"] == k and r["setup"] == setup]) for k in range(1, 11)})
rows = []
for c in ("best_val_loss", "best_val_acc"):
    for key, lab in (("test_acc", "accuracy"), ("test_macro_f1", "macro-F1")):
        b, s = per_split("control", c, key), per_split("full", c, key); m, lo, hi = ci(s - b)
        rows.append({"checkpoint": c, "metric": lab, "control %": b.mean(), "distilled %": s.mean(), "gain": m,
                     "95% CI": f"{lo:.2f} to {hi:.2f}", "splits better": f"{int((s > b).sum())}/10",
                     "Wilcoxon p": stats.wilcoxon(s - b).pvalue})
display(pd.DataFrame(rows))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, c in zip(axes, ("best_val_loss", "best_val_acc")):
    b, s = per_split("control", c), per_split("full", c)
    for k in b.index:
        ax.plot([0, 1], [b[k], s[k]], color="tab:green" if s[k] > b[k] else "tab:red", alpha=.7, marker="o")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["control", "distilled"]); ax.set_xlim(-.3, 1.3)
    ax.set_ylabel("test accuracy % (mean of 3 seeds)"); ax.set_title(f"each line = one split ({c})")
plt.tight_layout(); plt.show()'''),
     md("Green line = the distilled model is better on that split. With the best-validation-loss rule it is better on all 10."),

     md("## 5. Which part of distillation helps? (loss ablation, 10 splits)"),
     code(r'''order = ["control", "feat_only", "kd_only", "full"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
rows = []
for ax, c in zip(axes, ("best_val_loss", "best_val_acc")):
    base = per_split("control", c)
    for i, st in enumerate(order):
        v = per_split(st, c); ax.bar(i, v.mean(), color=["tab:gray", "tab:orange", "tab:blue", "tab:green"][i])
        if st != "control":
            m, lo, hi = ci(v - base); rows.append({"checkpoint": c, "setup": NAMES[st], "accuracy %": v.mean(), "gain over control": m,
                                                   "95% CI": f"{lo:.2f} to {hi:.2f}", "helps?": "yes" if lo > 0 else "no"})
    ax.set_xticks(range(4)); ax.set_xticklabels([NAMES[s].replace(" (", "\n(") for s in order], fontsize=8)
    ax.set_ylim(80, 93); ax.set_ylabel("mean test accuracy %"); ax.set_title(c)
plt.tight_layout(); plt.show()
pd.DataFrame(rows)'''),
     md("Soft predictions alone give the largest gain; features alone give none; using both is not better than soft predictions alone."),

     md("## 6. Per-class recall (10 splits, best-validation-loss rule)"),
     code(r'''rows = []
for cls in CN:
    vals = {st: pd.Series({k: np.mean([r["ckpt"]["best_val_loss"]["test_recall"][cls] for r in SPL if r["split"] == k and r["setup"] == st])
                           for k in range(1, 11)}) for st in ("control", "kd_only", "full")}
    m1, l1, h1 = ci(100 * (vals["kd_only"] - vals["control"])); m2, l2, h2 = ci(100 * (vals["full"] - vals["control"]))
    rows.append({"class": cls, "test images per split": {"blackspot": 10, "canker": 11, "dieback": 5, "healthy": 4}[cls],
                 "control": vals["control"].mean(), "soft predictions only": vals["kd_only"].mean(), "full": vals["full"].mean(),
                 "gain soft-only (CI)": f"{m1:+.1f} ({l1:.1f} to {h1:.1f})", "gain full (CI)": f"{m2:+.1f} ({l2:.1f} to {h2:.1f})"})
rec = pd.DataFrame(rows).set_index("class"); display(rec)
rec[["control", "soft predictions only", "full"]].plot.bar(figsize=(8, 3.6), ylim=(0.6, 1.0), rot=0, ylabel="recall")
plt.title("per-class recall, mean over 10 splits"); plt.tight_layout(); plt.show()'''),
     md("Dieback improves clearly. Canker: soft predictions alone give +6.7 points with an interval above 0 under this rule, but not under the best-validation-accuracy rule, and it varies a lot between splits (only 11 Canker test images per split), so it is not yet confirmed."),

     md("## 7. Where Canker errors go (all 10 splits and 3 seeds added)"),
     code(r'''fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, st in zip(axes, ("control", "kd_only")):
    cm = sum(np.asarray(r["ckpt"]["best_val_loss"]["cm"]) for r in SPL if r["setup"] == st)
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4)); ax.set_xticklabels(CN, rotation=30); ax.set_yticks(range(4)); ax.set_yticklabels(CN)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(NAMES[st])
plt.tight_layout(); plt.show()'''),
     md("Most Canker mistakes are predicted as **Blackspot** (both show dark lesions). Soft predictions reduce this confusion."),

     md("## 8. Public dataset (single split, 3 seeds, 259 test images)"),
     code(r'''d = pd.read_csv(R / "ro2_kd/v4_same_checkpoint/decision_secondary.csv")
d = d[d.checkpoint != "final"][["checkpoint", "baseline_mean", "baseline_sd", "student_mean", "student_sd", "gain_points"]]
d.columns = ["checkpoint", "control %", "sd", "distilled %", "sd ", "gain"]; d'''),

     md("## 9. Size and speed (unchanged)"),
     code(r'''e = pd.read_csv(R / "ro2_kd/v4_same_checkpoint/exp2_notebook/efficiency.csv"); e = e[e.source == "primary"].drop(columns="source")
e.set_index("model")'''),
     md("The distilled student is AgriVision-L5 itself (training-only parts removed): about 100x smaller than InceptionV3. CPU time is on the lab PC only."),

     md("## 10. Confirmation: 5-fold cross-validation x 3, every photo tested, new seeds (Experiment 6)"),
     code(r"""i6 = pd.read_csv(R / "ro2_kd/v8_cv_confirm/image_level_primary.csv"); i6 = i6[i6.checkpoint != "final"]
i6 = i6[i6.outcome.isin(["accuracy", "recall canker", "recall dieback"])].copy()
i6["95% CI"] = i6.boot_ci_low.round(2).astype(str) + " to " + i6.boot_ci_high.round(2).astype(str)
i6[["checkpoint", "outcome", "images", "control", "soft_only", "gain", "95% CI", "ci_above_0"]].rename(columns={"soft_only": "soft predictions only", "ci_above_0": "confirmed?"})"""),
     md("With the best-validation-loss rule the gain is confirmed (+4.41 points, higher on 14 of 15 folds). With the best-validation-accuracy rule it is not: with only 27 validation images that rule picks early epochs and over-fits the validation set. Canker is not confirmed."),

     md("## 11. RO3: field versus public data (Experiment 7, shared classes blackspot / canker / healthy)"),
     code(r"""t7 = pd.read_csv(R / "ro2_kd/v9_ro3_domain/public_test_accuracy.csv"); t7 = t7[t7.checkpoint == "best_val_loss"]
r7 = json.loads((R / "ro2_kd/v9_ro3_domain/runs.json").read_text()); d7 = json.loads((R / "ro2_kd/v9_ro3_domain/design.json").read_text()); y7 = np.array(d7["y_field"])
rows = []
for cond, lab in (("public_only", "trained on public"), ("field_only", "trained on field"), ("mixed", "trained on both")):
    rr = [r for r in r7 if r["condition"] == cond and r["setup"] == "control"]
    f = 100 * sum(int((np.asarray(r["ckpt"]["best_val_loss"]["field_pred"]) == y7[np.asarray(r["field_idx"])]).sum()) for r in rr) / sum(len(r["field_idx"]) for r in rr)
    rows.append({"model": lab, "accuracy on field photos %": f, "accuracy on public photos %": t7[(t7.condition == cond) & (t7.setup == "control")]["mean"].iloc[0]})
pd.DataFrame(rows).set_index("model").round(1)"""),
     md("A model trained on one dataset fails on the other (chance is 33 %). Distillation does not fix this, and adding the public photos does not improve field accuracy or Canker. One model trained on both works on both."),

     md(r"""## 12. What did not work, and open points

- Giving more weight to the better teacher did **not** help (Experiment 3).
- Canker improvement is **not yet confirmed**: 11 Canker test images per split are too few, and re-splitting the same 185 photos cannot fix that.
- Proposed next: comparison with other small models, and checking why the two datasets differ so much.

Full details: notebooks `exp1` to `exp5` and `CHANGELOG.md` in the repository."""),
     ]

nb = nbf.v4.new_notebook(cells=C)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
nbf.write(nb, OUT)
print("wrote", OUT)
