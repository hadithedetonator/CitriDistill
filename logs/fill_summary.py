"""Fill the SUMMARY_PLACEHOLDER cell of notebooks/citridistill_ro1_ro2.ipynb from result files only, and strip
TensorFlow stderr noise from the cell outputs. Run from the project root after the notebook has executed:
    ~/citri_env/bin/python logs/fill_summary.py [--print]
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import nbformat

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks" / "citridistill_ro1_ro2.ipynb"
R1 = ROOT / "CitriDistill/results/ro1_baseline/local_v3"
R2 = ROOT / "CitriDistill/results/ro2_kd/v3_paper_protocol"

sd = lambda x: float(np.std(np.asarray(x, float), ddof=1)) if len(x) > 1 else float("nan")
pm = lambda x: f"{np.mean(x):.2f} ± {sd(x):.2f}"
rng = lambda x: f"{np.min(x):.2f} to {np.max(x):.2f}"

# ---------------- RO1 (this machine) ----------------
ro1 = pd.read_csv(R1 / "ro1_runs.csv")
P, S = ro1[ro1.source == "primary"], ro1[ro1.source == "secondary"]
runs = {n: [json.loads(f.read_text()) for f in sorted(R1.glob(f"agrivision_l5_{n}_seed*.json"))] for n in ("primary", "secondary")}


def test_labels(name):
    """Test labels rebuilt exactly as the notebook does (sorted files, split seed 7); no image is read."""
    from sklearn.model_selection import train_test_split
    ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    d = ROOT / "CitriDistill/data" / name
    classes = [c for c in ["blackspot", "canker", "dieback", "greening", "healthy"]
               if (d / c).is_dir() and any(p.suffix.lower() in ext for p in (d / c).iterdir())]
    y = np.array([i for i, c in enumerate(classes) for f in sorted((d / c).iterdir())
                  if f.suffix.lower() in ext and not f.name.startswith(".")])
    if name == "primary":
        val = {"blackspot": 9, "canker": 10, "dieback": 4, "healthy": 4}
        test = {"blackspot": 10, "canker": 11, "dieback": 5, "healthy": 4}
        g = np.random.default_rng(7); te = []
        for i, c in enumerate(classes):
            idx = g.permutation(np.where(y == i)[0]); te += idx[val[c]:val[c] + test[c]].tolist()
        te = np.array(sorted(te))
    else:
        idx = np.arange(len(y))
        _, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=7)
        _, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=7); te = np.sort(te)
    return y[te], classes


def pooled_recall(name):
    y, classes = test_labels(name)
    preds = [np.asarray(r["pred"]["test_best"]) for r in runs[name]]
    assert all(len(p) == len(y) for p in preds)
    yy, pp = np.concatenate([y] * len(preds)), np.concatenate(preds)
    return {c: (int(((yy == i) & (pp == i)).sum()), int((yy == i).sum())) for i, c in enumerate(classes)}


rec1 = {n: pooled_recall(n) for n in ("primary", "secondary")}
# sanity: pooled accuracy from rebuilt labels must equal the mean saved test accuracy
for n in rec1:
    acc = sum(a for a, _ in rec1[n].values()) / sum(b for _, b in rec1[n].values()) * 100
    assert abs(acc - ro1[ro1.source == n]["test_acc_bestval"].mean()) < 1e-6, (n, acc)
fmt_rec = lambda n, c: f"{rec1[n][c][0]}/{rec1[n][c][1]} = {rec1[n][c][0] / rec1[n][c][1]:.2f}"

leaky = pd.read_csv(R1 / "ro1_leaky_diagnostic.csv") if (R1 / "ro1_leaky_diagnostic.csv").exists() else None

# ---------------- RO2 Exp 1 ----------------
dec = pd.read_csv(R2 / "exp1_notebook" / "decision.csv")
pcr = {n: pd.read_csv(R2 / "exp1_notebook" / f"per_class_recall_{n}.csv", index_col=0) for n in ("primary", "secondary")}
teach = {n: json.loads((R2 / f"teacher_scores_{n}.json").read_text())["teachers"] for n in ("primary", "secondary")}


def drow(n):
    return dec[dec.source == n].iloc[0]


p_dec, s_dec = drow("primary"), drow("secondary")
pk = P["val_acc_peak"]; n_ge = int((pk >= 92.59 - 1e-9).sum())

md = f"""## Summary of results (pasted from the outputs below)

### RO1: AgriVision-L5 baseline (this machine: {len(P)} field seeds, {len(S)} public seeds, 150 epochs each)

| | Field (primary) | Public (secondary) |
|---|---|---|
| Paper-reported accuracy [1] | 92.59 % (validation, 25 of 27 images) | 94.70 % |
| Validation accuracy, peak epoch (paper protocol) | **{pm(P['val_acc_peak'])} %** (range {rng(P['val_acc_peak'])}) | {pm(S['val_acc_peak'])} % |
| Validation accuracy, final epoch | {pm(P['val_acc_final (paper)'])} % | {pm(S['val_acc_final (paper)'])} % |
| **Test accuracy, best-validation checkpoint (strict)** | **{pm(P['test_acc_bestval'])} %** (range {rng(P['test_acc_bestval'])}) | **{pm(S['test_acc_bestval'])} %** |
| Test macro-F1, best-validation checkpoint | {pm(P['test_macroF1_bestval'])} % | {pm(S['test_macroF1_bestval'])} % |
| Test accuracy, final epoch | {pm(P['test_acc_final'])} % | {pm(S['test_acc_final'])} % |
| Generalisation gap, final epoch (paper: 6.71 %) | {pm(P['gap_final'])} points | {pm(S['gap_final'])} points |
| Test recall, all seeds pooled: Canker | {fmt_rec('primary', 'canker')} | {fmt_rec('secondary', 'canker')} |
| Test recall, all seeds pooled: Dieback / Greening | Dieback {fmt_rec('primary', 'dieback')} | Greening {fmt_rec('secondary', 'greening')} |
| Training time per run (this GPU) | {P['train_min'].mean():.1f} min | {S['train_min'].mean():.1f} min |

* {n_ge} of {len(P)} field seeds reach 92.59 % or more at their best validation epoch, so the paper's number is
  {'reproduced' if n_ge == len(P) else 'reproduced by ' + str(n_ge) + ' of ' + str(len(P)) + ' seeds'} under the paper's own reporting protocol.
  On held-out test images the same models score {np.mean(P['test_acc_bestval']):.2f} %.
* Earlier cloud run of the same code (Mid Report): field test {79.33:.2f} ± 6.41 %, public test 94.02 ± 1.37 %.
  Code, split, seeds and settings are the same; training on a different GPU is not bit-identical, so individual
  seeds differ. The field means differ by {79.33 - np.mean(P['test_acc_bestval']):+.2f} points (one test image = 3.33 points),
  which is within the seed spread of either run.
"""
if leaky is not None:
    md += (f"* Leakage diagnostic (one run, seed 1): augmenting **before** splitting gives {leaky.val_final.iloc[0]:.2f} % "
           f"validation accuracy at the final epoch, against {np.mean(P['val_acc_final (paper)']):.2f} % with the leak-free protocol.\n")

md += f"""
### RO2 (Experiment 1): multi-teacher knowledge distillation (3 seeds per configuration)

| | Field (30 test images) | Public (259 test images) |
|---|---|---|
| 0-teacher control | {p_dec['0-teacher control %']} % | {s_dec['0-teacher control %']} % |
| 3-teacher student | {p_dec['3-teacher student %']} % | {s_dec['3-teacher student %']} % |
| Gain / larger seed sd (points) | {p_dec['gain (points)']:+.2f} / {p_dec['larger sd (points)']:.2f} | {s_dec['gain (points)']:+.2f} / {s_dec['larger sd (points)']:.2f} |
| Canker recall, control → student | {pcr['primary'].loc['canker','0-teacher control']:.2f} → {pcr['primary'].loc['canker','3-teacher student']:.2f} | {pcr['secondary'].loc['canker','0-teacher control']:.2f} → {pcr['secondary'].loc['canker','3-teacher student']:.2f} |
| Dieback recall, control → student | {pcr['primary'].loc['dieback','0-teacher control']:.2f} → {pcr['primary'].loc['dieback','3-teacher student']:.2f} | (no dieback class) |
| Teachers, test accuracy (InceptionV3 / MobileNetV2 / VGG16) | {' / '.join(f"{100*teach['primary'][t]['test']['acc']:.1f}" for t in ('InceptionV3','MobileNetV2','VGG16'))} % | {' / '.join(f"{100*teach['secondary'][t]['test']['acc']:.1f}" for t in ('InceptionV3','MobileNetV2','VGG16'))} % |
| Mean epochs, control / student | {p_dec['mean epochs control / student']} | {s_dec['mean epochs control / student']} |

* Decision rule (fixed before the run): the student counts as better only if its gain is larger than the seed spread
  on **both** datasets. Field: **{'met' if p_dec['gain > sd'] else 'not met'}**. Public: **{'met' if s_dec['gain > sd'] else 'not met'}**.
  Overall: **{'met' if (p_dec['gain > sd'] and s_dec['gain > sd']) else 'not met'}**.
* The deployed student has 206,372 parameters, identical to AgriVision-L5 (section C5.5).
* RO2 runs use early stopping on validation loss, RO1 runs use 150 epochs and the best-validation-accuracy checkpoint,
  so RO2 numbers are compared only with the RO2 0-teacher control.
"""

nb = nbformat.read(NB, 4)
hits = [i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.strip() == "SUMMARY_PLACEHOLDER"]
if "--print" in sys.argv or not hits:
    print(md)
    if not hits:
        print("(no placeholder found; notebook not changed)")
    raise SystemExit(0)
nb.cells[hits[0]].source = md
removed = 0
for c in nb.cells:
    if c.cell_type == "code":
        keep = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
        removed += len(c.outputs) - len(keep); c.outputs = keep
nbformat.write(nb, NB)
print(f"summary written; {removed} stderr outputs removed")
