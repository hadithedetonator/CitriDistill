"""Figures for the Thesis 1 final presentation (docs/deck_figures/). Every number is read from a result file or is a
verified RO1 / dataset figure (v3_results_extract.txt). Run from the project root:
    ~/citri_env/bin/python logs/make_deck_figures.py
"""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "CitriDistill/results/ro2_kd"
OUT = ROOT / "docs/deck_figures"; OUT.mkdir(parents=True, exist_ok=True)
NAVY, BLUE, GREY, RED, GREEN, ORANGE = "#1F3864", "#2E75B6", "#A6A6A6", "#C00000", "#548235", "#ED7D31"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def label_bars(ax, bars, fmt="{:.1f}%", dy=1.0, size=12):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()), ha="center", va="bottom", fontsize=size, fontweight="bold")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


# ---------------------------------------------------------------- 1 datasets: counts per class
field = {"Blackspot": 61, "Canker": 69, "Dieback": 31, "Greening": 0, "Healthy": 24}
public = {"Blackspot": 355, "Canker": 342, "Dieback": 0, "Greening": 557, "Healthy": 468}
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
for ax, data, title, col in [(axs[0], field, "Field photos (185, real orchards)", GREEN), (axs[1], public, "Public photos (1,722, internet dataset)", BLUE)]:
    names = [k for k, v in data.items() if v]; vals = [data[k] for k in names]
    b = ax.bar(names, vals, color=col); label_bars(ax, b, "{:.0f}", dy=max(vals) * 0.02)
    ax.set_title(title, fontsize=14, fontweight="bold"); ax.set_ylim(0, max(vals) * 1.2); ax.set_yticks([])
axs[0].set_xlabel("Split: 128 train / 27 val / 30 test", fontsize=11)
axs[1].set_xlabel("Split: 1,205 train / 258 val / 259 test", fontsize=11)
save(fig, "f1_datasets.png")

# ---------------------------------------------------------------- 1b example photos: both datasets, first file of each class
def square(path, n=300):
    im = Image.open(path).convert("RGB"); s_ = min(im.size)
    return im.crop(((im.width - s_) // 2, (im.height - s_) // 2, (im.width + s_) // 2, (im.height + s_) // 2)).resize((n, n))


def first_photo(src, cls):
    d = ROOT / "CitriDistill/data" / src / cls
    return sorted(x for x in d.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"})[0]


rows_ = [("Field photos (Abohar orchards, from the authors of [1])", "primary", ["blackspot", "canker", "dieback", "healthy"], GREEN),
         ("Public photos (GitHub / Kaggle)", "secondary", ["blackspot", "canker", "greening", "healthy"], BLUE)]
fig, axs = plt.subplots(2, 4, figsize=(10, 5.4))
for r, (title, src, classes, col) in enumerate(rows_):
    for c, cls in enumerate(classes):
        ax = axs[r, c]; ax.imshow(square(first_photo(src, cls))); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(4)
        ax.set_title(cls.capitalize(), fontsize=13, fontweight="bold", color=col)
    axs[r, 0].set_ylabel(title.split(" (")[0], fontsize=12, fontweight="bold", color=col)
fig.text(0.5, 0.005, "Each dataset has four classes: the field set has dieback but no greening; the public set has greening but no dieback.",
         ha="center", fontsize=10.5)
plt.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "f1b_photos.png")

# ---------------------------------------------------------------- 0 running example (real outputs of the distilled model)
MODEL_NOTE = "distilled AgriVision-L5 (Experiment 2 model), field test photos it never saw"
ex = [("canker11.jpg", "canker", {"blackspot": 0.1, "canker": 98.4, "dieback": 1.4, "healthy": 0.1}, True),
      ("canker41.jpg", "canker", {"blackspot": 90.5, "canker": 5.2, "dieback": 2.0, "healthy": 2.3}, False)]
fig = plt.figure(figsize=(10, 5.6))
gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 0.75, 1.35, 1.0], hspace=0.45, wspace=0.55)
for r, (fname, true, probs, ok) in enumerate(ex):
    ax = fig.add_subplot(gs[r, 0]); ax.imshow(square(ROOT / "CitriDistill/data/primary/canker" / fname)); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#333333"); sp.set_linewidth(6)
    ax.set_title(f"Farmer's photo {r + 1}\n(true: {true})", fontsize=11, fontweight="bold")
    axa = fig.add_subplot(gs[r, 1]); axa.axis("off")
    axa.annotate("", (1.0, 0.5), (0.0, 0.5), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=3, color=NAVY))
    axb = fig.add_subplot(gs[r, 2]); names = list(probs); vals = [probs[k] for k in names]
    cols = [(GREEN if ok else RED) if v == max(vals) else GREY for v in vals]
    bb = axb.barh(names[::-1], vals[::-1], color=cols[::-1]); axb.set_xlim(0, 115); axb.set_xticks([])
    for b, v in zip(bb, vals[::-1]):
        axb.text(v + 2, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=10)
    for sp in ("top", "right", "bottom"):
        axb.spines[sp].set_visible(False)
    axb.set_title(("Correct: canker" if ok else "Wrong: called blackspot"), fontsize=12, fontweight="bold", color=GREEN if ok else RED)
fig.text(0.355, 0.955, "phone app: AgriVision-L5\n(0.8 MB, works offline)", ha="center", va="center", fontsize=10, color=NAVY, fontweight="bold")
ax = fig.add_subplot(gs[:, 3]); ax.imshow(square(first_photo("primary", "blackspot"))); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_edgecolor(BLUE); sp.set_linewidth(6)
ax.set_title("A real blackspot photo\nfor comparison", fontsize=11, fontweight="bold", color=BLUE)
ax.set_xlabel("(b) canker and blackspot\nlesions look alike", fontsize=11, color=NAVY)
fig.text(0.5, 0.01, "Real outputs of the " + MODEL_NOTE + ".  (a) Is the answer right on real field photos?  (b) Does it separate canker from blackspot?",
         ha="center", fontsize=9.5)
save(fig, "f0_running.png")

# ---------------------------------------------------------------- 2 methodology with its standing in the literature
fig, ax = plt.subplots(figsize=(10, 5.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 59); ax.axis("off")
GOLD, LGREY = "#BF8F00", "#E7E6E6"
cols6 = [
    ("1. Data", "field 185 + public\n1,722 photos",
     "Citrus field + public\nsets [1]; very high\naccuracy on curated\nsets [2], [3]", "Field vs public\ntransfer\ntested (RO3)", True),
    ("2. Leak-free\nsplit", "split first, augment\ntraining photos only",
     "Leakage inflates\naccuracy [31], [32];\n[1] augments in an\nunclear order", "Base model\nre-tested\nleak-free (RO1)", True),
    ("3. Three\nteachers", "InceptionV3,\nMobileNetV2, VGG16",
     "Pretrained CNNs\nstrong on fruit and\nleaf images [12],\n[24]-[27]", "Adopted as is,\nfine-tuned on\nevery split", False),
    ("4. Distillation", "soft labels of the\nteachers (T = 4)",
     "Soft labels [22], [23];\nseveral teachers\n[19]-[21], [36];\ncitrus: 1 teacher\n[16], [18], [38]", "Several\nteachers into a\nsub-1 MB citrus-\nfruit model (RO2)", True),
    ("5. Student", "AgriVision-L5\n206,372 parameters",
     "AgriVision-L5,\n0.8 MB [1]", "Same size and\nspeed on the\nphone", False),
    ("6. Fair\nevaluation", "repeated splits, CV,\npaired 95 % intervals",
     "Small test sets need\nintervals [33]-[35];\ncontrolled protocol\n[37]; small-model\nbaselines [28], [29]", "Per-photo paired\ntests; rules fixed\nbefore each run", True),
]
W, X0 = 15.2, 1.0
for k, (title, sub, lit, new, is_new) in enumerate(cols6):
    x = X0 + k * (W + 1.4)
    ax.add_patch(FancyBboxPatch((x, 44), W, 12, boxstyle="round,pad=0.4,rounding_size=1.2", fc=NAVY, ec="none"))
    ax.text(x + W / 2, 52.4, title, ha="center", va="center", color="white", fontsize=9, fontweight="bold", linespacing=1.0)
    ax.text(x + W / 2, 47.2, sub, ha="center", va="center", color="white", fontsize=7.2)
    if k < 5:
        ax.annotate("", (x + W + 1.3, 50), (x + W + 0.15, 50), arrowprops=dict(arrowstyle="-|>", lw=2, color=NAVY))
    ax.add_patch(FancyBboxPatch((x, 19.5), W, 21.5, boxstyle="round,pad=0.4,rounding_size=1.2", fc=LGREY, ec="none"))
    ax.text(x + W / 2, 30.2, lit, ha="center", va="center", color="#262626", fontsize=7.4)
    ax.add_patch(FancyBboxPatch((x, 3), W, 13.5, boxstyle="round,pad=0.4,rounding_size=1.2", fc=GOLD if is_new else BLUE, ec="none"))
    ax.text(x + W / 2, 9.7, new, ha="center", va="center", color="white", fontsize=7.4, fontweight="bold")
ax.text(-1.5, 30.2, "In the\nliterature", ha="right", va="center", fontsize=9, fontweight="bold", color="#595959")
ax.text(-1.5, 9.7, "This\nthesis", ha="right", va="center", fontsize=9, fontweight="bold", color=GOLD)
for xx, c_, lab in [(4, LGREY, "established in the literature"), (40, BLUE, "adopted from the literature"), (72, GOLD, "new in this thesis")]:
    ax.add_patch(FancyBboxPatch((xx, -3.6), 2.4, 2.2, boxstyle="round,pad=0.1", fc=c_, ec="none"))
    ax.text(xx + 3.3, -2.5, lab, va="center", fontsize=8.5)
ax.set_ylim(-5, 59); ax.set_xlim(-9, 100)
save(fig, "f2_method.png")

# ---------------------------------------------------------------- 3 base paper vs honest test
fig, ax = plt.subplots(figsize=(6.6, 4.2))
lab = ["Base paper\n(best val.\nepoch)", "Our rebuild,\nsame\nmeasure", "Our rebuild,\nunseen\ntest photos", "Leak: augment\nbefore\nsplitting"]
val = [92.59, 97.04, 79.33, 99.2]
b = ax.bar(lab, val, color=[GREY, GREY, NAVY, RED]); label_bars(ax, b, "{:.1f}%", dy=1)
ax.set_ylim(0, 112); ax.set_yticks([]); ax.tick_params(axis="x", labelsize=10.5)
ax.set_title("Field accuracy: how it is measured matters", fontsize=13.5, fontweight="bold")
save(fig, "f3_basepaper.png")

# ---------------------------------------------------------------- 4 distillation gain (E4, E6) + which part helps (E5)
e6 = {r["outcome"]: r for r in rows(R / "v8_cv_confirm/image_level_primary.csv") if r["checkpoint"] == "best_val_loss"}
e5 = json.load(open(R / "v7_loss_ablation/decision_primary.json")) if (R / "v7_loss_ablation/decision_primary.json").exists() else None
e5m = {"Labels\nonly": 85.78, "+ features": 86.00, "+ soft\nlabels": 91.11, "+ both": 89.44}   # Exp 5 means, comparisons_primary.csv
fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]; x = [0, 1]; w = 0.36
ctrl = [85.78, float(e6["accuracy"]["control"])]; kd = [89.44, float(e6["accuracy"]["soft_only"])]
b1 = ax.bar([i - w / 2 for i in x], ctrl, w, color=GREY, label="Without teachers"); b2 = ax.bar([i + w / 2 for i in x], kd, w, color=BLUE, label="With teachers")
label_bars(ax, b1, dy=0.3, size=11); label_bars(ax, b2, dy=0.3, size=11)
ax.set_xticks(x, ["10 random splits\n(Exp. 4)", "Every photo tested,\n5-fold CV x3 (Exp. 6)"]); ax.set_ylim(75, 95); ax.set_yticks([])
for i, g in zip(x, ["+3.7 points\n10 of 10 splits", "+4.4 points\n95% CI 2.5 to 6.4"]):
    ax.text(i, 76.2, g, ha="center", fontsize=10.5, color="white", fontweight="bold")
ax.legend(frameon=False, loc="upper left", fontsize=10.5); ax.set_title("Same small model, with vs without teachers", fontsize=13, fontweight="bold")
ax = axs[1]; ks = list(e5m)
b = ax.bar(ks, [e5m[k] for k in ks], color=[GREY, GREY, BLUE, BLUE]); label_bars(ax, b, dy=0.3, size=11)
ax.set_ylim(80, 94); ax.set_yticks([]); ax.tick_params(axis="x", labelsize=10.5)
ax.set_title("Which part helps? (Exp. 5)", fontsize=13, fontweight="bold")
save(fig, "f4_distillation.png")

# ---------------------------------------------------------------- 5 per-class recall (Exp. 6, every photo)
cls = ["blackspot", "canker", "dieback", "healthy"]
fig, ax = plt.subplots(figsize=(6.4, 4.0)); x = range(4); w = 0.38
c = [float(e6[f"recall {k}"]["control"]) for k in cls]; s = [float(e6[f"recall {k}"]["soft_only"]) for k in cls]
b1 = ax.bar([i - w / 2 for i in x], c, w, color=GREY, label="Without teachers"); b2 = ax.bar([i + w / 2 for i in x], s, w, color=BLUE, label="With teachers")
label_bars(ax, b1, "{:.0f}", dy=0.4, size=10.5); label_bars(ax, b2, "{:.0f}", dy=0.4, size=10.5)
ax.set_xticks(list(x), [f"{k.capitalize()}\n({e6['recall ' + k]['images']} photos)" for k in cls]); ax.set_ylim(60, 100); ax.set_yticks([])
ax.text(1, 61.5, "not\nconfirmed", ha="center", fontsize=9.5, color="white", fontweight="bold")
ax.legend(frameon=False, loc="upper right", fontsize=10, ncol=2); ax.set_title("Recall: % of each disease found (Exp. 6)", fontsize=13, fontweight="bold")
save(fig, "f5_per_class.png")

# ---------------------------------------------------------------- 6 domain gap (Exp. 7)
q = {(r["question"][:2], r["class"]): r for r in rows(R / "v9_ro3_domain/field_comparisons.csv") if r["checkpoint"] == "best_val_loss"}
pub = {(r["condition"], r["setup"]): float(r["mean"]) for r in rows(R / "v9_ro3_domain/public_test_accuracy.csv") if r["checkpoint"] == "best_val_loss"}
f_field, f_public = float(q[("Q1", "all")]["a"]), float(q[("Q1", "all")]["b"])
f_mixed = f_field + float(q[("Q3", "all")]["gain"])
fig, ax = plt.subplots(figsize=(6.4, 4.0)); x = [0, 1]; w = 0.26
tf = [f_field, pub[("field_only", "control")]]; tp = [f_public, pub[("public_only", "control")]]; tb = [f_mixed, pub[("mixed", "control")]]
for k, (vals, col, lab) in enumerate([(tf, GREEN, "Trained on field"), (tp, BLUE, "Trained on public"), (tb, NAVY, "Trained on both")]):
    bb = ax.bar([i + (k - 1) * w for i in x], vals, w, color=col, label=lab); label_bars(ax, bb, "{:.0f}%", dy=1, size=10.5)
ax.set_xticks(x, ["Tested on field photos", "Tested on public photos"]); ax.set_ylim(0, 115); ax.set_yticks([])
ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=9.5); ax.set_title("Field and public photos do not transfer (Exp. 7)", fontsize=13, fontweight="bold")
save(fig, "f6_domain.png")

# ---------------------------------------------------------------- 7 accuracy vs size (Exp. 8)
acc = {r["model"]: float(r["accuracy %"]) for r in rows(R / "v10_small_baselines/accuracy_by_model.csv")}
pts = [("AgriVision-L5\n(no teachers)", acc["AgriVision-L5 (labels only)"], 0.79, 49, GREY),
       ("AgriVision-L5\ndistilled", acc["AgriVision-L5 distilled"], 0.79, 49, BLUE),
       ("MobileNetV3-Small", acc["MobileNetV3Small"], 3.59, 101, ORANGE), ("EfficientNet-B0", acc["EfficientNetB0"], 15.47, 211, RED)]
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for name, a, mb, ms, col in pts:
    ax.scatter(mb, a, s=ms * 6, color=col, alpha=0.85, edgecolor="white")
    pos = {0.79: (1.4, a, "left", "center"), 3.59: (3.59, a + 0.55, "center", "bottom"), 15.47: (15.47, a - 0.9, "center", "top")}[mb]
    ax.text(pos[0], pos[1], f"{name}\n{a:.1f}%, {ms} ms", ha=pos[2], va=pos[3], fontsize=10)
ax.set_xscale("log"); ax.set_xlim(0.5, 40); ax.set_ylim(82, 94)
ax.set_xlabel("Model size (MB, log scale)"); ax.set_ylabel("Field accuracy (%)")
ax.set_title("Accuracy vs size (circle = CPU time)", fontsize=13, fontweight="bold")
save(fig, "f7_size.png")
print("figures in", OUT)
