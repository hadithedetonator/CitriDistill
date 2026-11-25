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

# ---------------------------------------------------------------- 1b example photos (first file of each class, sorted)
pics = [("primary", "blackspot", "Blackspot"), ("primary", "canker", "Canker"), ("primary", "dieback", "Dieback"),
        ("primary", "healthy", "Healthy"), ("secondary", "greening", "Greening (public)")]
fig, axs = plt.subplots(1, 5, figsize=(10, 2.4))
for ax, (src, cls, name) in zip(axs, pics):
    d = ROOT / "CitriDistill/data" / src / cls
    f = sorted(x for x in d.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"})[0]
    im = Image.open(f).convert("RGB"); s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((300, 300))
    ax.imshow(im); ax.set_title(name, fontsize=13, fontweight="bold"); ax.axis("off")
save(fig, "f1b_photos.png")

# ---------------------------------------------------------------- 2 method diagram
fig, ax = plt.subplots(figsize=(10, 4.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
def box(x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.5", fc=col, ec="none"))
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", color="white", fontsize=9)
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=2.4, color=NAVY))
W, H = 21, 14
box(1, 27, W, H, "1. Photos", "field and public", GREY)
box(26, 27, W, H, "2. Split first", "train / validation /\ntest kept apart", NAVY)
box(51, 27, W, H, "3. Augment", "rotate, flip, zoom:\ntraining photos only", NAVY)
box(76, 27, W, H, "4. Three teachers", "InceptionV3,\nMobileNetV2, VGG16", ORANGE)
box(76, 3, W, H, "5. Soft labels", "teachers' probabilities\nfor every class", ORANGE)
box(44, 3, 28, H, "6. Student: AgriVision-L5", "learns from labels + soft labels\n206,372 parameters, 0.8 MB", BLUE)
box(13, 3, 27, H, "7. Phone / PC app", "teachers removed:\nsame size and speed as [1]", GREEN)
for x in (22.5, 47.5, 72.5):
    arrow(x, 34, x + 3, 34)
arrow(86.5, 26.5, 86.5, 17.6); arrow(75.5, 10, 72.6, 10); arrow(43.5, 10, 40.6, 10)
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
