"""Fill templates/Thesis_1_Final_Report_Template.docx -> docs/Thesis-1-experiments/Thesis1_Final_Report_Abdul_Hadi.docx.
Every number comes from the result files in CitriDistill/results/ (see the experiment notebooks) or from the
base paper as recorded in v3_results_extract.txt. Supervisor-only parts, the GenAI declaration and the signatures are
left for Abdul Hadi / the supervisor. Run with the office tools environment:
    ~/office_env/bin/python logs/build_thesis1_report.py
"""
import copy, re
from pathlib import Path
import docx
from docx.shared import Cm
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "templates/Thesis_1_Final_Report_Template.docx"
OUT = ROOT / "docs/Thesis-1-experiments/Thesis1_Final_Report_Abdul_Hadi.docx"
R = ROOT / "CitriDistill/results/ro2_kd"

d = docx.Document(SRC)
body = d.element.body


# ----------------------------------------------------------------------------------------------- helpers
def tables():
    return [Table(t, d) for t in body.iterchildren() if t.tag.endswith("}tbl")]


def paragraphs():
    return [Paragraph(p, d) for p in body.iterchildren() if p.tag.endswith("}p")]


def set_par(p, text):
    """Replace paragraph text, keep the first run's formatting, not italic; '**x**' makes bold runs."""
    runs = p.runs
    proto = copy.deepcopy(runs[0]._r) if runs else None
    for r in runs:
        r._r.getparent().remove(r._r)
    for k, part in enumerate(re.split(r"(\*\*[^*]+\*\*)", text)):
        if not part:
            continue
        if proto is not None:
            r_el = copy.deepcopy(proto); p._p.append(r_el)
            from docx.text.run import Run
            run = Run(r_el, p)
            run.text = part.strip("*") if part.startswith("**") else part
        else:
            run = p.add_run(part.strip("*") if part.startswith("**") else part)
        run.italic = False
        run.bold = True if part.startswith("**") else None
        rpr = run._r.rPr
        if rpr is not None:                       # drop the template's grey placeholder colour
            for c in rpr.findall(qn("w:color")):
                rpr.remove(c)


def fill_placeholder(starts, texts):
    """Find the italic placeholder paragraph starting with `starts`; write texts (list) as consecutive paragraphs."""
    p = next(p for p in paragraphs() if p.text.strip().startswith(starts))
    set_par(p, texts[0]); last = p
    for t in texts[1:]:
        new = copy.deepcopy(p._p); last._p.addnext(new); np_ = Paragraph(new, d); set_par(np_, t); last = np_
    return last


def set_cell(cell, text):
    paras = cell.paragraphs
    for extra in paras[1:]:
        extra._p.getparent().remove(extra._p)
    lines = text.split("\n")
    set_par(paras[0], lines[0])
    last = paras[0]
    for ln in lines[1:]:
        new = copy.deepcopy(paras[0]._p); last._p.addnext(new); np_ = Paragraph(new, d); set_par(np_, ln); last = np_


def fill_table(tbl, rows, start=1):
    """Fill data rows (list of lists) from row `start`; add or delete rows as needed."""
    have = len(tbl.rows) - start
    proto = copy.deepcopy(tbl.rows[-1]._tr)
    for _ in range(len(rows) - have):
        tbl._tbl.append(copy.deepcopy(proto))
    for _ in range(have - len(rows)):
        tbl._tbl.remove(tbl.rows[-1]._tr)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            if val is not None:
                set_cell(tbl.rows[start + i].cells[j], val)


def table_by_header(first, nth=0):
    hits = [t for t in tables() if t.rows[0].cells[0].text.strip() == first]
    return hits[nth]


def new_table_after(anchor_el, like_first, header, rows):
    """Copy an existing table with the same column count, put it after anchor, write header and rows."""
    src = next(t for t in tables() if t.rows[0].cells[0].text.strip() == like_first)
    el = copy.deepcopy(src._tbl); anchor_el.addnext(el); t = Table(el, d)
    for j, h in enumerate(header):
        set_cell(t.rows[0].cells[j], f"**{h}**")
    fill_table(t, rows)
    return t


def paragraph_after(anchor_el, text, like):
    new = copy.deepcopy(like._p); anchor_el.addnext(new); p = Paragraph(new, d); set_par(p, text); return p


def figure_after(anchor_el, image, caption, like):
    cap = paragraph_after(anchor_el, caption, like)
    pic = paragraph_after(anchor_el, " ", like)
    for r in pic.runs:
        r._r.getparent().remove(r._r)
    pic.add_run().add_picture(str(image), width=Cm(15.5))
    return cap


def heading_after(anchor_el, text, level_like):
    new = copy.deepcopy(level_like._p); anchor_el.addnext(new); p = Paragraph(new, d); set_par(p, text)
    for r in p.runs:
        r.italic = None; r.bold = None
    return p


# ----------------------------------------------------------------------------------------------- title page
ps = paragraphs()
set_par(ps[0], "MS THESIS STAGE"); set_par(ps[1], "Thesis 1 Final Report"); set_par(ps[2], "End of Semester 1 | Two-Semester MS Thesis")
fill_table(table_by_header("Thesis Title"), [
    [None, "Lightweight Citrus Disease Classification Under Data Scarcity and Domain Shift"],
    [None, "Abdul Hadi, Reg. No. i257817 (25I-7817)"],
    [None, "MS Computer Science"],
    [None, "Dr. Labiba Fahad"],
    [None, "N/A"],
    [None, "FAST School of Computing, FAST-NUCES"],
    [None, "Thesis 1 - Final Report (Semester 1 of 2)"],
    [None, "November 2026, 3rd semester"]], start=0)

# ----------------------------------------------------------------------------------------------- feedback response
fill_table(table_by_header("Source"), [
    ["Supervision (meeting, 25 Nov 2026)", "Explain why this approach was chosen, with references.",
     "Design choices and the evidence behind each are given in one table.", "Section 7.1, Table 7.1", "Addressed"],
    ["Supervision (meeting, 25 Nov 2026)", "Give a clear comparison with the base paper.",
     "Side-by-side comparison of protocol, numbers and model size with Goyal et al. [1].", "Section 11.3, Table 11.1", "Addressed"],
    ["Supervision (meeting, 25 Nov 2026)", "State which evaluation metric improved.",
     "Metric-by-metric table: improved, not improved, not confirmed.", "Section 11.3, Table 11.2", "Addressed"],
    ["Supervision (meeting, 25 Nov 2026)", "Show how the comparison is fair.",
     "Fairness controls listed one by one (same model, data, seeds, epochs, checkpoint rule, rules fixed in advance).", "Section 10.3, Table 10.1", "Addressed"],
    ["Proposal defense panel (25 Sep 2026)", "The problem statement should be a statement, not bullet points or a paragraph.",
     "The problem statement is one sentence; the gaps are given in a short plain paragraph and a table.", "Section 5", "Addressed"],
    ["Proposal defense panel (25 Sep 2026)", "The research is focused on one disease, not all types.",
     "Scope stated as citrus disease classification over five labels (blackspot, canker, dieback, greening, healthy) on two datasets; no claim for other crops.", "Sections 3, 8", "Addressed"],
    ["Proposal defense panel (25 Sep 2026)", "There are many repetitive statements.",
     "Each result is reported once in Section 11; other sections summarise it and refer to it.", "Whole report; Section 11", "Addressed"],
    ["Proposal defense panel (25 Sep 2026)", "Explain the gap under consideration in simple words.",
     "Section 5 opens with a plain-words summary, followed by gaps G1-G3, each with its evidence.", "Section 5", "Addressed"],
    ["Proposal defense panel (25 Sep 2026)", "Further refine the tentative proposed methodology.",
     "The methodology is fixed and executed: leak-free protocol, teacher fine-tuning, distillation loss, repeated splits, cross-validation and decision rules set before each run; every design choice is justified with references.", "Sections 7, 10; Table 7.1", "Addressed"],
    ["Proposal defense panel (25 Sep 2026)", "Further explore existing techniques to refine the proposed idea.",
     "Existing techniques were reviewed and tested: weighted teacher fusion (E3), loss-term ablation (E5), domain-shift test (E7) and standard small models as baselines (E8).", "Sections 4, 11", "Addressed"]])

# ----------------------------------------------------------------------------------------------- remove guidance boxes
for t in tables():
    first = t.rows[0].cells[0].text.strip()
    if len(t.rows) == 1 and len(t.columns) == 1 and first.startswith(("Guidance", "Purpose of the Thesis 1", "Important distinctions", "Reference requirements")):
        t._tbl.getparent().remove(t._tbl)

# ----------------------------------------------------------------------------------------------- 1 requirement summary: keep table
# ----------------------------------------------------------------------------------------------- 2 checklist (Yes/No items only; 0-3 ratings are for the supervisor)
chk = {
    "Proposal-defense and mid-report comments answered": ("Yes", "Response table"),
    "Approved scope and all changes documented": ("Yes", "Sections 5.3, 9.4"),
    "Background, applied use case and running example updated": ("Yes", "Section 3"),
    "At least 5 core papers critically reviewed": ("Yes (12)", "Section 4.2, Table 4.1"),
    "At least 30 distinct references cited and listed": ("Yes", "Section 17 / count: 38"),
    "Data / study context, access and permissions are stated": ("Yes", "Section 8"),
    "Thesis 2 work plan, milestones and risks are realistic": ("Yes", "Section 15"),
    "GenAI use and verification steps are declared": ("Yes", "Section 16"),
}
evid = {"Literature review critically synthesizes recent and closest work": "Section 4", "Research gap and problem statement remain evidence-based": "Section 5",
        "RQs and ROs are aligned and traceable": "Section 6", "Methodology describes actual procedures and analysis": "Section 7",
        "Approach / solution implementation status is explicit": "Section 9.2", "Specific contributions C1, C2, ... are clearly stated": "Section 9.3",
        "Evaluation metrics / criteria and protocol are defined": "Section 10", "Results obtained so far are presented and analyzed": "Section 11",
        "Results are linked to RQs, ROs and contributions": "Sections 11.2, 11.4", "Detailed Thesis 1 progress is supported by evidence": "Section 12",
        "Limitations, failed attempts and threats are discussed": "Sections 12.5, 13.3", "References and key results have been spot-checked": "Supervisor record",
        "Key results can be reproduced / inspected from artifacts": "Section 11.6, Appendix B (GitHub repository)", "Student can explain methods, code, decisions and results unaided": "Supervisor discussion"}
ct = table_by_header("Checklist Item")
for row in ct.rows[1:]:
    item = row.cells[0].text.strip()
    if item in chk:
        set_cell(row.cells[1], chk[item][0]); set_cell(row.cells[2], chk[item][1])
    elif item in evid:
        set_cell(row.cells[2], evid[item])   # rating column left for the supervisor

# ----------------------------------------------------------------------------------------------- 3 background
fill_placeholder("[Write the updated background", [
    "Citrus is an important crop in South Asia, the Mediterranean and the Americas, and diseases such as blackspot, canker, dieback and Huanglongbing (greening) reduce yield and fruit quality [1], [8]. Image-based diagnosis with convolutional neural networks (CNNs) is widely studied because a CNN learns visual symptoms such as lesions, texture and colour change directly from photos [11], [12], [30].",
    "Four concepts are used throughout this report. **Transfer learning:** a network trained on a large dataset such as ImageNet [27] is used as a starting point for a small dataset. **Knowledge distillation (KD):** a small student network learns from the softened predictions (soft labels) of one or more large teacher networks, in addition to the true labels [22], [23]; with several teachers it is called multi-teacher distillation [19]-[21]. **Domain shift:** a model trained on images from one source (for example a public, lab-style dataset) is tested on images from another source (field photos), where lighting, background and camera differ [4], [5], [30]. **Leak-free evaluation:** the test images must never influence training or model choice, and copies or augmented versions of the same photo must not be split across training and test sets [31], [32].",
    "The base paper of this thesis, Goyal et al. [1], introduces AgriVision-L5, a five-block CNN with 206,372 parameters (about 0.8 MB) for citrus fruit disease classification, trained from scratch on a small field dataset (185 photos) and a public dataset."])
fill_placeholder("[Describe the current motivation", [
    "Farmers and extension workers in citrus areas such as Punjab often have a smartphone but unreliable internet and no immediate access to a plant pathologist; citrus disease detection is an active research topic in Pakistan [11]. A useful diagnostic model must therefore be small, fast and able to run offline on a phone, and it must work on the kind of photos taken in real orchards.",
    "AgriVision-L5 meets the size requirement, but its reported accuracy (92.59%) comes from a small validation set and a single data split [1]. Before improving the model, it is necessary to know how accurate it really is on unseen field photos, which classes it confuses, and whether a larger public dataset can help. This thesis therefore combines (1) a careful re-evaluation of the base model with (2) knowledge distillation to make the same small model more accurate without making it bigger, and (3) a test of whether public data transfers to field photos. Stakeholders are farmers and extension workers (users), developers of agricultural apps (who need small models), and researchers (who need reliable benchmarks)."])
last_re = fill_placeholder("[Insert the running example", [
    "**Running example.** A farmer near Abohar photographs a citrus fruit with brown, raised lesions and opens a phone app. The app runs AgriVision-L5 offline. Two things decide whether the answer can be trusted: (a) how accurate the model really is on unseen field photos of this kind, and (b) whether it separates canker from blackspot, whose lesions look alike.",
    "This example is followed through the report. RO1 measures (a) honestly. RO2 tries to improve (a) without making the app bigger or slower. Canker-versus-blackspot confusion is tracked in every experiment (Sections 11.3, 11.5). RO3 asks whether photos from a public dataset can teach the model about field photos like the farmer's. A working Android demo of this scenario was built (Section 9.2, P6); it runs the distilled model on the phone without internet."])

FIGS = ROOT / "docs/deck_figures"
figure_after(last_re._p, FIGS / "f0_running.png", "Figure 3.1: The running example with real outputs of the distilled AgriVision-L5 "
             "(Experiment 2 model) on two field test photos it never saw: one canker photo is recognised (98.4%), the other is called "
             "blackspot (90.5%); a real blackspot photo is shown for comparison.", last_re)

# ----------------------------------------------------------------------------------------------- 4 literature
fill_placeholder("[Describe the main themes", [
    "The literature reviewed falls into four themes. **(T1) High accuracy on curated datasets:** recent orange and citrus studies report 98.95% and 99.69% accuracy on public or benchmark datasets [2], [3], but test only within one dataset. **(T2) Generalisation and domain shift:** when models are tested on another dataset or on field photos, accuracy falls sharply; Mahapatra et al. report up to 99.38% within datasets but lower accuracy across datasets [4], and Xiang et al. report a fall from 99.73% to 32.05% from PlantVillage to PlantDoc [5]; a recent review reports the same lab-to-field problem for plant-disease models in general [30]. **(T3) Lightweight models and distillation:** distillation and pruning reduce model size and latency for plant-disease models [6], [7], [9], including citrus detection models with single-teacher distillation [16], [18] and attention-based distillation for crops [17]. **(T4) Multi-teacher distillation:** several teachers can outperform a single teacher, and weighted fusion of teachers has been reported to outperform plain averaging [19]-[21].",
    "A fifth, methodological theme runs across all of them: evaluation practice. Data leakage (for example augmenting before splitting) and single-split reporting can make results look better than they are [31], [32], and estimates from small test sets need confidence intervals [33]. Lei et al. [37] show such a controlled protocol for lightweight leaf-disease models (duplicate-audited group splits, five seeds, paired summaries) and find that an added attention block brings no reliable gain. The base paper itself describes its augmentation order inconsistently and does not fix a random seed [1], and OptiNet-B3 [38], which applies distillation to orange fruit images, describes augmentation before its train/test split."])
fill_table(table_by_header("Author(s) / Year"), [
    ["Goyal et al., 2026 [1]", "Efficient CNN for citrus disease classification", "AgriVision-L5 (5-block CNN) vs transfer learning and ML models", "185 field photos (4 classes) + 2,014 public photos", "92.59% (validation peak, 27 images) on field data; 94.70% on public data; 206,372 parameters", "Single split, no fixed seed, inconsistent augmentation order; base model and baseline of this thesis"],
    ["Mahalakshmi & Saravanan, 2026 [2]", "Orange fruit disease detection", "VGG-16 features + MHA-LSTM", "Kaggle orange dataset", "98.95% accuracy", "Single curated dataset, no field or cross-dataset test (T1)"],
    ["Arunapriya & Valli, 2026 [3]", "Enhanced CNN for citrus fruit/leaf disease", "Improved CNN with attention", "Benchmark citrus dataset, 759 images", "5-fold CV, 99.69% mean accuracy", "Benchmark only; generalisation not tested (T1)"],
    ["Mahapatra et al., 2026 [4]", "Classification across heterogeneous datasets", "Attention-based CNN, intra- and cross-dataset", "5 public datasets", "Up to 99.38% intra-dataset; up to 82.93% cross-dataset", "Shows the cross-dataset gap that RO3 measures for citrus (T2)"],
    ["Xiang et al., 2026 [5]", "Reliability under controlled-to-field shift", "ResNet-50 + calibration, OOD scoring, ensembles", "PlantVillage → PlantDoc", "Accuracy 99.73% → 32.05%", "Strong evidence of domain-shift failure; supports RO3 (T2)"],
    ["Shruthi et al., 2026 [6]", "Lightweight updateable model for edge devices", "MobileNetV2 teacher + KD + continual learning", "Tomato dataset", "Size 60 MB → 3.7 MB, latency 12.3 → 4.3 ms, accuracy 95.8% → 97.0%", "KD can shrink a model without losing accuracy; single teacher, tomato only (T3)"],
    ["Mo & Wei, 2024 [16]", "Lightweight citrus leaf disease detection", "YOLOv8n + cross-domain attention + teacher-assistant-student KD + pruning", "Field citrus leaf images", "mAP, size, speed", "Closest citrus KD work; detection not classification, single teacher (T3)"],
    ["Hamdi et al., 2025 [20]", "Multi-teacher KD for lightweight models", "Four teachers → MobileNet-style student", "EDEN plant-health dataset", "94.31% without KD, 96.85% single teacher, up to 99.29% multi-teacher", "Supports the multi-teacher design of RO2 (T4)"],
    ["Gondal et al., 2026 [21]", "Robust plant disease diagnosis in low light", "Two heterogeneous teachers, weighted logit fusion", "Field dataset incl. citrus canker leaves", "Weighted fusion beats either teacher alone; 86.88% field accuracy", "Motivated the weighted-fusion test of Exp. 3 (T4)"],
    ["Hasan et al., 2025 [36]", "Deployable cross-domain leaf disease detection", "Four-CNN ensemble teacher → ShuffleNetV2 student + INT8 quantisation", "PlantVillage + TomatoVillage (tomato leaves, 15 classes)", "98.53% student accuracy with 163× fewer parameters; 3.45% drop in cross-dataset validation", "Closest multi-teacher and cross-domain work; tomato leaves, large data, the student is a different network (T2, T4)"],
    ["Lei et al., 2026 [37]", "Controlled evaluation of lightweight disease recognition", "MobileNetV3-based DC-FEN; logit, feature and relation KD with same-backbone and heterogeneous teachers", "PlantVillage; Plant Pathology 2021 (FGVC8)", "Macro-F1 96.46-96.90% (PlantVillage) and 87.14-87.29% (FGVC8), 5 seeds; the added attention block changed FGVC8 F1 by -0.02 ± 0.55 points", "Evaluation rigour comparable to this thesis (duplicate-audited group splits, seeds, paired summaries); leaves only, no citrus (T3, T5)"],
    ["Naveen & Ajitha, 2025 [38]", "Lightweight explainable fruit and leaf disease classifier", "OptiNet-B3: Mish, CBAM, group normalisation + single-teacher KD", "Fruits (apple, banana, orange) 13,602 images; leaves 11,199", "98.12% (fruit), 99.23% (leaf)", "KD already applied to orange fruit; augmentation described before the 70/10/20 split (leakage risk) (T1, T3)"]])
fill_placeholder("[Explain what the literature collectively", [
    "Together the studies show that (i) high accuracy on curated data does not carry over to field or cross-dataset photos [4], [5], [30]; (ii) distillation can keep or raise accuracy while shrinking a model [6], [22], [23]; and (iii) multi-teacher distillation can beat single-teacher distillation [19]-[21], and an ensemble of four CNNs can be distilled into a far smaller network for tomato leaves [36]. However, almost all results are single-split numbers without repeated runs or confidence intervals, so small gains cannot be separated from luck [31]-[33].",
    "This review shaped the method in three ways. First, the base model is re-evaluated with a leak-free protocol before any improvement is claimed (RO1). Second, the improvement chosen is multi-teacher distillation, because it is the only family in the review that improves accuracy **without** changing the deployed model's size [6], [20], [22]; the three teachers are complementary ImageNet-pretrained CNNs [24]-[27] that have shown strong standalone performance on citrus disease classification [12]. Third, every claimed gain is tested on repeated splits with paired confidence intervals, and standard small models [28], [29] are used as baselines."])

# ----------------------------------------------------------------------------------------------- 5 gap and problem
fill_placeholder("[State the updated research gap", [
    "**G1 (evaluation gap, confirmed by our own results).** The base paper's 92.59% is a peak validation accuracy on 27 images from one split [1]. Reproducing it exactly, we obtain the same figure under the paper's own protocol but only 76-79% on held-out test photos (Section 11). Published citrus results therefore cannot be compared reliably without a leak-free, repeated-split protocol.",
    "**G2 (accuracy of very small models).** The literature shows that distillation can improve small plant-disease models [6], [20], [21], but, to our knowledge, no study tests multi-teacher distillation for citrus fruit classification with a sub-1 MB student (citrus fruit distillation exists only with a single teacher [38], and ensemble distillation only for tomato leaves [36]), and none reports whether the gain survives repeated splits and confidence intervals.",
    "**G3 (domain shift).** Cross-dataset studies [4], [5] report large drops, but whether the public citrus dataset used by [1] helps or transfers to field photos was not tested."])
fill_placeholder("[Write the current problem statement", [
    "Lightweight citrus disease classifiers such as AgriVision-L5 are reported with high accuracy, but these results come from small validation sets and single data splits, and the models are trained on very little field data. It is not known how accurate such a sub-1 MB model really is on unseen field photos, whether its accuracy, especially on the weakest classes, can be improved without increasing its size, and whether larger public datasets help it work on field photos."])
fill_table(table_by_header("Element"), [
    ["Research question(s)", "RQ1-RQ3 as in the proposal", "Unchanged", "No change needed"],
    ["Objectives", "RO2: multi-teacher KD + attention-based feature fusion", "RO2 tested with equal and with computed (validation- or confidence-based) teacher weights; a learned attention module is not yet built", "Computed weighting gave no gain (Exp. 3); learned attention is planned for Thesis 2 (Section 15)"],
    ["Data / study context", "Field 185 photos; public 2,014 photos in [1]", "Field 185 (exact match); public 1,722 obtained", "298 healthy public photos not in the obtained copy; the 1,722 available photos are used"],
    ["Method / evaluation", "One split, 3 seeds, comparison with the RO1 number", "Repeated random splits (10) and repeated 5-fold CV, paired 95% intervals, rules fixed before each run", "Single 30-image test set too small (1 image = 3.3 points); RO1 and RO2 used different checkpoint rules"],
    ["Contribution / scope", "KD + attention fusion + metadata fusion + domain-aware augmentation", "C1 evaluation protocol, C2 distilled student, C3 domain-shift evidence; metadata fusion and domain-aware augmentation planned for Thesis 2", "Evidence-driven re-scoping; remaining items planned for Thesis 2 (Section 15)"]])

# ----------------------------------------------------------------------------------------------- 6 RQ / RO
fill_table(table_by_header("RO ID"), [
    ["RO1", "Rebuild AgriVision-L5 and evaluate it with a leak-free protocol on the field data; find the weak classes", "RQ1", "Rebuilt model, leak-free protocol, per-class analysis, leakage test", "Completed (cloud and lab runs); Section 11, E1"],
    ["RO2", "Train a student of the same size that learns from three pretrained teachers and test whether accuracy and per-class recall improve", "RQ2", "Distillation pipeline, 5 experiments, deployed student, Android demo", "Completed for KD with equal and computed weights (E2-E6, E8); learned attention fusion pending"],
    ["RO3", "Test field-versus-public generalisation and whether fusion/augmentation helps both domains", "RQ3", "Cross-domain protocol and results", "Partially completed: domain gap measured (E7); domain-aware augmentation and metadata fusion pending"]])
fill_table(table_by_header("RQ ID"), [
    ["RQ1", "How accurate is AgriVision-L5 when tested properly, without leakage, on the small field dataset, and which classes are weakest?", "G1", "Leak-free re-test, held-out test images, several seeds, per-class recall", "Answered: 76-79% held-out test vs 92.59% reported; canker weakest (recall 0.58-0.60)"],
    ["RQ2", "Does learning from three larger models make the small model more accurate, especially on weak classes, at the same size and speed?", "G2", "Paired comparison over repeated splits and CV; per-class recall; size/FLOPs/CPU time", "Mostly answered: yes, about +4 points (best-validation-loss rule); canker gain not confirmed"],
    ["RQ3", "Do models trained on one domain work on the other, and does fusion/augmentation help both?", "G3", "Train-on-one, test-on-other; mixed training; distillation", "Partially answered: very large gap; KD and mixing do not help field accuracy; augmentation pending"]])
fill_table(table_by_header("RQ"), [
    ["RQ1", "RO1", "C1", "Leak-free re-evaluation, leakage diagnostic, repeated splits", "M1 test accuracy, M2 per-class recall", "Sections 11.2, 11.3 (E1)"],
    ["RQ2", "RO2", "C2", "Distillation experiments E2-E6, baselines E8", "M1, M2, M3 paired gain + 95% CI, M5 size/speed", "Sections 11.2-11.5 (E2-E6, E8)"],
    ["RQ3", "RO3", "C3", "Cross-domain experiment E7", "M1 on each domain, M4 domain gap", "Section 11.2, 11.3 (E7)"]])

# ----------------------------------------------------------------------------------------------- 7 methodology
last = fill_placeholder("[Describe the selected research methodology", [
    "The research follows a quantitative, experimental design. Each question is answered with controlled experiments in which only one factor changes at a time (for example, with or without teachers), all other settings are fixed, and the decision rule for calling a result an improvement is written down **before** the experiment is run. Every experiment is repeated with several random seeds and, from Experiment 4 on, over several data splits, because a single 30-image test set cannot show small differences (one image = 3.3 points).",
    "**Why this approach.** Figure 7.1 places every step of the method against the literature: what is established, what is adopted from earlier work, and what is new in this thesis. Table 7.1 then gives each design choice, the reason, and the supporting reference or evidence."])
t71 = new_table_after(last._p, "Issue", ["Design choice", "Why it was chosen", "Alternatives considered", "Reference / evidence"], [
    ["Rebuild the base model first, leak-free (RO1)", "A claimed improvement is only meaningful against an honest baseline; the reported 92.59% is a peak validation score", "Compare directly with the published number", "[1], [31], [32]; E1"],
    ["Knowledge distillation to improve accuracy", "It improves a small model without changing its size or speed, which is the deployment constraint", "Bigger model, pruning a bigger model, more data", "[6], [22], [23]"],
    ["Three teachers instead of one", "Several teachers carry complementary knowledge and have outperformed single teachers in plant-disease studies", "Single teacher", "[19], [20], [21]"],
    ["InceptionV3, MobileNetV2, VGG16 as teachers", "Different architectures (multi-scale, mobile, deep plain), all ImageNet-pretrained, with strong results on fruit and leaf disease images", "Other backbones", "[24], [25], [26], [27], [12]"],
    ["Soft labels (and features) as distillation signal", "Soft labels transfer how similar classes look (e.g. canker vs blackspot)", "Labels only", "[22], [23]; E5 tested each part"],
    ["Repeated splits / cross-validation, paired 95% intervals, Wilcoxon", "Single small splits cannot separate gains from luck; pairing removes split difficulty", "Mean ± sd over one split", "[33], [34], [35]; E4, E6"],
    ["Standard small models as extra baselines", "Shows where the distilled model stands against off-the-shelf small networks", "None", "[28], [29]; E8"],
    ["Decision rules fixed before each run", "Prevents choosing settings after seeing test results", "Post-hoc choice", "[31], [32]"]])
cap = paragraph_after(t71._tbl, "Table 7.1: Design choices, reasons and supporting references.", last)
figure_after(last._p, FIGS / "f2_method.png", "Figure 7.1: The proposed method and its standing in the literature. Top: the six steps; middle: what the literature already establishes (with references); bottom: what is adopted (blue) and what is new in this thesis (gold).", last)
fill_table(table_by_header("Stage / Step"), [
    ["S1", "Rebuild AgriVision-L5 and reproduce [1] with a leak-free protocol", "RQ1 / RO1", "Rebuilt model, cloud and lab results", "Done (cloud run; lab re-run 18 Nov 2026)", "Done"],
    ["S2", "Fine-tune three teachers; train students with and without teachers on one split (E2, E3)", "RQ2 / RO2", "Teacher scores, student runs", "Done 17-19 Nov 2026 (E2, E3 incl. Exp. 1)", "Done"],
    ["S3", "Repeat on 10 random splits; loss ablation; 5-fold CV confirmation; small-model baselines (E4-E6, E8)", "RQ2 / RO2", "Paired gains with 95% intervals", "Done 19-25 Nov 2026", "Done"],
    ["S4", "Field versus public cross-domain test (E7)", "RQ3 / RO3", "Cross-domain accuracy", "Done 24-25 Nov 2026", "Done (first part of RO3)"],
    ["S5", "Learned attention fusion, domain-aware augmentation, metadata fusion", "RQ2-RQ3", "Ablation results", "Not started", "Pending (Thesis 2)"]])
fill_placeholder("[Describe the statistical, computational", [
    "**Per-run metrics:** test accuracy, macro-F1, per-class recall and confusion matrices on held-out test photos. **Comparisons:** always paired: the student and the control are trained on the same split with the same seeds, and their difference is computed per split (E4, E5, E7) or per photo (E6-E8). **Uncertainty:** 95% confidence intervals from the t-distribution over splits (E4, E5) or from a bootstrap over photos with 10,000 resamples (E6-E8) [34]; Wilcoxon signed-rank tests as a check [35]; an interval corrected for overlapping training sets (Nadeau-Bengio correction) as a robustness check. **Decision rules:** a gain counts only if its 95% interval lies above zero (rules stated before each experiment; see Section 10.3). **Two checkpoint rules** (best validation loss, best validation accuracy) are always reported; from E7 on, best validation loss is the main rule, fixed before the run because E6 showed the accuracy rule over-fits small validation sets."])
fill_table(table_by_header("Issue"), [
    ["Ethics / institutional approval", "Not required: plant images only, no human participants", "N/A", "None"],
    ["Privacy / anonymization", "No personal data; images of fruit only", "N/A", "None"],
    ["Data / software licensing", "Field data received from the base-paper authors; public data from GitHub/Kaggle; open-source software (TensorFlow, Keras)", "Data shared by authors of [1]; public repositories", "Confirm usage permission for the field data in the thesis"],
    ["Validity / bias / confounding", "Small field test set; near-duplicates in the public set; GPU non-determinism", "Measured (Section 8.1, 13.3)", "Repeated splits, paired tests, near-duplicate checks, several seeds"]])

# ----------------------------------------------------------------------------------------------- 8 data
fill_table(table_by_header("Source ID / Name"), [
    ["D1 Field (primary)", "Citrus fruit photos from Abohar, Punjab, received from the authors of [1]", "185 photos: blackspot 61, canker 69, dieback 31, healthy 24 (no greening)", "Received; exact match with [1]", "Resized to 256×256, split before augmentation, ×9 augmentation of training photos only", "Small; one region; 30 test photos per split"],
    ["D2 Public (secondary)", "GitHub / Kaggle citrus images as used in [1]", "1,722 photos: blackspot 355, canker 342, greening 557, healthy 468 ([1] reports 2,014)", "Public", "Stratified 70/15/15 split, ×2 augmentation of training photos", "298 healthy photos missing; 57 of 259 test photos are near-copies of training photos"],
    ["D3 Shared-class subset (RO3)", "Blackspot, canker, healthy from D1 and D2", "Field 154, public 1,165", "As D1, D2", "Cross-dataset near-copy check: 0 public photos are near-copies of field photos", "Dieback and greening excluded (not in both)"]])
last_ds = fill_placeholder("[Describe inclusion / exclusion criteria", [
    "Image counts were checked against [1] after unpacking (field counts match exactly). Files are sorted before splitting so the split is identical in every run. The field split uses the base paper's per-class counts (128 / 27 / 30 photos); the public split is stratified 70/15/15. The split is always made **before** augmentation, and augmentation (rotation ±40°, shift 20%, shear 0.2, zoom 0.8-1.2, horizontal flip [1]) is applied to training photos only. A perceptual-hash near-duplicate check (dHash, Hamming distance ≤ 4) reports photos that are near-copies of a training photo: field test 2 of 30, public test 57 of 259. No photo was removed or relabelled. Data, models and code versions are recorded in the repository and run logs."])
figure_after(last_ds._p, FIGS / "f1b_photos.png", "Figure 8.1: Example photos, one per class (the first file of each class). Top: field dataset (D1); bottom: public dataset (D2). The field set has dieback but no greening; the public set has greening but no dieback.", last_ds)
fill_table(table_by_header("Item"), [
    ["Data collection / acquisition", "Field 185 + public 2,014", "Field 185, public 1,722", "298 public healthy photos not found"],
    ["Preprocessing / cleaning", "Resize, split, augment", "Done; split before augmentation", "None"],
    ["Annotation / labeling / coding", "Use labels from [1]", "Used as received", "3 canker photos are almost always misclassified; label check by eye planned"],
    ["Approvals / access", "Field data from authors", "Received", "Confirm permission for use in the thesis"]])

# ----------------------------------------------------------------------------------------------- 9 approach
last = fill_placeholder("[Explain the current approach", [
    "**Pipeline.** (1) Input photo, resized to 256×256. (2) Leak-free split, then augmentation of training photos only. (3) Three teachers (InceptionV3, MobileNetV2, VGG16, ImageNet-pretrained [24]-[27]) are fine-tuned on the training photos (8 epochs with the backbone frozen, then 12 epochs fully trainable). (4) The student is AgriVision-L5 [1] plus two training-only outputs: a softened prediction and a feature projection. (5) Loss = 0.5 × cross-entropy (true labels) + 0.5 × T² × KL-divergence to the teachers' averaged soft labels (T = 4) + 1 × mean-squared error to the teachers' joined features [22], [23]. (6) After training the two extra outputs are removed, so the deployed model is exactly AgriVision-L5 (206,372 parameters, 0.79 MB). (7) Evaluation on held-out photos with paired statistics.",
    "Experiment 5 showed that the feature term adds nothing measurable; the simpler version with soft labels only is therefore the current recommended method, and it is the one confirmed in Experiment 6."])
fill_table(table_by_header("Component ID"), [
    ["P1", "Leak-free data pipeline", "Split before augmentation, near-duplicate check", "Implemented, tested", "notebooks/ro2_run*.py; self-tests", "None"],
    ["P2", "Teacher fine-tuning", "Provide soft labels and features", "Implemented, tested", "teacher_scores_*.json", "None"],
    ["P3", "Distillation student and loss", "Train AgriVision-L5 from teachers", "Implemented, tested (E2-E6)", "ro2_run_v4-v8.py, notebooks exp2-exp6", "Learned attention fusion (Thesis 2)"],
    ["P4", "Evaluation and statistics", "Repeated splits, CV, bootstrap, Wilcoxon", "Implemented, tested", "Notebooks exp4-exp7; self-tests in every script", "None"],
    ["P5", "Cross-domain protocol", "Train on one dataset, test on the other", "Implemented, tested (E7)", "ro3_run_v9.py, exp7 notebook", "Domain-aware augmentation (Thesis 2)"],
    ["P6", "Deployment demo", "Run the distilled model on a phone and PC", "Implemented, tested", "android_app/ (TensorFlow Lite, 807 KB model), predict.py, live_demo.py", "Phone-speed measurement"]])
fill_table(table_by_header("Contribution ID"), [
    ["C1", "A leak-free, repeated-split evaluation of a published citrus model showing that its reported 92.59% corresponds to about 76-79% on unseen test photos", "No re-evaluation of AgriVision-L5 found; prior citrus papers report single splits [1]-[3]", "RQ1 / RO1", "E1, E4, E6", "Demonstrated"],
    ["C2", "Multi-teacher distilled AgriVision-L5 that is about 4 points more accurate on field photos at identical size and speed, with the gain traced to soft labels", "Citrus KD work uses single teachers and detection [16], [18]; gains here are tested with repeated splits and confidence intervals", "RQ2 / RO2", "E4, E5, E6, E8", "Demonstrated with the best-validation-loss rule; canker gain not confirmed"],
    ["C3", "Evidence that public and field citrus photos do not transfer to each other (38% and 34%) and that distillation does not fix it", "Cross-dataset studies exist for other crops [4], [5]; not for this citrus data", "RQ3 / RO3", "E7", "Demonstrated; cause not yet explained"]])
fill_placeholder("[Explain what has changed in the approach", [
    "Three changes were made, each because of evidence. (1) **Evaluation:** a single 30-image test set gave differences that were within noise, so the comparison moved to 10 random splits and then to repeated 5-fold cross-validation, with paired confidence intervals. (2) **Checkpoint rule:** the 0-teacher control and the students initially stopped at different epochs; from Experiment 2 on, all runs train the same 150 epochs and are scored at the same checkpoints. (3) **Fusion:** equal averaging of teachers was compared with validation-based and per-photo confidence weights (Experiment 3); weighting gave no gain, so a learned attention module is moved to Thesis 2, and the loss was simplified to soft labels only after Experiment 5."])

# ----------------------------------------------------------------------------------------------- 10 evaluation
fill_table(table_by_header("ID"), [
    ["M1", "Test accuracy", "Correct test photos / all test photos (%)", "RQ1-RQ3", "Overall measure used by [1]", "Applied"],
    ["M2", "Per-class recall and macro-F1", "Recall = TP / (TP + FN) per class; macro-F1 = mean F1 over classes", "RQ1, RQ2", "Classes are unbalanced and canker/dieback are the weak classes", "Applied"],
    ["M3", "Paired gain with 95% interval", "Mean difference (student − control) over splits or photos; t-interval or bootstrap; Wilcoxon p", "RQ2, RQ3", "Separates a real gain from luck on small test sets [33]-[35]", "Applied"],
    ["M4", "Domain gap", "Accuracy on own domain − accuracy on the other domain", "RQ3", "Measures domain shift as in [4], [5]", "Applied"],
    ["M5", "Size and speed", "Parameters, MB, FLOPs, median CPU time per image (lab PC)", "RQ2", "Deployment constraint", "Applied"]])
fill_table(table_by_header("Baseline / Comparator"), [
    ["B1 Base paper as reported [1]", "The published reference: 92.59% validation peak, 94.70% public", "Their split and protocol", "Compared in Table 11.1"],
    ["B2 AgriVision-L5, labels only (0-teacher control)", "The same model and training, without teachers; the fair baseline for RO2", "Same splits, seeds, epochs and checkpoint rule as the student", "Run (E1-E8)"],
    ["B3 MobileNetV3-Small [28], EfficientNet-B0 [29]", "Standard small pretrained networks", "Same 15 CV folds as E6", "Run (E8)"],
    ["B4 Teachers (InceptionV3, MobileNetV2, VGG16)", "Upper reference for accuracy at large size", "Same splits", "Run (E2-E7)"]])
last = fill_placeholder("[Describe the setup, splits, sampling", [
    "**Setup.** Lab PC with an NVIDIA RTX 4000 Ada Generation GPU, TensorFlow 2.20.0, Keras 3.13.2; training as in [1]: 150 epochs, batch 15, Adam with learning rate 0.001, no early stopping (from E2 on). Seeds: E2 7/21/99/123/456 (field); E4-E5 7/21/99 on 10 random splits (split seeds 1-10); E6-E8 new seeds 11/23 on 5-fold cross-validation repeated 3 times (every photo tested once per repetition). Teachers are re-trained for every split or fold, so no teacher has seen that split's test photos.",
    "**How the comparison is kept fair.** Table 10.1 lists every control used."])
t101 = new_table_after(last._p, "Issue", ["Fairness control", "What was done", "Why it matters", "Reference"], [
    ["Same model", "The deployed student is exactly AgriVision-L5 (206,372 parameters), checked automatically in every run", "Any gain is not from a bigger model", "[1]"],
    ["Same data and splits", "Student and control use the same split, the same augmented training photos and the same test photos", "Differences cannot come from easier test photos", "[32]"],
    ["Same training budget", "Same epochs, batch size, learning rate and checkpoint rules for both", "Exp. 1 showed unequal stopping can bias results", "E1 → E2"],
    ["Same seeds, paired comparison", "Each student run has a control run with the same seed on the same split", "Removes split difficulty from the comparison", "[33], [35]"],
    ["No test leakage", "Split before augmentation; test photos never used for training, epoch choice or settings; near-duplicate checks", "Leakage inflated validation accuracy to 99.2% in our test", "[31], [32]"],
    ["Rules fixed in advance", "The rule for 'improved' was written before each experiment and reported even when not met", "Prevents choosing what to report after seeing results", "[32]"],
    ["Uncertainty reported", "95% intervals, Wilcoxon tests, corrected intervals for overlapping splits", "Small test sets make single numbers unreliable", "[33]-[35]"],
    ["Same measure as the paper", "We also report the paper's own measure (validation peak) for direct comparison", "Shows the difference comes from the protocol, not the model", "[1]"]])
paragraph_after(t101._tbl, "Table 10.1: Controls that make the comparisons fair.", last)
fill_table(table_by_header("RQ / RO"), [
    ["RQ1 / RO1", "Leak-free re-test, leakage diagnostic, per-class analysis", "All done", "E1; Section 11", "Label check of 3 hard canker photos"],
    ["RQ2 / RO2", "KD vs control, ablations, baselines, size/speed", "Done for equal and computed weights", "E2-E6, E8", "Learned attention fusion; phone latency"],
    ["RQ3 / RO3", "Cross-domain test, fusion, domain-aware augmentation", "Cross-domain test done", "E7", "Augmentation and fusion for both domains; explain the gap"]])

# ----------------------------------------------------------------------------------------------- 11 results
fill_placeholder("[Describe the actual experimental / analytical setup", [
    "All results below were produced on the lab PC (Section 10.3) between 17 and 25 November 2026, except E1-cloud (earlier cloud GPU run of the same code). The 0-teacher control is always trained in the same run as the student. Field accuracies on one split are over 30 test photos (one photo = 3.3 points); from E4 on, results are averaged over 10 splits or over cross-validation folds in which every photo is tested."])
fill_table(table_by_header("Result ID"), [
    ["E1", "RQ1 / RO1", "Field, base-paper split, 5 seeds", "AgriVision-L5 rebuilt; paper protocol vs held-out test", "Validation peak 97.04 ± 3.10% (cloud), 94.07 ± 2.03% (lab); held-out test 79.33 ± 6.41% (cloud), 76.00 ± 7.23% (lab)", "Paper's 92.59% reproduced under its own protocol; real test accuracy is about 76-79%"],
    ["E2", "RQ2 / RO2", "Field, one split, 5 seeds, 150 epochs", "3-teacher student vs control", "85.33 ± 2.98% vs 80.00 ± 6.24% (best val loss)", "Higher but within seed spread on 30 photos"],
    ["E3", "RQ2 / RO2", "Field + public, one split", "Equal vs weighted teachers", "Weighted − equal ≤ +1.33 points (field)", "Weighting gives no gain"],
    ["E4", "RQ2 / RO2", "Field, 10 random splits × 3 seeds", "Student vs control, paired", "+3.67 points (95% CI 2.48 to 4.85), better on 10/10 splits; macro-F1 +3.86", "First reliable field gain"],
    ["E5", "RQ2 / RO2", "Same 10 splits", "Loss ablation", "Soft labels only 91.11% vs control 85.78% (+5.33, CI 2.94 to 7.73); features only +0.22", "Gain comes from soft labels"],
    ["E6", "RQ2 / RO2", "5-fold CV × 3, new seeds, every photo tested", "Soft labels only vs control", "88.83% vs 84.41% (+4.41, CI 2.52 to 6.40), 14/15 folds; best-val-acc rule +0.81 (CI −1.26 to 2.88)", "Confirmed with the loss rule only; canker not confirmed"],
    ["E7", "RQ3 / RO3", "Shared classes, field 154 + public 1,165", "Train on public / field / both", "Public→field 38.0%, field→public 34.4%, both 93.2% / 94.8%", "Very large domain gap; KD and mixing do not fix it"],
    ["E8", "RQ2 / RO2", "Same folds as E6", "vs MobileNetV3-Small, EfficientNet-B0", "88.83% vs 90.81% and 91.35%; 4.6× and 20× smaller, 2× and 4× faster on CPU", "Close to standard small models at a fraction of the size"]])
last = fill_placeholder("[For each major result, explain", [
    "**Comparison with the base paper.** Table 11.1 compares the base paper and this work side by side. The base paper's 92.59% is reproduced when it is measured the same way (best validation epoch on 27 images). The difference to our numbers comes from how accuracy is measured, not from a different model: the rebuilt model has exactly the same 206,372 parameters and 803.39 KB of trainable weights."])
t111 = new_table_after(last._p, "Issue", ["Aspect", "Base paper [1]", "This work", "Comment"], [
    ["Model", "AgriVision-L5, 206,372 parameters, 0.79 MB", "Same model rebuilt; distilled student has the same size", "Identical size and speed"],
    ["Field accuracy, paper's protocol", "92.59% (validation peak, 25/27)", "97.04 ± 3.10% (cloud), 94.07 ± 2.03% (lab), every seed ≥ 92.59%", "Reproduced"],
    ["Field accuracy, held-out test", "Not reported", "Baseline 76.00-79.33%; over 10 splits 85.78%", "Honest baseline"],
    ["Field accuracy after distillation", "–", "89.44% (10 splits), 88.83% (CV), +3.67 / +4.41 points", "Improvement at same size"],
    ["Public accuracy", "94.70%", "Baseline test 94.02 ± 1.37% (cloud), 95.37 ± 1.09% (lab); distilled +3.09 points (E2)", "Matched; distillation helps"],
    ["Evaluation", "One split, no fixed seed, validation accuracy", "Several seeds, 10 splits, 5-fold CV, paired 95% intervals", "More reliable"],
    ["Data leakage check", "Augmentation order described inconsistently", "Split before augmentation; leakage test shows 99.2% if augmented first", "Risk quantified"],
    ["Cross-dataset test", "Separate results per dataset", "Train-on-one, test-on-other: 38% and 34%", "New evidence"],
    ["Latency", "About 110 ms reported in [1] on a different CPU", "49 ms on the lab PC CPU (not comparable across machines)", "Same model, not compared"]])
cap = paragraph_after(t111._tbl, "Table 11.1: Base paper versus this work (sources: [1]; E1-E8 result files).", last)
p2 = paragraph_after(cap._p, "**Which evaluation metrics improved.** Table 11.2 lists every metric with the main checkpoint rule (best validation loss).", last)
t112 = new_table_after(p2._p, "Issue", ["Metric", "Without distillation", "With distillation", "Improved?"], [
    ["Test accuracy, 10 splits (E4)", "85.78%", "89.44% (+3.67, CI 2.48 to 4.85)", "Yes"],
    ["Test accuracy, 5-fold CV, every photo (E6)", "84.41%", "88.83% (+4.41, CI 2.52 to 6.40)", "Yes"],
    ["Macro-F1, 10 splits (E4)", "85.58%", "89.44% (+3.86, CI 2.66 to 5.06)", "Yes"],
    ["Dieback recall (E4 / E6)", "0.74 / 0.84", "0.81 / 0.88 (CI above 0 in both)", "Yes"],
    ["Blackspot recall (E4)", "0.93", "0.97 (+3.67, CI 0.40 to 6.93)", "Yes"],
    ["Canker recall (E4 / E6)", "0.82 / 0.85", "0.85 / 0.88 (CIs touch 0)", "Not confirmed"],
    ["Healthy recall (E4)", "0.93", "0.93", "No change"],
    ["Accuracy, best-validation-accuracy rule (E6)", "84.05%", "84.86% (+0.81, CI −1.26 to 2.88)", "No"],
    ["Field accuracy when trained on public data (E7)", "38.0%", "36.7%", "No"],
    ["Size / CPU time", "206,372 / 49 ms", "206,372 / 49 ms", "Unchanged (by design)"]])
cap2 = paragraph_after(t112._tbl, "Table 11.2: Evaluation metrics with and without distillation.", last)
p3 = paragraph_after(cap2._p, "**Interpretation.** Distillation helps the small model consistently, by about 4 points, on held-out field photos; the gain comes from the teachers' soft labels, which tell the student how similar the classes look [23]. Canker is the exception: its errors are mostly predicted as blackspot, and they are concentrated in a few photos (Section 11.5). The two checkpoint rules disagree in E6: with only 27 validation photos, about five epochs tie at the best validation accuracy and the rule picks an early one, where the student has higher validation accuracy (95.6% vs 92.7%) but not higher test accuracy (84.9% vs 84.1%). The evaluation method therefore changes the conclusion, which is the same lesson as RO1.", last)
fig = R / "v6_repeated_splits/exp4_notebook/paired_gain.png"
if fig.exists():
    figure_after(p3._p, fig, "Figure 11.1: Experiment 4, control and distilled student accuracy on each of 10 field splits, and the paired gain with its 95% interval.", last)
fill_table(table_by_header("RQ", nth=1), [
    ["RQ1", "E1 (cloud and lab), leakage test, E4 control", "The reported number reflects the reporting protocol; honest test accuracy is 76-79% on the original split, about 84-86% over many splits", "Answered", "High confidence; one field source only"],
    ["RQ2", "E2-E6, E8", "Distillation adds about 4 points at identical size; soft labels carry the gain; weighting teachers does not help", "Mostly answered", "Depends on checkpoint rule; canker not confirmed"],
    ["RQ3", "E7", "The two datasets do not transfer to each other; distillation and mixing do not fix it; one model trained on both works on both", "Partially answered", "Cause of the gap and remedies pending"]])
last = fill_placeholder("[Insert analysis tables, plots", [
    "**Ablation (E5).** Soft labels only: +5.33 points over the control (CI 2.94 to 7.73); features only: +0.22 (CI −2.72 to 3.17); full loss vs soft labels only: −1.67 (CI −3.47 to 0.14). **Teacher weighting (E3):** validation-based weights (InceptionV3 0.39, MobileNetV2 0.25, VGG16 0.36) and per-photo confidence weights gave at most +1.33 points over equal weights on the field data, within noise.",
    "**Error analysis (canker).** Over Experiments 4-5, 35 of the 56 canker photos that appeared in a test set were never misclassified by the control, while three photos (canker40, canker31, canker41) were wrong in almost every run of every model, mostly as blackspot. These may be ambiguous or mislabelled and will be checked by eye.",
    "**Cross-domain errors (E7).** The model trained on public photos calls field blackspot 'healthy' in 98 of 122 cases; the field-trained model reaches only 34.4% on public photos (chance is 33%).",
    "**Baselines (E8).** EfficientNet-B0 91.35%, MobileNetV3-Small 90.81%, distilled AgriVision-L5 88.83%, AgriVision-L5 control 84.41%. The distilled model is 2.0-2.5 points lower than the pretrained small models (intervals include 0) but 4.6× and 20× smaller and 2× and 4× faster on the lab CPU; MobileNetV3-Small has clearly higher canker recall (95.2% vs 87.7%)."])
fig7 = R / "v9_ro3_domain/exp7_notebook/domains.png"
if fig7.exists():
    figure_after(last._p, fig7, "Figure 11.2: Experiment 7, accuracy on field and public photos for models trained on public, field or both datasets.", last)
fill_table(table_by_header("Result ID", nth=1), [
    ["E1", "results/ro1_baseline/local_v3; notebooks/citridistill_ro1_ro2.ipynb", "Seeds 1-5 (field), 1-2 (public)", "Open the notebook; runs are cached", "Reproduced (cloud vs lab within seed spread)"],
    ["E4-E5", "results/ro2_kd/v6_repeated_splits, v7_loss_ablation; exp4/exp5 notebooks", "Split seeds 1-10, seeds 7/21/99", "Notebooks re-read saved runs; scripts ro2_run_v6.py / v7.py", "Inspected; self-tests pass"],
    ["E6-E8", "results/ro2_kd/v8_cv_confirm, v9_ro3_domain, v10_small_baselines; exp6-exp8", "Fold seeds 101/202/303, seeds 11/23", "Scripts ro2_run_v8.py, ro3_run_v9.py, ro2_run_v10.py", "Inspected; self-tests pass"]])
fill_placeholder("[Identify results not yet available", [
    "Pending for Thesis 2: (1) learned attention-based teacher fusion (RO2); (2) domain-aware augmentation and fusion for both domains, and an explanation of the domain gap (RO3); (3) a confirmation of the canker result after checking the three hard canker photos by eye; (4) inference speed measured on a phone; (5) the five-class combined label set (RO3). The Experiment 8 notebook is being finalised."])

# ----------------------------------------------------------------------------------------------- 12 progress
fill_placeholder("[Provide a concise overview of the overall progress", [
    "During Thesis 1 the base model was rebuilt and re-evaluated (RO1 complete), the distillation method was built and tested in five experiments with repeated splits and cross-validation (RO2 largely complete), and the first RO3 experiment measured the field-versus-public domain gap. All code, results, notebooks and a date-wise change log are in a private GitHub repository, and an Android demo runs the distilled model on a phone. The main outcomes are a reliable baseline (C1), a confirmed accuracy gain of about 4 points at identical size (C2) and evidence of a very large domain gap (C3)."])
fill_table(table_by_header("WP ID"), [
    ["WP1", "Literature review and problem formulation", "Proposal and mid report; 38 references (17 new, verified)", "Sections 4-5; docs/", "Done", "100%"],
    ["WP2", "Dataset access and baseline reproduction (RO1)", "Data counted and verified; RO1 rebuilt (cloud and lab)", "Section 11 E1; results/ro1_baseline", "Done", "100%"],
    ["WP3", "Teacher fine-tuning (RO2)", "Teachers trained per split / fold; scores saved", "teacher_scores_*.json", "Done", "100%"],
    ["WP4", "KD + fusion student training (RO2)", "E2-E6, E8; learned attention fusion pending", "Notebooks exp2-exp6", "Mostly done", "80%"],
    ["WP5", "Domain shift / augmentation (RO3)", "E7 domain-gap test done; augmentation and metadata fusion pending", "Notebook exp7", "Started", "30%"],
    ["WP6", "Evaluation, writing and demo", "7 experiment notebooks (Exp. 1-7), consolidated and supervisor notebooks, this report, Android app", "notebooks/, docs/, android_app/", "Ongoing", "70%"]])
fill_table(table_by_header("Milestone"), [
    ["Baseline reproduction (RO1)", "Thesis 1 (proposal timeline)", "Achieved (cloud run; lab re-run 18 Nov 2026)", "On time", "None", "None"],
    ["Teacher fine-tuning (RO2)", "Thesis 1", "Achieved 17 Nov 2026", "On time", "Cloud GPU quota ran out; moved to the lab GPU", "Lab GPU used"],
    ["KD student training (RO2)", "Thesis 1-2", "Achieved 17-25 Nov 2026 (E2-E6, E8)", "Ahead for KD; attention fusion revised", "Evidence-driven changes", "Learned attention in Thesis 2"],
    ["Domain-aware augmentation and metadata fusion (RO3)", "Thesis 2", "Domain-gap test done 25 Nov 2026", "Started early", "None", "Continue in Thesis 2"]])
fill_table(table_by_header("Period / Date"), [
    ["Before 17 Nov 2026", "RO1 on a cloud GPU; proposal and mid report", "Baseline 79.33 ± 6.41%; leakage test 99.2%", "RQ1 / WP2", "v3_results_extract.txt; docs/"],
    ["17-19 Nov 2026", "Lab setup; E1 re-run; Exp. 1, E2, E3", "Single-split gains within noise; weighting no help", "RQ2 / WP3-4", "notebooks exp1-exp3"],
    ["19-23 Nov 2026", "E4 (10 splits), E5 (loss ablation)", "+3.67 points, 10/10 splits; soft labels carry the gain", "RQ2 / WP4", "notebooks exp4-exp5"],
    ["23-25 Nov 2026", "E6 (CV confirmation), E7 (RO3), E8 (baselines); demo app", "Gain confirmed (loss rule); large domain gap; baselines", "RQ2-3 / WP4-6", "notebooks exp6-exp8; android_app/"]])
fill_table(table_by_header("Challenge / Attempt"), [
    ["Single 30-photo test set", "Compared student and control on one split (Exp. 1-3)", "Gains within seed spread", "Moved to 10 splits and CV (modified)", "Two extra experiments"],
    ["Unequal stopping in Exp. 1", "Early stopping for all runs", "Control stopped earlier than the students", "Same 150 epochs and checkpoints for all (modified)", "E2 onward"],
    ["Weighted teacher fusion", "Validation and confidence weights (E3)", "No gain over equal weights", "Kept equal weights; learned attention to Thesis 2 (discarded for now)", "RO2 scope revised"],
    ["Feature loss term", "Ablation (E5)", "No measurable gain", "Simplified to soft labels only", "Simpler method"],
    ["Checkpoint rule", "Both rules reported (E6)", "Accuracy rule over-fits 27 validation photos", "Best validation loss as main rule, fixed before E7", "Clearer protocol"],
    ["Out-of-memory crash (E4)", "One process trained 27 teachers", "Run stopped at split 9; no result lost", "One process per split", "None"]])
fill_table(table_by_header("Area"), [
    ["Literature and problem formulation", "Completed", "Sections 4-5", "Verify remaining proposal references"],
    ["Methodology and study design", "Completed", "Sections 7, 10", "None"],
    ["Data / study preparation", "Completed", "Section 8", "Missing public healthy photos; label check"],
    ["Approach / implementation", "Mostly completed", "Section 9.2", "Learned attention fusion; domain-aware augmentation"],
    ["Evaluation and results", "Mostly completed", "Section 11", "RO3 remedies; phone speed"],
    ["Writing and documentation", "Ongoing", "This report, notebooks, CHANGELOG", "Thesis chapters"]])

# ----------------------------------------------------------------------------------------------- 13 discussion
fill_placeholder("[Discuss the implications of the results", [
    "The results support two practical messages. First, reported accuracies of small citrus models should be read with care: the same model scores 92.59% or more under the paper's protocol and 76-79% on unseen photos, and leakage can push validation accuracy to 99.2%. Second, a small model does not have to stay weak: learning from three larger models raises its field accuracy by about 4 points without any change in size or speed, which matters for offline phone use. However, the improvement depends on how the training epoch is chosen, and it does not solve the domain gap: a model is only reliable on the kind of photos it was trained on."])
fill_placeholder("[Compare the current results / approach", [
    "Our domain-gap result (38% and 34% across datasets) agrees with the large drops reported by Xiang et al. [5] (99.73% to 32.05%) and with the cross-dataset gap of Mahapatra et al. [4]. The distillation gain is consistent with the improvements reported for distilled plant-disease models [6], [20], [21], but we did not find the benefit of weighted over equal teacher fusion reported in [19] (adaptive teacher weights beat equal weights); with only 185 field photos the teachers' relative quality may not be estimated well enough to help. Compared with standard small networks [28], [29], the distilled AgriVision-L5 is 2.0-2.5 points less accurate but much smaller and faster. Numbers from other papers use other data and protocols, so they are not directly comparable to ours."])
fill_table(table_by_header("Limitation / Threat"), [
    ["Small field dataset (185 photos, one region)", "Results may not generalise to other orchards or seasons", "All field experiments", "More field data (Thesis 2); state clearly"],
    ["Gain depends on the checkpoint rule", "The improvement is not shown with the accuracy rule", "E6", "Report both rules; main rule fixed in advance from E7"],
    ["Canker not confirmed; possible label issues", "Weak-class claim cannot be made", "E4-E6, error analysis", "Visual label check; more canker photos"],
    ["Public dataset incomplete and with near-copies", "Public accuracies may be optimistic", "D2 (1,722 of 2,014; 57/259 near-copies)", "Find missing photos; near-duplicate-aware split"],
    ["Multiple comparisons; overlapping splits", "Some intervals may be too narrow", "E4-E6", "Corrected intervals reported as a check"],
    ["Latency measured only on a lab CPU", "Not comparable to [1] or phones", "E8", "Measure on a phone with the demo app"]])
fill_table(table_by_header("Contribution ID", nth=1), [
    ["C1", "Leak-free, repeated-split re-evaluation of AgriVision-L5", "E1, E4, E6 result files and notebooks", "Demonstrated; one field dataset", "None for the claim; external data would strengthen it"],
    ["C2", "Distilled AgriVision-L5, +4 points at identical size", "E4-E6, E8", "Demonstrated with the best-validation-loss rule; canker not confirmed", "Attention fusion; more field data"],
    ["C3", "Field and public citrus photos do not transfer", "E7", "Demonstrated; cause unknown", "Explain the gap; test domain-aware augmentation"]])

# ----------------------------------------------------------------------------------------------- 14 conclusion
fill_placeholder("[Write a concise, self-contained conclusion", [
    "This thesis set out to make a sub-1 MB citrus disease classifier reliable on field photos. In Thesis 1 the base model AgriVision-L5 [1] was rebuilt exactly and re-evaluated: its reported 92.59% is reproduced under the paper's protocol, but its accuracy on unseen field photos is 76-79%. Multi-teacher knowledge distillation raises field accuracy by about 4 points at identical size and speed, confirmed over 10 random splits and repeated cross-validation with the best-validation-loss rule, and the gain comes from the teachers' soft labels. Canker improvement and the benefit of weighted teacher fusion were not confirmed. Public and field citrus photos do not transfer to each other, which defines the main open problem for Thesis 2. The work is ready to continue: the code, data pipeline, evaluation protocol and results are complete, documented and reproducible."])
fill_table(table_by_header("Readiness Area"), [
    ["Research scope and questions", "RQ1-RQ3 with traceability (Section 6)", "Yes", "Confirm RO2/RO3 re-scoping with the supervisor"],
    ["Methodology and study design", "Protocol with fixed decision rules", "Yes", "None"],
    ["Data / resources / permissions", "Field and public data prepared", "Partial", "Missing public photos; usage permission"],
    ["Approach / implementation", "Distillation pipeline, demo app", "Yes", "Attention fusion, augmentation"],
    ["Evaluation setup", "Metrics, baselines, statistics", "Yes", "None"],
    ["Initial results and artifacts", "E1-E8, notebooks, repository", "Yes", "Experiment 8 notebook"]])

# ----------------------------------------------------------------------------------------------- 15 plan
fill_table(table_by_header("Task ID"), [
    ["T2-1", "Check hard canker photos and missing public photos", "RQ1-RQ2 / C1-C2", "Label check note; updated data", "Access to photos", "Month 1"],
    ["T2-2", "Learned attention-based teacher fusion", "RQ2 / RO2 / C2", "Attention-fusion experiment", "GPU time", "Months 1-2"],
    ["T2-3", "Explain the domain gap; domain-aware augmentation; near-duplicate-aware split", "RQ3 / RO3 / C3", "RO3 experiments", "Depends on T2-1", "Months 2-3"],
    ["T2-4", "Five-class combined set and metadata fusion (if metadata available)", "RQ3 / RO3", "Combined-set results", "Metadata availability", "Months 3-4"],
    ["T2-5", "Phone latency and final model", "RQ2 / C2", "Phone measurements; final model", "Device access", "Month 4"],
    ["T2-6", "Thesis writing, paper draft, defence", "All", "Thesis, paper, defence", "Supervisor review", "Months 4-6"]])
gt = table_by_header("Task / Activity")
marks = [[1], [1, 2], [2, 3, 4], [3, 4], [4], [4, 5, 6], [6]]
for r, mm in zip(gt.rows[1:], marks):
    for m in range(1, 7):
        set_cell(r.cells[m], "■" if m in mm else "")
fill_placeholder("[Replace the sample months", ["M1-M6 are the six months of Thesis 2. ■ marks the active months of each task."])
fill_table(table_by_header("Risk / Dependency"), [
    ["Attention fusion gives no gain", "Medium / medium", "No gain over equal weights in first runs", "Report as a null result; keep soft-labels-only method", "Student"],
    ["Domain gap cannot be reduced", "Medium / high", "Cross-domain accuracy stays near chance", "Report the gap as a finding; train on mixed data", "Student / supervisor"],
    ["GPU or data access interruption", "Low / medium", "Lab machine unavailable", "Runs resume from saved files; cloud fallback", "Student"]])

# ----------------------------------------------------------------------------------------------- 17 references
refs = [
    '[1] P. Goyal, J. Gill, R. Goyal, M. Sharma, and K. Sharma, "Deep learning-based citrus plant disease classification using a computationally efficient CNN model," Scientific Reports, vol. 16, art. 19316, 2026.',
    '[2] C. Mahalakshmi and S. Saravanan, "Automated orange fruit disease detection and classification using an enhanced VGG-MHA-LSTM deep learning model," VFAST Transactions on Software Engineering, vol. 14, no. 2, pp. 281-297, 2026.',
    '[3] R. Arunapriya and S. P. Valli, "Development of a spontaneous disease diagnosis tool by executing an enhanced convolutional neural network model for citrus fruits and leaves," Scientific Reports, vol. 16, art. 15092, 2026.',
    '[4] P. Mahapatra, M. Panda, S. K. Dash, et al., "Advancing plant disease classification using an attention-based CNN for intra-dataset and cross-dataset training," Scientific Reports, vol. 16, art. 10925, 2026.',
    '[5] K. Xiang, D. Shi, and C. Zhu, "Quantifying the reliability gap in cross-domain plant disease classification: benchmarking the limited efficacy of standard mitigation techniques under controlled-to-field shift," Frontiers in Plant Science, vol. 17, art. 1826962, 2026.',
    '[6] K. S. Shruthi, B. Naveen, and K. B. Naveen, "Knowledge distillation-driven continual learning for lightweight plant disease detection on edge devices," Ingénierie des Systèmes d\'Information, vol. 31, no. 1, pp. 243-251, 2026.',
    '[7] H. Jiang, X. Cao, J. Liu, G. Yi, Z. Wang, Y. Peng, and M. Li, "CADP: Connection-aware DenseNet pruning for lightweight plant disease classification," BMC Plant Biology, vol. 26, art. 1035, 2026.',
    '[8] C. Luo, L. Yin, Y. Li, Y. Liao, Z. Wang, X. Wang, Z. Pu, L. Lu, and P. Liang, "A cross-cultivar hyperspectral framework for huanglongbing detection in citrus via wavelength optimization and deep learning," Spectrochimica Acta Part A, vol. 348, pt. 2, art. 127189, 2026.',
    '[9] T. M. Hoang, V. H. Bui, V. S. Nguyen, et al., "A comprehensive evaluation of lightweight deep learning models for tomato disease classification on edge computing environments," Scientific Reports, vol. 16, 2026.',
    '[10] S. F. Tahir, M. Usman, A. Mustafa, M. S. Ali, and L. G. Fahad, "View-invariant person re-identification in camera network by pose-aware AE-GAN and attention-driven feature fusion," The Visual Computer, vol. 42, no. 1, art. 84, 2026.',
    '[11] N. Butt, M. M. Iqbal, S. Ramzan, A. Raza, L. Abualigah, N. L. Fitriyani, et al., "Citrus diseases detection using innovative deep learning approach and Hybrid Meta-Heuristic," PLOS ONE, vol. 20, no. 1, art. e0316081, 2025.',
    '[12] A. Goyal and K. Lakhwani, "Integrating advanced deep learning techniques for enhanced detection and classification of citrus leaf and fruit diseases," Scientific Reports, vol. 15, art. 12659, 2025.',
    '[13] T. Apleni, F. O. Isinkaye, and M. O. Olusanya, "Ensemble-based feature fusion for accurate plant disease classification using pre-trained models," Scientific Reports, vol. 15, art. 41925, 2025.',
    '[14] C. Vanmathi, N. N. Shetty, M. Ramaiah, T. Selvamuthukumaran, S. Muneer, and V. Shankar, "AgriFusionNet: a context-aware multimodal leaf disease diagnosis and classification system for sustainable plant health monitoring," Frontiers in Fungal Biology, vol. 7, art. 1779786, 2026.',
    '[15] C. Zhao, T. Xu, Z. Zhang, and X. Geng, "Lightweight cross-domain few-shot plant disease recognition through target-domain statistical calibration," Sensors, vol. 26, no. 12, art. 3632, 2026.',
    '[16] H. Mo and L. Wei, "Lightweight citrus leaf disease detection model based on ARMS and cross-domain dynamic attention," Journal of King Saud University - Computer and Information Sciences, vol. 36, art. 102133, 2024.',
    '[17] X. Zhu, T. Mao, J. Chen, F. Peng, and K. Li, "Attention-based and context-aware knowledge distillation for enhancing crop disease detection," Applied Soft Computing, vol. 195, art. 115017, 2026.',
    '[18] L. Yang, Z. Huang, Y. Huangfu, R. Liu, X. Wang, Z. Pan, and J. Shi, "GYS-RT-DETR: A lightweight citrus disease detection model based on integrated adaptive pruning and dynamic knowledge distillation," Agronomy, vol. 15, no. 7, art. 1515, 2025.',
    '[19] Y. Liu, W. Zhang, and J. Wang, "Adaptive multi-teacher multi-level knowledge distillation," Neurocomputing, vol. 415, pp. 106-113, 2020.',
    '[20] A. Hamdi, H. N. Noura, and J. Azar, "A multi-teacher knowledge distillation framework with aggregation techniques for lightweight deep models," Applied System Innovation, vol. 8, no. 5, art. 146, 2025.',
    '[21] H. A. H. Gondal, S. J. Im, M. H. Tariq, M. Irfan, M. Usman, M. A. Zeshan, et al., "Seeing through the dark: adaptive switch-guided knowledge distillation via heterogeneous teachers for robust plant disease diagnosis," Journal of King Saud University - Computer and Information Sciences, vol. 38, art. 826, 2026.',
    '[22] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015. [Online]. Available: https://arxiv.org/abs/1503.02531',
    '[23] J. Gou, B. Yu, S. J. Maybank, and D. Tao, "Knowledge distillation: A survey," International Journal of Computer Vision, vol. 129, pp. 1789-1819, 2021, doi: 10.1007/s11263-021-01453-z.',
    '[24] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception architecture for computer vision," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 2818-2826, doi: 10.1109/CVPR.2016.308.',
    '[25] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 4510-4520, doi: 10.1109/CVPR.2018.00474.',
    '[26] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in Proc. Int. Conf. Learning Representations (ICLR), 2015, arXiv:1409.1556.',
    '[27] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2009, pp. 248-255, doi: 10.1109/CVPR.2009.5206848.',
    '[28] A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, and H. Adam, "Searching for MobileNetV3," in Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), 2019, pp. 1314-1324. [Online]. Available: https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html',
    '[29] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in Proc. 36th Int. Conf. Machine Learning (ICML), PMLR vol. 97, 2019, pp. 6105-6114.',
    '[30] S. P. Mohanty, D. P. Hughes, and M. Salathé, "Using deep learning for image-based plant disease detection," Frontiers in Plant Science, vol. 7, art. 1419, 2016, doi: 10.3389/fpls.2016.01419.',
    '[31] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," Patterns, vol. 4, art. 100804, 2023, doi: 10.1016/j.patter.2023.100804.',
    '[32] M. A. Lones, "Avoiding machine learning pitfalls," Patterns, 2024, doi: 10.1016/j.patter.2024.101046 (preprint arXiv:2108.02497).',
    '[33] C. Nadeau and Y. Bengio, "Inference for the generalization error," Machine Learning, vol. 52, no. 3, pp. 239-281, 2003, doi: 10.1023/A:1024068626366.',
    '[34] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993, ISBN 0-412-04231-2.',
    '[35] F. Wilcoxon, "Individual comparisons by ranking methods," Biometrics Bulletin, vol. 1, pp. 80-83, 1945.']
NEW = {8: 'X. Wen, Y. Zhu, Y. Liao, Z. Lu, L. Gao, L. Tang, and Y. Xu, "Hyperspectral imaging combined with feature selection and deep learning for early detection of huanglongbing in citrus," Smart Agricultural Technology, vol. 14, art. 102051, 2026, doi: 10.1016/j.atech.2026.102051.', 22: 'M. A. Kiflie, "Leveraging knowledge distillation for lightweight and interpretable deep learning in Ethiopian medicinal plant classification," Intelligent Systems with Applications, vol. 30, art. 200638, 2026, doi: 10.1016/j.iswa.2026.200638.', 23: 'X. Li, L. Li, M. Li, P. Yan, T. Feng, H. Luo, et al., "Knowledge distillation and teacher-student learning in medical imaging: Comprehensive overview, pivotal role, and future directions," Medical Image Analysis, vol. 107, art. 103819, 2026, doi: 10.1016/j.media.2025.103819.', 24: 'M. P. Mathew, "A comparative deep learning framework for grape leaf disease classification using EfficientNetB0, InceptionV3, and Xception," Discover Applied Sciences, vol. 7, no. 10, art. 1222, 2025, doi: 10.1007/s42452-025-07457-5.', 25: 'C. Pal, S. Karmakar, I. Mukherjee, and P. P. Chakrabarti, "A lightweight and explainable CNN model for empowering plant disease diagnosis," Scientific Reports, vol. 15, art. 30720, 2025, doi: 10.1038/s41598-025-94083-1.', 26: 'Y. Gulzar, "Papaya leaf disease classification using pre-trained deep learning models: A comparative study," Applied Fruit Science, vol. 67, no. 4, art. 287, 2025, doi: 10.1007/s10341-025-01533-1.', 27: 'M. Naveenkumar and S. Nandagopal, "Adaptive hybrid segmentation combined with meta heuristic optimization in transfer learning for plant leaf disease classification," Scientific Reports, vol. 15, art. 9838, 2025, doi: 10.1038/s41598-025-93225-9.', 28: 'J. Zhang, X. Yang, X. Fu, B. Wang, and H. Li, "LDL-MobileNetV3S: An enhanced lightweight MobileNetV3-small model for potato leaf disease diagnosis through multi-module fusion," Frontiers in Plant Science, vol. 16, art. 1656731, 2025, doi: 10.3389/fpls.2025.1656731.', 29: 'M. Devora-Guadarrama, B. Luna-Benoso, A. Alarcón-Paredes, J. C. Martínez-Perales, and Ú. S. Morales-Rodríguez, "Deep learning-based citrus canker and huanglongbing disease detection using leaf images," Computers, vol. 14, no. 11, art. 500, 2025, doi: 10.3390/computers14110500.', 30: 'T. Nyawose, R. C. Maswanganyi, and P. Khumalo, "A review on the detection of plant disease using machine learning and deep learning approaches," Journal of Imaging, vol. 11, no. 10, art. 326, 2025, doi: 10.3390/jimaging11100326.', 31: 'A. Apicella, F. Isgrò, and R. Prevete, "Don\'t push the button! Exploring data leakage risks in machine learning and transfer learning," Artificial Intelligence Review, vol. 58, no. 11, art. 339, 2025, doi: 10.1007/s10462-025-11326-3.', 32: 'C. M. L. Hughes and Y. Zhang, "Bursting the bubble: Data leakage and inflated deep learning accuracy in multivariate time-series frailty classification," Frontiers in Computer Science, vol. 8, art. 1700489, 2026, doi: 10.3389/fcomp.2026.1700489.', 33: 'R. El Jurdi, G. Varoquaux, and O. Colliot, "Confidence intervals for performance estimates in brain MRI segmentation," Medical Image Analysis, vol. 103, art. 103565, 2025, doi: 10.1016/j.media.2025.103565.', 34: 'B. Efron, "A diagnostic function for the accuracy of bootstrap confidence intervals," Statistical Science, vol. 41, no. 4, pp. 793-810, 2026, doi: 10.1214/25-STS1009.', 35: 'S. Bae, S. I. Bae, S. Bae, J. Lee, and J. Koo, "What actually matters in deep learning for breast ultrasound classification: A systematic ablation study with Wilcoxon signed-rank and Holm-Bonferroni analysis," IEEE Access, vol. 14, pp. 138790-138804, 2026, doi: 10.1109/ACCESS.2026.3728154.'}
refs = [f'[{i + 1}] ' + NEW[i + 1] if (i + 1) in NEW else r for i, r in enumerate(refs)]
refs += ['[36] M. J. Hasan, S. Mazumdar, and S. Momen, "Deployable deep learning for cross-domain plant leaf disease detection via ensemble learning, knowledge distillation, and quantization," IEEE Access, vol. 13, pp. 140313-140336, 2025, doi: 10.1109/ACCESS.2025.3595390.',
         '[37] X. Lei, Y. Liu, A. Behera, R. Reena, Y. Sun, F. Li, W. Zhang, and C. Lei, "A controlled evaluation of dual-channel feature enhancement and multi-level knowledge distillation for lightweight plant disease recognition," Agriculture, vol. 16, no. 16, art. 1790, 2026, doi: 10.3390/agriculture16161790.',
         '[38] K. Naveen and D. Ajitha, "OptiNet-B3: A lightweight explainable deep learning model for multiclass classification of fruit and leaf diseases," Scientific Reports, vol. 15, art. 41890, 2025, doi: 10.1038/s41598-025-25888-3.']
DOIS = {10: '10.1007/s00371-025-04300-1', 17: '10.1016/j.asoc.2026.115017', 19: '10.1016/j.neucom.2020.07.048', 1: '10.1038/s41598-026-50684-y', 2: '10.21015/vtse.v14i2.2464', 3: '10.1038/s41598-026-40896-7', 4: '10.1038/s41598-026-45464-7', 5: '10.3389/fpls.2026.1826962', 6: '10.18280/isi.310123', 7: '10.1186/s12870-026-08818-x', 9: '10.1038/s41598-026-42439-6', 11: '10.1371/journal.pone.0316081', 12: '10.1038/s41598-025-97159-0', 13: '10.1038/s41598-025-25927-z', 14: '10.3389/ffunb.2026.1779786', 15: '10.3390/s26123632', 16: '10.1016/j.jksuci.2024.102133', 18: '10.3390/agronomy15071515', 20: '10.3390/asi8050146', 21: '10.1007/s44443-026-01238-9'}
refs = [r.replace("Scientific Reports, vol. 16, 2026.", "Scientific Reports, vol. 16, art. 12320, 2026.") for r in refs]
refs = [r[:-1] + f", doi: {DOIS[i + 1]}." if (i + 1) in DOIS else r for i, r in enumerate(refs)]
fill_table(table_by_header("Reference Check"), [
    [None, "38"], [None, "12 (Table 4.1)"], [None, "38 of 38 with DOI; all 38 are peer-reviewed journal articles, 36 of them published in 2025-2026"],
    [None, "All 38 checked on 25 Nov 2026 against the publisher record (DOI metadata: authors, title, journal, volume, article number, year); 21 also checked against the full-text PDF."]])
fill_placeholder("[Insert the complete IEEE-formatted reference list", refs)

# ----------------------------------------------------------------------------------------------- 18 appendices
fill_table(table_by_header("Appendix ID"), [
    ["A", "Dataset description and split files", "Counts per class, split and fold definitions", "CitriDistill/results/*/design.json, folds_primary.json, splits_primary.json"],
    ["B", "Code and repository", "Training scripts with self-tests; run logs; CHANGELOG", "Private GitHub repository hadithedetonator/CitriDistill (notebooks/, logs/, CHANGELOG.md)"],
    ["C", "Extended results", "Executed notebooks for Experiments 1-7, the consolidated RO1+RO2 notebook and the supervisor summary notebook", "notebooks/exp1-exp7*.ipynb, ro2_checkpoint_understanding.ipynb"],
    ["D", "Ethics / permissions", "Not required (plant images); field data shared by the authors of [1]", "Section 7.4"],
    ["E", "Demo application", "Android app and local test tools for the distilled model", "android_app/, predict.py, live_demo.py"]])

fill_table(table_by_header("Tool / Version"), [
    ["Generative AI assistant (chat-based)", "Coding support; language editing and formatting",
     "Help with writing and debugging experiment scripts, and with the wording and layout of this report. The research questions, design decisions, experiments and interpretation of results are the student's own.",
     "Every reported number was checked against the saved result files and run logs; every reference was checked against the publisher record (peer-reviewed journal articles); all code was run and tested by the student.",
     "Sections 7-12, 17"]])
pd_ = next(p for p in paragraphs() if p.text.strip().startswith("Student Name:"))
set_par(pd_, "Student Name: Abdul Hadi          Registration No.: i257817 (25I-7817)")

from docx.shared import RGBColor
from docx.text.run import Run
CIT = re.compile(r"\[\d+\](?:\s*[-–,]\s*\[\d+\])*")
def blue_cites(par):
    if re.match(r"^\s*\[\d+\]\s", par.text):
        return
    for run in list(par.runs):
        t = run.text
        if not CIT.search(t):
            continue
        parts, cits, seq = CIT.split(t), CIT.findall(t), []
        for k, pt in enumerate(parts):
            if pt: seq.append((pt, False))
            if k < len(cits): seq.append((cits[k], True))
        proto = copy.deepcopy(run._r); prev = run._r
        for txt, blue in seq:
            el = copy.deepcopy(proto); prev.addnext(el); prev = el
            r2 = Run(el, par); r2.text = txt
            if blue: r2.font.color.rgb = RGBColor(0x05, 0x63, 0xC1)
        run._r.getparent().remove(run._r)
for p_el in list(d.element.body.iter(qn("w:p"))):
    blue_cites(Paragraph(p_el, d))

for sec in d.sections:                            # footer: template name -> report name
    for part in (sec.footer, sec.first_page_footer, sec.even_page_footer):
        for fp in part.paragraphs:
            for r in fp.runs:
                if "Template" in r.text:
                    r.text = r.text.replace("Template", "- Abdul Hadi (i257817)")
cp = d.core_properties
cp.author = "Abdul Hadi"; cp.last_modified_by = "Abdul Hadi"; cp.title = "Thesis 1 Final Report - Abdul Hadi (i257817)"
d.save(OUT)
print("wrote", OUT)
