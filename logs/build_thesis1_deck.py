"""Fill templates/Thesis_1_Final_Presentation_Template_V1.pptx -> docs/Thesis1_Final_Presentation_Abdul_Hadi.pptx.
Content is the slide-sized version of docs/Thesis1_Final_Report_Abdul_Hadi.docx (same numbers, same reference numbers).
Structure: the instructions slide is removed; three slides are added (design choices with references; comparison with
the base paper; metrics improved and fairness). Run:
    PPTX_SCRIPTS=<pptx helper scripts folder> ~/office_env/bin/python logs/build_thesis1_deck.py
"""
import copy, os, subprocess, sys, zipfile, shutil, tempfile
from pathlib import Path
from pptx import Presentation
from pptx.util import Pt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "templates/Thesis_1_Final_Presentation_Template_V1.pptx"
OUT = ROOT / "docs/Thesis1_Final_Presentation_Abdul_Hadi.pptx"
SK = Path(os.environ["PPTX_SCRIPTS"])   # folder with add_slide.py and clean.py (pptx helper scripts)
PY = sys.executable

# ------------------------------------------------------------------ structure (before any content edits)
work = Path(tempfile.mkdtemp()); u = work / "u"
zipfile.ZipFile(SRC).extractall(u)
run = lambda *a: subprocess.run([PY, *map(str, a)], check=True, capture_output=True)
run(SK / "add_slide.py", u, "slide9.xml", "--after", "slide9.xml")      # -> design choices with references
run(SK / "add_slide.py", u, "slide14.xml", "--after", "slide14.xml")    # -> comparison with the base paper
run(SK / "add_slide.py", u, "slide14.xml", "--after", "slide24.xml")    # -> metrics improved and fairness
pres_xml = u / "ppt/presentation.xml"
s = pres_xml.read_text(); s = s.replace('<p:sldId id="257" r:id="rId3"/>', "")   # drop the instructions slide
pres_xml.write_text(s)
run(SK / "clean.py", u)
struct = work / "struct.pptx"
subprocess.run(["zip", "-qXrDy", str(struct), "."], cwd=u, check=True)

p = Presentation(struct)
slides = list(p.slides)


# ------------------------------------------------------------------ helpers
def set_para(par, text, bold=None):
    runs = par.runs
    if not runs:
        r = par.add_run(); r.text = text
    else:
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
    if bold is not None:
        par.runs[0].font.bold = bold


def set_lines(shape, lines, size=None):
    tf = shape.text_frame; ps = tf.paragraphs
    proto = copy.deepcopy(ps[-1]._p)
    for extra in ps[len(lines):]:
        extra._p.getparent().remove(extra._p)
    while len(tf.paragraphs) < len(lines):
        tf._txBody.append(copy.deepcopy(proto))
    for par, line in zip(tf.paragraphs, lines):
        set_para(par, line)
        if size:
            for r in par.runs:
                r.font.size = Pt(size)


def shape_with(slide, pred):
    return next(sh for sh in slide.shapes if sh.has_text_frame and pred(sh.text_frame.text))


def bullets(slide, items, size=None):
    set_lines(shape_with(slide, lambda t: t.lstrip().startswith("•")), [f"•  {x}" for x in items], size)


def callout(slide, label, text, size=None):
    sh = shape_with(slide, lambda t: len(t.split("\n")) == 2 and not t.lstrip().startswith(("•", "[")))
    ps = sh.text_frame.paragraphs
    set_para(ps[0], label); set_para(ps[1], text)
    if size:
        for r in ps[1].runs:
            r.font.size = Pt(size)


def title(slide, text):
    set_lines(shape_with(slide, lambda t: t.strip()[:1].isdigit() and "." in t[:4]), [text])


def table(slide, rows, header=None, size=None):
    tb = next(sh for sh in slide.shapes if sh.has_table).table
    if header:
        for j, h in enumerate(header):
            set_lines_cell(tb.cell(0, j), h)
    have = len(tb.rows) - 1
    proto = copy.deepcopy(tb._tbl.tr_lst[-1])
    for _ in range(len(rows) - have):
        tb._tbl.append(copy.deepcopy(proto))
    for _ in range(have - len(rows)):
        tb._tbl.remove(tb._tbl.tr_lst[-1])
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            set_lines_cell(tb.cell(i, j), val, size)


def set_lines_cell(cell, text, size=None):
    tf = cell.text_frame; par = tf.paragraphs[0]
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    set_para(par, text)
    for r in par.runs:
        r.font.italic = False
        if size:
            r.font.size = Pt(size)


# ------------------------------------------------------------------ footers and page numbers
for i, sl in enumerate(slides, start=1):
    for sh in sl.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t == "[Date]":
                set_lines(sh, ["November 2026"])
            elif t.isdigit() and sh.top > 6000000:
                set_lines(sh, [str(i)])

S = {k: slides[k - 1] for k in range(1, len(slides) + 1)}

# 1 title
set_lines(next(sh for sh in S[1].shapes if sh.has_text_frame and "[Thesis Title]" in sh.text_frame.text), [
    "Lightweight Citrus Disease Classification Under Data Scarcity and Domain Shift",
    "Abdul Hadi (i257817)", "Supervisor: Dr. Labiba Fahad", "MS Computer Science | 3rd semester, November 2026"])

# 2 overview
bullets(S[2], ["Aim: a sub-1 MB citrus disease classifier that is reliable on real field photos.",
               "Thesis 1: base model rebuilt and re-tested (RO1), distillation built and tested in 8 experiments (RO2), first domain-shift test (RO3).",
               "All results are saved, reproducible and in a private GitHub repository."], 13)
table(S[2], [
    ["Literature and problem formulation", "Critical review, updated gap", "Completed", "35 references; report Sec. 4-5"],
    ["Methodology and study design", "Leak-free protocol, fixed decision rules", "Completed", "Report Sec. 7, 10"],
    ["Data and implementation", "Data verified; distillation pipeline; demo app", "Completed", "Code, results, Android app"],
    ["Evaluation and results", "RO1, RO2 experiments; RO3 start", "Completed (RO3 partial)", "Notebooks Exp. 1-7, result files"]])
callout(S[2], "KEY RESULT", "Distilled AgriVision-L5: 88.8% vs 84.4% field accuracy (+4.4 points, every photo tested), same 206,372 parameters and speed.")

# 3 feedback
table(S[3], [
    ["Supervisor (25 Nov 2026)", "Why this approach? Give references", "Design choices with reasons and references", "Slide 9; report Table 7.1; Addressed"],
    ["Supervisor (25 Nov 2026)", "Clear comparison with the base paper", "Side-by-side table", "Slide 15; report Table 11.1; Addressed"],
    ["Supervisor (25 Nov 2026)", "Which evaluation metric improved?", "Metric-by-metric table", "Slide 16; report Table 11.2; Addressed"],
    ["Supervisor (25 Nov 2026)", "How is the comparison fair?", "Fairness controls listed", "Slide 16; report Table 10.1; Addressed"]])
callout(S[3], "NOTE", "Proposal-defence and mid-report panel comments are to be added by Abdul Hadi.")

# 4 background
bullets(S[4], ["Citrus diseases (blackspot, canker, dieback, greening) reduce yield; CNNs learn their visual symptoms from photos [1], [30].",
               "Users: farmers and extension workers with a phone but often no internet or expert nearby.",
               "Base model AgriVision-L5 [1]: 5-block CNN, 206,372 parameters (0.79 MB), small enough for a phone."], 13)
callout(S[4], "RUNNING EXAMPLE — Citrus fruit photo in an orchard",
        "A farmer near Abohar photographs a fruit with brown, raised lesions; a phone app runs AgriVision-L5 offline. Can the answer be trusted on real field photos, and does the model separate canker from blackspot, whose lesions look alike? An Android demo of this scenario was built.")
set_lines(shape_with(S[4], lambda t: t.startswith("Keep background")), ["We follow this example in the results: canker vs blackspot errors, and field vs public photos."])

# 5 literature
table(S[5], [
    ["Goyal et al., 2026 [1]", "AgriVision-L5; field 185 + public 2,014 photos", "92.59% (validation peak, 27 photos)", "One split, no fixed seed; our base model"],
    ["Xiang et al., 2026 [5]", "ResNet-50; PlantVillage → PlantDoc", "Accuracy 99.73% → 32.05%", "Domain shift is severe; motivates RO3"],
    ["Hamdi et al., 2025 [20]", "4 teachers → small student; plant health", "Up to 99.29% vs 96.85% single teacher", "Multi-teacher > single; motivates RO2"],
    ["Mo & Wei, 2024 [16]", "Citrus leaf detection; single-teacher KD", "Smaller, faster model", "Detection, one teacher; not our setting"]])
callout(S[5], "WHAT THE LITERATURE ESTABLISHES",
        "High accuracy on curated data does not carry over to field photos [4], [5]; distillation can shrink models without losing accuracy [6], [22]; several teachers can beat one [19]-[21]. Most results are single-split numbers without confidence intervals.")

# 6 gap
bullets(S[6], ["G1: the base paper's 92.59% is a peak validation score on 27 photos; on unseen test photos the same model scores 76-79% (our RO1).",
               "G2: no study tests multi-teacher distillation for citrus fruit with a sub-1 MB student over repeated splits.",
               "G3: whether the public citrus data helps or transfers to field photos was not tested."], 12)
callout(S[6], "EVIDENCE FROM THESIS 1",
        "Same model, same data: 92.59% or more when measured the paper's way; 76.00 ± 7.23% (lab) and 79.33 ± 6.41% (cloud) on held-out test photos.")
set_lines(shape_with(S[6], lambda t: t.startswith("Problem statement")), [
    "Problem statement: sub-1 MB citrus classifiers are reported from small validation sets and single splits; their real field accuracy, how to improve it without making them bigger, and whether public data helps are not known."], 11)

# 7 RQs
table(S[7], [
    ["RQ1: How accurate is AgriVision-L5 when tested properly?", "RO1: rebuild and test leak-free", "Rebuild, leakage test, per-class analysis", "Results E1, notebooks", "Answered"],
    ["RQ2: Do three teachers make the small model better at the same size?", "RO2: distilled student", "Experiments E2-E6, E8", "Results, notebooks, app", "Mostly answered"],
    ["RQ3: Does training on one dataset work on the other?", "RO3: cross-domain test", "Experiment E7", "Results, notebook", "Partially answered"]], size=9)
callout(S[7], "TRACEABILITY", "RQ1-RO1-C1-E1; RQ2-RO2-C2-E2...E6, E8; RQ3-RO3-C3-E7. Metrics M1-M3 (slide 13).")

# 8 methodology
bullets(S[8], ["Controlled experiments: only one factor changes (with or without teachers); everything else is the same.",
               "The rule for calling something an improvement is written down before each experiment.",
               "Repeated over seeds, 10 random splits and 5-fold cross-validation, because one 30-photo test set is too small."], 12)
table(S[8], [
    ["Design / planning", "Leak-free protocol; decision rules per experiment", "Scripts with self-tests", "Done"],
    ["Data / study preparation", "Counts verified; split before augmentation; near-duplicate check", "Data report", "Done"],
    ["Implementation / analysis", "Teachers, distillation, 8 experiments (17-25 Nov 2026)", "Code, result files", "Done"],
    ["Evaluation / validation", "Paired 95% intervals, bootstrap, Wilcoxon", "Notebooks Exp. 1-7", "Done"]])
callout(S[8], "NOTE", "Ethics approval not needed (plant photos only). Two checkpoint rules are always reported.")

# 9 NEW: design choices
title(S[9], "7b. Why This Approach: Design Choices and References")
bullets(S[9], ["Every choice follows from the deployment need (small, offline) or from evidence.",
               "Each row gives the reason and the supporting reference or experiment.",
               "Alternatives were considered and, where possible, tested."], 12)
table(S[9], [
    ["Knowledge distillation", "Improves a small model without changing its size or speed", "Report Table 7.1", "[6], [22], [23]"],
    ["Three teachers, not one", "Teachers carry complementary knowledge; multi-teacher beat single teacher", "Single teacher", "[19]-[21]"],
    ["InceptionV3, MobileNetV2, VGG16", "Different ImageNet-pretrained designs, strong on citrus", "Other backbones", "[12], [24]-[27]"],
    ["Repeated splits, paired tests", "One small split cannot separate gains from luck", "Mean ± sd on one split", "[33]-[35]; E4, E6"]],
    header=["Design choice", "Why it was chosen", "Alternative considered", "Reference / evidence"], size=9)
callout(S[9], "ALSO", "We first rebuilt the base model leak-free, because a gain only counts against an honest baseline [31], [32]; standard small models were added as baselines [28], [29].")

# 10 data
table(S[10], [
    ["D1 Field (from authors of [1])", "Planned 185; obtained 185 (exact)", "Resize 256×256; split before ×9 augmentation", "Received"],
    ["D2 Public (GitHub/Kaggle)", "Planned 2,014; obtained 1,722", "Stratified 70/15/15; ×2 augmentation", "Public; 298 healthy missing"],
    ["D3 Shared classes (RO3)", "Field 154, public 1,165", "0 public photos are near-copies of field photos", "Ready"]], size=9)
callout(S[10], "DATA RISKS", "Field test set has 30 photos per split; 57 of 259 public test photos are near-copies of training photos.")

# 11 approach
for sh in S[11].shapes:
    if sh.has_text_frame and sh.text_frame.text.strip() in ("Input / Data", "Preprocessing", "Core Method", "Evaluation", "Output"):
        new = {"Input / Data": "Field / public photo 256×256", "Preprocessing": "Split first, augment train only",
               "Core Method": "3 teachers → soft labels → AgriVision-L5", "Evaluation": "Repeated splits, 95% CI",
               "Output": "0.79 MB model, phone app"}[sh.text_frame.text.strip()]
        set_lines(sh, [new], 8)
bullets(S[11], ["Teachers are fine-tuned per split; the student learns from labels and the teachers' averaged soft labels.",
                "Training-only outputs are removed: the deployed model is exactly AgriVision-L5.",
                "Simplified after Exp. 5: soft labels only (the feature term added nothing)."], 12)
table(S[11], [
    ["Leak-free pipeline and statistics", "Scripts with self-tests; notebooks", "Implemented, tested"],
    ["Distilled student", "Experiments E2-E6, E8", "Implemented, tested"],
    ["Learned attention fusion", "—", "Pending (Thesis 2)"]])

# 12 contributions
table(S[12], [
    ["C1", "Leak-free, repeated-split re-test of AgriVision-L5: 92.59% reported → 76-79% on unseen photos", "E1, E4, E6", "Demonstrated"],
    ["C2", "Distilled AgriVision-L5: about +4 points on field photos at identical size; gain from soft labels", "E4, E5, E6, E8", "Demonstrated (loss rule); canker not confirmed"],
    ["C3", "Public and field citrus photos do not transfer (38% / 34%); distillation does not fix it", "E7", "Demonstrated; cause open"]], size=9)
callout(S[12], "DIFFERENCE FROM CLOSEST WORK", "No re-evaluation of AgriVision-L5 found; citrus KD work uses one teacher and detection [16], [18]; our gains are tested with repeated splits and 95% intervals.")

# 13 evaluation
bullets(S[13], ["Each RQ has fixed metrics and a rule for 'improved', written before the run.",
                "Baselines: 0-teacher control (same training), standard small models, the teachers.",
                "Executed: all metrics below for E1-E8."], 12)
table(S[13], [
    ["M1: Test accuracy, macro-F1", "% correct on unseen test photos; mean F1 over classes", "RQ1-RQ3", "0-teacher control; same split"],
    ["M2: Per-class recall", "TP / (TP + FN) per class", "RQ1, RQ2", "Canker and dieback tracked"],
    ["M3: Paired gain + 95% CI", "Student − control per split or photo; t / bootstrap; Wilcoxon", "RQ2, RQ3", "10 splits; 5-fold CV ×3"]], size=9)
callout(S[13], "MAIN CHECKPOINT RULE", "Best validation loss (fixed before Exp. 7, because the accuracy rule over-fits 27 validation photos); both rules are always reported.")

# 14 results
bullets(S[14], ["Lab PC, NVIDIA RTX 4000 Ada GPU, TensorFlow 2.20; 150 epochs, batch 15, Adam 0.001 as in [1].",
                "Student and control trained on the same splits with the same seeds.",
                "Field: 30 test photos per split (1 photo = 3.3 points)."], 12)
table(S[14], [
    ["E1", "Rebuilt base model, 5 seeds", "Validation peak 94-97%; held-out test 76.0% / 79.3%", "RQ1", "Paper's number reproduced; real accuracy lower"],
    ["E4", "10 random splits × 3 seeds", "+3.67 points (CI 2.48 to 4.85), 10/10 splits", "RQ2", "First reliable gain"],
    ["E6", "5-fold CV × 3, new seeds", "88.83% vs 84.41% (+4.41, CI 2.52 to 6.40)", "RQ2", "Confirmed (loss rule)"],
    ["E7", "Train on public / field / both", "Public→field 38.0%; field→public 34.4%", "RQ3", "Very large domain gap"],
    ["E8", "vs MobileNetV3-S, EfficientNet-B0", "88.8% vs 90.8% / 91.4%", "RQ2", "4.6× / 20× smaller, 2× / 4× faster"]], size=8)
callout(S[14], "SOURCE", "All values from the saved result files and executed notebooks (Exp. 1-7); E2, E3, E5 details in the report.")

# 15 NEW: base paper comparison
title(S[15], "12b. Comparison with the Base Paper")
bullets(S[15], ["Same model rebuilt exactly: 206,372 parameters, 803.39 KB trainable (identical to [1]).",
                "The paper's number is reproduced when measured the paper's way.",
                "The difference comes from how accuracy is measured, not from a different model."], 12)
table(S[15], [
    ["Field accuracy, paper's way", "92.59% (validation peak)", "94-97% (validation peak)", "—", "Reproduced"],
    ["Field accuracy, unseen test photos", "Not reported", "76.0-79.3% (one split)", "85.3% (one split, 5 seeds)", "Honest baseline"],
    ["Field accuracy, every photo tested", "—", "84.4%", "88.8%", "+4.4 points"],
    ["Public accuracy", "94.70%", "94.0-95.4%", "94.6% (+3.1, E2)", "Matched; KD helps"],
    ["Evaluation", "1 split, no fixed seed", "Seeds, 10 splits, CV, 95% CI", "Same", "More reliable"]],
    header=["Aspect", "Base paper [1]", "This work: rebuilt", "This work: distilled", "Comment"], size=8)
callout(S[15], "LEAKAGE CHECK", "If photos are augmented before splitting (as one passage of [1] describes), validation accuracy rises to 99.2% in our test.")

# 16 NEW: metrics improved + fairness
title(S[16], "12c. Which Metrics Improved, and Why the Comparison Is Fair")
bullets(S[16], ["Main rule: best validation loss; every photo tested (Exp. 6) or 10 splits (Exp. 4).",
                "Improved: accuracy, macro-F1, dieback and blackspot recall. Not confirmed: canker.",
                "Fair: same model, same splits, same seeds, same epochs, rules fixed in advance."], 12)
table(S[16], [
    ["Test accuracy (E6)", "84.41%", "88.83%", "+4.41 (2.52 to 6.40)", "Yes"],
    ["Macro-F1 (E4)", "85.58%", "89.44%", "+3.86 (2.66 to 5.06)", "Yes"],
    ["Dieback recall (E4)", "0.74", "0.81", "+7.33 (2.08 to 12.58)", "Yes"],
    ["Canker recall (E6)", "0.85", "0.88", "+2.90 (−0.00 to 6.04)", "Not confirmed"],
    ["Size / CPU time", "206,372 / 49 ms", "206,372 / 49 ms", "—", "Unchanged"]],
    header=["Metric", "Without distillation", "With distillation", "Gain (95% CI)", "Improved?"], size=8)
callout(S[16], "FAIRNESS CONTROLS", "Student and control: same model size, same photos, same seeds, same training budget and checkpoint rule; test photos never used for any choice; nulls reported [31], [32].")

# 17 RQ-wise
table(S[17], [
    ["RQ1", "E1, leakage test", "Reported accuracy reflects the reporting method; real accuracy 76-79%", "Answered"],
    ["RQ2", "E2-E6, E8", "About +4 points at the same size; soft labels carry it; teacher weighting no help", "Mostly answered"],
    ["RQ3", "E7", "No transfer between datasets; KD and mixing do not fix field accuracy", "Partially answered"]], size=9)
callout(S[17], "WHY IT MATTERS", "The evaluation method changes conclusions (protocol, checkpoint rule); a small model can be made better without growing, but only on the kind of photos it was trained on.")

# 18 progress
table(S[18], [
    ["WP1: Literature / gap", "Updated review and gap", "35 references; report Sec. 4-5", "Done"],
    ["WP2: Method / data", "Leak-free protocol; data", "Data verified; split/fold files", "Done"],
    ["WP3: Approach / build", "Teachers, distilled student", "Scripts, models, Android app", "Done (attention pending)"],
    ["WP4: Evaluation / writing", "Experiments, report", "E1-E8, notebooks, this report", "Done for Thesis 1"]])
callout(S[18], "EVIDENCE", "Private GitHub repository (code, results, notebooks, date-wise CHANGELOG); docs/Thesis1_Final_Report_Abdul_Hadi.docx.")

# 19 challenges
table(S[19], [
    ["30-photo test set too small", "One split (Exp. 1-3)", "Gains within noise → 10 splits, CV", "Two extra experiments"],
    ["Control stopped earlier", "Early stopping for all", "Same 150 epochs for all", "Fair comparison"],
    ["Weighted teacher fusion", "Validation / confidence weights", "No gain → equal weights kept", "Attention to Thesis 2"],
    ["Feature loss term", "Ablation (Exp. 5)", "No gain → soft labels only", "Simpler method"]], size=9)
callout(S[19], "SUPERVISOR FEEDBACK", "25 Nov 2026: explain choices with references, compare clearly with the base paper, state which metric improved and why it is fair → slides 9, 15, 16.")

# 20 limitations
table(S[20], [
    ["Small field data (185 photos, one region)", "May not generalise", "More field data (Thesis 2)"],
    ["Gain depends on checkpoint rule", "Not shown with the accuracy rule", "Report both; main rule fixed in advance"],
    ["Canker not confirmed; 3 hard photos", "No weak-class claim", "Label check by eye; more canker photos"],
    ["Public data incomplete; near-copies", "Public accuracy optimistic", "Find missing photos; near-duplicate-aware split"]], size=9)

callout(S[20], "WHAT CAN AND CANNOT BE CONCLUDED", "Can: distillation helps the small model by about 4 points on these field photos (loss rule). Cannot yet: a canker gain, a gain under the accuracy rule, or transfer to other orchards.")

# 21 readiness
table(S[21], [
    ["Scope, RQs, and methodology", "RQ1-RQ3 traceable; protocol fixed", "Ready; confirm RO2/RO3 re-scoping"],
    ["Data / resources / permissions", "Field and public data prepared", "Missing public photos; usage permission"],
    ["Approach / implementation", "Distillation pipeline; demo app", "Ready; add attention fusion"],
    ["Evaluation / results / artifacts", "E1-E8 results, notebooks, repository", "Ready"]], size=9)
callout(S[21], "READY FOR THESIS 2", "Yes: next actions are the canker label check, learned attention fusion, and domain-aware augmentation for RO3.")

# 22 gantt
tb = next(sh for sh in S[22].shapes if sh.has_table).table
marks = [[1], [1, 2], [2, 3, 4], [3, 4], [4], [4, 5, 6], [6]]
for r, mm in enumerate(marks, start=1):
    for m in range(1, 7):
        set_lines_cell(tb.cell(r, m), "■" if m in mm else "")

set_lines(shape_with(S[22], lambda t: t.startswith("Add task dependencies")), ["M1-M6 = the six months of Thesis 2; ■ = active. Task details, dependencies and risks: report Section 15."])

# 23 integrity
table(S[23], [
    ["[GenAI tool / version: to be completed by Abdul Hadi]", "", "", "Report Sec. 16"],
    ["Code / scripts", "Python 3.13, TensorFlow 2.20.0, Keras 3.13.2", "Self-tests in every script; run logs", "GitHub repository"],
    ["Dataset / environment", "Field 185, public 1,722; fixed split and fold seeds", "Split and fold files; requirements file", "results/, logs/"]], size=9)
callout(S[23], "VERIFICATION", "14 new references checked online; result numbers taken from saved result files; notebooks re-read the saved runs.")

# 24 references (report numbering)
refs_a = ['[1] P. Goyal et al., "Deep learning-based citrus plant disease classification using a computationally efficient CNN model," Sci. Rep., vol. 16, art. 19316, 2026.',
          '[5] K. Xiang, D. Shi, and C. Zhu, "Quantifying the reliability gap in cross-domain plant disease classification...," Front. Plant Sci., vol. 17, art. 1826962, 2026.',
          '[20] A. Hamdi, H. N. Noura, and J. Azar, "A multi-teacher knowledge distillation framework with aggregation techniques for lightweight deep models," Appl. Syst. Innov., vol. 8, no. 5, art. 146, 2025.',
          '[22] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015.',
          '[23] J. Gou et al., "Knowledge distillation: A survey," Int. J. Comput. Vis., vol. 129, pp. 1789-1819, 2021, doi: 10.1007/s11263-021-01453-z.']
refs_b = ['[24] C. Szegedy et al., "Rethinking the Inception architecture for computer vision," CVPR, 2016, pp. 2818-2826, doi: 10.1109/CVPR.2016.308.',
          '[28] A. Howard et al., "Searching for MobileNetV3," ICCV, 2019, pp. 1314-1324.',
          '[29] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," ICML, PMLR 97, 2019, pp. 6105-6114.',
          '[31] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," Patterns, vol. 4, art. 100804, 2023, doi: 10.1016/j.patter.2023.100804.',
          '[33] C. Nadeau and Y. Bengio, "Inference for the generalization error," Mach. Learn., vol. 52, no. 3, pp. 239-281, 2003, doi: 10.1023/A:1024068626366.']
bullets(S[24], ["Key sources shown; the report cites 35 references (IEEE style).",
                "Numbering matches the report.",
                "31 of 35 verified (paper PDFs or online); [8] and [17] are being corrected."], 12)
set_lines(shape_with(S[24], lambda t: t.startswith("[1]")), refs_a, 8)
set_lines(shape_with(S[24], lambda t: t.startswith("[6]")), refs_b, 8)

# ------------------------------------------------------------------ bullets on the remaining slides
more = {
    3: ["Feedback from the supervisor meeting on 25 Nov 2026 is answered point by point.",
        "Each answer points to a slide and to the report section.", "Panel comments from the defence and mid report will be added."],
    5: ["Themes: curated accuracy, domain shift, lightweight models and distillation, multi-teacher distillation.",
        "Three core studies and the closest citrus distillation work are compared below.",
        "The review shaped the method: honest baseline first, multi-teacher distillation, repeated-split tests."],
    7: ["RQs and ROs are unchanged from the proposal.", "Each RQ is linked to completed experiments and saved evidence.",
        "RO2 attention fusion and RO3 augmentation are moved to Thesis 2."],
    10: ["Two datasets: 185 field photos (from the authors of [1]) and 1,722 public photos.",
         "Counts verified; files sorted; split made before augmentation.", "Near-duplicate check reports copies across splits (nothing removed)."],
    12: ["Three contributions with stable IDs C1-C3.", "Each is backed by saved results and notebooks.",
         "The status column shows what is demonstrated and what is not yet."],
    17: ["Results are interpreted per research question.",
         "The domain gap agrees with [4], [5]; teacher weighting did not help, unlike [19].",
         "The last column states what is answered and what is still open."],
    18: ["Progress by work package, with evidence for each.",
         "Experiments ran on the lab GPU, 17-25 Nov 2026; the first RO1 run on a cloud GPU.", "Every result can be inspected in the repository."],
    19: ["Not everything worked the first time; each change was driven by evidence.",
         "Null results are kept and reported.", "Supervisor feedback changed how the results are presented."],
    20: ["Distillation helps on field photos, but the gain depends on the checkpoint rule.",
         "Canker is not confirmed; three canker photos are almost always misclassified.",
         "Small, single-region field data limits generalisation."],
    21: ["C1-C3 are demonstrated; method and evaluation protocol are settled.",
         "RQ1 answered, RQ2 mostly answered, RQ3 partially answered.",
         "Only pending permission: use of the field data in the thesis."],
    22: ["Remaining work: canker check, attention fusion, RO3 domain experiments.",
         "Then phone speed, final model, thesis writing and defence.",
         "Each task is linked to an RQ in the report (Section 15)."],
    23: ["GenAI declaration: to be completed by Abdul Hadi.",
         "Code, data versions and settings for every result are saved.", "References added in the report were checked online."]}
for k, items in more.items():
    bullets(S[k], items, 12)

# ------------------------------------------------------------------ compact tables that would run under the callout
from pptx.util import Emu
for k in (14, 15, 16, 19, 20):
    gf = next(sh for sh in S[k].shapes if sh.has_table); tb = gf.table
    for i, row in enumerate(tb.rows):
        row.height = Emu(300000 if i == 0 else 330000)

cp = p.core_properties
cp.author = "Abdul Hadi"; cp.last_modified_by = "Abdul Hadi"; cp.title = "Thesis 1 Final Presentation - Abdul Hadi (i257817)"
p.save(OUT)
shutil.rmtree(work)
print("wrote", OUT)
