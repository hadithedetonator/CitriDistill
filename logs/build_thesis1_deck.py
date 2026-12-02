"""Fill templates/Thesis_1_Final_Presentation_Template_V1.pptx -> docs/Thesis-1-experiments/Thesis1_Final_Presentation_Abdul_Hadi.pptx.
Content is the slide-sized version of docs/Thesis-1-experiments/Thesis1_Final_Report_Abdul_Hadi.docx (same numbers, same reference numbers).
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
OUT = ROOT / "docs/Thesis-1-experiments/Thesis1_Final_Presentation_Abdul_Hadi.pptx"
SK = Path(os.environ["PPTX_SCRIPTS"])   # folder with add_slide.py and clean.py (pptx helper scripts)
PY = sys.executable

# ------------------------------------------------------------------ structure (before any content edits)
work = Path(tempfile.mkdtemp()); u = work / "u"
zipfile.ZipFile(SRC).extractall(u)
run = lambda *a: subprocess.run([PY, *map(str, a)], check=True, capture_output=True)
run(SK / "add_slide.py", u, "slide9.xml", "--after", "slide9.xml")      # -> design choices with references
run(SK / "add_slide.py", u, "slide14.xml", "--after", "slide14.xml")    # -> comparison with the base paper
run(SK / "add_slide.py", u, "slide14.xml", "--after", "slide24.xml")    # -> metrics improved and fairness
for _ in range(7):                                                        # -> seven visual slides (moved into place later)
    run(SK / "add_slide.py", u, "slide14.xml")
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
    ["Literature and problem formulation", "Critical review, updated gap", "Completed", "38 references; report Sec. 4-5"],
    ["Methodology and study design", "Leak-free protocol, fixed decision rules", "Completed", "Report Sec. 7, 10"],
    ["Data and implementation", "Data verified; distillation pipeline; demo app", "Completed", "Code, results, Android app"],
    ["Evaluation and results", "RO1, RO2 experiments; RO3 start", "Completed (RO3 partial)", "Notebooks Exp. 1-7, result files"]])
callout(S[2], "KEY RESULT", "Distilled AgriVision-L5: 88.8% vs 84.4% field accuracy (+4.4 points, every photo tested), same 206,372 parameters and speed.")

# 3 feedback
table(S[3], [
    ["Panel (25 Sep 2026)", "Problem statement should be a statement, not bullets", "One-sentence problem statement; gaps in a table", "Report Sec. 5; Addressed"],
    ["Panel", "Focus is on one disease, not all types", "Scope: five citrus labels, two datasets", "Report Sec. 3, 8; Addressed"],
    ["Panel", "Too many repeated statements", "Each result reported once (Sec. 11)", "Whole report; Addressed"],
    ["Panel", "Explain the gap in simple words", "Plain summary, gaps G1-G3 with evidence", "Report Sec. 5; Addressed"],
    ["Panel", "Refine the proposed methodology", "Protocol fixed and run; choices with references", "Slides 10-11; report Sec. 7; Addressed"],
    ["Panel", "Explore existing techniques further", "Tested: weighting, loss ablation, domain test, small models", "Slides 17-23; Addressed"],
    ["Supervisor (25 Nov 2026)", "Why this approach, base-paper comparison, metrics, fairness", "Four dedicated tables", "Slides 10, 22, 23; Addressed"]], size=8)
callout(S[3], "STATUS", "All six panel comments and the four supervisor points are addressed; the last column gives the evidence.")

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
    ["Hasan et al., 2025 [36]", "4-CNN ensemble → ShuffleNetV2; tomato leaves", "98.53% student; -3.45% cross-dataset", "Closest multi-teacher + cross-domain; not citrus"],
    ["Lei et al., 2026 [37]", "Controlled KD evaluation; leaf benchmarks", "5 seeds, paired; attention: no reliable gain", "Same rigour; leaves only, no citrus"],
    ["Naveen & Ajitha, 2025 [38]", "OptiNet-B3 + KD; incl. orange fruit", "98.12% fruit", "Single teacher; augments before split"]], size=8)
callout(S[5], "WHAT THE LITERATURE ESTABLISHES",
        "High accuracy on curated data does not carry over to field photos [4], [5]; distillation can shrink models without losing accuracy [6], [22]; several teachers can beat one [19]-[21], [36]. Most results are single-split numbers without confidence intervals.")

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
callout(S[7], "TRACEABILITY", "RQ1-RO1-C1-E1; RQ2-RO2-C2-E2...E6, E8; RQ3-RO3-C3-E7. Metrics M1-M3 (slide 16).")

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
    ["InceptionV3, MobileNetV2, VGG16", "Different ImageNet-pretrained designs, strong on plant disease", "Other backbones", "[12], [24]-[27]"],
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
    ["WP1: Literature / gap", "Updated review and gap", "38 references; report Sec. 4-5", "Done"],
    ["WP2: Method / data", "Leak-free protocol; data", "Data verified; split/fold files", "Done"],
    ["WP3: Approach / build", "Teachers, distilled student", "Scripts, models, Android app", "Done (attention pending)"],
    ["WP4: Evaluation / writing", "Experiments, report", "E1-E8, notebooks, this report", "Done for Thesis 1"]])
callout(S[18], "EVIDENCE", "Private GitHub repository (code, results, notebooks, date-wise CHANGELOG); docs/Thesis-1-experiments/Thesis1_Final_Report_Abdul_Hadi.docx.")

# 19 challenges
table(S[19], [
    ["30-photo test set too small", "One split (Exp. 1-3)", "Gains within noise → 10 splits, CV", "Two extra experiments"],
    ["Control stopped earlier", "Early stopping for all", "Same 150 epochs for all", "Fair comparison"],
    ["Weighted teacher fusion", "Validation / confidence weights", "No gain → equal weights kept", "Attention to Thesis 2"],
    ["Feature loss term", "Ablation (Exp. 5)", "No gain → soft labels only", "Simpler method"]], size=9)
callout(S[19], "SUPERVISOR FEEDBACK", "25 Nov 2026: explain choices with references, compare clearly with the base paper, state which metric improved and why it is fair → slides 10, 22, 23.")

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
    ["Generative AI assistant (chat-based)", "Coding support, language editing", "Numbers vs result files; references vs publisher records", "Report Sec. 16"],
    ["Code / scripts", "Python 3.13, TensorFlow 2.20.0, Keras 3.13.2", "Self-tests in every script; run logs", "GitHub repository"],
    ["Dataset / environment", "Field 185, public 1,722; fixed split and fold seeds", "Split and fold files; requirements file", "results/, logs/"]], size=9)
callout(S[23], "VERIFICATION", "All 38 references checked against publisher records (DOI); result numbers taken from saved result files; notebooks re-read the saved runs.")

# 24 references (report numbering)
refs_a = ['[1] P. Goyal et al., "Deep learning-based citrus plant disease classification using a computationally efficient CNN model," Sci. Rep., vol. 16, art. 19316, 2026.',
          '[5] K. Xiang, D. Shi, and C. Zhu, "Quantifying the reliability gap in cross-domain plant disease classification...," Front. Plant Sci., vol. 17, art. 1826962, 2026.',
          '[20] A. Hamdi, H. N. Noura, and J. Azar, "A multi-teacher knowledge distillation framework with aggregation techniques for lightweight deep models," Appl. Syst. Innov., vol. 8, no. 5, art. 146, 2025.',
          '[22] M. A. Kiflie, "Leveraging knowledge distillation for lightweight and interpretable deep learning in Ethiopian medicinal plant classification," Intell. Syst. Appl., vol. 30, art. 200638, 2026.',
          '[23] X. Li et al., "Knowledge distillation and teacher-student learning in medical imaging," Med. Image Anal., vol. 107, art. 103819, 2026.']
refs_b = ['[24] M. P. Mathew, "A comparative deep learning framework for grape leaf disease classification using EfficientNetB0, InceptionV3, and Xception," Discov. Appl. Sci., vol. 7, art. 1222, 2025.',
          '[28] J. Zhang et al., "LDL-MobileNetV3S: an enhanced lightweight MobileNetV3-small model for potato leaf disease diagnosis," Front. Plant Sci., vol. 16, art. 1656731, 2025.',
          '[29] M. Devora-Guadarrama et al., "Deep learning-based citrus canker and huanglongbing disease detection using leaf images," Computers, vol. 14, art. 500, 2025.',
          '[31] A. Apicella, F. Isgrò, and R. Prevete, "Don\'t push the button! Exploring data leakage risks in machine learning and transfer learning," Artif. Intell. Rev., vol. 58, art. 339, 2025.',
          '[33] R. El Jurdi, G. Varoquaux, and O. Colliot, "Confidence intervals for performance estimates in brain MRI segmentation," Med. Image Anal., vol. 103, art. 103565, 2025.']
bullets(S[24], ["Key sources shown; the report cites 38 references (IEEE style).",
                "Numbering matches the report.",
                "All 38 are journal articles checked against publisher records (DOI); 36 are from 2025-2026."], 12)
set_lines(shape_with(S[24], lambda t: t.startswith("[1]")), refs_a, 8)
set_lines(shape_with(S[24], lambda t: t.startswith("[6]")), refs_b, 8)

# ------------------------------------------------------------------ bullets on the remaining slides
more = {
    3: ["Proposal-defence panel comments (25 Sep 2026) and supervisor points (25 Nov 2026) are answered one by one.",
        "Each answer points to a slide and a report section."],
    5: ["Themes: curated accuracy, domain shift, lightweight models and distillation, multi-teacher distillation.",
        "Key studies and the closest multi-teacher, controlled-evaluation and citrus-fruit distillation work are compared below.",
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
    23: ["GenAI use declared (report Section 16): coding support and language editing.",
         "Code, data versions and settings for every result are saved.", "All 38 references checked against publisher records (DOI)."]}
for k, items in more.items():
    bullets(S[k], items, 12)

# ------------------------------------------------------------------ compact tables that would run under the callout
from pptx.util import Emu
for k in (3, 5, 14, 15, 16, 19, 20):
    gf = next(sh for sh in S[k].shapes if sh.has_table); tb = gf.table
    for i, row in enumerate(tb.rows):
        row.height = Emu(300000 if i == 0 else 330000)

import re as _re
_gf = next(sh for sh in S[3].shapes if sh.has_table); _gf.top = _gf.top - Emu(460000)
from pptx.dml.color import RGBColor as _RGB
_CIT = _re.compile(r"\[\d+\](?:\s*[-–,]\s*\[\d+\])*")
def _blue(par):
    if _re.match(r"^\s*\[\d+\]\s", "".join(r.text for r in par.runs)):
        return
    for run in list(par.runs):
        tx = run.text
        if not _CIT.search(tx):
            continue
        parts, cits, seq = _CIT.split(tx), _CIT.findall(tx), []
        for k, pt in enumerate(parts):
            if pt: seq.append((pt, False))
            if k < len(cits): seq.append((cits[k], True))
        proto = copy.deepcopy(run._r); prev = run._r
        from pptx.text.text import _Run
        for txt, blue in seq:
            el = copy.deepcopy(proto); prev.addnext(el); prev = el
            r2 = _Run(el, par); r2.text = txt
            if blue: r2.font.color.rgb = _RGB(0x05, 0x63, 0xC1)
        run._r.getparent().remove(run._r)
for sl in p.slides:
    for sh in sl.shapes:
        frames = [sh.text_frame] if sh.has_text_frame else []
        if getattr(sh, "has_table", False) and sh.has_table:
            frames += [c.text_frame for row in sh.table.rows for c in row.cells]
        for fr in frames:
            for par in fr.paragraphs:
                _blue(par)
# ------------------------------------------------------------------ visual slides (figures from logs/make_deck_figures.py)
from pptx.util import Inches, Emu as _E
from PIL import Image as _Img
FIG = ROOT / "docs/deck_figures"
def vslide(sl, title_text, pics, texts):
    for sh in list(sl.shapes):
        keep = (sh.is_placeholder and sh.placeholder_format.type == 1) or (sh.has_text_frame and sh.top > 6000000)
        if not keep:
            sh._element.getparent().remove(sh._element)
    tsh = next(sh for sh in sl.shapes if sh.is_placeholder); set_lines(tsh, [title_text])
    for name, l, tp, mw, mh in pics:
        w, h = _Img.open(FIG / name).size; sc = min(mw / w, mh / h)
        sl.shapes.add_picture(str(FIG / name), Inches(l + (mw - w * sc) / 2), Inches(tp), Inches(w * sc), Inches(h * sc))
    for l, tp, w, h, paras, size in texts:
        tb = sl.shapes.add_textbox(Inches(l), Inches(tp), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
        for k, para in enumerate(paras):
            par = tf.paragraphs[0] if k == 0 else tf.add_paragraph(); par.space_after = Pt(5)
            for k2, seg in enumerate(para.split("**")):
                if not seg: continue
                r = par.add_run(); r.text = seg; r.font.size = Pt(size); r.font.bold = (k2 % 2 == 1)
                r.font.color.rgb = _RGB(0x1F, 0x38, 0x64) if k2 % 2 == 1 else _RGB(0x26, 0x26, 0x26)

N = [S[k] for k in range(25, 32)]
vslide(N[0], "7c. The Method and Its Standing in the Literature", [("f2_method.png", 0.3, 1.25, 9.4, 4.45)],
       [(0.5, 5.75, 9.0, 0.9, ["**Judged by:** accuracy (% of unseen test photos named correctly), recall (% of one disease's photos found), and the paired gain "
                                 "with its 95% interval (fully above 0 = a real gain)."], 10.5)])
vslide(N[1], "8b. Datasets at a Glance: Example Photos", [("f1b_photos.png", 0.6, 1.2, 8.8, 4.75)],
       [(0.5, 6.0, 9.0, 0.6, ["**Field:** 185 photos (blackspot 61, canker 69, dieback 31, healthy 24), split 128 / 27 / 30.  "
                                 "**Public:** 1,722 photos (blackspot 355, canker 342, greening 557, healthy 468), split 1,205 / 258 / 259."], 10.5)])
vslide(N[6], "3b. The Running Example in Pictures", [("f0_running.png", 0.3, 1.25, 9.4, 5.2)], [])
vslide(N[2], "12a. What Happened 1: The Base Paper's 92.59%", [("f3_basepaper.png", 0.25, 1.45, 5.5, 4.9)],
       [(5.85, 1.5, 3.85, 4.9, ["**What happened:** we rebuilt the paper's model exactly (206,372 parameters). Measured the paper's way, it reaches 97.0% (5 seeds), so 92.59% is reproduced.",
         "On 30 photos it never saw, the same models score 79.3%.",
         "**Why:** the paper picks the best epoch using the same 27 photos it reports on. Augmenting before splitting puts copies of test photos in training (99.2%).",
         "**How we fixed it:** split first, augment training photos only, report unseen test photos."], 12)])
vslide(N[3], "12a. What Happened 2: Teachers Help the Small Model", [("f4_distillation.png", 0.3, 1.35, 9.4, 3.7)],
       [(0.5, 5.15, 9.0, 1.4, ["**What happened:** with teachers, the same small model names about 4 more field photos in 100 correctly (Exp. 4: higher on 10 of 10 splits; Exp. 6: every photo tested).",
         "**Why:** the teachers' soft labels carry the gain (+5.3 points alone); copying their features adds nothing.",
         "**Cost:** none at use time: 206,372 parameters, 0.79 MB, 49 ms on the lab CPU, same as before."], 11.5)])
vslide(N[4], "12a. What Happened 3: Per Disease and vs Small Models", [("f5_per_class.png", 0.2, 1.4, 4.75, 3.5), ("f7_size.png", 5.05, 1.4, 4.75, 3.5)],
       [(0.4, 5.0, 9.2, 1.5, ["**Per disease:** blackspot, dieback and healthy are found more often; canker +2.9 points is not confirmed (three canker photos are almost always called blackspot).",
         "**Against standard small models:** the distilled model is 2.0-2.5 points below MobileNetV3-Small and EfficientNet-B0, but 4.5x / 20x smaller and 2x / 4x faster."], 11.5)])
vslide(N[5], "12a. What Happened 4: Field vs Public Photos", [("f6_domain.png", 0.25, 1.45, 5.7, 4.8)],
       [(6.0, 1.5, 3.7, 4.9, ["**What happened:** a model trained on public photos gets only 38% of field photos right (chance = 33%); trained on field photos it gets 34% of public photos.",
         "A model trained on both works on both (93% field, 95% public).",
         "**Distillation** does not close this gap (-1.3 points).",
         "**Why it matters:** high public-dataset scores do not show field performance. Finding the cause (background, light, camera) is the next RO3 step."], 12)])

# move the visual slides into place and renumber
lst = p.slides._sldIdLst; ids = list(lst); new = ids[24:31]; base = ids[:24]
order = base[:4] + [new[6]] + base[4:9] + [new[0]] + [base[9]] + [new[1]] + base[10:14] + new[2:6] + base[14:]
for el in ids: lst.remove(el)
for el in order: lst.append(el)
for i, sl in enumerate(p.slides, start=1):
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().isdigit() and sh.top > 6000000:
            set_lines(sh, [str(i)])
cp = p.core_properties
cp.author = "Abdul Hadi"; cp.last_modified_by = "Abdul Hadi"; cp.title = "Thesis 1 Final Presentation - Abdul Hadi (i257817)"
p.save(OUT)
shutil.rmtree(work)
print("wrote", OUT)
