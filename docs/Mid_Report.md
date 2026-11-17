**MS Thesis Stage**

**Thesis 1 Mid Report**

| **Thesis Title** | Lightweight Citrus Disease Classification Under Data Scarcity and Domain Shift |
| --- | --- |
| **Student Name and Registration No.** | Abdul Hadi, Reg. No. i257817 |
| **Program** | MS Computer Science |
| **Supervisor** | Dr. Labiba Fahad |
| **Co-Supervisor, if any** | N/A |
| **Department** | FAST School of Computing |
| **Date / Semester** | October 2026, 3rd Semester (Thesis 1 Mid Report) |

| **Supervisor approval before submission**   * The supervisor must confirm that the document matches the approved thesis scope, addresses proposal defense feedback, and reports work actually completed and the current stage requirements. * Any change in research question, objective, data sources, methodology, evaluation plan, or contribution must be clearly stated, justified, and approved. * This template assumes the student has used generative AI tools in searching, drafting, coding, or analysis. Supervisor approval certifies the student's own understanding and the verifiability of the work, not the fluency of the writing. * Verify a random sample of citations before approving that each must exist, be correctly attributed, and actually support the statement it is attached to. * Confirm in discussion that the student can explain the method, justify the design choices, and interpret the results without assistance. |
| --- |

# Point-by-Point Response to Proposal Defense Comments

| **Panel comment or required change** | **Action taken or reason pending** | **Evidence location** | **Status** |
| --- | --- | --- | --- |
| The problem statement should be a statement not bullet points / paragraph. | The problem statement in Section 5.2 is now one sentence, with no bullet points. The gaps in Section 5.1, which were bullet points, are now a short plain paragraph and a table. | Sections 5.1, 5.2 | Addressed |
| The research is focused towards one disease not all types. | Scope is now stated directly under the problem statement: citrus disease classification only, using the two datasets in Section 8 (labels: blackspot, canker, dieback, greening, healthy). No claim is made for other crops or for other citrus diseases. The running example in Section 3.3 no longer centres on one disease. This is the student's reading of the comment and should be confirmed with the supervisor. | Sections 3.3, 5.2, 8 | Addressed (reading to be confirmed) |
| There are a lot of repetitive statements. | Repeated statements were removed. The headline RO1 accuracy and recall figures are now quoted only in Sections 3.3 (Table 1), 5.1 and 11; other sections refer to them. The status of RO1-RO3 is set out in Sections 6 and 11 and mentioned only briefly elsewhere. | Whole report; mainly Sections 5, 7, 9, 12 | Addressed |
| Need to explain in simple words of the gap under consideration | Section 5.1 now opens with a three-sentence plain-words summary of the gap, followed by a table of four specific gaps (G1-G4), each in one or two short sentences with its evidence. | Section 5.1 | Addressed |
| Student need to further refine the Tentative proposed methodology. | Section 9 now fixes every setting that is already coded in the notebook (teacher fine-tuning schedule, student with training-only heads, loss and its settings, the 8-configuration x 3-seed ablation) and lists the planned refinements separately. Still to do: the design of the attention-based fusion and of the domain-aware augmentation (RO3), and coding the planned refinements. | Sections 7, 9, 13 | Ongoing |
| Need to further explore existing techniques to refine proposed idea | Since the comments, the reading covered teacher weighting, data leakage and field-versus-lab shift. One new study [22] was added (Section 4.4); it led to one new item in the plan, a split that keeps near-duplicate images together. Adaptive teacher weighting [19], [21] was already motivated in the revised proposal and is now listed as a planned comparison against the plain average that is coded. No technique from this reading has been implemented or tested yet, and the reading of attention-fusion and domain-adaptation methods is not finished. | Sections 4.4, 9 | Ongoing |

*Note: the table above follows the panel's comment sheet of 25 September 2026. Earlier, informal feedback from a faculty member before the defense (to phrase the problem and research questions as gaps in the literature rather than gaps in one paper, and to check three further papers) was also used in Sections 4.2 and 5.1; it is not part of that sheet.*

## Declaration of Generative AI Use

Claude, an AI assistant made by Anthropic, was used to help prepare this report. It was used to (i) draft and edit the text of the report; (ii) search for related work and summarise it, with reference details checked against a publisher or index page only for the references that show a DOI in Section 14; and (iii) check the numbers in this report against the outputs saved in the submitted Jupyter notebook. No result in this report was generated or estimated by the AI tool: each reported number is taken from a saved notebook output, and work that was not run is marked as not run. [Student to complete: any AI help with the notebook code, and a statement that you can explain the method and results yourself.]

#

# Table of Contents

1. Stage Requirement Summary
2. Submission Compliance Checklist
3. Background, Motivation and Running Example
4. Literature Review or Related Work
5. Research Gap and Problem Statement
6. Research Objectives and Questions
7. Research Methodology
8. Data / Dataset / Study Context
9. Proposed Approach / Framework / Solution
10. Performance Evaluation Metrics / Evaluation Measures and Criteria
11. Preliminary Results / Evidence of Progress / Initial Working of Proposed Approach
12. Conclusion / Summary
13. Timeline
14. References

# 1. Stage Requirement Summary

| **Requirement** | **Mid-stage requirement** |
| --- | --- |
| *Proposal-defense response* | *Address panel comments and locate the corresponding revisions or evidence.*  **Status in this report:** Partly. See the response table above: the problem statement, scope, repetition and plain-words gap are revised (Sections 5.1, 5.2); the methodology refinement and the exploration of existing techniques are still ongoing (Sections 4.4, 9). |
| *Applied context and example* | *Keep a concise, current use case and running example relevant to the approved problem.*  **Status in this report:** Kept in Section 3.3 (farmer field-photo scenario), reworded so that it no longer centres on one disease. |
| *Literature review* | *Add relevant studies since proposal defense and critically compare the closest work.*  **Status in this report:** Limited. The closest-work and multi-teacher studies in Sections 4.2 and 4.3 were already in the revised proposal. Since the comments, one study [22] was added (Section 4.4); further reading is ongoing. |
| *Core papers* | *Critically review high-quality core papers in the review and comparison table.*  **Status in this report:** 12 papers are in the review table (6 core, 3 closest work, 3 multi-teacher), Section 4; one further study is discussed in Section 4.4. |
| *Total references* | *At least 20 cited references in the mid report; relevance and coverage matter more than count.*  **Status in this report:** Met by count: 22 IEEE-style references, Section 14. DOIs are given for 4 of the 22; the rest are still to be added (see Section 2). |
| *Research questions* | *Carry forward the 3 approved RQs unless the panel approved a different number or a justified revision.*  **Status in this report:** Carried forward unchanged: RQ1-RQ3 and RO1-RO3, Section 6. |
| *Research design and evidence* | *Specify a feasible method, study context, evidence sources, collection/analysis procedures, and validity risks.*  **Status in this report:** Specified in Section 7 (design, analysis, validity risks), Section 8 (data and its status) and Section 9 (settings as coded). RO1 was run; RO2 is coded but not trained to completion; RO3 is design only (Section 11). |
| *Approach and contribution* | *Update the approach, solution, or empirical study procedure and distinguish intended from demonstrated contribution.*  **Status in this report:** Updated in Section 9; each stage is marked as run, coded but not run to completion, or planned. |
| *Evaluation and progress* | *Define RQ-linked criteria and show verifiable work completed with preliminary evidence appropriate to the method.*  **Status in this report:** M1-M3 are defined in Section 10. M1 is reported (Section 11, E1); M2 and M3 are not yet available. |
| *Continuity and plan* | *Keep stable labels, document changes, and revise the plan through the next evaluation and Thesis 2.*  **Status in this report:** RQ, RO and metric labels are unchanged. One clarification: feature fusion in the code is plain concatenation, and attention-based fusion is still planned (Section 9). Revised timeline in Section 13. |

# 2. Submission Compliance Checklist

| **Checklist item** | **Status / Rating** | **Evidence location** |
| --- | --- | --- |
| *Proposal-defense comments answered* | Partly | Response table above; two comments (methodology refinement, exploring existing techniques) are ongoing |
| *Changes to approved study identified and justified* | Yes - no change to RQs, ROs or datasets | Problem statement reworded and scope stated (Section 5.2); RQs and ROs unchanged (Section 6) |
| *Current use case and running example included* | Yes | Section 3.3 |
| *New and closest literature critically compared* | [0 / 1 / 2 / 3 - for supervisor] | Sections 4.2, 4.3 |
| *5+ core papers critically reviewed* | Yes - 12 papers reviewed | Section 4 (6 core + 3 closest-work + 3 multi-teacher) |
| *At least 20 sources cited and listed* | Yes - 22 references | Section 14 |
| *Gap and problem supported by evidence* | [0 / 1 / 2 / 3 - for supervisor] | Section 5 |
| *Approved or justified RQs and objectives aligned* | Yes - unchanged | Section 6 |
| *Research design and analysis procedures specified* | [0 / 1 / 2 / 3 - for supervisor] | Section 7 |
| *Study context and data access/status stated* | Yes | Section 8 |
| *Approach or study procedure updated and contribution stated* | [0 / 1 / 2 / 3 - for supervisor] | Section 9 |
| *Evaluation criteria linked to RQs and method* | [0 / 1 / 2 / 3 - for supervisor] | Section 10 |
| *Completed work and preliminary evidence shown* | [0 / 1 / 2 / 3 - for supervisor] | Section 11 |
| *Remaining work and revised timeline provided* | Yes | Section 13 |
| *GenAI use declared: tools, purpose, and extent of assistance* | Yes | Declaration of Generative AI Use, page 1 |
| *Cited sources verified to exist and to support the claim made* | [0 / 1 / 2 / 3 - for supervisor] | Spot-check sample, Section 14 |
| *Student explains method, code, and results unaided in discussion* | [0 / 1 / 2 / 3 - for supervisor] | Supervisor meeting date |
| *Preliminary results reproducible from the submitted artifacts* | [0 / 1 / 2 / 3 - for supervisor] | Submitted notebook (ro1\_ro2\_agrivision\_l5\_v3.ipynb) |
| *DOI links are added in the references* | Partly - 4 of 22 | Section 14; the other 18 are to be added (Section 13) |

**Rating scale.** *Items shown as Yes / No are presence checks — the material is there or it is not. Items shown as 0–3 require judgement: 0 = not evident, 1 = partial with significant gaps, 2 = meets the stage requirement, 3 = meets it and the supervisor has independently verified it. A rating of 2 or above rests on what the supervisor knows or has checked, not on the student’s assertion.*

**Assessing work produced with GenAI assistance.** *Fluent prose, a well-formed comparison table, or a plausible reference list is no longer evidence that the student did the work. Rate each item on what was actually verified — sources opened, code executed, results reproduced, or the student questioned directly. Where an item cannot be verified, record 1 rather than 2 and note what remains to be checked.*

**2.1 How to carry out this evaluation**

*This evaluation is completed when the report is submitted and is designed to take 15 to 20 minutes for a student the supervisor has been meeting regularly. That budget is only achievable because the supervisor already knows the work: most items are answered from recall, and verification is done by exception rather than as a matter of course.*

* *Recall first, about 2 minutes. Before opening the report, note from memory what you expect: which sections should have advanced, what the student was struggling with, and what you last asked for. Doing this before reading stops the report from overwriting your own recollection.*
* *Scan against the checklist, about 5 minutes. Work down the Yes / No items first; these are presence checks and should take seconds each. Flag anything that is absent or that you are seeing for the first time.*
* *Rate the judgement items, about 5 minutes. For the 0–3 items, rate what you already know of the work from supervision. Where your knowledge is current, that is sufficient evidence for a 2.*
* *Verify by exception, about 3 minutes. Spot-check only what your recall does not cover: material that appeared complete without passing through a meeting, a result you have not seen run, or a claim that reads beyond the student’s demonstrated grasp. Open two or three references, or ask for one result to be re-run in front of you. If nothing is unfamiliar, this step costs nothing.*
* *Decide and record, about 3 minutes. Apply the gates in 2.3, mark the outcome, and write any required actions with deadlines.*

**2.2 Drawing on the last six weeks of supervision**

*Generative AI produces competent text at a single point in time. What it cannot produce is a credible six-week history of a student developing understanding. The signals below come from supervision rather than from the document, and they are what makes a 15 to 20 minute evaluation defensible: the questioning that supports gate G3 should already have happened across the supervision period, not in a separate viva at submission. Where it has not — for a student seen rarely, or whose meetings were brief — these signals are unavailable, the evaluation cannot be completed in the time budgeted, and a separate discussion is required before the gates can be rated.*

* *Progression. Did the work appear incrementally across meetings, or arrive largely complete at submission? Results you are seeing for the first time at submission warrant closer verification.*
* *Consistency of understanding. Does the sophistication of the writing match the level the student demonstrates when questioned? A large gap in either direction is worth exploring, not assuming.*
* *Dead ends and discarded attempts. Real research leaves debris. A student who cannot describe anything that failed, was abandoned, or had to be redone has either had an implausibly smooth project or did not run it.*
* *Ownership of decisions. Can the student say why this method, this dataset, this baseline, and what they rejected? Generated text states choices; researchers defend them.*
* *Response to your feedback. Did the comments you gave in meetings actually shape the report, or were they answered generically?*
* *Terminology. Does the student use the domain vocabulary in discussion the way it is used in the report, including the parts they got wrong earlier and have since corrected?*

**Record of supervision meetings.** *Complete from your own notes. This is evidence for the ratings, not an attendance register.*

| **Meeting / date** | **What the student presented or demonstrated** | **Section advanced** | **Supervisor observation** |
| --- | --- | --- | --- |
| *[Date]* | *[What was shown, run, or discussed]* | *[Section]* | *[Progress, concern, or action set]* |
| *[Date]* | *[What was shown]* | *[Section]* | *[Observation]* |
| *[Date]* | *[What was shown]* | *[Section]* | *[Observation]* |

**2.3 Evaluation outcome and decision**

**Mandatory gates.** *These four items decide the outcome; the remaining checklist items inform it but cannot override it. Carry the ratings forward from the checklist rather than re-rating them here.*

| **Gate** | **Requirement** | **Rating (0–3)** |
| --- | --- | --- |
| G1 | Work matches the approved scope; any change stated, justified and approved | *[0 / 1 / 2 / 3]* |
| G2 | Cited sources verified to exist and to support the claims made | *[0 / 1 / 2 / 3]* |
| G3 | Student explains the method, code and results unaided in discussion | *[0 / 1 / 2 / 3]* |
| G4 | Reported results reproducible from the submitted artifacts | *[0 / 1 / 2 / 3]* |

**Decision rule.** *Satisfactory requires all four gates at 2 or above, with no checklist item at 0. Any gate at 1 is at best Satisfactory with required actions, and must be resolved before Thesis 2. Any gate at 0 is Unsatisfactory. A gate cannot be rated from the report alone — each one requires something the supervisor checked or witnessed.*

| **Decision** | **Record** |
| --- | --- |
| Outcome (mark one) | ☐ Satisfactory   ☐ Satisfactory with required actions   ☐ Unsatisfactory |
| Required actions before Thesis 2 | *[Action — owner — deadline. Leave blank only if the outcome is Satisfactory.]* |
| Re-check date | *[Date the supervisor will verify the required actions]* |
| Meetings held in this period | *[Number] — [note any extended gap in contact]* |
| Integrity concern | ☐ None identified   ☐ Refer to the departmental process — reason: [state briefly] |
| Supervisor name and signature |  |
| Co-supervisor, if any |  |
| Date |  |

**A fabricated citation or a fabricated result is not a low rating.** *It is referred through the departmental academic-integrity process and recorded above. Rate the remaining items only after that referral is noted.*

# 3. Background, Motivation and Running Example

## 3.1 Background and Domain Concepts

Citrus is an important crop grown in many parts of the world, including South Asia, the Mediterranean, and the Americas. It provides income for many farmers and also contributes to large-scale fruit production. However, citrus plants can be affected by several diseases, such as blackspot, canker, dieback, and Huanglongbing (citrus greening). Huanglongbing is spread by the Asian citrus psyllid and is considered a serious citrus disease because there is no effective treatment for infected trees in the field. Recent studies have also focused on detecting this disease at an early stage using hyperspectral imaging and deep-learning methods across different citrus types [8]. Therefore, detecting citrus diseases early and at low cost is an important problem, especially for use directly in farms.

Deep learning, especially Convolutional Neural Networks (CNNs), is widely used for plant disease classification from images, including citrus leaf and fruit images [12]. CNNs can learn useful patterns from images without requiring the researcher to manually define features. For citrus disease images, these patterns may include edges, texture, colour changes, and visible disease symptoms. The lightweight CNN used as the base model in this thesis follows a simple structure: Conv2D, batch normalisation, ReLU activation, max-pooling, and dropout layers, followed by global average pooling and a softmax classification layer.

Three ideas are central to this research. Transfer learning reuses a model already trained on a large image dataset, such as ImageNet, as a starting point for a smaller dataset, which is useful when only a limited number of disease images are available. Knowledge distillation trains a smaller student model to learn from one or more larger teacher models, keeping some of the larger models' useful knowledge while using a much smaller model for deployment. Domain shift occurs when training and testing images are collected under different conditions: a model trained on clean images with simple backgrounds may give weaker results on photos taken in real farms, which can have different lighting, backgrounds, camera angles, and image quality. Since this thesis targets citrus disease detection in field conditions, addressing this difference is a core part of the proposed work.

## 3.2 Motivation and Applied Use Case

The main motivation for this thesis is the need for a practical way to detect citrus diseases in the field. Farmers and agricultural extension workers in areas such as Punjab may have access to a smartphone, but internet access may not always be available or reliable, and they may not have immediate access to a plant-disease expert. Citrus disease detection has therefore received growing research attention in Pakistan specifically, where recent work combining deep learning with metaheuristic feature optimisation has been proposed for citrus leaf and fruit disease diagnosis [11]. A disease-detection system should therefore be lightweight and able to work mostly offline on a mobile phone, give results quickly, and work well with the kind of pictures farmers normally take - pictures that may have poor lighting, varied backgrounds and angles, and other conditions not usually present in clean public datasets.

This problem is relevant to several users. Farmers and orchard managers can use disease predictions when deciding whether further action, such as treatment or removal of affected plants, is needed. Agricultural extension workers can use such a system to flag cases that may need further inspection. Developers of agricultural mobile applications also need models that are small, fast, and accurate enough for practical use. The base paper used in this thesis, AgriVision-L5, reports that a small five-layer CNN can reach accuracy comparable to much larger transfer-learning models at a fraction of their size, which supports the case for a lightweight model suitable for mobile use [1]. At the same time, its results leave open questions about the small field dataset, weaker performance on some disease classes, and differences between field and public data. These questions are the motivation for the objectives of this thesis.

## 3.3 Running Example / Case Study Scenario

Consider a farmer in a rural area of Pakistan who photographs a diseased citrus plant in the evening, in low light and shade. The farmer needs to know which of several conditions it is: blackspot, canker, dieback, greening (Huanglongbing), or healthy. The example shows two limits of the current AgriVision-L5 model that this thesis is designed to address.

First, the field dataset used to train and test AgriVision-L5 has four classes: Blackspot, Canker, Dieback, and Healthy. It has no Greening class, which appears only in the separate public dataset (Table 1). A model trained on the field data alone can therefore never answer “Greening” for the farmer's photo, however well it does on the other four classes.

Second, the model is weaker on some classes than its overall accuracy suggests. The base paper reports a Dieback recall of 0.75, which is three of four validation images [1]. In our leak-free reproduction (Section 11), the weakest class on held-out test images is Canker, not Dieback. In practice, a canker-infected plant may then be labelled as another disease and treated wrongly. Table 1 puts the two datasets and the key numbers side by side.

| **Comparison Point** | **Primary (Field, Self-Collected) Dataset** | **Secondary (Public) Dataset** |
| --- | --- | --- |
| Number of images | 185 (61 Blackspot, 69 Canker, 31 Dieback, 24 Healthy) | 2,014 in [1] (355 Blackspot, 342 Canker, 551 Greening, 766 Healthy); 1,722 used here (355 Blackspot, 342 Canker, 557 Greening, 468 Healthy) |
| Disease classes present | Blackspot, Canker, Dieback, Healthy (no Greening) | Blackspot, Canker, Greening, Healthy (no Dieback) |
| AgriVision-L5 overall accuracy | 92.59% in [1] (peak validation accuracy, 27 images); 79.33 ± 6.41% in our RO1 reproduction (held-out test, 30 images, 5 runs) | 94.7% in [1]; 94.02 ± 1.37% in our RO1 reproduction (held-out test, 2 runs; about 22% of test images have a near-duplicate in training, Section 11) |
| Weakest class (AgriVision-L5) | [1]: Dieback, recall 0.75 (validation, 4 images). RO1: Canker, recall 0.60 (test, 5 runs pooled, 33/55); Dieback 0.84 (21/25) | Not reported per class in [1]. RO1 (1 run shown): all classes with recall of 0.89 or more |
| Generalisation gap | 6.71% in [1]; 25.24 ± 9.96% in RO1 (final-epoch training accuracy minus validation accuracy) | Not reported in [1]; 2.31 ± 0.67% in RO1 |

*Base-paper values are as reported in [1]. RO1 values are taken from the saved outputs of the submitted notebook; the full results and the confusion matrices are in Section 11. They are the reference points against which RO2 and RO3 will be compared.*

# 4. Literature Review or Related Work

This section critically reviews twelve peer-reviewed, mostly 2025-2026 studies related to citrus and crop disease classification and to the methodological techniques this thesis builds on: knowledge distillation, cross-dataset generalisation, and domain shift. Six core papers (reviewed at the proposal stage) are retained below. Section 4.2 adds three closest-work studies (Mo & Wei; Zhu et al.; Yang et al.) that a faculty member suggested checking in an informal review before the defense, and Section 4.3 adds three multi-teacher distillation studies. Section 4.4 records one further study added after the panel's comments. Together they ground the problem and research questions in gaps across the literature rather than in a single base paper.

| **Author(s) & Year** | **Problem / Objective** | **Methodology** | **Dataset / Context** | **Evaluation** | **Limitations / Gap** | **Relevance to This Thesis** |
| --- | --- | --- | --- | --- | --- | --- |
| Goyal et al., 2026 [1] | Efficient CNN for citrus disease classification | 5-layer CNN (AgriVision-L5) vs. transfer learning & ML baselines | ~185 field images (Punjab) + 2,014 public images; 4 classes | Accuracy, precision/recall/F1, model size, FLOPs, latency, generalisation gap | Small field dataset; limited illumination/geo/season variation; inconsistent augmentation reporting | Base architecture and baseline this thesis reproduces and improves on (RO1) |
| Mahalakshmi & Saravanan, 2026 [2] | Detect/classify orange fruit surface diseases | VGG-16 features + MHA-LSTM classifier; Wiener filter, CLAHE, RGB segmentation | Kaggle orange dataset (canker, melanose, healthy) | 98.95% accuracy | Single public dataset only; no cross-dataset/field testing | Shows a high ceiling on curated data vs. the harder field setting (motivates G1) |
| Arunapriya & Valli, 2026 [3] | Enhanced CNN for citrus fruit/leaf disease detection | Improved CNN (ICNN): custom conv/pooling + attention + batch norm + dropout | Benchmark Citrus dataset, 759 images; 4 classes | 5-fold CV; 99.69% mean accuracy | Benchmark-only evaluation; no cross-dataset/field robustness test | Further evidence for G1 (curated-data ceiling) |
| Mahapatra et al., 2026 [4] | Improve classification across heterogeneous datasets | Attention-based CNN for intra- and cross-dataset training | 5 public datasets (corn & potato) | Intra-dataset acc. up to 99.38%; cross-dataset up to 82.93% | Large intra-/cross-dataset performance gap | Independent evidence of the generalisation problem (RQ1, G1) |
| Xiang, Shi & Zhu, 2026 [5] | Test reliability under controlled-to-field domain shift | Fine-tuned ResNet-50 + temperature scaling, selective prediction, OOD scoring | PlantVillage (source) → PlantDoc (target) | Accuracy, macro-F1, ECE, selective risk | Accuracy dropped 99.73% → 32.05% (67.7 pt); calibration fixes do not fully recover performance | Strong evidence of severe domain-shift degradation, supports RQ3/RO3 |
| Shruthi, Naveen B. & Naveen K. B., 2026 [6] | Lightweight, updateable model for edge deployment | PlantKD-CLNet: MobileNetV2 teacher + KD + compact student + replay-based continual learning | Tomato\_10 dataset; 4-phase incremental learning | Accuracy, model size, latency, incremental-stage performance | Tomato-only focus; no cross-dataset/domain-shift evaluation | Shows KD can cut size (60MB→3.7MB) and latency while raising accuracy - motivates RO2 |
| Mo & Wei, 2024 [16] | Lightweight citrus leaf disease detection for edge deployment | YOLOv8n-CDDA: cross-domain dynamic attention + teacher-assistant-student KD + channel pruning | Self-collected citrus leaf disease dataset (field) | mAP, model size, inference speed | Object detection, not classification; single-teacher (same-architecture) distillation; no controlled-to-field test | Closest citrus-specific KD + attention work; motivates G4 (Section 4.2) |
| Yang et al., 2025 [18] | Lightweight citrus disease detection via compression | GYS-RT-DETR: adaptive channel pruning + feature-logic KD (single RT-DETR teacher → student) | Citrus disease detection dataset (field) | mAP, parameters, FLOPs, speed | Object detection, not classification; single-teacher, same-architecture; no cross-domain evaluation | Confirms citrus KD + pruning is active, but not multi-teacher classification (Section 4.2) |
| Zhu et al., 2026 [17] | Attention-based KD for lightweight crop disease detection | ACKD: attention-based, context-aware KD (single YOLOv7 teacher → YOLOv7-tiny) | Strawberry, tomato, bean disease datasets | mAP, model size, inference latency | Not citrus-specific; object detection; single-teacher only | Confirms attention-based KD helps elsewhere, not yet applied to citrus classification (Section 4.2) |
| Liu, Zhang & Wang, 2020 [19] | Improve student accuracy via multi-teacher distillation | AMTML-KD: adaptive per-image teacher weighting + intermediate-hint transfer | Public image-classification benchmarks | Outperforms single-teacher and equal-weighted multi-teacher KD | Not plant-disease specific | Supports the multi-teacher design of RO2; motivates weighted over plain-average fusion (Section 4.3) |
| Hamdi, Noura & Azar, 2025 [20] | Multi-teacher KD for lightweight plant-health models | 4 teachers (MobileNetV1, ResNet50, Xception, EfficientNetB0) → MobileNet-style student | EDEN plant-health dataset (incl. mandarin trees) | Up to 99.29% accuracy / 99.27% F1 (multi-teacher) vs. 96.85% (single teacher) | Not citrus-fruit specific; no domain-shift test | Direct evidence multi-teacher outperforms single-teacher for plant health (Section 4.3) |
| Gondal et al., 2026 [21] | Plant disease classification under real low-light field conditions | 2 heterogeneous teachers → 5.16M-parameter student; weighted-logit fusion | Field dataset incl. citrus canker leaves | 86.88% accuracy (field); weighted fusion outperforms either teacher alone | Student well above the <1MB target; no controlled-to-field shift test across mismatched taxonomies | Supports weighted multi-teacher fusion (RO2); gap remains for citrus fruit, sub-1MB, domain shift (Section 4.3, G4) |

## 4.1 Critical Synthesis

The results reported in [2] and [3] show a clear contrast between performance on curated datasets and performance on field-collected data: both studies report accuracy above 98% on public orange and citrus disease datasets. Read alongside the field results reported in the base paper [1], this indicates that high classification performance on curated images does not necessarily translate to field conditions. This is directly relevant to the primary dataset used in this thesis, which is small and imbalanced and where RO1 finds weaker performance on some classes (Section 11).

The generalisation problem is independently supported by two further studies. Mahapatra et al. [4] evaluate an attention-based CNN across five public plant-disease datasets and report accuracy up to 99.38% within individual datasets, while performance decreases under cross-dataset evaluation. Xiang, Shi and Zhu [5] evaluate a ResNet-50 trained on PlantVillage and tested on the field-oriented PlantDoc dataset, where accuracy decreases from 99.73% to 32.05% (a 67.7-percentage-point drop), and show that the model remains poorly calibrated under domain shift even after applying standard mitigation techniques. Together with the generalisation results reported in the base paper [1], these findings are the main literature support for investigating cross-dataset and field-domain generalisation in this thesis (G1, RQ1).

The literature also supports knowledge distillation as a way to reduce computational requirements. Shruthi, Naveen B. and Naveen K. B. [6] report that a distilled PlantKD-CLNet student reaches 97.0% accuracy (vs. 95.8% for its teacher) while model size drops from approximately 60 MB to 3.7 MB and latency from 12.3 ms to 4.3 ms. Jiang et al. [7] and Hoang, Bui, Nguyen et al. [9] provide further evidence on model compression and lightweight architectures for plant-disease applications. Together, these studies support the feasibility of the knowledge-distillation direction investigated under RO2.

Overall, the reviewed literature indicates that the central challenge is no longer obtaining high accuracy on curated citrus or orange datasets, but maintaining reliable performance when training data are limited and the model is exposed to field conditions or a different data source [1], [4], [5], while recent knowledge-distillation and lightweight-model work [6], [7], [9] shows that computational efficiency can be improved without a corresponding loss in classification performance. These findings motivate the cross-dataset generalisation, domain shift, and knowledge-distillation investigation proposed in this thesis.

## 4.2 Closest Related Work: Knowledge Distillation and Attention for Citrus and Crop Disease

Because the proposed framework combines multi-teacher knowledge distillation with attention-based feature fusion, three additional peer-reviewed studies that already combine knowledge distillation with attention mechanisms for citrus or crop disease are reviewed separately here - the three papers suggested in the informal faculty review before the defense - to position this thesis against the closest existing work rather than only against the base paper. Mo and Wei [16] propose a citrus leaf disease detection model that combines a cross-domain attention module with a teacher-assistant-student knowledge-distillation pipeline and channel pruning. Yang et al. [18] propose a citrus disease detection model that combines a feature-logic knowledge-distillation framework with structured pruning, distilling a single RT-DETR teacher into a compact RT-DETR student. Zhu et al. [17] propose an attention-based, context-aware knowledge-distillation approach for crop disease detection, evaluated on strawberry, tomato, and bean datasets rather than citrus, again using a single teacher-student pair.

These three studies confirm that knowledge distillation combined with attention mechanisms is an active and productive direction for lightweight plant-disease models, and that citrus-specific work along these lines already exists. In each case, however, the task is object detection rather than the whole-image disease classification addressed in this thesis, and distillation is performed from a single teacher - in two cases sharing the student's own architecture - rather than from multiple heterogeneous pretrained backbones fused before distillation. None of the three studies evaluates its approach under an explicit controlled-to-field domain shift with mismatched class taxonomies. Multi-teacher distillation has recently been applied to plant disease classification [20], [21] (Section 4.3), but on leaf images, with considerably larger students, and without a controlled-to-field shift across mismatched class taxonomies. On this basis, the specific combination proposed in this thesis - multi-teacher knowledge distillation with attention-based deep-feature fusion for citrus disease classification with a sub-1 MB student under class-taxonomy-aware domain shift - was not found in the studies reviewed here, even though each of its individual components appears separately: citrus-specific knowledge distillation [16], [18], attention-based knowledge distillation for crop disease [17], and multi-teacher distillation for plant disease [20], [21]. This is a finding of this review, not a claim about every paper ever published.

## 4.3 Multi-Teacher Knowledge Distillation: Evidence (2020-2026)

Because RO2 distils three pretrained teachers into one lightweight student, three further peer-reviewed studies that test multi-teacher distillation against single-teacher distillation are reviewed here. Liu, Zhang and Wang [19] propose adaptive multi-teacher multi-level distillation (AMTML-KD), which learns a per-image importance weight for each teacher and also transfers intermediate-level hints gathered from several teachers; on public image-classification benchmarks the resulting student outperforms both single-teacher distillation and equally weighted multi-teacher distillation. Hamdi, Noura and Azar [20] distil four teachers (MobileNetV1, ResNet50, Xception, and EfficientNetB0) into a lightweight MobileNet-style student on the EDEN plant-health dataset, which includes mandarin trees: the student reaches 94.31% accuracy without distillation and 96.85% with a single MobileNetV1 teacher, while every multi-teacher aggregation strategy reaches a higher peak accuracy, up to 99.29% accuracy and 99.27% F1-score. Gondal et al. [21] distil two heterogeneous teachers into a 5.16-million-parameter student for plant disease classification under real low-light field conditions, using a dataset that includes citrus canker leaves; their ablation shows that a weighted sum of both teachers' logits outperforms distillation from either teacher alone, and the student reaches 86.88% accuracy on their field dataset.

In these three studies, multi-teacher distillation outperformed single-teacher distillation [20], [21], and weighted or adaptive fusion of teacher knowledge outperformed plain averaging [19], [21]. They support the multi-teacher design of RO2 and motivate comparing plain-average and weighted teacher fusion once training resumes. None of them targets citrus fruit, a student below 1 MB, or a controlled-to-field shift with mismatched class taxonomies, which is the gap addressed in this thesis (G4).

## 4.4 Techniques Explored After the Panel Comments

After the panel asked for further exploration of existing techniques, the reading focused on three questions that affect the method: how to weight several teachers, how to keep the evaluation free of leakage, and how to handle field-versus-lab shift.

**Teacher weighting.** Per-image adaptive weights [19] and weighted logit fusion [21] both beat plain averaging in their own experiments. The code in this thesis currently uses a plain average (Section 9), so adaptive weighting stays in the plan as a comparison against that baseline. This was already motivated in the revised proposal.

**Leakage.** Tampu et al. [22] show, on OCT images, that putting near-identical images into both training and test sets inflated reported accuracy by roughly 5 to 30%, and argue that splits should be made at the level of the original scan or subject. The same risk applies here: the near-duplicate check in RO1 found a near-duplicate in training for about one in five of the public-dataset validation and test images (Sections 7 and 11). A split that keeps near-duplicate images together is therefore added to the plan; it is new since the proposal.

**Field-versus-lab shift.** Studies [5] and [15] examine calibration and target-domain statistics; they remain in the RO3 plan.

No technique from this reading has been implemented or tested yet. This subsection records what the reading changed in the plan, not new results. The reading of attention-based fusion and domain-adaptation methods is not finished.

# 5. Research Gap and Problem Statement

## 5.1 Research Gap

In simple words: small neural networks for citrus disease are usually judged on clean photos or on very small test sets, so it is not known how well they work on real field photos. Also, as far as the studies reviewed in Section 4 show, nobody has yet tried teaching such a small network with several larger networks at once for citrus disease classification. The table splits this into four specific gaps; the research questions in Section 6 refer to them as G1-G4.

| **Gap** | **In simple words** | **Evidence** |
| --- | --- | --- |
| G1 | Small models lose accuracy on small, real field data, mostly on their weakest classes. | Very high accuracy on curated sets [2], [3], but large drops across datasets or on field images [4], [5]. In our RO1 check, AgriVision-L5's reported 92.59% is a peak validation score on 27 images; on a held-out test set it reaches 79.33 ± 6.41%, and Canker is the weakest class (recall 0.60) (Section 11). |
| G2 | The two datasets use different disease labels, so their results cannot be compared directly. | Dieback appears only in the field dataset and Greening only in the public one [1] (Table 1). |
| G3 | When images are augmented before the train/test split, near-copies of test images end up in training and the accuracy looks better than it is. | [1] describes both orders in different places. Near-identical images in both training and test sets inflated accuracy by roughly 5-30% in another image task [22]. In RO1, augmenting first gave 99.2% validation accuracy in one run, against 72.59 ± 10.34% in five leak-free runs (the validation sets differ, so this is an indication, not a controlled measurement). |
| G4 | Several larger models teaching one very small model has not been tried for citrus disease classification. | Citrus work uses a single teacher, mostly for detection [16], [18]; attention-based distillation is on other crops [17]; multi-teacher distillation is on other plant tasks with larger students [20], [21]. Not found for citrus classification with a student under 1 MB in the studies reviewed (Section 4). |

## 5.2 Problem Statement

Small neural networks for citrus disease classification lose accuracy on small, real field image sets, especially on their weakest disease classes, and it is not yet known whether teaching one network of under 1 MB with several larger pretrained networks, evaluated without data leakage, can close this gap.

*Scope: this thesis covers citrus disease classification only, using the two image sets described in Section 8 (labels: blackspot, canker, dieback, greening, healthy). It makes no claim about other crops or about citrus diseases outside these labels.*

# 6. Research Objectives and Questions

## 6.1 Research Objectives

| **RO ID** | **Research Objective** | **Linked RQ** | **Deliverable / Output** | **Evaluation Evidence** |
| --- | --- | --- | --- | --- |
| *RO1* | Rebuild and evaluate the AgriVision-L5 baseline under a leak-free, documented protocol on the small field dataset; identify which disease classes drive the weak results. | *RQ1* | A rebuilt baseline (notebook code; best-validation and final-epoch weights saved per run in the student's Google Drive), per-class confusion matrices summed over five seeds, and a leakage diagnostic (augment-before-split vs. leak-free split, one run). | COMPLETE. Accuracy, per-class recall and F1-score (5 seeds, mean ± std, per-run bootstrap 95% intervals) compared with the base paper's figures and generalisation gap - see Section 11, E1. |
| *RO2* | Design and train a compact student that learns from three pretrained teachers (InceptionV3, MobileNetV2, VGG16) via combined knowledge distillation and deep-feature fusion; test whether this improves accuracy and per-class recall while keeping the model close to AgriVision-L5 in size and speed. | *RQ2* | A trained lightweight student, the KD + feature-fusion training and evaluation code, and ablations (a teacher-count ablation is coded; a loss-term ablation is planned, not coded). | PARTIAL. Teacher fine-tuning, the student with training-only heads, the combined loss and the ablation runner are written in the notebook. The main training cell was not completed in the submitted copy, and the notebook records that the Google Colab GPU quota ran out. No RO2 accuracy, size or latency results exist yet - see Section 11, E2. |
| *RO3* | Add attention-based feature fusion, metadata-aware fusion, and domain-aware augmentation; test whether these improve performance on both controlled and field data rather than just one. | *RQ3* | A class-taxonomy-harmonised evaluation protocol run on both datasets, the final trained model, and a component-wise ablation. | NOT STARTED. No attention-based fusion, metadata fusion or domain-aware augmentation code exists; design only (Section 9) - see Section 11, E3, and the timeline in Section 13. |

## 6.2 Research Questions

| **RQ ID** | **Research Question** | **Link to Gap / Problem** | **Expected Evidence** |
| --- | --- | --- | --- |
| *RQ1* | If AgriVision-L5 is tested properly - no leakage, no mixed-up data, the same disease names in both datasets - how good is it really at spotting diseases in the small field dataset, especially its weakest classes, compared to the bigger dataset? | G1, G3 | COMPLETE for the rebuilt model: documented leak-free split, five-seed confusion matrices per class, accuracy/recall/F1 compared with the original paper (Section 11, E1). Each dataset was evaluated with its own labels; a shared label set is planned under RO3. |
| *RQ2* | Does teaching a small model by combining lessons from three bigger models (InceptionV3, MobileNetV2, VGG16) make it more accurate and better at catching its weakest classes (Canker, Dieback), while keeping it as small and fast as AgriVision-L5? | G1, G4 | IN PROGRESS - side-by-side comparison of the new model vs. baseline on accuracy, per-class recall, F1-score, model size, FLOPs and CPU speed. The code is written, but the comparison cannot be reported yet because the training run did not finish (Section 11, E2). |
| *RQ3* | Will combining features smartly and using smarter data augmentation help the model perform well on both lab photos and real farm photos, instead of doing worse on farm photos like models usually do? | G2, G3 | NOT STARTED - planned before/after comparison of the generalisation gap, results on both datasets using matched categories, and ablation results (Section 11, E3; Section 13). |

# 7. Research Methodology

This thesis uses a quantitative, experimental design. Models are trained and evaluated under a fixed, leakage-safe protocol, and results are reported as mean ± standard deviation over several training seeds, with a bootstrap 95% interval over the test images for each run. The analysis for each research question is as follows.

* **RQ1 / RO1:** Train a re-implemented AgriVision-L5 from scratch with five seeds on a fixed split made before augmentation (the base paper's per-class validation and test counts). Report accuracy, macro-F1 and per-class recall from confusion matrices under two protocols side by side: the base paper's (validation accuracy at the final and the peak epoch) and a strict one (held-out test accuracy at the best-validation checkpoint).
* **RQ2 / RO2:** Fine-tune three ImageNet-pretrained teachers (InceptionV3, MobileNetV2, VGG16), cache their outputs, and train the AgriVision-L5 student with the combined loss in Section 9. Compare eight teacher configurations (none, each teacher alone, each pair, all three) with three seeds each on the test split, and report accuracy, per-class recall, parameters, FLOPs and CPU latency against the baseline and the teachers. A loss-term ablation (cross-entropy only, then adding soft labels, then adding the feature term) is planned and not yet coded.
* **RQ3 / RO3:** Planned: compare the generalisation gap and cross-dataset accuracy and recall between the field and public datasets under a shared five-label set, with an ablation of attention-based fusion, metadata fusion and domain-aware augmentation.

**Threats to validity.** (1) Small test sets: the primary test split has 30 images, so one image is 3.3 points, and the mean per-run bootstrap 95% interval for test accuracy is 64.7-92.7%; differences of a few points are within noise. (2) Near-duplicate images: a dHash check (Hamming distance of 4 or less) found a near-duplicate in the training split for 2 of 30 primary test images and 57 of 259 public test images (22%). The check only reports these pairs; it does not remove them, so the public-dataset results are probably optimistic. (3) The two datasets use different disease labels (Section 8). (4) The base paper's split files are not published, so exact equality with its numbers cannot be expected. (5) Compute: the RO2 run was cut short when the Google Colab GPU quota ran out (Section 11).

The study uses plant images only and involves no human participants.

# 8. Data / Dataset / Study Context

Two datasets are used, as in the base paper. The primary dataset is the field dataset of 185 images with four labels (Blackspot 61, Canker 69, Dieback 31, Healthy 24), received from the base-paper authors; all 185 images are loaded in the notebook. The secondary dataset is a larger public set with four labels (Blackspot, Canker, Greening, Healthy). The base paper reports 2,014 images for it; the notebook uses 1,722 (355, 342, 557 and 468). Healthy is therefore 298 images short of the 766 reported, and the Greening count (557) is higher than the 551 reported in [1]. Why the counts differ has not been checked, and the full 2,014-image set has not been obtained.

The two datasets share Blackspot, Canker and Healthy, but Dieback is in the field dataset only and Greening in the public dataset only. At present each dataset is evaluated with its own four labels. Planned under RO3: a combined five-label set (Blackspot, Canker, Dieback, Greening, Healthy), with Dieback and Greening reported separately so that the effect of these single-source classes can be seen.

Preprocessing as implemented for RO1: images are resized to 256 × 256 × 3 and stored as 8-bit integers, and pixel scaling (1/255) is done inside the model. Splits are made before augmentation, with files sorted first: for the primary dataset, the base paper's per-class validation and test counts (128 training / 27 validation / 30 test); for the secondary dataset, a stratified 70/15/15 split (1,205 / 258 / 259). Augmentation is applied to training images only, with the base paper's settings (rotation ±40°, shift ±20%, shear 0.2, zoom 0.8-1.2, horizontal flip, nearest-neighbour fill), ×9 for the primary dataset (128 to 1,152 images) and ×2 for the secondary (1,205 to 2,410). No metadata capture (for RO3) has been implemented.

Labels were not independently re-checked. The terms for sharing the datasets have not been checked and should be confirmed with the base-paper authors before any release of the data or of models trained on it.

# 9. Proposed Approach / Framework / Solution

The pipeline proposed at the defense is unchanged: leakage-safe preprocessing and train-only augmentation, then distillation from three teachers into the AgriVision-L5 student with feature fusion (RO2), then attention-based fusion, metadata and domain-aware augmentation (RO3), then classification and evaluation. Following the panel's request to refine the methodology, the table below fixes every setting that is already written in the notebook and lists the planned refinements separately. “Coded” means the code is written; it does not mean it has been run to completion.

| **Stage** | **Specification** | **Status** |
| --- | --- | --- |
| Data and split | 256 × 256 × 3, 8-bit. Primary: 128 / 27 / 30 (the base paper's per-class validation and test counts). Secondary: stratified 70/15/15. Split before augmentation, fixed seed, files sorted. | Run (RO1) |
| Augmentation | Training images only, settings of [1], ×9 (primary) and ×2 (secondary). No CLAHE. | Run (RO1) |
| Baseline (AgriVision-L5) | Rescaling, then 5 × [Conv 3×3 (64/128/64/64/32 filters), BatchNorm, ReLU, MaxPool 2×2, Dropout 0.2/0.2/0.2/0.2/0.3], global average pooling, Dropout 0.3, softmax; “valid” padding. 206,372 parameters (803.39 KB trainable, about 0.8 MB at float32); FLOPs within 0.5% of [1]. Adam (lr 0.001), batch 15, 150 epochs, no early stopping. | Run (RO1) |
| Teachers | InceptionV3, MobileNetV2, VGG16 with ImageNet weights, then global average pooling, Dropout 0.3 and a Dense layer. Fine-tuned in two steps: 8 epochs with the backbone frozen (Adam 1e-3), then 12 epochs with all layers trainable (Adam 1e-5); batch 16; early stopping on validation loss (patience 5). Logits and pooled features are computed once and cached. | Coded. The notebook note says the teachers were fine-tuned and cached; no teacher scores are shown in the submitted copy. |
| Student for distillation | AgriVision-L5 plus two training-only branches: a softened-output branch (softmax of logits / T) and a feature branch (Dense, then unit-norm; 3,840 dimensions for all three teachers). Both branches are dropped at inference, so the deployed model has the baseline's layers, size and speed. | Coded. Parameter-count self-tests are recorded as run separately, not re-run in the submitted copy. |
| Loss | L = (1 − α)·CE + α·T²·KL + γ·MSE, with T = 4, α = 0.5, γ = 1. KL compares the student's softened output with the plain average of the teachers' softmax(logits / T). MSE compares the student's projected feature with the teachers' L2-normalised pooled features, concatenated and divided by √k for k teachers. | Coded |
| Ablation design | All eight subsets of the three teachers (none = plain student, three single, three pairs, all three) × three seeds (7, 21, 99) on each dataset. Early stopping on validation classification loss (patience 40). Comparison on the test split. The 3-teacher student with the best validation accuracy is saved. | Coded. The main run did not finish (GPU quota). |
| Evaluation | Accuracy, macro-F1, per-class recall, confusion matrices; parameters, float32 size, FLOPs (TensorFlow profiler, batch 1), median CPU latency; paper and strict protocols; mean ± std over seeds. | Run for RO1. RO2 summary and efficiency code written, not run. |
| Planned refinements | (a) Replace the plain teacher average by adaptive or learned teacher weights [19], [21], compared with the plain average inside the same ablation. (b) Replace concatenation by attention-based fusion of the teacher features [10], [13], [14] (RO3). (c) A split that keeps near-duplicate images (found by dHash) together [22]. (d) A loss-term ablation. (e) Metadata fusion, domain-aware augmentation, a combined five-label evaluation and target-domain calibration [5], [15] (RO3). | Planned. None is implemented. |

Since the proposal, one design point has been clarified: the feature fusion in the code is a plain concatenation, and the attention-based version is deferred to RO3.

# 10. Performance Evaluation Metrics / Evaluation Measures and Criteria

Three metrics are defined, one per research objective, so that each objective's success can be judged against a concrete, pre-specified criterion rather than after the fact. AgriVision-L5 (reproduced under RO1) is the baseline for all comparisons. The validation protocol is the leakage-safe fixed split described in Sections 7-8 (same per-class validation and test counts as the base paper for the primary dataset). RO1 used 5 seeds on the primary dataset and 2 on the secondary dataset; the RO2 ablation is coded with 3 seeds per configuration. Each run also gets a bootstrap 95% interval over its test images, and results are reported under both the “paper protocol” and the “strict protocol” so that the augmentation-leakage effect in Gap G3 stays visible.

| **Metric ID** | **Metric** | **Definition / Formula** | **Linked RQ / RO** | **Why It Is Appropriate** |
| --- | --- | --- | --- | --- |
| *M1* | Multi-Seed Test Accuracy & Per-Class Recall/F1 | Accuracy and per-class Precision/Recall/F1 from the confusion matrix, reported as mean ± std over 5 seeds (primary) / 2 seeds (secondary), with a per-run bootstrap 95% interval over the test images. | RQ1 / RO1 | Directly measures reproduced-baseline reliability per class on the small field dataset, where single-run point estimates would be misleading given the sample size. |
| *M2* | Student vs. Baseline Accuracy/Recall and Efficiency Delta | Δ accuracy and Δ per-class recall of the distilled student vs. the AgriVision-L5 baseline, plus model size (MB), parameter count, FLOPs, and CPU inference latency (ms). | RQ2 / RO2 | RO2's objective is explicitly “more accurate, especially on weak classes, while staying as small and fast as the baseline”, so accuracy/recall deltas and efficiency figures must be reported together. |
| *M3* | Generalisation Gap & Cross-Domain Accuracy/Recall | Generalisation gap (final-epoch training accuracy − held-out accuracy, as in [1]) and cross-domain accuracy/recall between the primary and secondary datasets under the shared five-label set. | RQ3 / RO3 | Uses the same gap measure as the base paper [1] and as Gap G1, so a before/after comparison is made on the measure the gap was identified with. |

M1 has been computed for RO1 and is reported in Section 11 (E1). M2 and M3 are defined but cannot be reported yet: M2 needs a completed RO2 training run, and M3 needs the RO3 implementation, which has not been started. Section 11 says so instead of showing estimated numbers. Together, M1-M3 answer the three RQs in sequence: M1 shows how the baseline performs once leakage and small-sample variance are controlled; M2 will show whether multi-teacher distillation improves on it without losing size or speed; and M3 will show whether the RO3 components narrow the field-versus-public gap identified in G1.

# 11. Preliminary Results / Evidence of Progress / Initial Working of Proposed Approach

This section reports what has been run and what has not. RO1 is complete: five training runs on the field dataset and two on the public dataset. RO2 is coded but has no completed training run. RO3 has not been started. No RO2 or RO3 number is estimated. Every number below is taken from the saved outputs of the submitted notebook (ro1\_ro2\_agrivision\_l5\_v3.ipynb) and can be traced to a cell there.

| **Exp. ID** | **Completed activity / Setup / Dataset** | **Method / Baseline / Evidence** | **Result (Metric / Criterion)** | **Linked RQ / RO** | **Observation** |
| --- | --- | --- | --- | --- | --- |
| *E1* | Field dataset (185 images, 4 classes; split 128/27/30) and public dataset (1,722 images; split 1,205/258/259). AgriVision-L5 re-implemented from [1]; 5 seeds (field), 2 seeds (public). | Trained as in [1] (150 epochs, no early stopping). Reported under the paper protocol (validation accuracy, final and peak epoch) and the strict protocol (held-out test accuracy at the best-validation checkpoint). | Field, strict: M1 = 79.33 ± 6.41% test accuracy (macro-F1 80.15 ± 6.64%); Canker recall 0.60, Dieback 0.84. Field, paper protocol: validation accuracy 97.04 ± 3.10% at the peak epoch (every seed at least 92.59%) and 72.59 ± 10.34% at the final epoch; gap 25.24 ± 9.96% (6.71% in [1]). Public: test accuracy 94.02 ± 1.37%, gap 2.31 ± 0.67%. Leakage diagnostic (field, 1 run): augmenting before a 70/15/15 split of the pooled 1,665 images gives 99.2% validation accuracy, and every validation image has an augmented copy in training. Near-duplicates of training images (dHash): field 1/27 validation and 2/30 test; public 54/258 validation and 57/259 test. | RQ1 / RO1 | COMPLETE. Supports G1 and G3 (Figure 2). Limits: 30 test images; 2 seeds on the public set; near-duplicates in the public set; the base paper's own split is not available. |
| *E2* | Same splits as E1. Three ImageNet-pretrained teachers; AgriVision-L5 student with training-only heads; 8 teacher configurations × 3 seeds on each dataset (designed). | The cells defining the teachers, student, loss and ablation runner were executed with no errors recorded. The main training cell (notebook Section 14) was not completed in the submitted copy; the notebook records that the Google Colab GPU quota ran out. The notebook also states that the teachers were fine-tuned and cached, but no teacher scores are shown. | M2 = not available. No completed student run exists, so no accuracy, per-class recall, model-size or latency comparison can be reported. | RQ2 / RO2 | INCOMPLETE. Re-running to completion is the first remaining action (Section 13). |
| *E3* | Not started. | None. | M3 = not available. | RQ3 / RO3 | NOT STARTED. Attention-based fusion, metadata fusion and domain-aware augmentation are at design stage only (Section 9) and are scheduled in Section 13. |

![Primary-dataset confusion matrices, summed over 5 seeds](data:image/png;base64...)

*Figure 2. Primary-dataset confusion matrices (4 classes, summed over the 5 training seeds). Left: validation split at the final epoch (the base paper's confusion-matrix protocol). Right: held-out test split at the best-validation checkpoint (strict protocol); M1 is computed from this panel: 119 of 150 images correct, Canker recall 33/55, Dieback recall 21/25.*

RO1 shows that the base paper's headline accuracy can be reproduced under its own reporting protocol, which takes the best validation accuracy over 150 epochs on 27 images. The same models score much lower at the final epoch and on held-out test images, and the weakest class changes from Dieback to Canker (E1). The uncertainty of a single run's test accuracy is large (Section 7), so the held-out figure is a rough reference for RO2 to beat, not a precise one: a difference of a few points on 30 test images would not be conclusive. The public-dataset result should be read with caution because of the near-duplicates in training (E1). The comparison of Dieback recall with the base paper is also not like for like, since the base paper's figure comes from a 4-image validation set and ours from a 25-image pooled test set. RO2 and RO3 have no results to discuss. The next step is to run the RO2 ablation to completion (Section 13).

# 12. Conclusion/Summary

The thesis asks whether a very small network for citrus disease classification can be made more reliable on field images by learning from several larger pretrained networks, when evaluated without data leakage (Section 5.2). RQ1-RQ3 and RO1-RO3 are unchanged from the proposal.

At this stage RO1 is complete and gives a reference result for the baseline (Section 11). RO2 is coded but has no completed training run, so nothing can yet be said about the benefit of distillation. RO3 is at design stage only. The panel's requests for a refined methodology and for further exploration of existing techniques are ongoing; Sections 4.4 and 9 record what has changed in the plan so far, and Section 13 sets out the remaining work for Thesis 2.

# 13. Timeline

The table below replaces the proposal-stage sample activities with the remaining work, starting from the current status (RO1 complete, RO2 coded but not trained to completion, RO3 not started) through to Thesis 2 submission. Shaded cells mark each activity's active month(s). The month labels (Mo 1 to Mo 8) are not related to the metrics M1-M3.

| **Task / Activity** | **Mo 1** | **Mo 2** | **Mo 3** | **Mo 4** | **Mo 5** | **Mo 6** | **Mo 7** | **Mo 8** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Re-run RO2 to completion (8 teacher configurations x 3 seeds, both datasets) |  |  |  |  |  |  |  |  |
| RO2 evaluation: accuracy, per-class recall, size, FLOPs, latency vs. baseline and teachers |  |  |  |  |  |  |  |  |
| Method refinement: adaptive teacher weighting, loss-term ablation, near-duplicate-aware split (Section 9) |  |  |  |  |  |  |  |  |
| Design & implement attention-based and metadata fusion (RO3) |  |  |  |  |  |  |  |  |
| Domain-aware augmentation + five-label cross-dataset evaluation (RO3) |  |  |  |  |  |  |  |  |
| Full RO1-RO3 comparative evaluation & ablations |  |  |  |  |  |  |  |  |
| Results analysis, comparison with related work |  |  |  |  |  |  |  |  |
| Thesis 2 report writing |  |  |  |  |  |  |  |  |
| Thesis 2 defense preparation & submission |  |  |  |  |  |  |  |  |

# 14. References

[1] P. Goyal, J. Gill, R. Goyal, M. Sharma, and K. Sharma, “Deep learning-based citrus plant disease classification using a computationally efficient CNN model,” Scientific Reports, vol. 16, art. 19316, 2026. doi:10.1038/s41598-026-50684-y

[2] C. Mahalakshmi and S. Saravanan, “Automated orange fruit disease detection and classification using an enhanced VGG-MHA-LSTM deep learning model,” VFAST Transactions on Software Engineering, vol. 14, no. 2, pp. 281-297, 2026.

[3] R. Arunapriya and S. P. Valli, “Development of a spontaneous disease diagnosis tool by executing an enhanced convolutional neural network model for citrus fruits and leaves,” Scientific Reports, vol. 16, art. 15092, 2026.

[4] P. Mahapatra, M. Panda, S. K. Dash, et al., “Advancing plant disease classification using an attention-based CNN for intra-dataset and cross-dataset training,” Scientific Reports, vol. 16, art. 10925, 2026.

[5] K. Xiang, D. Shi, and C. Zhu, “Quantifying the reliability gap in cross-domain plant disease classification: benchmarking the limited efficacy of standard mitigation techniques under controlled-to-field shift,” Frontiers in Plant Science, vol. 17, art. 1826962, 2026.

[6] K. S. Shruthi, B. Naveen, and K. B. Naveen, “Knowledge distillation-driven continual learning for lightweight plant disease detection on edge devices,” Ingénierie des Systèmes d’Information, vol. 31, no. 1, pp. 243-251, 2026.

[7] H. Jiang, X. Cao, J. Liu, G. Yi, Z. Wang, Y. Peng, and M. Li, “CADP: Connection-aware DenseNet pruning for lightweight plant disease classification,” BMC Plant Biology, vol. 26, art. 1035, 2026. doi:10.1186/s12870-026-08818-x

[8] C. Luo, L. Yin, Y. Li, Y. Liao, Z. Wang, X. Wang, Z. Pu, L. Lu, and P. Liang, “A cross-cultivar hyperspectral framework for huanglongbing detection in citrus via wavelength optimization and deep learning,” Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy, vol. 348, pt. 2, art. 127189, 2026.

[9] T. M. Hoang, V. H. Bui, V. S. Nguyen, et al., “A comprehensive evaluation of lightweight deep learning models for tomato disease classification on edge computing environments,” Scientific Reports, vol. 16, 2026.

[10] S. F. Tahir, M. Usman, A. Mustafa, M. S. Ali, and L. G. Fahad, “View-invariant person re-identification in camera network by pose-aware AE-GAN and attention-driven feature fusion,” The Visual Computer, vol. 42, no. 1, art. 84, 2026.

[11] N. Butt, M. M. Iqbal, S. Ramzan, A. Raza, L. Abualigah, N. L. Fitriyani, et al., “Citrus diseases detection using innovative deep learning approach and Hybrid Meta-Heuristic,” PLOS ONE, vol. 20, no. 1, art. e0316081, 2025.

[12] A. Goyal and K. Lakhwani, “Integrating advanced deep learning techniques for enhanced detection and classification of citrus leaf and fruit diseases,” Scientific Reports, vol. 15, art. 12659, 2025.

[13] T. Apleni, F. O. Isinkaye, and M. O. Olusanya, “Ensemble-based feature fusion for accurate plant disease classification using pre-trained models,” Scientific Reports, vol. 15, art. 41925, 2025.

[14] C. Vanmathi, N. N. Shetty, M. Ramaiah, T. Selvamuthukumaran, S. Muneer, and V. Shankar, “AgriFusionNet: a context-aware multimodal leaf disease diagnosis and classification system for sustainable plant health monitoring,” Frontiers in Fungal Biology, vol. 7, art. 1779786, 2026.

[15] C. Zhao, T. Xu, Z. Zhang, and X. Geng, “Lightweight cross-domain few-shot plant disease recognition through target-domain statistical calibration,” Sensors, vol. 26, no. 12, art. 3632, 2026.

[16] H. Mo and L. Wei, “Lightweight citrus leaf disease detection model based on ARMS and cross-domain dynamic attention,” Journal of King Saud University - Computer and Information Sciences, vol. 36, art. 102133, 2024.

[17] X. Zhu, T. Mao, J. Chen, F. Peng, and K. Li, “Attention-based and context-aware knowledge distillation for enhancing crop disease detection,” Applied Soft Computing, vol. 195, art. 115017, 2026.

[18] L. Yang, Z. Huang, Y. Huangfu, R. Liu, X. Wang, Z. Pan, and J. Shi, “GYS-RT-DETR: A lightweight citrus disease detection model based on integrated adaptive pruning and dynamic knowledge distillation,” Agronomy, vol. 15, no. 7, art. 1515, 2025. doi:10.3390/agronomy15071515

[19] Y. Liu, W. Zhang, and J. Wang, “Adaptive multi-teacher multi-level knowledge distillation,” Neurocomputing, vol. 415, pp. 106-113, 2020. doi:10.1016/j.neucom.2020.07.048

[20] A. Hamdi, H. N. Noura, and J. Azar, “A multi-teacher knowledge distillation framework with aggregation techniques for lightweight deep models,” Applied System Innovation, vol. 8, no. 5, art. 146, 2025.

[21] H. A. H. Gondal, S. J. Im, M. H. Tariq, M. Irfan, M. Usman, M. A. Zeshan, et al., “Seeing through the dark: adaptive switch-guided knowledge distillation via heterogeneous teachers for robust plant disease diagnosis,” Journal of King Saud University - Computer and Information Sciences, vol. 38, art. 826, 2026.

[22] I. E. Tampu, A. Eklund, and N. Haj-Hosseini, “Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images,” Scientific Data, vol. 9, 2022.

*DOIs are given where they were confirmed against Crossref or the publisher's page ([1], [7], [18], [19]). They are still to be added for the other 18 references, and the article details of those should be re-checked against the publisher's page at the same time.*
