# Changelog

Research log of the CitriDistill thesis (Abdul Hadi, i257817, FAST-NUCES; supervisor Dr. Labiba Fahad).
It records, date by date, what the base paper does, what was tested here, what changed and what the results were.
Every number comes from a results file in `CitriDistill/results/` or the run logs in `logs/`; the file is named next to it.
Times are Pakistan Standard Time (PST). Field test set = 30 images, so one image = 3.3 accuracy points.

---

## Starting point: the base paper

**Goyal et al., *Scientific Reports* 16:19316, 2026: AgriVision-L5.** A 5-block CNN (206,372 parameters, about 0.8 MB)
for citrus fruit disease classification.

| What the base paper does | Why it matters |
|---|---|
| Reports **92.59 %** accuracy on the field data, which is the **peak validation accuracy** (25 of 27 validation images) | A single best epoch on 27 images is optimistic and was also used to choose the model |
| Uses **one fixed train / validation / test split** | With 30 test images, one image changes accuracy by 3.3 points |
| Describes augmentation both **before** and **after** splitting | Augmenting before splitting lets copies of test photos into training (leakage) |
| Public set reported as 2,014 images | 1,722 were available for this work (cause of the difference not checked) |
| No distillation; one model trained on labels only | Starting point that this thesis tries to improve at the same size |

---

## Earlier (before 17 Nov 2026): RO1 on a cloud GPU (v3 notebook)

- Rebuilt AgriVision-L5 exactly (206,372 parameters, 803.39 KB trainable, same as the paper).
- Leak-free protocol: split first, then augment the training split only; report validation (paper protocol) and
  held-out test accuracy (strict protocol). 5 field seeds, 2 public seeds.
- Results (source: `v3_results_extract.txt`): every field seed reaches the paper's 92.59 % at its best validation epoch,
  but **held-out test accuracy is 79.33 ± 6.41 %**. Augmenting before splitting raised validation accuracy to 99.2 % in one run.
- The distillation part (RO2) was coded but could not finish (cloud GPU quota ran out).

## 17 Nov 2026: moved to the lab GPU; Experiment 1 (RO2, v3 settings)

- Set up the lab machine (NVIDIA RTX 4000 Ada Generation, TensorFlow 2.20.0, Keras 3.13.2); data unpacked and counted
  (field 185, public 1,722 images, counts match).
- **Experiment 1:** the student (AgriVision-L5) learns from three fine-tuned teachers (InceptionV3, MobileNetV2, VGG16):
  their softened predictions plus their image features. 8 teacher combinations x 3 seeds x 2 datasets, early stopping.
- Teachers (test): field 93.3 / 76.7 / 86.7 %, public 95.8 / 95.8 / 96.1 % (`results/ro2_kd/v3_paper_protocol/teacher_scores_*.json`).
- Result: field control 78.89 ± 8.39 % vs 3-teacher student 81.11 ± 6.94 % (gain within noise); public 90.60 ± 0.45 % vs
  93.69 ± 0.59 %. Concern found: the control stopped training earlier than the students.
- Notebook: `notebooks/exp1_ro2_multiteacher_kd.ipynb`.

## 18 Nov 2026: RO1 re-run on the lab GPU; consolidated notebook; Experiment 2 started

- **RO1 re-run here** with the same code (`results/ro1_baseline/local_v3/`): field test 76.00 ± 7.23 % (5 seeds), public
  95.37 ± 1.09 % (2 seeds); all field seeds again reach ≥ 92.59 % peak validation. Canker recall checked from saved
  predictions: 32/55 = 0.58. Leakage check again 99.20 %.
- Notebook: `notebooks/citridistill_ro1_ro2.ipynb` (RO1 and RO2 in one place).
- **Experiment 2 (change: same rule for every run):** every run trains the full 150 epochs; test scored at the best
  validation loss, best validation accuracy and final epoch; 5 field seeds. Removes the early-stopping difference of Exp 1.

## 19 Nov 2026: Experiment 2 results; Experiment 3 (weighted teachers); Experiment 4 started

- **Experiment 2 result** (`results/ro2_kd/v4_same_checkpoint/decision_*.csv`): field 80.00 ± 6.24 % → 85.33 ± 2.98 %
  (best validation loss), still within the seed spread on 30 images; public gain holds (91.51 → 94.59 %). At the final
  epoch the field control drops to 60.67 % while the student stays at 80.00 %: distillation keeps training stable.
- **Experiment 3 (change: weight the teachers instead of averaging them):** a weaker teacher counts less, either one
  weight per teacher from validation data or one weight per training image. Result (`results/ro2_kd/v5_weighted_fusion/`):
  **no gain over equal weights** on either dataset (field +1.33 points at most). Null result, reported as such.
- **Experiment 4 started (change: repeat the field test on 10 random splits):** the single 30-image test set was the main
  weakness, so the whole comparison is repeated on 10 different splits with the paper's per-class counts, teachers
  re-trained on each split, 3 seeds each, and judged with a paired 95 % interval.

## 20 Nov 2026: Experiment 4 result (first reliable field gain); Experiment 5 started

- **Experiment 4 result** (`results/ro2_kd/v6_repeated_splits/decision_primary.csv`): over 10 splits the 3-teacher student
  beats the control by **+3.67 points** (95 % interval 2.48 to 4.85, higher on **10 of 10** splits, best validation loss)
  and +3.22 points (1.26 to 5.19, 9 of 10, best validation accuracy). Dieback recall +7.3 points; Canker +3.0 (not shown).
  Same size and speed as AgriVision-L5.
- Robustness check (interval corrected for overlapping splits): best validation loss stays above zero (1.49 to 5.84).
- A run stopped once from lack of memory; it was resumed with one process per split, no result lost.
- **Experiment 5 started (change: switch off one part of the distillation loss at a time)** to find out which part gives
  the gain.

## 23 Nov 2026: Experiment 5 result (the gain comes from the soft labels)

- Result (`results/ro2_kd/v7_loss_ablation/comparisons_primary.csv`), mean test accuracy over the same 10 field splits,
  best validation loss: control 85.78 %, **soft labels only 91.11 %**, features only 86.00 %, both 89.44 %.
- Learning the teachers' softened predictions helps on its own (+5.33 points, interval 2.94 to 7.73); copying their
  features does not (+0.22). Using both is not better than soft labels alone.
- Dieback recall improves clearly; Canker improves at one checkpoint only (+6.67 points), so it is not yet shown.
- Notebook: `notebooks/exp5_ro2_loss_ablation.ipynb`.

- Added `notebooks/ro2_checkpoint_understanding.ipynb`: a short supervisor notebook with all graphs and metrics.
- **Canker error analysis** (exploratory, from saved predictions, `results/analysis/canker_errors_exp4_exp5.csv`): of the 56
  Canker photos that appeared in a test set, 35 were never misclassified by the control; a few photos (canker40, canker31,
  canker41) are wrong in almost every run of every setup, mostly called Blackspot. These are being checked by eye.
- **Experiment 6 started (change: confirm with cross-validation and new seeds).** Re-splitting the same 185 photos cannot make
  the Canker result more precise, so the field data is now split with 5-fold cross-validation (repeated 3 times), so every
  image, including all 69 Canker photos, is tested; control versus soft labels only; new seeds; analysis per image with a
  bootstrap interval. Rule fixed before the run: interval above 0 for accuracy and for Canker recall, at both checkpoints.

- Added local test tools (`predict.py`, `live_demo.py`) and an Android demo app (`android_app/`): the distilled model,
  converted to TensorFlow Lite (same predictions as the original on the 30 test images), runs offline on a phone.

## 24 Nov 2026: Experiment 6 result (gain confirmed with one checkpoint rule; Canker not confirmed)

- Result (`results/ro2_kd/v8_cv_confirm/image_level_primary.csv`), every field photo tested 6 times, analysis per photo:
  - best validation loss: accuracy 84.41 % → **88.83 %** with soft labels only, **+4.41 points** (95 % interval 2.52 to 6.40),
    higher on 14 of 15 folds. Confirmed on new data partitions and new seeds.
  - best validation accuracy: 84.05 % → 84.86 %, +0.81 (-1.26 to 2.88): no gain.
  - Canker: +2.90 (-0.00 to 6.04) and -2.17: **not confirmed**. Dieback +4.30 (0.54 to 8.60) at best validation loss.
- Rule fixed before the run (gain at both checkpoints): **not met**. Reason found: with 27 validation images the best
  validation accuracy is tied over about 5 epochs; the accuracy rule takes an early one and over-fits the validation set
  (student validation 95.6 % vs control 92.7 %, test 84.9 % vs 84.1 %). How the epoch is chosen changes the conclusion.
- Notebook: `notebooks/exp6_ro2_cv_confirmation.ipynb`.

## 24 to 25 Nov 2026: Experiment 7 (RO3): field versus public data

- Change: the first test of domain shift. Only the classes in both datasets (blackspot, canker, healthy; field 154, public
  1,165 photos). Models trained on public only, field only, or both; with and without distillation. No public photo is a
  near-copy of a field photo. Main checkpoint fixed in advance: best validation loss.
- Result (`results/ro2_kd/v9_ro3_domain/field_comparisons.csv`):
  - **Very large domain gap:** trained on public photos, 38.0 % on field photos (chance 33 %); trained on field photos,
    91.6 %. The other way round, field-trained models reach 34.4 % on public photos. The public-trained model calls most
    field blackspot photos "healthy".
  - Distillation does **not** bridge the gap (-1.3 points, interval includes 0).
  - Adding the public photos does **not** improve field accuracy (+1.6, interval includes 0) or field Canker (-2.9).
  - One model trained on both datasets works on both (93.2 % field, 94.8 % public).
- Notebook: `notebooks/exp7_ro3_field_vs_public.ipynb`.

## 25 Nov 2026: Experiment 8 (small-model baselines); Thesis 1 final report and presentation

- **Experiment 8:** MobileNetV3-Small and EfficientNet-B0 trained on the same cross-validation folds as Experiment 6
  (`results/ro2_kd/v10_small_baselines/accuracy_by_model.csv`). Accuracy per photo: EfficientNet-B0 91.35 %,
  MobileNetV3-Small 90.81 %, distilled AgriVision-L5 88.83 %, AgriVision-L5 without teachers 84.41 %. The distilled model
  is 2.0 to 2.5 points lower (rule "as good as" fixed before the run: not met) but 4.5x / 20x smaller and 2x / 4x faster
  on the lab CPU (0.79 / 3.59 / 15.47 MB; 49 / 101 / 211 ms).
- **Thesis 1 final report and presentation** (`docs/`), filled from the department templates, with the design choices
  and their references, a side-by-side comparison with the base paper, the metrics that improved and the fairness
  controls. The presentation includes charts and diagrams (`docs/deck_figures/`, made by `logs/make_deck_figures.py`).
- **Literature check:** no published work re-evaluates AgriVision-L5, distils several teachers into it for citrus
  fruit, or tests field versus public citrus photos. The closest work (ensemble distillation for tomato leaves; a
  controlled distillation study on leaf benchmarks; single-teacher distillation including orange fruit) is now
  reviewed. 38 references, all journal articles with DOI, 36 from 2025-2026.

## 25 to 26 Nov 2026: Thesis 2 week 1, Experiments 9 to 13 (RO2) and Experiment 12 (RO3)

- **Experiments 9-13** (`notebooks/ro2_run_v11.py`, `results/ro2_kd/v11_thesis2_rq2/comparisons_primary.csv`): ideas from
  recent work tested against the current distilled model on the Experiment 6 folds and seeds (180 runs, every field photo
  tested 6 times per setup); rules fixed in the script before the run. **No rule was met.**
  - Reference reproduced: with teachers 88.65 % vs without 84.50 % (+4.14, interval 2.07 to 6.40); Canker recall +4.59
    (0.97 to 8.45), the first time the Canker interval is above 0 at the main checkpoint (Experiment 6: +2.90, touching 0).
  - **E9, weight averaging (EMA, SWA):** raises the model without teachers by about 3 points (EMA +2.88, SWA +3.06, both
    above 0) and does not change the distilled model; with averaged weights the distillation gain is +1.35 / +1.44 and its
    interval reaches 0 (rule not met). About two thirds of the gain at the best-validation-loss checkpoint can also be
    obtained without teachers by averaging weights.
  - **E10, stronger teachers:** five teachers +1.26 (interval includes 0); DINOv2 teacher +0.45, although DINOv2 is the
    best single teacher (96.2 %).
  - **E11, DKD loss** (published defaults): -1.53; Canker -4.83 (interval below 0).
  - **E13, learned teacher weights:** +0.09; the gate puts most weight on VGG16 and almost none on MobileNetV2.
  - Best setup (five teachers, 89.91 %) vs MobileNetV3-Small 90.81 %: -0.90 (-4.51 to 2.70), "as good as" still not met.
- **Experiment 12** (`notebooks/ro3_run_v12.py`, `results/ro2_kd/v12_ro3_domain_aug/field_comparisons.csv`): models
  trained on public photos, tested on the 154 field photos, 5 seeds. **No rule was met.** Control 38.18 %; domain
  augmentation 32.86 % (-5.32); test-time batch-norm calibration (AdaBN, uses the unlabeled field photos) 25.97 % (-12.21,
  below 0); both 42.60 % (+4.42, interval includes 0). Predictions move between classes (healthy up, canker down) instead of
  field symptoms being recognised; public test accuracy rises with domain augmentation (93.94 % to 96.00 %). Light, colour
  and camera changes do not explain the gap; the cause is not measured.
- Notebooks: `notebooks/exp9_13_ro2_improvements.ipynb`, `notebooks/exp12_ro3_domain_augmentation.ipynb`.

## 30 Nov 2026: Experiment 14, RO2 confirmation with weight averaging

- Change: new cross-validation partitions (repetitions 404, 505, 606) and new seeds (31, 47); model without teachers vs with
  three teachers; both keep EMA and SWA weights (`notebooks/ro2_run_v13.py`, `results/ro2_kd/v13_ro2_confirm/`), 60 runs.
- Rule fixed before the run (gain above 0 under both EMA and SWA): **not met.** With averaged weights the distillation gain
  is +0.72 points (EMA, interval -0.72 to 2.25; SWA -0.72 to 2.34). Weight averaging alone raises the model without
  teachers by +3.78 (EMA, 1.89 to 5.77) and +3.24 (SWA); with EMA it reaches 89.91 %, above the distilled model at the
  best-validation-loss checkpoint (88.56 %). At that checkpoint distillation gives +2.43 (0.18 to 4.77). Canker not confirmed.
- Conclusion for RO2: on this field data most of the distillation gain is a training-stability effect that weight averaging
  also gives, at no cost and without teachers. Notebook: `notebooks/exp14_ro2_confirmation.ipynb`.

## 2 Dec 2026: Thesis 1 report and presentation revised after supervisor review

- Methodology diagram redrawn to show the standing of each step in the literature (established, adopted, new in this
  thesis); report Figure 7.1 and presentation slide 11.
- Dataset example photos, one per class for both datasets; report Figure 8.1 and slide 13.
- Running example illustrated with real outputs of the distilled model on two field test photos it never saw (one canker
  photo recognised, one called blackspot); report Figure 3.1 and new slide 5.

---

## Summary: base paper versus this work so far

| | Base paper | This work |
|---|---|---|
| Field accuracy reported | 92.59 % peak validation, 27 images, one split | 76 to 79 % held-out test on the original split; about 84 to 86 % averaged over 10 splits (control) |
| Evaluation | one split, best validation epoch | leak-free split, held-out test, several seeds, 10 random splits, paired intervals, decision rules fixed before each run |
| Model | AgriVision-L5 trained on labels | same AgriVision-L5 (same size and speed) taught by three teachers |
| Field gain from distillation | – | +3.67 points (10 of 10 splits); soft labels alone +5.33; confirmed +4.41 with cross-validation (best-validation-loss rule only) |
| Cross-dataset (RO3) | reports 94.70 % on the public set as a second dataset | public and field photos are not interchangeable: 38 % field accuracy from public training, 34 % the other way |
| Limits found | – | Canker improvement not yet shown; public set 1,722 of 2,014 images with 22 % near-duplicate test images; latency only on a lab CPU |
