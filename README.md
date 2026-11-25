# CitriDistill

**Lightweight Citrus Disease Classification Under Data Scarcity and Domain Shift**
MS Computer Science thesis, FAST-NUCES. Student: Abdul Hadi (i257817). Supervisor: Dr. Labiba Fahad.

The project rebuilds AgriVision-L5 (Goyal et al., *Scientific Reports* 16:19316, 2026; a 5-block CNN with
206,372 parameters, about 0.8 MB) with a leak-free evaluation protocol (RO1), then trains the same small model
with help from three large pretrained teachers, InceptionV3, MobileNetV2 and VGG16, by knowledge distillation (RO2).

## Where the distilled models are

The trained models are saved **on the lab machine only**, under `CitriDistill/models/ro2_kd/`. Model files
(`*.keras`, `*.h5`) are kept out of this repository by `.gitignore`.

| Experiment | Folder (under `CitriDistill/models/ro2_kd/`) | Files |
|---|---|---|
| Experiment 1 | `v3_paper_protocol/` | `citridistill_student_primary.keras`, `citridistill_student_secondary.keras` |
| Experiment 2 | `v4_same_checkpoint/` | `citridistill_student_<primary\|secondary>_<best_val_loss\|best_val_acc>.keras` (4 files) |
| Experiment 3 | `v5_weighted_fusion/` | `citridistill_student_<primary\|secondary>_<best_val_loss\|best_val_acc>_<equal\|val_global\|conf_per_image>.keras` (12 files) |
| Experiments 4 and 5 | none | these experiments save scores and per-image predictions only, not model files |

**Recommended field-data model:**
`CitriDistill/models/ro2_kd/v4_same_checkpoint/citridistill_student_primary_best_val_loss.keras`

* Each file is the **deployed** student: plain AgriVision-L5 with the training-only distillation outputs removed,
  206,372 parameters (0.79 MB of weights; the file is about 906 KB with Keras metadata). Size, FLOPs (3.15 G) and
  speed are the same as the original AgriVision-L5.
* Each was trained on the original field split (split seed 7) or the public split. Of the 3-teacher student's seeds,
  the one with the best **validation** accuracy was kept; test images played no part in choosing it.
* Fine-tuned teacher weights are in the `teachers/` sub-folder of each experiment folder
  (`<teacher>_<source>.weights.h5`; Experiment 4: `<teacher>_primary_split<k>.weights.h5`).

Loading a model (inside the project environment):

```python
import keras
model = keras.models.load_model("CitriDistill/models/ro2_kd/v4_same_checkpoint/citridistill_student_primary_best_val_loss.keras")
# input: RGB images 256 x 256 x 3 with values 0-255 (scaling is inside the model); output: class probabilities
```

Class order: field data `blackspot, canker, dieback, healthy`; public data `blackspot, canker, greening, healthy`.

## Try the model on this PC

* `predict.py`: accuracy on the 30 held-out field test images (`--evaluate`, add `--baseline` to compare with the five
  RO1 baseline models), or the prediction for any photo or folder: `~/citri_env/bin/python predict.py photo.jpg`.
* `live_demo.py`: a small web page (http://localhost:8765) that classifies a webcam stream or a photo.
  The lab PC has no camera; for a live stream open the page through an SSH tunnel from a laptop
  (`ssh -L 8765:localhost:8765 <user>@<lab-pc>`). Both run on the CPU.
* The model only knows the four field classes and always answers one of them; photos from the dataset are only a fair
  test if they are among the 30 test images (listed by `predict.py --evaluate`).

## Android demo app

`android_app/` is a small Android app (Java, CameraX, TensorFlow Lite) with the distilled model inside. It classifies the
live camera view or a gallery photo, on the phone and offline. Build steps (Android SDK and JDK 17 in `~/android-toolchain`):

```bash
~/citri_env/bin/python android_app/convert_model.py      # .keras -> .tflite, checked against Keras on the 30 test images
cd android_app && JAVA_HOME=~/android-toolchain/jdk ANDROID_HOME=~/android-toolchain/sdk \
  ~/android-toolchain/gradle-8.7/bin/gradle assembleDebug   # -> app/build/outputs/apk/debug/app-debug.apk
```

The APK and the `.tflite` file are not in the repository (model weights stay local).

## Notebooks (executed, with outputs)

| Notebook | Content |
|---|---|
| `notebooks/ro2_checkpoint_understanding.ipynb` | **Start here:** short RO2 summary for the supervisor (graphs, all metrics, code hidden) |
| `notebooks/ro1_ro2_agrivision_l5_v3_supervisor.ipynb` | Original v3 notebook (earlier cloud run): RO1 baseline and the RO2 code |
| `notebooks/citridistill_ro1_ro2.ipynb` | RO1 re-run on the lab GPU plus RO2 Experiment 1 |
| `notebooks/exp1_ro2_multiteacher_kd.ipynb` | Experiment 1: 8 teacher combinations x 3 seeds x 2 datasets, early stopping |
| `notebooks/exp2_ro2_same_checkpoint.ipynb` | Experiment 2: every run 150 epochs, three checkpoints, 5 field / 3 public seeds |
| `notebooks/exp3_ro2_weighted_fusion.ipynb` | Experiment 3: equal versus validation-weighted versus per-image teacher weights |
| `notebooks/exp4_ro2_repeated_splits.ipynb` | Experiment 4: control versus 3-teacher student over 10 random field splits |
| `notebooks/exp5_ro2_loss_ablation.ipynb` | Experiment 5: which loss term helps (soft labels only, features only) over the same 10 field splits |
| `notebooks/exp6_ro2_cv_confirmation.ipynb` | Experiment 6: confirmation with repeated 5-fold cross-validation, new seeds, every photo tested |
| `notebooks/exp7_ro3_field_vs_public.ipynb` | Experiment 7 (RO3): models trained on public, field or both, tested on both domains |

Every notebook starts with a results summary and has a short note before each cell. The training scripts are
`notebooks/ro2_run.py` (Experiment 1) and `notebooks/ro2_run_v4.py` to `ro2_run_v8.py` (Experiments 2 to 6) and `notebooks/ro3_run_v9.py` (Experiment 7).

## Results and logs

* `CitriDistill/results/ro1_baseline/` and `CitriDistill/results/ro2_kd/<run tag>/`: per-run results (`runs_*.json`),
  teacher scores, decision tables and the notebook tables (CSV / JSON).
* `logs/`: run logs, launch scripts and `timing.txt` (time per run on the lab GPU, NVIDIA RTX 4000 Ada Generation).

## Running

Environment: Python 3.13, TensorFlow 2.20.0, Keras 3.13.2 (`logs/citri_env_requirements_2026-11-17.txt`).
Data is not in the repository; it goes in `CitriDistill/data/primary/<class>/` and `CitriDistill/data/secondary/<class>/`.

```bash
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg
python notebooks/ro2_run_v6.py --selftest          # self-tests, no data needed
python notebooks/ro2_run_v6.py --splits 1          # one field split (Experiment 4)
```

Finished runs are read from the saved run files and skipped, so a stopped run can simply be started again.
