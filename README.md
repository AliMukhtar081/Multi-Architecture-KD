# dl-project

Knowledge distillation experiments for CIFAR-100. The repo trains teacher and student models, runs logit and feature distillation, evaluates checkpoints, and writes summaries under `results/`.

## Setup

Create and activate a local virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Stage 2: Teacher Models

Train the teacher first. Later distillation runs load the teacher checkpoint from `configs/distill/hinton.yaml`, `configs/distill/feature.yaml`, or `configs/distill/rsd.yaml`.

Train the main ResNet-110 teacher:

```bash
python scripts/train.py \
  --config configs/experiment/stage02_teacher/teacher_resnet110.yaml
```

Train the WideResNet-40x2 teacher:

```bash
python scripts/train.py \
  --config configs/experiment/stage02_teacher/teacher_wrn40x2.yaml
```

Check that the run folders and config merge work without training:

```bash
python scripts/train.py \
  --config configs/experiment/stage02_teacher/teacher_resnet110.yaml \
  --dry-run
```

## Stage 3: Student Baselines

Train students with cross-entropy only. These runs give the baseline accuracy before distillation.

Train ResNet-20:

```bash
python scripts/train.py \
  --config configs/experiment/stage03_student_ce/resnet20_ce.yaml
```

Train MobileNetV2:

```bash
python scripts/train.py \
  --config configs/experiment/stage03_student_ce/mobilenetv2_ce.yaml
```

Train MobileViT:

```bash
python scripts/train.py \
  --config configs/experiment/stage03_student_ce/mobilevit_ce.yaml
```

## Stage 4: Logit Distillation

Train students with Hinton-style KD. Before running these commands, set `distill.teacher_checkpoint` in `configs/distill/hinton.yaml` to the teacher `best.pt` checkpoint.

Train ResNet-20 with logit KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage04_kd/resnet20_from_resnet110_t4.yaml
```

Train MobileNetV2 with logit KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage04_kd/mobilenetv2_from_resnet110_t4.yaml
```

Train MobileViT with logit KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage04_kd/mobilevit_from_resnet110_t4.yaml
```

## Stage 5: Temperature Sweep

Run KD at different temperatures to compare how soft teacher targets affect each student.

ResNet-20 sweep:

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/resnet20_from_resnet110_t1.yaml
```

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/resnet20_from_resnet110_t4.yaml
```

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/resnet20_from_resnet110_t8.yaml
```

MobileNetV2 sweep:

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/mobilenetv2_from_resnet110_t1.yaml
```

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/mobilenetv2_from_resnet110_t4.yaml
```

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/mobilenetv2_from_resnet110_t8.yaml
```

MobileViT sweep:

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/mobilevit_from_resnet110_t1.yaml
```

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/mobilevit_from_resnet110_t4.yaml
```

```bash
python scripts/train.py \
  --config configs/experiment/stage05_temperature/mobilevit_from_resnet110_t8.yaml
```

Summarize the core temperature sweep:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage05_temperature/core_temperature.yaml
```

Summarize the sweep including MobileViT:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage05_temperature/extended_temperature_mobilevit.yaml
```

## Stage 6: Capacity Comparison

Compare CE and KD results across student model capacity.

Summarize the core ResNet-20 and MobileNetV2 comparison:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage06_capacity/core_capacity.yaml
```

Summarize the comparison including MobileViT:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage06_capacity/extended_capacity_mobilevit.yaml
```

## Stage 7: Dark Knowledge Analysis

Build the analysis artifacts for teacher, CE student, and KD student behavior: confidence, agreement, per-class accuracy, top-5 outputs, and saved probability tensors.

Before running, you must set every path under `analysis.teacher_run`, `analysis.ce_runs`, and `analysis.kd_runs` in the Stage 7 config to real runs available on your machine. The paths currently shown in the config can be treated as examples only. Old checkpoints can fail to load if the model layer names changed.

Update those config paths first, then run:

Run the core analysis:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage07_dark_knowledge/core_dark_knowledge.yaml
```

Run the analysis including MobileViT:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage07_dark_knowledge/extended_dark_knowledge_mobilevit.yaml
```

## Stage 8: Feature Distillation

Run MobileNetV2 distillation with feature-level transfer and RSD-style embedding alignment. Set the teacher checkpoint in `configs/distill/feature.yaml` or `configs/distill/rsd.yaml` before running.

Train feature-only KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage08_feature_kd/mobilenetv2_feature_only.yaml
```

Train logit plus feature KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage08_feature_kd/mobilenetv2_logit_plus_feature.yaml
```

Train logit plus RSD KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage08_feature_kd/mobilenetv2_logit_plus_rsd.yaml
```

Summarize the feature-transfer runs:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage08_feature_kd/core_feature_kd.yaml
```

## Stage 9: Cross-Architecture Transfer

Repeat the transfer-signal comparison with MobileViT as the student.

Train MobileViT logit KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage09_cross_architecture/mobilevit_logit_kd.yaml
```

Train MobileViT feature-only KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage09_cross_architecture/mobilevit_feature_only.yaml
```

Train MobileViT logit plus feature KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage09_cross_architecture/mobilevit_logit_plus_feature.yaml
```

Train MobileViT logit plus RSD KD:

```bash
python scripts/train.py \
  --config configs/experiment/stage09_cross_architecture/mobilevit_logit_plus_rsd.yaml
```

Summarize the cross-architecture runs:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage09_cross_architecture/core_cross_architecture.yaml
```

## Stage 10: Compression

Apply dynamic quantization to selected MobileViT checkpoints and compare size, latency, and accuracy.

Compress the CE MobileViT checkpoint:

```bash
python scripts/compress.py \
  --config configs/experiment/stage10_compression/best_student_quantized.yaml
```

Compress the best KD MobileViT checkpoint:

```bash
python scripts/compress.py \
  --config configs/experiment/stage10_compression/best_student_kd_plus_quantized.yaml
```

Summarize the compression comparison:

```bash
python scripts/summarize_stage.py \
  --config configs/experiment/stage10_compression/core_compression.yaml
```

## Utility Commands

Rebuild evaluation output for a checkpoint:

```bash
python scripts/evaluate.py \
  --config configs/experiment/stage02_teacher/teacher_resnet110.yaml \
  --checkpoint results/stage02_teacher/.../checkpoints/best.pt
```

Rebuild benchmark output for a checkpoint:

```bash
python scripts/benchmark.py \
  --config configs/experiment/stage02_teacher/teacher_resnet110.yaml \
  --checkpoint results/stage02_teacher/.../checkpoints/best.pt
```

Write a run somewhere outside the default `results/` tree:

```bash
python scripts/train.py \
  --config configs/experiment/stage02_teacher/teacher_resnet110.yaml \
  --output-root /tmp/project15_runs
```
