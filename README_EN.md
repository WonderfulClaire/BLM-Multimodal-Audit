<div align="center">

<h1>BLM Multimodal Audit</h1>

<p><strong>From fine-grained data curation and visual representation learning to structured-output GRPO post-training and error-driven data flywheels.</strong></p>

<p>Image &amp; Video · Visual Pretraining · GRPO · Data Flywheel</p>

<p>
  <a href="README.md">简体中文</a> &nbsp;·&nbsp; <strong>English</strong>
</p>

<p>
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#core-capabilities">Methods</a> &nbsp;·&nbsp;
  <a href="#experiments--verification">Experiments</a> &nbsp;·&nbsp;
  <a href="docs/DATA_FLYWHEEL.md">Data Flywheel</a> &nbsp;·&nbsp;
  <a href="#attribution--license">License</a>
</p>

<img src="docs/assets/project-overview.svg" alt="BLM workflow: reviewed data, visual representation, structured generation and GRPO, independent evaluation, and error feedback" width="100%">

</div>

[![CPU correctness CI](https://github.com/WonderfulClaire/BLM-Multimodal-Audit/actions/workflows/tests.yml/badge.svg)](https://github.com/WonderfulClaire/BLM-Multimodal-Audit/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)](.github/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-00b7c7.svg)](LICENSE)

| ① Data Curation | ② Visual Representation | ③ Policy Learning |
| :--- | :--- | :--- |
| Fine-grained annotation, region grounding, reviewed hard negatives | Dynamic resolution, window attention, multi-GPU contrastive learning | Structured generation, GRPO, independent evaluation, error feedback |

## Quickstart

Python 3.12; verifies core training paths locally with no external model downloads:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
OMP_NUM_THREADS=1 python -m pytest tests -q
python -m scripts.run_visual_pretrain_demo
python -m scripts.run_grpo_demo
```

Demo images are programmatically rendered, with boxes and attributes derived from the renderer; labeling red shapes as "risk" is purely an integration-test convention. Outputs are written to `runs/` with losses, trajectories, reward decompositions, failure queues, and checkpoints.

## Core Capabilities

Connects data production, visual pretraining, post-training, evaluation, and error feedback for image and video auditing, with standalone verification entry points for each module:

| Objective | Implementation | Verification |
|---|---|---|
| Preserve fine detail within visual token budgets | Smart Resize, true window partitioning, global attention layers, 2D Q/K RoPE | Dimension constraints, RoPE norm preservation, forward-pass checks |
| Expand contrastive negative pools across GPUs | Uneven-batch bidirectional ring feature sync, differentiable backward gather, symmetric CLIP | 3/4-process & empty-rank checks matching centralized gradients |
| Discriminate fine-grained local detail | Caption → referring expression → bounding boxes → reviewed hard negatives; global/region/hard-negative losses | Training on rendered images; invalid-box & false-negative rejection tests |
| Retain temporal coverage under video budgets | Coverage + change-based frame sampling, segmented masks, local/global temporal attention, binpacking | Frame budget, cross-video & padding isolation tests |
| Improve auditing policy from feedback | Autoregressive sampling, decomposable rewards, GRPO, frozen reference policy, failure queue, teacher review gate | Per-item reward recomputation, optimizer update & checkpoint tests |

### Learning-Signal Data Flywheel

Implemented as a standalone `data_flywheel/` package covering error-budgeted sampling, audit-rationale preference pairs, targeted teacher requests, content-hash-bound reviews, cross-modal leakage prevention, replay mixing, and independent release gates. It also ingests real GRPO trajectories from `5G-Diagnostic-Agent` to route mastered, consistently failing, learnable, and reward-only-variance groups separately.

[Data flywheel design & usage](docs/DATA_FLYWHEEL.md)

## Data Pipeline & Training

```bash
python -m scripts.make_fixture runs/fixtures
python -m visual_pretrain.pipeline runs/fixtures/raw.jsonl --output runs/fixtures/train.jsonl
python -m visual_pretrain.train_manifest runs/fixtures/train.jsonl --output runs/visual --steps 10
python -m grpo_post_training.train runs/fixtures/audit.jsonl --output runs/grpo --steps 6
```

`pipeline` supports cached outputs as well as Qwen2.5-VL, spaCy, and YOLO-World backends (`requirements-models.txt`, weights supplied by user via `--caption-model`, `--spacy-model`, `--yolo-weights`). Hard negatives require explicit review or a verifier; missing models or detections raise errors rather than fabricating placeholder boxes.

The error-feedback entry point `grpo_post_training.flywheel` enforces candidate provenance, independent review decisions, and an exclusion list of evaluation IDs; passing review does not by itself prove real-world accuracy gains.

## Multi-GPU Image Training

```bash
python -m torch.distributed.run --master_addr=127.0.0.1 --master_port=29618 --nproc_per_node=2 -m visual_pretrain.train_distributed runs/fixtures/train.jsonl --output runs/ddp-visual --backend nccl --steps 10 --verify-central
```

Shards by image with unequal image and region counts across ranks. Global image and region negative pools sync separately and normalize by global counts; local hard negatives adjust DDP averaging weights accordingly. `--verify-central` compares step-0 gradients against a centralized reference (use `--backend gloo` on CPU). This verifies numerical correctness, not production throughput or business accuracy.

## Experiments & Verification

| Report | Scope |
| :--- | :--- |
| [Real VLM Experiments](reports/vlm/20260915/REPORT.md) | GPU training, checkpoint reload evaluation, SFT / GRPO runs, and recorded failure cases |
| [4-GPU NCCL Experiments](reports/distributed/20260915/REPORT.md) | Uneven batches, empty ranks, centralized gradient parity (`~1.11e-16` FP64), and per-call communication timings |
| [Validation Record](reports/validation.md) · [Experiment Protocol](docs/EXPERIMENT_PROTOCOL.md) | Verification scope, experimental conditions, and audit procedures |
| [Reward Quality Audit](docs/REWARD_AUDIT.md) | Pairwise ranking inversions and high-reward failures under an independent evaluator |

### Multimodal Training

Provides both compact dual-tower / three-token test trainers and real Qwen2.5-VL image-conditioned LoRA SFT/GRPO trainers. GPU runs in [reports/vlm/20260915/REPORT.md](reports/vlm/20260915/REPORT.md) explicitly retain failed 24-step SFT/GRPO runs alongside 96-step coverage controls and layout checks. Synthetic rule improvements do not imply real-world moderation performance.

See [VLM Training Guide](docs/VLM_TRAINING.md) and [Training Dashboard](docs/TRAINING_DASHBOARD.md) (`requirements-monitoring.txt`, `scripts/export_tensorboard.py`). Note: 2D visual RoPE is implemented in the compact model, not full temporal/height/width MRoPE; large-scale multi-node streaming and joint video training remain unverified.

### Distributed Training & Communication

[4-GPU NCCL Report](reports/distributed/20260915/REPORT.md) verifies exact DDP gradient alignment against centralized CLIP objectives under uneven batches and empty ranks, and compares backward `ReduceScatter` vs. `AllReduce` and native differentiable `AllGather` timings separately from end-to-end training claims.

### Reward Quality Audit

GRPO reward is treated strictly as an optimization proxy, not ground truth. An independent pairwise audit reports ranking inversions and top-reward failures; see [docs/REWARD_AUDIT.md](docs/REWARD_AUDIT.md).

No proprietary data, internal models, or personal materials are included in this repository.

## Attribution & License

This repository builds on standard CLIP, GRPO, window-attention, and rotary-embedding techniques to implement data validation, training pipelines, and test harnesses for auditing tasks; method names do not claim algorithmic novelty. Code is licensed under [MIT](LICENSE); optional third-party models and backends remain governed by their own licenses (including Ultralytics licensing terms for YOLO-World).
