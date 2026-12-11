# HW4: Optimized Sound Detective

The final application compares the global MLP, HW3 fixed fusion and the optimized **frozen PANNs Cnn6 + regularized residual gMLP** on real uploaded or held-out audio. All seven evaluated systems remain visible in the evidence dashboard.

## Final measured results

| Model | Mean accuracy ± fold SD | Mean macro F1 | Trainable parameters |
|---|---:|---:|---:|
| Global MLP | 57.86% ± 5.71 | 0.5895 | 11,466 |
| Concatenation | 60.46% ± 4.11 | 0.6101 | 54,474 |
| Fixed fusion | 63.81% ± 5.23 | 0.6511 | 54,538 |
| Scalar gate | 61.81% ± 4.67 | 0.6249 | 54,667 |
| Initial gMLP | 58.51% ± 5.39 | 0.5845 | 62,214 |
| Transfer linear control | 80.36% ± 3.54 | 0.8096 | 5,130 |
| Optimized transfer gMLP | 80.70% ± 3.57 | 0.8098 | 28,466 |

The optimized model changes accuracy by **+16.88 percentage points** against fixed fusion and wins **10/10 folds**. Its macro F1 is **0.8098**. The same-encoder linear control reaches **80.36%**, so gains over HW3 must not be attributed entirely to gMLP. Both transfer systems also use 4,567,104 frozen encoder parameters, additional to the trainable counts above.

The initial 58.51% gMLP experiment is preserved below and in `report-initial.pdf`; its raw run files and weights were not altered. The follow-up is exploratory because earlier benchmark results were already inspected. External pretraining-content overlap has not been audited.

## Methods and reproduction

See [optimization protocol](optimized/README.md) and [encoder attribution](optimized/ATTRIBUTION.md). Each outer fold selects one of two fixed regularization settings and its checkpoint solely using that fold's validation loss. There is no global cross-fold configuration selection. The original source-isolated test partitions are reused. The original AudioSet checkpoint is used, not HW2's six-class fine-tuned model.

```bash
python -m training.hw4.optimized.prepare
python -m training.hw4.optimized.train
python -m training.hw4.analyze
python scripts/update-hw4-docs.py
python scripts/build-hw4-demo-script.py
python scripts/build-hw4-report.py
```

The frozen encoder and all selected heads are committed. Uploaded WAV inference works without the original training audio. Built-in held-out examples require the original dataset; run `python -m training.hw3.prepare` once. Follow the repository-root quick start to run FastAPI and Vite.

Current deliverables: `report.pdf` (five pages), `demo-script.txt`, and the locally generated `output/hw4/sound-detective-hw4-demo.mp4` and `output/hw4/Sound-Detective-HW4.zip`. Optional artifact dependencies and browser/video commands appear below. The student still needs to verify personal AI-use hours and actual course coverage.

---

## Initial experiment documentation (historical, retained)

# HW4: From sound experiments to a working application

The final project connects UrbanSound8K ten-class inference to a React/FastAPI application and evaluates a new residual feature-token gMLP. The original HW2 lab and HW3 research viewer remain at `#hw2` and `#hw3`; the default page and `#hw4` open the final application.

## Results, including the negative result

| Model | Mean accuracy ± sample fold SD | Mean macro F1 | Parameters |
|---|---:|---:|---:|
| Global MLP | 57.86% ± 5.71 | 0.5895 | 11,466 |
| Concatenation | 60.46% ± 4.11 | 0.6101 | 54,474 |
| Fixed fusion | **63.81% ± 5.23** | **0.6511** | 54,538 |
| Scalar gate | 61.81% ± 4.67 | 0.6249 | 54,667 |
| HW4 residual gMLP | 58.51% ± 5.39 | 0.5845 | 62,214 |

The new model improves accuracy over the small MLP by only 0.65 percentage points and slightly reduces macro F1. It is 5.30 points below fixed fusion and wins only one of ten folds against it. Fixed fusion remains the strongest observed system; the application exposes it alongside the small baseline and the experimental gMLP. No failed experiment was removed or test-driven rescue tuning performed.

## Architecture and experiment

Inspired by Liu, Dai, So and Le, *Pay Attention to MLPs*, NeurIPS 2021, https://arxiv.org/abs/2105.08050. This implementation adapts the spatial gating unit to five tokens: one global and four chronological 168-dimensional audio-statistics vectors. A shared projection maps tokens to 64 dimensions; two residual blocks use LayerNorm, a 64→256 GELU channel expansion, a split into two 128-channel halves, a learned 5→5 token projection on a normalized half, multiplicative gating, and a 128→64 projection. Final normalization, token mean pooling and a 64→10 head produce logits. There is no sigmoid gate and no attention mechanism. This is an adaptation, not a reproduction of the paper's benchmarks. Whether this architecture was covered in the course must be checked against the actual syllabus.

All ten original test folds are evaluated. Validation is the cyclic next fold; the other eight supply training. The exact HW3 source-purge function prevents overlap in Freesound source IDs. Scaling is fitted on training only. The fixed `config.json` was written before the new experiment. CPU deterministic operations, seed 7400+fold, AdamW lr 0.001, weight decay 0.01, dropout 0.25, batch 128, gradient-norm clipping 5, 40 epochs. The lowest-validation-cross-entropy checkpoint is restored before testing. No pretrained weights or external training data are used by gMLP. One seed per fold; fold SD is not a confidence interval.

HW3 models used SGD and 80 epochs. This is a **system comparison**, not a capacity/optimizer-matched architecture ablation. The benchmark had already been explored in HW3, so these are exploratory follow-up findings, not an untouched external confirmation. Shared projection across heterogeneous global/local tokens, mean pooling, limited temporal statistics, and overfitting are possible causes of the negative result; none is established causally.

## Run the final application

Follow the repository-root README. All 10 gMLP checkpoints and all prior HW3 checkpoints are committed. Inference does **not** require downloading the full dataset when uploading your own WAV.

Demo samples are not redistributed. Install the original UrbanSound8K dataset with `python -m training.hw3.prepare` to enable them. Audio is read from `data/raw/urbansound8k/UrbanSound8K/audio/fold1`. The original archive is about 6 GB; extracted data requires additional space. Preserve the archive's CC BY-NC 3.0 license and Freesound attribution. Demo metadata includes source IDs; examples are selected by sorted filename, one success and one failure per class where available. Their labels describe gMLP's fold-1 result. All three serving checkpoints hold out fold 1; never average cross-validation checkpoints for these demo samples, because other checkpoints trained on those samples.

WAV uploads: mono/stereo, 8–192 kHz, 0.02–10 seconds, ≤5 MB. Features use the first five seconds and pad shorter input. Silence, malformed audio and excessive duration/size are rejected. Scores are uncalibrated softmax values; unfamiliar sounds are forced into one of the ten classes. Uploads are processed in memory and not persisted by this service. This local homework app has no authentication or production deployment hardening.

## Reproduce the experiment

```bash
python -m training.hw3.prepare
python -m training.hw4.train
python -m training.hw4.analyze
python -m pytest -q
npm --prefix frontend test
npm --prefix frontend run build
```

Saved runs resume only when config and cache SHA-256 match. For a genuinely fresh retraining, move the existing `training/hw4/results/gmlp-fold*.json` and matching checkpoints to a backup first. Do not change a config while reusing its completed run files. The original HW3 evaluation can be reproduced with its own README commands.

`results/dashboard.json` is derived from all 50 saved runs. `verification.json` checks 8,732 unique predictions per model and exact agreement with HW3 test record order and partition counts. `examples.json` links displayed examples to actual predictions. `training.log` retains the execution log. Ten-fold gMLP training took approximately 166 seconds in this local run, excluding feature preparation; historical HW3 timings used concurrent workers and are not isolated speed comparisons.

## Submission artifacts and AI disclosure

- `report.pdf`: five-page report, generated by `scripts/build-hw4-report.py`.
- `demo-script.txt`: spoken demo script; `scripts/record-hw4-demo.py` records the real app and creates a narrated 4–5 minute MP4 under `output/hw4/`.
- `output/hw4/`: local screenshots, browser verification, generated video and submission ZIP (Git-ignored).
- AI assistance: OpenAI Codex (GPT-6) inspected the previous project, designed and implemented the new experiment, ran training/evaluation, developed the UI/API, wrote tests and documentation, and produced report/demo materials. The user requested help in Chinese and supplied the HW3 branch; the assistant iterated using test failures, browser checks and actual metrics. The negative experiment is retained. Automated checks do not substitute for the student's understanding.
- The author must verify prior AI interaction hours and course coverage; these cannot be inferred from repository history. This session's elapsed wall time is recorded in `session.json`; it is not the user's active interaction time.

### Rebuild report and demo

```bash
pip install -r training/hw4/requirements-artifacts.txt
python -m playwright install chromium
# Start both application servers first (default frontend port 5173).
python scripts/check-hw4-browser.py
python scripts/build-hw4-report.py
# macOS only: uses the installed Samantha voice and records real browser actions.
python scripts/record-hw4-demo.py
python scripts/package-hw4.py
```

Set `SOUND_APP_URL=http://127.0.0.1:5174/#hw4` for the browser scripts if using the alternate port. The video script requires the original dataset for its demonstrated held-out examples. The report can rebuild from committed results and the committed interface screenshot without raw audio. The ZIP contains tracked project files, the report and locally generated demo when present; raw data, environments and node_modules are excluded.
