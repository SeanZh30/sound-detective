"""Refresh the submission overview from the completed experiment summaries."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'training/hw4'
m=json.loads((HERE/'results/dashboard.json').read_text())
f=m['models']['transfer'];fixed=m['models']['fixed'];linear=m['models']['transfer_linear']
delta=100*(f['accuracy_mean']-fixed['accuracy_mean'])
labels={'baseline':'Global MLP','concat':'Concatenation','fixed':'Fixed fusion','gated':'Scalar gate','gmlp':'Initial gMLP','transfer_linear':'Transfer linear control','transfer':'Optimized transfer gMLP'}
table='| Model | Mean accuracy ± fold SD | Mean macro F1 | Trainable parameters |\n|---|---:|---:|---:|\n'
for k,label in labels.items():
 v=m['models'][k];table+=f"| {label} | {100*v['accuracy_mean']:.2f}% ± {100*v['accuracy_sd']:.2f} | {v['f1_mean']:.4f} | {v['parameters']:,} |\n"
intro=f'''# HW4: Optimized Sound Detective

The final application compares the global MLP, HW3 fixed fusion and the optimized **frozen PANNs Cnn6 + regularized residual gMLP** on real uploaded or held-out audio. All seven evaluated systems remain visible in the evidence dashboard.

## Final measured results

{table}
The optimized model changes accuracy by **{delta:+.2f} percentage points** against fixed fusion and wins **{m['paired']['fixed']['wins']}/10 folds**. Its macro F1 is **{f['f1_mean']:.4f}**. The same-encoder linear control reaches **{100*linear['accuracy_mean']:.2f}%**, so gains over HW3 must not be attributed entirely to gMLP. Both transfer systems also use {f['frozen_encoder_parameters']:,} frozen encoder parameters, additional to the trainable counts above.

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

'''
p=HERE/'README.md';old=p.read_text()
marker='## Initial experiment documentation (historical, retained)\n\n'
if marker in old:old=old.split(marker,1)[1]
p.write_text(intro+old)
p=ROOT/'README.md';old=p.read_text();rest=old[old.index('# HW3: Temporal feature gating on UrbanSound8K'):]
header=f'''# Sound Detective — HW4 Optimized Final Application

A ten-class urban-sound application with WAV upload, held-out examples, live model comparison, waveform inspection, score visualization, JSON export and a ten-fold evidence dashboard.

**Start here:** [HW4 results and reproduction](training/hw4/README.md) · [Five-page report](training/hw4/report.pdf) · [Optimization protocol](training/hw4/optimized/README.md) · [Demo script](training/hw4/demo-script.txt)

The optimized transfer gMLP scores **{100*f['accuracy_mean']:.2f}%** mean accuracy versus **{100*fixed['accuracy_mean']:.2f}%** for HW3 fixed fusion (**{delta:+.2f} points**). Macro F1 is **{f['f1_mean']:.4f}**. The initial failed 58.51% experiment and a same-encoder linear control are retained. Improvements involve external pretraining and representation changes, not architecture alone.

## Quick start (Python 3.11; Node >=22.12)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm --prefix frontend ci
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In a second terminal run `npm --prefix frontend run dev`, then open **http://127.0.0.1:5173/#hw4**. Keep both servers running. Encoder and head weights are included; you can upload a WAV without downloading training data. For built-in examples, run `python -m training.hw3.prepare` once (approximately 6 GB download plus extraction space). Uninstalled examples are disabled. See [encoder licensing and attribution](training/hw4/optimized/ATTRIBUTION.md).

For alternate backend ports set `SOUND_API_URL`, e.g. `SOUND_API_URL=http://127.0.0.1:8001 npm --prefix frontend run dev -- --port 5174`. This also applies to Vite preview. Earlier interfaces remain at `#hw2` and `#hw3`.

Verify with `python -m pytest -q`, `npm --prefix frontend test`, and `npm --prefix frontend run build`. Optional report/video dependencies are in `training/hw4/requirements-artifacts.txt`; they are unnecessary for inference.

---

'''
p.write_text(header+rest)
print('Updated README summaries from measured results')
