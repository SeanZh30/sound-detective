"""Generate narration using the completed optimized experiment, not guesses."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'training/hw4'
m=json.loads((HERE/'results/dashboard.json').read_text())
f=m['models']['transfer'];b=m['models']['fixed'];linear=m['models']['transfer_linear']
examples=json.loads((HERE/'results/examples.json').read_text())
failures=[x for x in examples if x['case']=='failure']
failure=next((x for x in failures if x['actual']==7),failures[0])
delta=(f['accuracy_mean']-b['accuracy_mean'])*100
text=f'''SOUND DETECTIVE — OPTIMIZED HW4 DEMO
Target duration: 4 minutes 30 seconds. Narration is synthetic (macOS Samantha).

1. INTRODUCTION
Welcome to Sound Detective, a deep learning application for exploring urban sounds. The task is to identify ten environmental categories, including dog bark, siren, drilling and engine idling. The final project connects the earlier audio interface with the ten-class UrbanSound experiment. The initial gated MLP reached only 58.51 percent accuracy and showed substantial overfitting. This follow-up improves the audio representation and regularizes a smaller classification head. We will inspect the complete user workflow, compare the optimized model with two references, examine the ten-fold evaluation, and discuss both the improvement and the limitations. The original unsuccessful experiment remains in the repository.

2. INPUT TO OUTPUT
The studio accepts a WAV upload or a held-out dataset example. Here I select a dog-bark recording from official fold one. The player lets the user listen before running inference. Compare models sends the actual waveform to the Python backend. All three models analyze the same recording: the original global MLP, fixed fusion, and the optimized transfer gated MLP. Each card displays all ten class scores and agreement with the known label. The optimized model includes a frozen audio encoder, so its displayed latency includes both that encoder and the classification head. These scores are uncalibrated softmax outputs, not guarantees of correctness.

3. INTERACTION AND RELIABILITY
Users can upload their own audio without changing source code. Here the same recording is passed through the upload workflow. Uploaded files are not retained as project data and are not included in evaluation scores. The waveform supports inspection, and export downloads the actual predictions as JSON. Inputs are limited to short mono or stereo WAV files up to five megabytes. The models use the first five seconds and pad shorter clips. Invalid or silent audio produces an understandable error. Changing the input clears previous predictions and discards stale responses. The interface also adapts to smaller screens, while the evidence view keeps full experimental results available.

4. MODEL AND EXPERIMENT
The optimized system uses the original AudioSet-pretrained PANNs Cnn6, with its parameters and normalization statistics frozen. It creates five embeddings: one global and four temporal summaries, each with five hundred twelve features. A small residual gated MLP has width thirty-two and one block. Its output is a correction to a direct global linear classifier. Stronger dropout, weight decay and label smoothing control overfitting. Within each outer fold, two predefined settings and their checkpoints are selected only by that fold's validation loss. A separate linear head uses the same pretrained encoder as a control. This distinction helps separate the benefit of better representations from the benefit of the gated head.

5. RESULTS AND FAILURE
All eight thousand seven hundred thirty-two recordings receive an out-of-fold prediction. The ten official test folds and source-purged training partitions match homework three. The optimized model reaches {f['accuracy_mean']*100:.2f} percent mean accuracy, compared with {b['accuracy_mean']*100:.2f} percent for fixed fusion: a change of {delta:+.2f} percentage points. Macro F1 is {f['f1_mean']:.4f}. The same-encoder linear control reaches {linear['accuracy_mean']*100:.2f} percent, so not every improvement can be credited to gating. Here a held-out {failure['label']} example demonstrates a remaining error. Inspecting failures and disagreements remains necessary even when the average score improves. Unknown sound categories are still forced into one of the ten known labels.

6. REFLECTION AND REPRODUCTION
The main lesson is that generalization depends on representation quality and regularization, not simply on adding network complexity. The first experiment's failure is retained, while the new experiment uses a bounded validation-only selection procedure within each outer fold. However, this is an exploratory follow-up on a previously inspected benchmark. External pretraining differs from the old baseline, and possible content overlap between AudioSet and UrbanSound has not been audited. Multiple seeds and an external test dataset would strengthen the conclusions. The repository includes encoder attribution, selected weights, candidate histories, predictions, tests and reproduction instructions. The updated five-page report explains the full progression and AI assistance. This demonstration uses synthetic narration.
'''
(HERE/'demo-script.txt').write_text(text)
print('Updated narration with measured metrics')
