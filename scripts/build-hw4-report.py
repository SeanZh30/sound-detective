"""Generate the five-page report from actual experiment artifacts."""
import json
from pathlib import Path
from datetime import datetime, timezone
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'training/hw4';R=HERE/'results'
m=json.loads((R/'dashboard.json').read_text())
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='Body2',fontName='Helvetica',fontSize=9.3,leading=13.3,spaceAfter=8,textColor=colors.HexColor('#243e36')))
styles.add(ParagraphStyle(name='Title2',fontName='Helvetica-Bold',fontSize=23,leading=26,spaceAfter=12,textColor=colors.HexColor('#173f35')))
styles.add(ParagraphStyle(name='Section2',fontName='Helvetica-Bold',fontSize=13,leading=16,spaceBefore=11,spaceAfter=9,textColor=colors.HexColor('#173f35')))
styles.add(ParagraphStyle(name='Caption2',fontName='Helvetica',fontSize=8,leading=10,spaceAfter=8,textColor=colors.HexColor('#65766a')))
story=[]
def p(text):story.append(Paragraph(text,styles['Body2']))
def h(text):story.append(Paragraph(text,styles['Section2']))
def fig(path,width,height,caption):
    story.append(Image(str(path),width=width,height=height,kind='proportional'));story.append(Paragraph(caption,styles['Caption2']))
def table(rows,widths):
    data=[[Paragraph(str(c),styles['Caption2']) for c in row] for row in rows]
    t=Table(data,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6eddf')),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#cdd7c8')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)]));story.append(t);story.append(Spacer(1,8))
def page():story.append(PageBreak())
def footer(canvas,doc):
    canvas.saveState();canvas.setStrokeColor(colors.HexColor('#cdd7c8'));canvas.line(45,39,567,39);canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#65766a'));canvas.drawString(45,26,'SOUND DETECTIVE | DS7400 Final Homework | December 11, 2026');canvas.drawRightString(567,26,f'{doc.page} / 5');canvas.restoreState()

opt=HERE/'optimized'
final=m['models']['transfer'];fixed=m['models']['fixed'];linear=m['models']['transfer_linear']
runs=[json.loads((opt/f'results/transfer-fold{i}.json').read_text()) for i in range(1,11)]
import numpy as np
acc=lambda v:f"{v['accuracy_mean']*100:.2f}%"
delta=100*(final['accuracy_mean']-fixed['accuracy_mean'])
linear_delta=100*(final['accuracy_mean']-linear['accuracy_mean'])
wins=m['paired']['fixed']['wins']
extraction=json.loads((opt/'results/extraction.json').read_text())
selected_epochs=[r['best_epoch'] for r in runs]

story.append(Paragraph('Sound Detective: Regularized Transfer<br/>Learning for Urban Audio Classification',styles['Title2']))
p('<b>Sean Zhang | DS7400 Deep Learning | Final Homework</b>')
h('Abstract')
p(f'Sound Detective integrates audio upload, playback, neural classification and interpretable evaluation into a working local application. An initial residual gMLP trained on summary statistics overfit and achieved only 58.51% mean accuracy. A follow-up replaces those statistics with frozen AudioSet-pretrained Cnn6 embeddings, reduces the gMLP head, and selects stronger regularization within each outer validation fold. It achieves {acc(final)} mean accuracy and {final["f1_mean"]:.4f} macro F1, compared with {acc(fixed)} and {fixed["f1_mean"]:.4f} for HW3 fixed fusion. A linear transfer control reaches {acc(linear)}. All experiments use the same source-purged ten-fold UrbanSound8K partitions. The original negative result is retained, and external-pretraining advantages and limitations are explicitly reported.')
h('1. Problem and semester progression')
p('The task is to identify ten urban sound categories, including dog bark, siren, drilling and engine idling, while making model behavior accessible to users. The application is an educational exploration tool, not a safety-critical monitor. HW1 established playback, waveform exploration and annotations; HW2 added six-class ESC-50 classification; HW3 evaluated global/local fusion on 8,732 UrbanSound8K clips. Before HW4, those ten-class models were experimental artifacts rather than live application models. HW2 and UrbanSound8K percentages cannot be compared directly because the datasets and label sets differ.')
p('HW4 first connected the ten-class task to the interface and evaluated a 62,214-parameter gMLP on global and temporal statistics. Its selected checkpoints were at epochs 1–5; later training loss fell while validation loss increased. The optimization follow-up therefore targets representation quality and generalization, rather than simply training that model longer. It preserves the failed experiment and adds a same-encoder linear control.')
h('2. Application design and workflow')
p('Users upload a WAV or select a held-out recording, listen, and request a comparison. FastAPI validates the audio and runs the global MLP, HW3 fixed fusion and optimized transfer gMLP. The React interface shows all ten class scores, waveform peaks, ground-truth agreement for known examples and inference latency. Predictions can be exported as JSON. An evidence view reports all seven evaluated systems, fold scores and class recall. Historical HW2 and HW3 views remain available.')
fig(R/'interface.png',500,170,'Figure 1. The prediction studio supports both uploaded audio and original held-out dataset examples.')
page()
h('3. Architectures and optimization strategy')
p('HW3 uses 22.05 kHz mono audio padded/cropped to five seconds; log-Mel and MFCC means/standard deviations yield 168 global and 672 ordered local features. Its global MLP, concatenation, fixed fusion and scalar gating results are retained. The initial HW4 gMLP projects five 168-dimensional tokens to width 64, uses two residual blocks, and averages tokens before classification. This compresses the signal heavily and provided weak generalization in the initial run.')
p('The optimized model uses the original AudioSet-pretrained PANNs Cnn6 [2], not the HW2 six-class fine-tuned weights. Every encoder parameter and BatchNorm statistic is frozen. Mono 32 kHz audio, cropped/padded to five seconds, passes through four convolution blocks. Frequency averaging produces a 512-channel temporal sequence. Global and four ordered max-plus-mean pools each pass through the pretrained fc1 layer, giving five 512-dimensional tokens. Each clip is encoded independently without UrbanSound8K labels or fitted statistics.')
p(f'The trainable head preserves a direct 512→10 global linear path. A shared 512→32 projection and one residual gMLP block produce a correction, scaled by 0.25 and added to the global logits. The correction output layer starts at zero. The spatial gating unit [1] uses normalized token mixing and multiplication, without a sigmoid router. There are {final["parameters"]:,} trainable parameters plus {extraction["encoder_parameters"]:,} frozen encoder parameters. The linear control uses only the global embedding and has {linear["parameters"]:,} trainable parameters.')
table([['Candidate','Dropout / LR / weight decay / label smoothing'],['gMLP regularized','0.5 / 0.0005 / 0.05 / 0.05'],['gMLP strong','0.7 / 0.0003 / 0.1 / 0.1'],['Linear control','0.5 / 0.001 / 0.01 / 0.05']],[135,375])
p('All candidates use AdamW, batch 128, gradient-norm clipping 5 and 60 epochs. For each outer fold, the epoch and one of the two gMLP settings are selected solely by that fold\'s validation cross-entropy. The separately trained linear control is not part of gMLP selection. Both gMLP candidate histories are retained. There is no global hyperparameter selection across folds, since a validation recording in one outer fold can be a test recording in another. Choices are saved before test tensors are constructed.')
h('4. Data and evaluation protocol')
p('Each of the ten official UrbanSound8K folds [3] is tested once. The cyclic next fold supplies validation; the other eight supply training. The exact HW3 source-purge function removes test sources from validation and test/retained-validation sources from training. Its audit found five sources crossing official folds, affecting 152 clips. Scaling is fitted only on the retained training partition. Test filenames, labels and partition counts match HW3 exactly; every system makes 8,732 unique out-of-fold predictions.')
p('Accuracy is the share of correct predictions; macro F1 averages class-level F1 equally; recall measures the fraction of each class correctly recognized. One seed (7400 plus test fold) is used per fold. Fold sample SD is descriptive, not a confidence interval. This is an exploratory follow-up on a previously inspected benchmark. External pretraining-content overlap has not been audited; source isolation covers the supervised UrbanSound8K splits, not AudioSet.')
page()
h('5. Results and controlled interpretation')
rows=[['System','Accuracy ± fold SD','Macro F1','Trainable params']]
labels={'baseline':'Global MLP','concat':'Concatenation','fixed':'Fixed fusion','gated':'Scalar gate','gmlp':'Initial gMLP','transfer_linear':'Transfer linear','transfer':'Transfer gMLP'}
for k,label in labels.items():
 v=m['models'][k];rows.append([label,f"{100*v['accuracy_mean']:.2f}% ± {100*v['accuracy_sd']:.2f}",f"{v['f1_mean']:.4f}",f"{v['parameters']:,}"])
table(rows,[135,145,95,135])
p(f'Transfer gMLP changes mean accuracy by {delta:+.2f} percentage points relative to fixed fusion and wins {wins}/10 paired folds. Its macro F1 changes by {final["f1_mean"]-fixed["f1_mean"]:+.4f}. Relative to the same-encoder linear control, its accuracy changes by {linear_delta:+.2f} points. The linear control is essential: pretraining and richer features changed alongside the head, so a gain over HW3 cannot be credited to gMLP alone. Optimizer, regularization and budgets also differ from HW3, which used SGD for 80 epochs.')
fig(R/'comparison.png',500,175,'Figure 2. Seven systems evaluated on identical outer test partitions; bars show mean accuracy and sample fold SD.')
fig(R/'learning-curves.png',500,145,'Figure 3. Training and validation curves for the selected gMLP configuration in each outer fold, averaged across folds.')
p(f'Selected optimized epochs range from {min(selected_epochs)} to {max(selected_epochs)}. Mean selected training accuracy is {100*np.mean([r["metrics"]["train"]["accuracy"] for r in runs]):.2f}% and validation accuracy is {100*np.mean([r["metrics"]["validation"]["accuracy"] for r in runs]):.2f}%. All 30 candidate training runs are retained in validation histories; all ten final and ten linear-control test evaluations are reported. Frozen feature extraction took {extraction["seconds"]:.0f} seconds locally on {extraction["device"].upper()}, excluding initial dataset preparation.')
page()
h('6. Qualitative results and failure analysis')
examples=json.loads((R/'examples.json').read_text())
rows=[['Held-out fold-1 recording','Truth → optimized prediction','Top score']]
chosen=[next(e for e in examples if e['actual']==3 and e['case']=='success')]
chosen+=([e for e in examples if e['case']=='failure'])[:2]
for x in chosen:
 rows.append([x['filename'],f"{x['label']} → {m['classes'][x['predicted']]['label']}",f"{max(x['probabilities'])*100:.1f}%"])
table(rows,[180,240,90])
p('The application selects examples deterministically by filename order, one success and one failure per class where available. They are illustrative, not a separate unbiased benchmark. Users can listen and compare all three live model outputs. Serving checkpoints always hold out fold 1; they are not chosen by the best test score. Cross-validation checkpoints are not averaged for demo inference because most saw the demo recordings during training.')
fig(R/'confusion.png',430,265,'Figure 4. Optimized-model out-of-fold confusion matrix. Counts are printed; colors are normalized by true class.')
p(m['failure_analysis'].replace('→','to'))
p('Softmax scores remain uncalibrated, and arbitrary sounds outside the ten classes must still receive a label. Waveforms show signal structure but do not explain causal model decisions. Different microphones, overlapping events, background noise and very short recordings remain sources of error. Stronger benchmark performance does not establish reliability on those shifts.')
h('Usability and validation')
p('The interface accepts mono/stereo WAVs at 8–192 kHz, 0.02–10 seconds and at most 5 MB. The first five seconds are used; shorter audio is padded. Invalid, silent, nonfinite and oversized input is rejected. Changing input clears old results and prevents stale responses from replacing new ones. The layout supports keyboard interaction and mobile screens. Transfer latency includes the encoder and head; reference latency covers its head, with statistical feature extraction reported separately. Automated checks include saved-prediction parity, validation-choice integrity, real upload/sample inference, JSON export and mobile overflow.')
page()
h('7. Reflection, limitations and reproducibility')
p('The initial failure motivated improving feature representation rather than relying on a richer gate over the same compressed statistics. The follow-up improves the representation and reduces the trainable head, while preserving a direct global path. Its two regularization settings are selected locally by validation loss, and the same-encoder linear baseline tests how much the extra head contributes. Failed and successful experiments are both retained rather than rewriting the project history.')
p('The main limitations are one initialization per fold, overlapping training partitions, previously observed benchmark results, fixed-duration padding, uncalibrated scores and external pretraining without a content-overlap audit. Any advantage over HW3 is a complete-system result, not an architecture-only claim. The course syllabus has not been checked to establish whether gMLP was covered in class.')
p('With another month, the priority would be an external dataset and multiple-seed evaluation, followed by a capacity/optimizer-matched ablation of the residual head, valid-duration temporal pooling, and validation-only calibration or unknown-class rejection. Fine-tuning the encoder would be considered only with a separate controlled experiment and sufficient validation evidence.')
p('The repository includes source, the attributed pretrained encoder, all selected heads, both experimental configurations, training histories, per-recording predictions, figures and installation commands. StandardScaler state and feature version are stored with each checkpoint. Install Python and frontend dependencies, start FastAPI and Vite, then open #hw4. Uploaded WAV inference works without downloading the training data. Original UrbanSound8K audio is needed only for built-in examples or retraining; retain its attribution and license. Reproduction uses training.hw4.optimized.prepare, training.hw4.optimized.train and training.hw4.analyze. The initial experiment is reproducible separately.')
h('8. AI assistance disclosure')
session_path=opt/'session.json'
start=datetime.fromtimestamp((opt/'config.json').stat().st_mtime,timezone.utc)
now=datetime.now(timezone.utc)
previous=json.loads((HERE/'session.json').read_text())['elapsed_wall_hours']
current=round((now-start).total_seconds()/3600,2)
session={'started_at':start.isoformat(),'last_artifact_build_at':now.isoformat(),'elapsed_wall_hours':current,'initial_report_recorded_wall_hours':previous,'prior_ai_hours':'Not supplied by the author.'}
session_path.write_text(json.dumps(session,indent=2)+'\n')
p('OpenAI Codex (GPT-6) assisted with repository inspection, architecture design, coding, training execution, metrics analysis, API/UI development, testing, documentation, report generation and demo scripting. The user supplied the HW3 branch, requested completion in Chinese, then explicitly requested optimization beyond fixed fusion. The assistant diagnosed the initial overfitting, used the existing attributed pretrained checkpoint, implemented a bounded validation-selected follow-up and checked actual outputs. The demo uses synthetic narration. No experiment metric is invented; the initial negative run remains available.')
p(f'The initial report recorded approximately {previous:.2f} hours of automated elapsed work; this optimization session records approximately {current:.2f} hours at report generation. These are elapsed automation measurements, not the student\'s active interaction time, and omit later artifact work. Earlier HW1–HW3 AI hours and additional personal interaction time must be supplied or verified by the author before submission. The author remains responsible for understanding and explaining the code.')
h('References and attribution')
p('[1] H. Liu, Z. Dai, D. R. So and Q. V. Le. Pay Attention to MLPs. NeurIPS, 2021. https://arxiv.org/abs/2105.08050.<br/>[2] Q. Kong et al. PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. IEEE/ACM TASLP, 2020. https://arxiv.org/abs/1912.10211. Checkpoint: https://zenodo.org/records/3987831, CC BY 4.0; code MIT. Frozen feature extraction was adapted; encoder weights unchanged.<br/>[3] J. Salamon, C. Jacoby and J. P. Bello. A Dataset and Taxonomy for Urban Sound Research. ACM Multimedia, 2014. https://zenodo.org/records/1203745.<br/>[4] Sound Detective source and recorded HW2/HW3 experiments. https://github.com/SeanZh30/sound-detective.')
SimpleDocTemplate(str(HERE/'report.pdf'),pagesize=(612,792),rightMargin=45,leftMargin=45,topMargin=40,bottomMargin=52,title='Sound Detective - HW4 Optimized Final Report',author='Sean Zhang').build(story,onFirstPage=footer,onLaterPages=footer)
print('Created',HERE/'report.pdf')
