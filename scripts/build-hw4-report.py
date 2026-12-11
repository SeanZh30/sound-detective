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

story.append(Paragraph('Sound Detective: From Audio Prototypes<br/>to an Evaluated Learning Application',styles['Title2']))
p('<b>Sean Zhang | DS7400 Deep Learning | Final Homework</b>')
h('Abstract')
p('Sound Detective combines an interactive audio interface with reproducible environmental-sound classification. The final application integrates ten-class UrbanSound8K inference, held-out examples, three-model comparison, waveform visualization and downloadable predictions. A new residual gMLP adapts multiplicative token mixing to global and temporal summary features. Under the same source-isolated ten-fold protocol used in HW3, it achieves 58.51% mean accuracy and 0.5845 macro F1. It does not improve on fixed fusion (63.81%, 0.6511), so the stronger reference remains available. The contribution is a complete application and an interpretable negative experiment, rather than a claim of state-of-the-art performance.')
h('1. Problem, motivation and semester progression')
p('Environmental recordings contain useful cues about activities and surroundings, but listening alone does not reveal which cues a classifier uses or when it is unreliable. This project provides a local tool for exploring ten urban sound categories, including dog bark, siren, drilling and engine idling. The intended use is educational inspection, not safety-critical monitoring.')
p('HW1 established playback, waveform exploration and annotations. HW2 added six-class ESC-50 inference using an MLP and a fine-tuned PANNs model. HW3 moved to 8,732 UrbanSound8K recordings and compared four global/local feature architectures. Before HW4, those ten-class models were only experimental artifacts; the live application still used the six-class task. HW4 closes that integration gap and adds a new architectural experiment. HW2 and HW3 percentages are not directly comparable because their datasets and labels differ.')
h('2. Application design and workflow')
p('The React interface accepts a WAV or a labeled, held-out example. FastAPI validates and decodes the audio, extracts a shared 840-dimensional representation, and runs the global MLP, fixed-fusion model and gMLP. The interface displays all ten scores, model disagreement, waveform peaks, latency and ground-truth agreement for dataset examples. JSON export makes the result inspectable. A separate evidence view reports every model, all folds and per-class recall. Historical HW2 and HW3 views remain accessible.')
shot=R/'interface.png'
if shot.exists():fig(shot,500,180,'Figure 1. Final prediction studio. Upload and held-out-example workflows require no source-code edits.')
page()
h('3. Neural architectures and optimization')
p('All UrbanSound8K models share mono resampling to 22,050 Hz, a five-second padded/cropped waveform, FFT size 1,024, hop 256, 64 log-Mel bands and 20 MFCCs. Means and standard deviations produce 168 global features and 168 features for each of four chronological frame groups. This representation is compact but discards fine timing and phase. It also includes padded regions for short clips.')
table([['Model','Design and purpose'],['Global MLP','168 → 64 ReLU → dropout → 10; HW2 design retrained on UrbanSound8K.'],['Concatenation','All 840 features → 64 → 10; tests additional temporal features.'],['Fixed fusion','Separate global/local 64-unit branches, averaged before a ten-class head.'],['Scalar gate','Same branches, but one input-dependent sigmoid coefficient chooses their mixture.'],['HW4 residual gMLP','Five 168-dimensional tokens → shared 64-unit embedding → two residual spatial-gating blocks → normalization/mean pooling → ten-class head.']],[105,405])
p('The new design adapts the spatial gating unit from Liu et al. [1]. Within each block, LayerNorm and a 64→256 GELU projection produce two 128-channel halves. One half is normalized and mixed across five token positions by a learned 5→5 linear map. Elementwise multiplication gates the other half; a 128→64 projection and dropout precede the residual addition. Token-mixing weights start near zero with bias one. Unlike HW3, there is no saturating sigmoid router. This is an audio-feature adaptation, not a reproduction of the original vision/language experiments.')
p('The hypothesis was that residual token interactions would combine global and local evidence more effectively than a single branch-routing scalar. The model has 62,214 parameters. Its configuration was fixed before training: AdamW, learning rate 0.001, weight decay 0.01, dropout 0.25, batch size 128, gradient-norm clipping at 5, 40 epochs and seed 7400 plus test-fold index. Training used deterministic CPU operations. The selected checkpoint minimizes validation cross-entropy. No pretrained weights or external training data are used by gMLP.')
h('4. Evaluation protocol')
p('UrbanSound8K contains 8,732 clips and ten classes [2]. Each official fold is held out once; the cyclic next fold is validation and the remaining eight supply training. The HW3 audit found five Freesound source IDs crossing official folds (152 affected clips). The exact same purge function keeps test recordings intact, removes test sources from validation and removes test/retained-validation sources from training. Training, validation and test source sets are asserted disjoint. Standardization is fitted only on training data.')
p('For each model, all 8,732 clips receive exactly one out-of-fold prediction. HW4 verifies exact agreement with HW3 test filenames, labels and partition counts. Accuracy measures correct predictions; macro F1 gives each class equal importance by averaging class F1; recall identifies class-specific misses. Each fold has one seed. Fold sample standard deviation describes variation, not confidence or statistical significance, because training partitions overlap.')
p('<b>Comparison limit.</b> HW3 used SGD and 80 epochs. HW4 changes optimizer, capacity and training budget as well as architecture. These are complete-system comparisons, not isolated causal ablations. The benchmark had already been inspected during HW3, so this follow-up is exploratory rather than external confirmation. No HW4 test-driven hyperparameter search was performed.')
page()
h('5. Quantitative results')
rows=[['Model','Accuracy ± SD','Macro F1','Parameters']]
for k,label in [('baseline','Global MLP'),('concat','Concatenation'),('fixed','Fixed fusion'),('gated','Scalar gate'),('gmlp','HW4 residual gMLP')]:
    v=m['models'][k];rows.append([label,f"{100*v['accuracy_mean']:.2f}% ± {100*v['accuracy_sd']:.2f}",f"{v['f1_mean']:.4f}",f"{v['parameters']:,}"])
table(rows,[155,145,95,115])
p('The residual gMLP improves mean accuracy over the small global MLP by 0.65 percentage points (seven of ten folds), but its macro F1 is lower by 0.0050. It trails fixed fusion by 5.30 points and the scalar gate by 3.29 points, beating each in only one fold. The hypothesis that richer token gating would improve this system is not supported. Fixed fusion remains the strongest observed option and is exposed alongside gMLP in the application.')
fig(R/'comparison.png',500,205,'Figure 2. Mean test accuracy with sample SD across the ten folds. The negative HW4 result is retained.')
fig(R/'learning-curves.png',500,175,'Figure 3. gMLP training and validation curves averaged over ten runs; all 40 epochs are retained.')
p('Selected checkpoints occur at epochs 1–5. Their mean training accuracy is 77.45%, versus 60.82% validation accuracy. By epoch 40, mean training loss is 0.021 while validation loss is 2.940. This pattern supports substantial overfitting under the chosen configuration; more training alone does not solve generalization. Ten-fold training took about 166 seconds locally, excluding feature extraction. Historical HW3 timing used concurrent workers and is not a controlled speed benchmark.')
page()
h('6. Qualitative examples and failure analysis')
examples=json.loads((R/'examples.json').read_text())
rows=[['Held-out fold-1 recording','Truth → gMLP prediction','Top score']]
for actual,correct in [(3,True),(7,False),(0,False)]:
    x=next(e for e in examples if e['actual']==actual and (e['case']=='success')==correct)
    labels=[c['label'] for c in m['classes']]
    rows.append([x['filename'],f"{x['label']} → {labels[x['predicted']]}",f"{max(x['probabilities'])*100:.1f}%"])
table(rows,[180,240,90])
p('Examples are selected deterministically by filename order: one success and one failure per class where available, rather than choosing high-confidence successes. Users can listen and compare all three predictions. The demo checkpoints always hold out fold 1; they were not selected by the best test score. Cross-validation checkpoints are not averaged for demo inference, because most would have trained on the demo samples.')
fig(R/'confusion.png',430,265,'Figure 4. gMLP out-of-fold confusion matrix. Cell counts are shown; color is normalized within each true class.')
p(m['failure_analysis'].replace('→','to'))
p('The successful dog-bark example demonstrates a recognizable class cue; the failure examples show that an apparently decisive label is not a guarantee. The evidence dashboard makes class recall visible, while live predictions show the full score distribution. These are descriptive outputs, not explanations of causal audio regions. A waveform is a signal display, not an attribution map.')
h('Usability and input limitations')
p('The uploader accepts mono/stereo WAVs at 8–192 kHz, 0.02–10 seconds and at most 5 MB. Audio beyond five seconds is explicitly cropped. Malformed, silent, nonfinite or oversized inputs return readable errors. Predictions are invalidated when the input changes. Uploads stay in memory; sample paths are allowlisted. The interface supports keyboard controls, native audio playback and narrow mobile layouts. This is a local application, without production authentication or public-hosting hardening.')
page()
h('7. Discussion, reproducibility and next steps')
p('The semester progression showed that application quality and predictive quality are different dimensions. HW3 fixed fusion improved over the small global MLP, while the scalar gate underperformed the fixed mixture. HW4 successfully integrated the larger task into a usable application, but its new architecture failed to beat that stronger reference. Retaining the reference and exposing disagreement is more useful than presenting the newest model as automatically best.')
p('Plausible explanations include excessive fitting capacity, shared projection of heterogeneous global/local tokens, loss of positional distinctions through mean pooling, and insufficient information in summary statistics. The curves provide evidence for overfitting, but no ablation identifies its cause. Limitations also include one seed per fold, overlapping training sets, fixed-duration padding, class imbalance, closed-set predictions and uncalibrated scores. Course coverage of gMLP has not been verified against a syllabus.')
p('With another month, the highest-priority improvement would be a validation-only comparison using full time-frequency features and a compact pretrained audio encoder, with several seeds and capacity/optimizer-matched controls. Valid-duration segmentation and audio augmentation should be tested separately. Calibration and an unknown-sound rejection rule would then be assessed on distinct validation data, followed by a genuinely external test set.')
h('Reproduction and verification')
p('The repository includes application source, all selected checkpoints, fixed configuration, epoch histories, per-recording predictions, figures and setup instructions. Install Python requirements and frontend dependencies, run FastAPI and Vite, then open #hw4. Uploaded audio works without the training dataset. Download the original UrbanSound8K archive only for built-in examples or retraining; preserve its license and attribution. Reproduction commands are in training/hw4/README.md. StandardScaler state and feature version are stored with every checkpoint.')
p('Validation completed: 25 Python tests (including input rejection, source/test integrity, model gradients and checkpoint-to-prediction parity); 20 frontend tests (including stale-response rejection); production frontend build; live-browser checks for successful and failed examples, upload, export, evidence and mobile overflow. These checks verify implementation behavior, not real-world model reliability.')
h('8. AI assistance disclosure')
session_path=HERE/'session.json'
if session_path.exists():session=json.loads(session_path.read_text())
else:session={'started_at':datetime.fromtimestamp((HERE/'config.json').stat().st_mtime,timezone.utc).isoformat()}
session['last_artifact_build_at']=datetime.now(timezone.utc).isoformat()
session['elapsed_wall_hours']=round((datetime.now(timezone.utc)-datetime.fromisoformat(session['started_at'])).total_seconds()/3600,2)
session['prior_ai_hours']='Not supplied by the author; cannot be inferred from repository history.'
session_path.write_text(json.dumps(session,indent=2)+'\n')
p('OpenAI Codex (GPT-6) assisted with repository inspection, gMLP design and implementation, training execution, metrics analysis, API/UI development, tests, documentation, report generation and demo scripting. The user requested assistance in Chinese and supplied the existing HW3 branch. The assistant iterated using actual training results, test outputs and browser observations. The demo uses synthetic narration. AI did not supply fabricated experiment metrics; the unsuccessful experiment remains reported.')
p(f"This HW4 automated work session has approximately {session['elapsed_wall_hours']:.2f} hours of elapsed wall time at report generation. This is not a measurement of the student's active interaction time. Prior HW1–HW3 AI session hours and any additional personal interaction time were not available; the author must supply or verify those totals before submission. The author is responsible for understanding and explaining the submitted implementation.")
h('References')
p('[1] H. Liu, Z. Dai, D. R. So and Q. V. Le. Pay Attention to MLPs. NeurIPS, 2021. https://arxiv.org/abs/2105.08050.<br/>[2] J. Salamon, C. Jacoby and J. P. Bello. A Dataset and Taxonomy for Urban Sound Research. ACM Multimedia, 2014. Dataset: https://zenodo.org/records/1203745.<br/>[3] Sound Detective HW2/HW3 source and recorded experiments, branch codex/hw3-temporal-gating, commit 21644c8. https://github.com/SeanZh30/sound-detective.')
SimpleDocTemplate(str(HERE/'report.pdf'),pagesize=(612,792),rightMargin=45,leftMargin=45,topMargin=40,bottomMargin=52,title='Sound Detective - HW4 Final Report',author='Sean Zhang').build(story,onFirstPage=footer,onLaterPages=footer)
print('Created',HERE/'report.pdf')
