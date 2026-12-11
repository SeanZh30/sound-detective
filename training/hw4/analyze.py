"""Derive dashboard, plots, paired scores and examples from all saved runs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from backend.hw4 import LABELS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'training/hw4/results'
NAMES = {'baseline':'Global MLP','concat':'Concatenation','fixed':'Fixed fusion','gated':'Scalar gate','gmlp':'Residual gMLP'}

def main():
    optimized = all((ROOT/f'training/hw4/optimized/results/transfer-fold{f}.json').exists() for f in range(1,11))
    names = dict(NAMES)
    if optimized:
        names.update({'transfer_linear':'Transfer linear', 'transfer':'Transfer gMLP'})
    final_name = 'transfer' if optimized else 'gmlp'
    models, runs = {}, {}
    for name in names:
        folder = 'hw4/optimized' if name.startswith('transfer') else 'hw4' if name == 'gmlp' else 'hw3'
        runs[name] = [json.loads((ROOT/f'training/{folder}/results/{name}-fold{fold}.json').read_text()) for fold in range(1,11)]
        acc = [r['metrics']['test']['accuracy'] for r in runs[name]]
        f1 = [r['metrics']['test']['macro_f1'] for r in runs[name]]
        models[name] = {'accuracy_mean':float(np.mean(acc)), 'accuracy_sd':float(np.std(acc,ddof=1)),
            'f1_mean':float(np.mean(f1)), 'folds':acc,'f1_folds':f1,'parameters':runs[name][0]['parameters'],
            'frozen_encoder_parameters':runs[name][0].get('frozen_encoder_parameters',0),
            'total_training_seconds':sum(r['seconds'] for r in runs[name])}
    for fold in range(10):
        reference = runs['fixed'][fold]
        final = runs[final_name][fold]
        assert reference['counts'] == final['counts']
        assert [(p['filename'],p['actual']) for p in reference['test_predictions']] == [(p['filename'],p['actual']) for p in final['test_predictions']]
    for name, model_runs in runs.items():
        all_predictions = [p for r in model_runs for p in r['test_predictions']]
        assert len(all_predictions) == len({p['filename'] for p in all_predictions}) == 8732
        for fold, run in enumerate(model_runs):
            reference = runs['fixed'][fold]
            assert run['counts'] == reference['counts']
            assert [(p['filename'],p['actual']) for p in run['test_predictions']] == [(p['filename'],p['actual']) for p in reference['test_predictions']]
    predictions = [p for r in runs[final_name] for p in r['test_predictions']]
    assert len(predictions)==8732 and len({p['filename'] for p in predictions})==8732
    cm = np.sum([r['metrics']['test']['confusion_matrix'] for r in runs[final_name]],axis=0)
    classes = [{'label':label,'recall':float(cm[i,i]/cm[i].sum()),'correct':int(cm[i,i]),'total':int(cm[i].sum())} for i,label in enumerate(LABELS)]
    errors=cm.copy();np.fill_diagonal(errors,0)
    i,j=np.unravel_index(errors.argmax(),errors.shape)
    protocol = 'Ten official test folds; cyclic next fold for validation; remaining eight folds for training with source-overlap purging. Training-only standardization. One seed per fold. HW3: SGD, 80 epochs. HW4: AdamW, 40 epochs. Lowest validation-loss checkpoint; all test recordings evaluated once per model. System comparison, not an isolated architectural ablation. Live inference uses fold-1 checkpoints only.'
    failure=f'The largest off-diagonal error is {LABELS[i]} → {LABELS[j]} ({int(errors[i,j])} recordings). Similar spectral texture and background interference are possible explanations, not established causes. Averaged features lose fine timing; zero padding and fixed segmentation can shift the representation. Softmax scores are not calibrated, and unknown sound types are forced into one of ten classes.'
    paired={name:{'mean_accuracy_difference':float(np.mean(np.array(models[final_name]['folds'])-np.array(models[name]['folds']))),
        'wins':int(np.sum(np.array(models[final_name]['folds'])>np.array(models[name]['folds'])))} for name in (['baseline','fixed','gated','gmlp','transfer_linear'] if optimized else ['baseline','fixed','gated'])}
    if optimized:
        protocol = 'Same ten source-purged official folds and training-only scaling as HW3. Frozen AudioSet Cnn6 features. In each outer fold, select the epoch and one of two regularized gMLP configurations only by its validation cross-entropy; 60 epochs per candidate. Linear transfer head is a separate ablation. No aggregate cross-fold tuning. This exploratory follow-up uses external pretraining; architecture alone cannot explain gains. Pretraining-content overlap has not been audited. Live inference uses fold-1 checkpoints.'
    dashboard={'final_model':final_name,'models':models,'classes':classes,'protocol':protocol,'failure_analysis':failure,'paired':paired,'confusion_matrix':cm.tolist()}
    (OUT/'dashboard.json').write_text(json.dumps(dashboard,indent=2)+'\n')
    provenance=json.loads((ROOT/'training/hw3/results/provenance.json').read_text())
    sources={r['slice_file_name']:r for r in provenance['recordings']}
    examples=[]
    fold1=runs[final_name][0]['test_predictions']
    for actual in range(10):
        for correct in [True,False]:
            # Deterministic filename-order selection, not confidence cherry-picking.
            choices=sorted([p for p in fold1 if p['actual']==actual and (p['predicted']==actual)==correct],key=lambda p:p['filename'])
            if choices:
                p=choices[0];s=sources[p['filename']]
                examples.append({**p,'label':LABELS[actual],'case':'success' if correct else 'failure',
                    'source_id':s['fsID'],'duration':s['duration'],'license':'CC BY-NC 3.0'})
    (OUT/'examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(9,3.5));keys=list(models)
    ax.bar(range(len(keys)),[models[k]['accuracy_mean']*100 for k in keys],yerr=[models[k]['accuracy_sd']*100 for k in keys],capsize=4,color=(['#a6b1a1','#9cbeb3','#477b6c','#94a985','#c9ab90','#7da6b5','#ed6a37'] if optimized else ['#a6b1a1','#9cbeb3','#477b6c','#94a985','#ed6a37']))
    ax.set_xticks(range(len(keys)),[names[k].replace(' ','\n',1) for k in keys]);ax.set_ylabel('Mean fold accuracy (%)');ax.set_ylim(0,100)
    for n,k in enumerate(keys):ax.text(n,models[k]['accuracy_mean']*100+models[k]['accuracy_sd']*100+2,f"{models[k]['accuracy_mean']*100:.2f}",ha='center')
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,5));im=ax.imshow(cm/cm.sum(1,keepdims=True),cmap='YlGnBu',vmin=0,vmax=1)
    ax.set_xticks(range(10),LABELS,rotation=45,ha='right');ax.set_yticks(range(10),LABELS);ax.set_xlabel('Predicted');ax.set_ylabel('True class')
    for i in range(10):
        for j in range(10):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]/cm[i].sum()>.5 else 'black')
    fig.colorbar(im,ax=ax,label='Class recall fraction');fig.tight_layout();fig.savefig(OUT/'confusion.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,2.8))
    for name,color in [('train','#477b6c'),('validation','#ed6a37')]:
        for ax,metric in zip(axes,['loss','accuracy']):
            histories=np.array([[h[name+'_'+metric] for h in r['history']] for r in runs[final_name]])
            ax.plot(range(1,histories.shape[1]+1),histories.mean(0),label=name,color=color);ax.set_xlabel('Epoch');ax.set_ylabel(metric);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'learning-curves.png',dpi=180);plt.close(fig)
    (OUT/'verification.json').write_text(json.dumps({'test_predictions_per_model':8732,'fold_count':10,'counts_and_test_order_match_hw3':True,'final_model':final_name,'unique_final_predictions':8732,'models_verified':list(models)},indent=2)+'\n')
    print(json.dumps({'models':models,'paired':paired,'failure':failure},indent=2))

if __name__=='__main__':main()
