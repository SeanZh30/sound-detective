"""Per-outer-fold validation selection; test is evaluated after choices freeze."""
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from training.hw3.train import split_masks
from training.hw4.train import evaluate
from .prepare import CACHE
from .model import TransferHead, VERSION
HERE=Path(__file__).resolve().parent

def main():
    cfg=json.loads((HERE/'config.json').read_text())
    config_hash=hashlib.sha256((HERE/'config.json').read_bytes()).hexdigest()
    cache_hash=hashlib.sha256(CACHE.read_bytes()).hexdigest()
    saved=np.load(CACHE)
    assert saved['version'].item()==VERSION
    X=saved['X'].reshape(len(saved['X']),-1);y=saved['y']
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    extraction=json.loads((HERE/'results/extraction.json').read_text())
    for fold in cfg['test_folds']:
        targets={k:HERE/'results'/f'{k}-fold{fold}.json' for k in ['transfer','transfer_linear']}
        if all(p.exists() for p in targets.values()):
            for p in targets.values():
                old=json.loads(p.read_text());assert old['config_sha256']==config_hash and old['cache_sha256']==cache_hash
            continue
        masks=split_masks(saved['fold'],saved['sources'],fold)
        scaler=StandardScaler().fit(X[masks['train']])
        # Do not even construct test tensors until validation choices are saved.
        xs={k:torch.tensor(scaler.transform(X[masks[k]]),dtype=torch.float32) for k in ['train','validation']}
        ys={k:torch.tensor(y[masks[k]],dtype=torch.long) for k in ['train','validation']}
        candidates=[]
        for candidate in cfg['candidates']:
            torch.manual_seed(cfg['seed']+fold)
            model=TransferHead(candidate['kind'],candidate['width'],candidate['dropout'])
            optimizer=torch.optim.AdamW(model.parameters(),lr=candidate['lr'],weight_decay=candidate['weight_decay'])
            generator=torch.Generator().manual_seed(cfg['seed']+fold+10000)
            best_loss=float('inf');history=[];start=time.perf_counter()
            for epoch in range(1,cfg['epochs']+1):
                model.train()
                for idx in torch.randperm(len(ys['train']),generator=generator).split(cfg['batch_size']):
                    optimizer.zero_grad()
                    loss=torch.nn.functional.cross_entropy(model(xs['train'][idx]),ys['train'][idx],label_smoothing=candidate['label_smoothing'])
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);optimizer.step()
                entry={'epoch':epoch}
                for name in ['train','validation']:
                    metrics,_=evaluate(model,xs[name],ys[name])
                    entry.update({name+'_'+k:metrics[k] for k in ['loss','accuracy','macro_f1']})
                history.append(entry)
                if entry['validation_loss']<best_loss:
                    best_loss=entry['validation_loss'];best_epoch=epoch;best=copy.deepcopy(model.state_dict())
            candidates.append({'config':candidate,'state_dict':best,'history':history,'best_epoch':best_epoch,'validation_loss':best_loss,'seconds':time.perf_counter()-start,'parameters':sum(p.numel() for p in model.parameters())})
            print(f'fold {fold} {candidate["id"]}: selected epoch={best_epoch}, validation CE={best_loss:.4f}, accuracy={history[best_epoch-1]["validation_accuracy"]:.4f}',flush=True)
        selected=min([c for c in candidates if c['config']['kind']=='gmlp'],key=lambda c:c['validation_loss'])
        linear=next(c for c in candidates if c['config']['kind']=='linear')
        # Persist choices before test access. No global selection across folds.
        validation_record={'test_fold':fold,'config_sha256':config_hash,'selected':selected['config']['id'],
            'candidates':[{k:v for k,v in c.items() if k!='state_dict'} for c in candidates]}
        (HERE/'results'/f'validation-fold{fold}.json').write_text(json.dumps(validation_record,indent=2)+'\n')
        xs['test']=torch.tensor(scaler.transform(X[masks['test']]),dtype=torch.float32)
        ys['test']=torch.tensor(y[masks['test']],dtype=torch.long)
        for variant,chosen in [('transfer',selected),('transfer_linear',linear)]:
            c=chosen['config'];model=TransferHead(c['kind'],c['width'],c['dropout']);model.load_state_dict(chosen['state_dict'])
            report={'variant':variant,'test_fold':fold,'validation_fold':fold%10+1,'seed':cfg['seed']+fold,
                'config_sha256':config_hash,'cache_sha256':cache_hash,'selected_config':c,
                'counts':{k:int(m.sum()) for k,m in masks.items()},'best_epoch':chosen['best_epoch'],
                'parameters':chosen['parameters'],'frozen_encoder_parameters':extraction['encoder_parameters'],
                'seconds':chosen['seconds'],'selection_training_seconds':sum(x['seconds'] for x in candidates),
                'history':chosen['history'],'metrics':{}}
            for name in masks:
                metrics,probabilities=evaluate(model,xs[name],ys[name]);report['metrics'][name]=metrics
                if name=='test':
                    report['test_predictions']=[{'filename':str(f),'actual':int(label),'predicted':int(p.argmax()),'probabilities':p.tolist()} for f,label,p in zip(saved['filenames'][masks[name]],y[masks[name]],probabilities)]
            torch.save({'state_dict':chosen['state_dict'],'selected_config':c,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),
                'feature_version':VERSION,'test_fold':fold,'validation_fold':fold%10+1,'config_sha256':config_hash},HERE/'checkpoints'/f'{variant}-fold{fold}.pt')
            targets[variant].write_text(json.dumps(report,indent=2)+'\n')
            print(f'FINISHED {variant} fold {fold}: test={report["metrics"]["test"]["accuracy"]:.4f}',flush=True)

if __name__=='__main__':main()
