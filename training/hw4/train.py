"""Fixed-config ten-fold gMLP run; resume only matching config and features."""
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, confusion_matrix
from training.hw3.prepare import CACHE, VERSION
from training.hw3.train import split_masks
from .model import AudioGMLP

HERE = Path(__file__).resolve().parent

def evaluate(model, x, y):
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in x.split(512)])
        loss = torch.nn.functional.cross_entropy(logits, y).item()
        probabilities = logits.softmax(1).numpy()
    pred = probabilities.argmax(1)
    return {'loss': loss, 'accuracy': float((pred == y.numpy()).mean()),
        'macro_f1': float(f1_score(y.numpy(), pred, labels=range(10), average='macro', zero_division=0)),
        'confusion_matrix': confusion_matrix(y.numpy(), pred, labels=range(10)).tolist()}, probabilities

def main():
    cfg = json.loads((HERE / 'config.json').read_text())
    config_hash = hashlib.sha256((HERE / 'config.json').read_bytes()).hexdigest()
    cache_hash = hashlib.sha256(CACHE.read_bytes()).hexdigest()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    saved = np.load(CACHE)
    assert saved['version'].item() == VERSION
    X, y = saved['X'], saved['y']
    for name in ['results', 'checkpoints']:
        (HERE / name).mkdir(exist_ok=True)
    for fold in cfg['test_folds']:
        target = HERE / 'results' / f'gmlp-fold{fold}.json'
        if target.exists():
            old = json.loads(target.read_text())
            assert old['config_sha256'] == config_hash and old['cache_sha256'] == cache_hash
            continue
        masks = split_masks(saved['fold'], saved['sources'], fold)
        scaler = StandardScaler().fit(X[masks['train']])
        xs = {k: torch.tensor(scaler.transform(X[m]), dtype=torch.float32) for k,m in masks.items()}
        ys = {k: torch.tensor(y[m], dtype=torch.long) for k,m in masks.items()}
        seed = cfg['seed'] + fold
        torch.manual_seed(seed)
        model = AudioGMLP(cfg['width'], cfg['depth'], cfg['dropout'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        generator = torch.Generator().manual_seed(seed + 10000)
        best_loss, history = float('inf'), []
        start = time.perf_counter()
        for epoch in range(1, cfg['epochs'] + 1):
            model.train()
            for idx in torch.randperm(len(ys['train']), generator=generator).split(cfg['batch_size']):
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(xs['train'][idx]), ys['train'][idx])
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            entry = {'epoch': epoch}
            for name in ['train', 'validation']:
                metrics, _ = evaluate(model, xs[name], ys[name])
                entry.update({name + '_' + k: metrics[k] for k in ['loss','accuracy','macro_f1']})
            history.append(entry)
            if entry['validation_loss'] < best_loss:
                best_loss, best_epoch = entry['validation_loss'], epoch
                best = copy.deepcopy(model.state_dict())
            if epoch % 10 == 0:
                print(f'fold={fold} epoch={epoch} val={entry["validation_accuracy"]:.3f}', flush=True)
        model.load_state_dict(best)
        report = {'variant':'gmlp', 'test_fold':fold, 'validation_fold':fold % 10 + 1,
            'seed':seed, 'config_sha256':config_hash, 'cache_sha256':cache_hash,
            'counts':{k:int(m.sum()) for k,m in masks.items()}, 'best_epoch':best_epoch,
            'seconds':time.perf_counter()-start, 'parameters':sum(p.numel() for p in model.parameters()),
            'history':history, 'metrics':{}}
        for name in masks:
            metrics, probabilities = evaluate(model, xs[name], ys[name])
            report['metrics'][name] = metrics
            if name == 'test':
                report['test_predictions'] = [{'filename':str(f), 'actual':int(label),
                    'predicted':int(p.argmax()), 'probabilities':p.tolist()}
                    for f,label,p in zip(saved['filenames'][masks[name]],y[masks[name]],probabilities)]
        torch.save({'state_dict':best, 'width':cfg['width'], 'depth':cfg['depth'], 'dropout':cfg['dropout'],
            'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'feature_version':VERSION,
            'test_fold':fold,'validation_fold':fold % 10 + 1,'config_sha256':config_hash}, HERE / 'checkpoints' / f'gmlp-fold{fold}.pt')
        target.write_text(json.dumps(report, indent=2)+'\n')
        print(f'Finished fold {fold}: test={report["metrics"]["test"]["accuracy"]:.4f} seconds={report["seconds"]:.1f}',flush=True)

if __name__ == '__main__':
    main()
