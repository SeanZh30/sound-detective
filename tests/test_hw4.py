"""Live HW4 inference parity, input handling and evaluation integrity."""
import io
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from backend.app import app
from backend.hw4 import load, LABELS, ROOT
from training.hw4.model import AudioGMLP

client = TestClient(app)

def wav(samples=None):
    b=io.BytesIO()
    sf.write(b, np.sin(np.arange(22050)*.1).astype('float32') if samples is None else samples,22050,format='WAV')
    return b.getvalue()

def test_upload_three_models_and_normalized_scores():
    response=client.post('/api/hw4/predict/upload',files={'file':('sound.wav',wav(),'audio/wav')})
    assert response.status_code==200
    result=response.json()
    assert [p['model'] for p in result['predictions']]==['baseline','fixed','gmlp']
    for p in result['predictions']:
        assert len(p['probabilities'])==10 and abs(sum(p['probabilities'])-1)<1e-5
        assert p['label']==LABELS[np.argmax(p['probabilities'])]
    assert len(result['waveform'])==240 and result['used_seconds']==1

def test_invalid_upload_and_path_rejected():
    for content in [b'not audio',wav(np.zeros(22050,dtype='float32'))]:
        assert client.post('/api/hw4/predict/upload',files={'file':('bad.wav',content)}).status_code==422
    assert client.post('/api/hw4/predict/upload',files={'file':('huge.wav',b'x'*(5*1024*1024+1))}).status_code==413
    assert client.post('/api/hw4/predict/sample',json={'filename':'../../README.md'}).status_code==404

def test_sample_manifest_contains_only_fold1_predictions():
    reference=json.loads((ROOT/'training/hw4/results/gmlp-fold1.json').read_text())
    index={p['filename']:p for p in reference['test_predictions']}
    samples=client.get('/api/hw4/samples').json()
    assert len(samples)>=10
    for sample in samples:
        assert sample['filename'] in index
        assert sample['predicted']==index[sample['filename']]['predicted']
        assert sample['case']==('success' if sample['actual']==sample['predicted'] else 'failure')

def test_checkpoint_matches_saved_out_of_fold_predictions():
    cache=ROOT/'data/cache/hw3-features.npz'
    if not cache.exists():
        import pytest
        pytest.skip('Optional local feature cache is not installed')
    data=np.load(cache)
    for name in ['baseline','fixed','gmlp']:
        model,mean,scale=load(name)
        folder='hw4' if name=='gmlp' else 'hw3'
        report=json.loads((ROOT/f'training/{folder}/results/{name}-fold1.json').read_text())
        indices={str(f):i for i,f in enumerate(data['filenames'])}
        expected=report['test_predictions'][:8]
        x=np.stack([data['X'][indices[p['filename']]] for p in expected])
        with torch.inference_mode():
            probabilities=model(torch.tensor((x-mean)/scale)).softmax(1).numpy()
        np.testing.assert_allclose(probabilities,[p['probabilities'] for p in expected],atol=2e-5)

def test_gmlp_learns_token_mixing():
    torch.manual_seed(1)
    model=AudioGMLP()
    logits=model(torch.randn(3,840))
    assert logits.shape==(3,10)
    logits.square().mean().backward()
    assert model.blocks[0].layers[3].mix.weight.grad.abs().sum()>0

def test_all_evaluations_cover_same_records_without_duplicates():
    paths=list((ROOT/'training/hw4/results').glob('gmlp-fold*.json'))
    assert len(paths)==10
    names=[]
    for path in paths:
        report=json.loads(path.read_text())
        baseline=json.loads((ROOT/f'training/hw3/results/fixed-fold{report["test_fold"]}.json').read_text())
        assert report['counts']==baseline['counts']
        assert [(p['filename'],p['actual']) for p in report['test_predictions']]==[(p['filename'],p['actual']) for p in baseline['test_predictions']]
        names.extend(p['filename'] for p in report['test_predictions'])
    assert len(names)==len(set(names))==8732
