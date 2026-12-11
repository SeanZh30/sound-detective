"""HW4 live inference. Demo fold is fixed in advance, never chosen by score."""
from functools import lru_cache
from pathlib import Path
import io
import json
import time
import numpy as np
import soundfile as sf
import torch
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from training.hw3.model import TemporalMLP
from training.hw3.prepare import extract, VERSION
from training.hw4.model import AudioGMLP
from training.hw4.optimized.model import FrozenEncoder, TransferHead, VERSION as TRANSFER_VERSION, waveform as transfer_waveform

router = APIRouter(prefix='/api/hw4')
ROOT = Path(__file__).resolve().parents[1]
LABELS = ['Air conditioner','Car horn','Children playing','Dog bark','Drilling',
          'Engine idling','Gun shot','Jackhammer','Siren','Street music']
MODELS = ['baseline', 'fixed', 'transfer']
MAX_BYTES = 5 * 1024 * 1024

@lru_cache(maxsize=5)
def load(name):
    if name not in MODELS + ['gmlp','transfer_linear']:
        raise HTTPException(422, 'Unknown model.')
    folder = 'hw4/optimized' if name.startswith('transfer') else 'hw4' if name == 'gmlp' else 'hw3'
    path = ROOT / f'training/{folder}/checkpoints/{name}-fold1.pt'
    if not path.exists():
        raise HTTPException(503, f'{name} checkpoint is unavailable. See the README training instructions.')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    expected_version = TRANSFER_VERSION if name.startswith('transfer') else VERSION
    if ckpt['feature_version'] != expected_version or ckpt['test_fold'] != 1:
        raise HTTPException(503, 'Checkpoint preprocessing or fold mismatch.')
    if name.startswith('transfer'):
        c = ckpt['selected_config']
        model = TransferHead(c['kind'],c['width'],c['dropout'])
    else:
        model = AudioGMLP(ckpt['width'], ckpt['depth'], ckpt['dropout']) if name == 'gmlp' else TemporalMLP(name,ckpt['hidden'],ckpt['dropout'])
    model.load_state_dict(ckpt['state_dict']); model.eval()
    return model, np.array(ckpt['mean'],dtype='float32'), np.array(ckpt['scale'],dtype='float32')

@lru_cache(maxsize=1)
def load_encoder():
    path = ROOT / 'training/hw4/optimized/encoder.pt'
    if not path.exists():
        raise HTTPException(503, 'Pretrained encoder missing. See the HW4 optimization instructions.')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['feature_version'] != TRANSFER_VERSION:
        raise HTTPException(503, 'Encoder feature version mismatch.')
    model = FrozenEncoder()
    missing, unexpected = model.load_state_dict(ckpt['state_dict'], strict=False)
    if set(missing) != {'fc_audioset.weight','fc_audioset.bias'} or unexpected:
        raise HTTPException(503, 'Encoder weights do not match the architecture.')
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model

@router.get('/metrics')
def metrics():
    path = ROOT / 'training/hw4/results/dashboard.json'
    if not path.exists():
        raise HTTPException(503, 'Evaluation is not ready. Run python -m training.hw4.analyze.')
    return json.loads(path.read_text())

@router.get('/samples')
def samples():
    path = ROOT / 'training/hw4/results/examples.json'
    if not path.exists():
        return []
    items = json.loads(path.read_text())
    for item in items:
        item['available'] = audio_path(item['filename']).exists()
    return items

def audio_path(filename):
    return ROOT / 'data/raw/urbansound8k/UrbanSound8K/audio/fold1' / filename

def checked_path(filename):
    allowed = {x['filename'] for x in samples()}
    if filename not in allowed:
        raise HTTPException(404, 'Unknown held-out example.')
    path = audio_path(filename)
    if not path.exists():
        raise HTTPException(503, 'Demo audio is not installed. Run python -m training.hw3.prepare, or upload your own WAV.')
    return path

@router.get('/audio/{filename}')
def audio(filename: str):
    return FileResponse(checked_path(filename), media_type='audio/wav')

def predict(content):
    if len(content) > MAX_BYTES:
        raise HTTPException(413, 'Choose a WAV smaller than 5 MB.')
    if content[:4] != b'RIFF' or content[8:12] != b'WAVE':
        raise HTTPException(422, 'Choose a valid WAV file.')
    try:
        with sf.SoundFile(io.BytesIO(content)) as f:
            duration = len(f) / f.samplerate
            if not 8000 <= f.samplerate <= 192000 or f.channels not in [1,2]:
                raise ValueError('Use mono or stereo audio at 8–192 kHz.')
            if not 0.02 <= duration <= 10:
                raise ValueError('Use audio between 0.02 and 10 seconds.')
            waveform, sr = f.read(dtype='float32'), f.samplerate
        if not np.isfinite(waveform).all() or np.max(np.abs(waveform)) < 1e-6:
            raise ValueError('The recording is silent or contains invalid samples.')
        start = time.perf_counter()
        features = extract(waveform, sr)
        feature_ms = (time.perf_counter()-start)*1000
    except (ValueError, RuntimeError) as error:
        raise HTTPException(422, str(error)) from error
    predictions = []
    with torch.inference_mode():
        for name in MODELS:
            model, mean, scale = load(name)
            encoder = load_encoder() if name == 'transfer' else None
            start = time.perf_counter()
            if encoder is not None:
                wave = transfer_waveform(waveform, sr)
                encoded = encoder(torch.from_numpy(wave).unsqueeze(0)).numpy().reshape(-1)
                x = torch.from_numpy((encoded-mean)/scale).unsqueeze(0)
            else:
                x = torch.from_numpy((features-mean)/scale).unsqueeze(0)
            probabilities = model(x).softmax(1)[0].tolist()
            predictions.append({'model':name, 'label':LABELS[int(np.argmax(probabilities))],
                'predicted':int(np.argmax(probabilities)), 'probabilities':probabilities,
                'inference_ms':(time.perf_counter()-start)*1000})
    mono = waveform.mean(1) if waveform.ndim == 2 else waveform
    peaks = [float(np.max(np.abs(a))) for a in np.array_split(mono, min(240,len(mono)))]
    return {'predictions':predictions, 'labels':LABELS,'duration':duration,'waveform':peaks,
        'feature_ms':feature_ms,'used_seconds':min(duration,5),
        'note':'Scores are uncalibrated softmax outputs, not guaranteed correctness. Audio outside these ten classes will still receive a label.',
        'preprocessing':'Mono, first 5 seconds; shorter recordings zero-padded. HW3: 22.05 kHz statistics. Transfer gMLP: frozen AudioSet Cnn6 at 32 kHz. Transfer latency includes encoder and head.'}

class SampleRequest(BaseModel):
    filename: str

@router.post('/predict/sample')
def predict_sample(request: SampleRequest):
    return {**predict(checked_path(request.filename).read_bytes()), 'split':'Held-out official fold 1'}

@router.post('/predict/upload')
def predict_upload(file: UploadFile = File(...)):
    return {**predict(file.file.read(MAX_BYTES+1)), 'split':'User upload; not included in reported evaluation'}
