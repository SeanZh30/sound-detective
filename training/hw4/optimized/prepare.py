"""Cache immutable pretrained features; no UrbanSound8K labels used in encoder."""
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
import torch
from training.pretrained import load_audioset, PRETRAIN_MD5, PRETRAIN_URL
from training.hw3.prepare import CACHE as OLD_CACHE
from .model import FrozenEncoder, VERSION, waveform
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
CACHE=ROOT/'data/cache/hw4-transfer-features.npz'

def main():
    old=np.load(OLD_CACHE)
    source=ROOT/'data/cache/Cnn6_mAP=0.343.pth'
    source_model=load_audioset()
    encoder=FrozenEncoder()
    encoder.load_state_dict(source_model.state_dict())
    for p in encoder.parameters():p.requires_grad=False
    # fc_audioset is unused; exclude it from the exported encoder artifact.
    state={k:v for k,v in encoder.state_dict().items() if not k.startswith('fc_audioset.')}
    torch.save({'state_dict':state,'feature_version':VERSION,'pretrained_md5':PRETRAIN_MD5},HERE/'encoder.pt')
    if CACHE.exists():
        saved=np.load(CACHE)
        assert saved['version'].item()==VERSION and saved['pretrained_md5'].item()==PRETRAIN_MD5
        assert np.array_equal(saved['filenames'],old['filenames'])
        print('Verified existing encoder cache',flush=True);return
    device='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    encoder=encoder.eval().to(device)
    paths=[ROOT/'data/raw/urbansound8k/UrbanSound8K/audio'/f'fold{fold}'/str(f) for fold,f in zip(old['fold'],old['filenames'])]
    def read(path):return waveform(*sf.read(path))
    features=[];start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool,torch.inference_mode():
        for start_idx in range(0,len(paths),16):
            batch=np.stack(list(pool.map(read,paths[start_idx:start_idx+16])))
            features.append(encoder(torch.tensor(batch,device=device)).cpu().numpy())
            if start_idx%512==0:print(f'Encoder features {min(start_idx+16,len(paths))}/{len(paths)} ({time.perf_counter()-start:.1f}s)',flush=True)
    X=np.concatenate(features)
    np.savez_compressed(CACHE,X=X,y=old['y'],fold=old['fold'],sources=old['sources'],filenames=old['filenames'],version=VERSION,pretrained_md5=PRETRAIN_MD5)
    report={'device':device,'seconds':time.perf_counter()-start,'shape':list(X.shape),'version':VERSION,
        'pretrained_url':PRETRAIN_URL,'pretrained_md5':PRETRAIN_MD5,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'encoder_parameters':sum(p.numel() for name,p in encoder.named_parameters() if not name.startswith(('fc_audioset.','spectrogram_extractor.','logmel_extractor.'))),
        'frozen':True,'external_pretraining_overlap_audited':False}
    (HERE/'results/extraction.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
