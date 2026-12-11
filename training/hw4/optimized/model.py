"""Frozen AudioSet CNN features plus a strongly regularized residual gMLP."""
import numpy as np
import librosa
import torch
from torch import nn
from training.pretrained import Cnn6Transfer
from training.hw4.model import Block

VERSION = 'audioset-cnn6-32k-5s-global-four-fc512-v1'

def waveform(audio, sr):
    audio=np.asarray(audio,dtype='float32')
    if audio.ndim==2:
        audio=audio.mean(1)
    if audio.ndim!=1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Invalid waveform')
    # Keep every official short recording, including clips below uploader limits.
    audio=librosa.resample(audio,orig_sr=sr,target_sr=32000)
    return librosa.util.fix_length(audio,size=160000)

class FrozenEncoder(Cnn6Transfer):
    def forward(self, x):
        # Eval-only feature extraction, no data-dependent fitting on UrbanSound8K.
        x=self.conv_block4(self.prefix(x)).mean(3)
        regions=[x]+list(torch.tensor_split(x,4,dim=2))
        return torch.stack([torch.relu(self.fc1(r.amax(2)+r.mean(2))) for r in regions],1)

class TransferHead(nn.Module):
    def __init__(self, kind='gmlp', width=32, dropout=0.5):
        super().__init__()
        self.kind=kind
        self.dropout=nn.Dropout(dropout)
        self.global_head=nn.Linear(512,10)
        if kind=='gmlp':
            self.project=nn.Linear(512,width)
            self.block=Block(width,dropout)
            self.norm=nn.LayerNorm(width)
            self.residual_head=nn.Linear(width,10)
            # Learn a small correction around a global transfer classifier.
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)

    def forward(self,x):
        x=x.reshape(-1,5,512)
        logits=self.global_head(self.dropout(x[:,0]))
        if self.kind=='gmlp':
            tokens=self.norm(self.block(self.project(x)))
            logits=logits+0.25*self.residual_head(self.dropout(tokens.mean(1)))
        return logits
