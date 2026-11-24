"""Tiny foundation-model module for the smoke test (validation/fm_contract.md): a 2-layer strided Conv1d stem
returning tokens [B, N, D] and a mask. "Pretrained" weights are a fixed-seed initialisation (no pretraining):
the module only exercises the contract and the pipeline."""
import numpy as np
import torch
from torch import nn

EMBED_DIM = 32
MODEL_INFO = {"family": "tiny Conv1d stem (smoke test only)", "pretrained": "fixed-seed init, not pretrained"}


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(1, 16, 15, stride=8), nn.GELU(), nn.Conv1d(16, EMBED_DIM, 9, stride=4), nn.GELU())

    def forward(self, x):
        tok = self.net(x).transpose(1, 2)
        return tok, torch.ones(tok.shape[:2], dtype=torch.bool, device=tok.device)


def to_tensors(dataset, inputs):
    assert dataset == "cuore"
    x = np.asarray(inputs, dtype=np.float32)
    assert x.ndim == 3 and x.shape[1] == 1, x.shape
    return (torch.from_numpy(x),)


def load_encoder(dataset, pretrained=True):
    torch.manual_seed(0 if pretrained else 1)
    return Stem()
