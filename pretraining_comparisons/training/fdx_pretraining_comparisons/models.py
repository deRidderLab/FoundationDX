"""Matched master initialization, symmetric reconstruction, and fully trainable targets."""
import copy
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fdx_attention_study.pooling.model import PoolingBackbone
from fdx_pretraining_study.common import core
from .common import config


def setup(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def head_rng(seed):
    torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())


class AxisSSL(nn.Module):
    def __init__(self, mc, arm, lc, activation_checkpointing=True):
        super().__init__()
        self.arm, self.loss_config = dict(arm), dict(lc)
        pool_arm = dict(arm, backbone='isab128', mean_before_decoder=False)
        self.backbone = PoolingBackbone(mc, pool_arm, activation_checkpointing)
        self.target_backbone = copy.deepcopy(self.backbone) if arm['encoders'] == 'dual' else None
        d = mc['d_model']
        with torch.random.fork_rng(devices=[]):
            head_rng(1000 + torch.initial_seed())
            self.projector = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
            self.decoder = nn.Sequential(nn.Linear(2*d, 2*d), nn.GELU(), nn.Linear(2*d, 1))
        self.query_attention = None
        if arm['decoder'] == 'query':
            with torch.random.fork_rng(devices=[]):
                head_rng(3000 + torch.initial_seed())
                self.query_attention = nn.MultiheadAttention(d, mc['n_heads'], dropout=0., batch_first=True)
        self.predictor = None
        if arm['alignment'] == 'predictor':
            with torch.random.fork_rng(devices=[]):
                head_rng(4000 + torch.initial_seed())
                self.predictor = core().make_predictor(d)
        self.sigreg = core().sigreg_loss

    def decode(self, slots, ids, source):
        genes = source.gene_emb(ids)
        if self.query_attention is None:
            if slots.shape[1] != 1:
                raise ValueError('MLP decoding requires one consumed slot')
            context = slots[:, :1].expand(-1, ids.shape[1], -1)
        else:
            context, _ = self.query_attention(genes, slots, slots, need_weights=False)
        return self.decoder(torch.cat((context, genes), dim=-1)).squeeze(-1)

    def regularize_slots(self, slots):
        return torch.stack([self.sigreg(slots[:, s, :], self.loss_config)
                            for s in range(slots.shape[1])]).mean()

    def forward(self, x, context, targets):
        if targets.ndim == 2:
            targets = targets[:, None, :]
        a = self.backbone.encode_slots(x.gather(1, context), context)
        target_encoder = self.target_backbone if self.target_backbone is not None else self.backbone
        bs = [target_encoder.encode_slots(x.gather(1, t), t) for t in targets.unbind(1)]
        zero = a.sum() * 0.
        auxiliary = zero
        if self.arm['loss'] != 'jepa':
            auxiliary = torch.stack([
                .5 * (F.mse_loss(self.decode(a, t, self.backbone), x.gather(1, t))
                      + F.mse_loss(self.decode(b, context, target_encoder), x.gather(1, context)))
                for t, b in zip(targets.unbind(1), bs)]).mean()
        alignment, sigreg = zero, zero
        if self.arm['loss'] != 'expression':
            if self.arm['alignment'] == 'centroid':
                projected = [self.projector(z) for z in [a] + bs]
                stacked = torch.stack(projected)
                alignment = (stacked - stacked.mean(0, keepdim=True)).square().mean()
                sigreg = torch.stack([self.regularize_slots(z) for z in projected]).mean()
            else:
                prediction = self.predictor(a)
                alignment = torch.stack([F.mse_loss(prediction, b) for b in bs]).mean()
                sigreg = (self.regularize_slots(a) + self.regularize_slots(prediction)
                          + torch.stack([self.regularize_slots(b) for b in bs]).mean()) / 3.
        terms = {'alignment': alignment, 'sigreg': sigreg, 'auxiliary': auxiliary}
        total = (self.loss_config['pooled_weight'] * alignment + self.loss_config['sigreg_weight'] * sigreg
                 + self.loss_config['auxiliary_weight'] * auxiliary)
        return total, terms, [a] + bs


def build(arm_id, device='cuda', overrides=None):
    cfg = config(); arm = cfg['arms'][arm_id]; setup(cfg['seed'])
    if arm.get('legacy') and overrides is None:
        if arm_id == 'R':
            from fdx_attention_study.engine import build as legacy
        else:
            from fdx_pretraining_study.engine import build as legacy
        return legacy(arm['legacy'], cfg['seed'], device=device)
    model = AxisSSL(overrides or cfg['model_config'], arm, cfg['loss'],
                    cfg['training']['activation_checkpointing']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['training']['lr'], weight_decay=cfg['training']['weight_decay'])
    return model, optimizer
