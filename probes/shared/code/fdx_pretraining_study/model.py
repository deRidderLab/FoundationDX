"""Shared initialization and explicitly separated backbone/objective changes."""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fdx_probes.common import load_module
from .common import SOURCE, core

native = load_module(SOURCE / "vendor/model.py", "fdx_study_native_model")


class LocalFeedForward(nn.Module):
    def __init__(self, source):
        super().__init__()
        for name in ("ln1", "ln2", "ff", "dropout"):
            setattr(self, name, copy.deepcopy(getattr(source, name)))

    def forward(self, x):
        x = self.ln1(x)
        return self.ln2(x + self.dropout(self.ff(x)))


class LocalBlock(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.mab2 = LocalFeedForward(source.mab2)

    def forward(self, x):
        return self.mab2(x)


class CheckpointedEncoder(native.SetEncoder):
    def __init__(self, source, enabled):
        nn.Module.__init__(self)
        for name in ("config", "n_genes", "d_model", "gene_emb", "value_proj", "input_ln", "isabs", "pma"):
            setattr(self, name, getattr(source, name))
        self.activation_checkpointing = enabled

    def encode_tokens(self, x, gene_idx=None):
        idx = self._resolve_gene_idx(x, gene_idx)
        h = self.input_ln(self.gene_emb(idx) + self.value_proj(x.unsqueeze(-1)))
        for block in self.isabs:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                h = checkpoint(block, h, use_reentrant=False, preserve_rng_state=True)
            else:
                h = block(h)
        return h


class StudyBackbone(native.FoundationDXModel):
    def __init__(self, model_config, arm, activation_checkpointing=True):
        # Construct the same master encoder first, then reuse its shared parameters.
        master = dict(model_config, n_inducing=128 if model_config["n_genes"] == 19205 else model_config["n_inducing"])
        super().__init__(master)
        if arm["encoder"] == "local_mlp":
            self.global_encoder.isabs = nn.ModuleList([LocalBlock(block) for block in self.global_encoder.isabs])
        elif arm["encoder"] == "isab32":
            for block in self.global_encoder.isabs:
                block.I = nn.Parameter(block.I[:min(32, len(block.I))].detach().clone())
            self.config.n_inducing = min(32, master["n_inducing"])
        elif arm["encoder"] != "isab128":
            raise ValueError("Unknown encoder")
        self.global_encoder = CheckpointedEncoder(self.global_encoder, activation_checkpointing)


def centroid_loss(views):
    if views.ndim != 3 or views.shape[0] < 2:
        raise ValueError("Expected views x samples x channels")
    return (views - views.mean(dim=0, keepdim=True)).square().mean()


class StudyModel(nn.Module):
    def __init__(self, model_config, arm, loss_config, activation_checkpointing=True):
        super().__init__()
        self.arm = arm
        self.loss_config = loss_config
        self.backbone = StudyBackbone(model_config, arm, activation_checkpointing)
        d = self.backbone.d_model
        self.predictor = core().make_predictor(d) if arm["objective"] == "predictor" else None
        # Auxiliary modules start identically even when encoder size changes.
        with torch.random.fork_rng(devices=[]):
            head_rng = torch.Generator(device="cpu").manual_seed(1000 + torch.initial_seed())
            torch.set_rng_state(head_rng.get_state())
            self.projector = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) if arm["projector"] else nn.Identity()
            self.decoder = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1)) if arm["auxiliary"] else None
        self.sigreg = core().sigreg_loss

    def decode(self, pooled, target_ids):
        if self.decoder is None:
            raise ValueError("This arm has no expression decoder")
        genes = self.backbone.gene_emb(target_ids)
        context = pooled[:, None, :].expand(-1, target_ids.shape[1], -1)
        return self.decoder(torch.cat((context, genes), dim=-1)).squeeze(-1)

    def forward(self, x, context, target):
        a = self.backbone.encode_pooled(x.gather(1, context), context)
        b = self.backbone.encode_pooled(x.gather(1, target), target)
        if self.arm["objective"] == "predictor":
            prediction = self.predictor(a)
            alignment = F.mse_loss(prediction, b)
            regularized = (a, prediction, b)
        elif self.arm["objective"] == "centroid":
            regularized = tuple(self.projector(z) for z in (a, b))
            alignment = centroid_loss(torch.stack(regularized))
        else:
            raise ValueError("Unknown objective")
        # SIGReg acts across samples within each view, never across a flattened view/sample axis.
        sigreg = torch.stack([self.sigreg(z, self.loss_config) for z in regularized]).mean()
        auxiliary = a.sum() * 0
        if self.decoder is not None:
            auxiliary = .5 * (F.mse_loss(self.decode(a, target), x.gather(1, target))
                              + F.mse_loss(self.decode(b, context), x.gather(1, context)))
        terms = {"alignment": alignment, "sigreg": sigreg, "auxiliary": auxiliary}
        total = (self.loss_config["pooled_weight"] * alignment + self.loss_config["sigreg_weight"] * sigreg
                 + self.loss_config["auxiliary_weight"] * auxiliary)
        return total, terms, (a, b)


def gradient_contributions(model, terms):
    parameters = [p for p in model.backbone.parameters() if p.requires_grad]
    weights = {"alignment": model.loss_config["pooled_weight"], "sigreg": model.loss_config["sigreg_weight"],
               "auxiliary": model.loss_config["auxiliary_weight"]}
    result = {}
    for name, term in terms.items():
        grads = torch.autograd.grad(term * weights[name], parameters, retain_graph=True, allow_unused=True)
        result[name] = float(sum(g.detach().double().square().sum() for g in grads if g is not None).sqrt())
    return result
