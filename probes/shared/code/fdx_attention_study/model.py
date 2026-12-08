"""Matched SSL losses with an explicit pooled expression-prediction bottleneck."""
import torch
from torch import nn
from torch.nn import functional as F

from fdx_pretraining_study.common import core
from fdx_pretraining_study.model import centroid_loss
from .backbones import AttentionBackbone


OBJECTIVES = {"hybrid", "recon_sigreg", "recon_only", "conditioned_hybrid"}


class AttentionSSL(nn.Module):
    def __init__(self, model_config, arm, loss_config, activation_checkpointing=True):
        super().__init__()
        if arm["objective"] not in OBJECTIVES:
            raise ValueError("Unknown SSL objective")
        if not arm["disjoint"]:
            raise ValueError("This study requires disjoint views")
        self.arm, self.loss_config = dict(arm), dict(loss_config)
        self.backbone = AttentionBackbone(model_config, arm["backbone"], activation_checkpointing)
        d = self.backbone.d_model
        # Same heads and RNG convention as old F, independent of removed losses.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(1000 + torch.initial_seed()).get_state())
            self.projector = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
            self.decoder = nn.Sequential(nn.Linear(2*d, 2*d), nn.GELU(), nn.Linear(2*d, 1))
            self.predictor = (nn.Sequential(nn.Linear(2*d, 2*d), nn.GELU(), nn.Linear(2*d, d))
                              if arm["objective"] == "conditioned_hybrid" else None)
        self.sigreg = core().sigreg_loss

    def decode(self, pooled, target_ids):
        genes = self.backbone.gene_emb(target_ids)
        context = pooled[:, None, :].expand(-1, target_ids.shape[1], -1)
        return self.decoder(torch.cat((context, genes), dim=-1)).squeeze(-1)

    def predict_latent(self, projected_context, target_ids):
        if self.predictor is None:
            raise ValueError("Only conditioned_hybrid has a latent predictor")
        target_identity = self.backbone.gene_emb(target_ids).mean(dim=1)
        return self.predictor(torch.cat((projected_context, target_identity), dim=-1))

    def forward(self, x, context, target):
        a = self.backbone.encode_pooled(x.gather(1, context), context)
        b = self.backbone.encode_pooled(x.gather(1, target), target)
        auxiliary = .5 * (F.mse_loss(self.decode(a, target), x.gather(1, target))
                          + F.mse_loss(self.decode(b, context), x.gather(1, context)))
        objective = self.arm["objective"]
        alignment, sigreg = a.sum()*0, a.sum()*0
        if objective != "recon_only":
            za, zb = self.projector(a), self.projector(b)
            sigreg = torch.stack([self.sigreg(z, self.loss_config) for z in (za, zb)]).mean()
            if objective == "hybrid":
                alignment = centroid_loss(torch.stack((za, zb)))
            elif objective == "conditioned_hybrid":
                # Two-view centroid MSE is one quarter of pairwise MSE.
                alignment = .125 * (F.mse_loss(self.predict_latent(za, target), zb)
                                     + F.mse_loss(self.predict_latent(zb, context), za))
        terms = {"alignment": alignment, "sigreg": sigreg, "auxiliary": auxiliary}
        total = (self.loss_config["pooled_weight"]*alignment + self.loss_config["sigreg_weight"]*sigreg
                 + self.loss_config["auxiliary_weight"]*auxiliary)
        return total, terms, (a, b)

    @torch.no_grad()
    def latent_diagnostics(self, a, b, context, target):
        if self.predictor is None:
            return {}
        za, zb = self.projector(a), self.projector(b)

        def loss(left, right):
            return .125 * (F.mse_loss(self.predict_latent(left, target), zb)
                            + F.mse_loss(self.predict_latent(right, context), za))

        return {"conditioned_actual_mse": float(loss(za, zb)),
                "conditioned_shuffled_context_mse": float(loss(za.roll(1, 0), zb.roll(1, 0))),
                "conditioned_identity_only_mse": float(loss(torch.zeros_like(za), torch.zeros_like(zb)))}
