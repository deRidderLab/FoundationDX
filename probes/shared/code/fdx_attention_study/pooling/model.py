"""Several PMA slots used by a target-gene-conditioned reconstruction decoder."""
import torch
from torch import nn
from torch.nn import functional as F

from fdx_attention_study.backbones import AttentionBackbone


class PoolingBackbone(AttentionBackbone):
    def __init__(self, model_config, arm, activation_checkpointing=True):
        super().__init__(model_config, arm["backbone"], activation_checkpointing)
        self.arm = dict(arm)
        if arm["slots"] > 1:
            original = self.global_encoder.pma.S.detach().clone()
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(torch.Generator().manual_seed(2000 + torch.initial_seed()).get_state())
                extra = torch.randn(arm["slots"] - 1, self.d_model) / self.d_model**0.5
            self.global_encoder.pma.S = nn.Parameter(torch.cat((original, extra), dim=0))

    def encode_slots(self, x, gene_idx=None):
        tokens = self.encode_tokens(x, gene_idx)
        return self.global_encoder.pma(tokens)

    def consumed_slots(self, slots):
        return slots.mean(dim=1, keepdim=True) if self.arm["mean_before_decoder"] else slots

    def pooled_features(self, slots):
        return self.consumed_slots(slots).flatten(1)

    def encode_pooled(self, x, gene_idx=None, encoder=None):
        if encoder not in (None, "global"):
            raise ValueError("Only the shared global encoder is used")
        return self.pooled_features(self.encode_slots(x, gene_idx))


class PoolingSSL(nn.Module):
    def __init__(self, model_config, arm, activation_checkpointing=True):
        super().__init__()
        self.arm = dict(arm)
        self.backbone = PoolingBackbone(model_config, arm, activation_checkpointing)
        d = self.backbone.d_model
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(1000 + torch.initial_seed()).get_state())
            # Preserve the original reconstruction arm's head initialization.
            self.projector = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
            self.decoder = nn.Sequential(nn.Linear(2*d, 2*d), nn.GELU(), nn.Linear(2*d, 1))
        self.query_attention = None
        if arm["decoder"] == "query":
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(torch.Generator().manual_seed(3000 + torch.initial_seed()).get_state())
                self.query_attention = nn.MultiheadAttention(d, model_config["n_heads"],
                                                            dropout=0., batch_first=True)

    def decode(self, slots, target_ids, return_attention=False):
        genes = self.backbone.gene_emb(target_ids)
        values = self.backbone.consumed_slots(slots)
        attention = None
        if self.query_attention is None:
            context = values[:, :1, :].expand(-1, target_ids.shape[1], -1)
        else:
            context, attention = self.query_attention(genes, values, values,
                need_weights=return_attention, average_attn_weights=False)
        prediction = self.decoder(torch.cat((context, genes), dim=-1)).squeeze(-1)
        return (prediction, attention) if return_attention else prediction

    def forward(self, x, context, target):
        a = self.backbone.encode_slots(x.gather(1, context), context)
        b = self.backbone.encode_slots(x.gather(1, target), target)
        loss = .5 * (F.mse_loss(self.decode(a, target), x.gather(1, target))
                     + F.mse_loss(self.decode(b, context), x.gather(1, context)))
        return loss, (a, b)
