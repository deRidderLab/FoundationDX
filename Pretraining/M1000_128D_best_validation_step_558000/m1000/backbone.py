"""Unchanged source definitions for the shared ISAB/PMA backbone."""
import copy
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from . import native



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




class SelfAttentionBlock(nn.Module):
    """Direct gene self-attention, with exact all-key query chunking in eval.

    Chunking changes neither the key/value set nor the attention normalization.
    It bounds inference intermediates for full-transcriptome frozen probes.
    Training uses one native call to preserve the native dropout RNG behavior.
    The ``mab2`` attribute also preserves the frozen no-token-mixing control API.
    """

    def __init__(self, source, query_chunk_size=1024):
        super().__init__()
        if query_chunk_size < 1:
            raise ValueError("query_chunk_size must be positive")
        self.mab2 = source.mab2
        self.query_chunk_size = int(query_chunk_size)

    def forward(self, x):
        if self.training or x.shape[1] <= self.query_chunk_size:
            return self.mab2(x, x)
        return torch.cat(
            [self.mab2(q, x) for q in x.split(self.query_chunk_size, dim=1)],
            dim=1,
        )



class AttentionBackbone(StudyBackbone):
    """ISAB128, direct SAB, or alternating ISAB/SAB with shared master init.

    ``mixed`` uses ISAB in layers 1/3 and direct SAB in layers 2/4. The inherited
    CheckpointedEncoder implements activation checkpointing and retains the
    existing encode_tokens/encode_pooled and global_encoder inspection APIs.
    ``isab128`` performs no architectural modification to the old study model.
    """

    def __init__(self, model_config, backbone_name, activation_checkpointing=True):
        if backbone_name not in {"isab128", "sab", "mixed"}:
            raise ValueError(f"Unknown attention backbone: {backbone_name!r}")
        if model_config.get("architecture", "shared_encoder") != "shared_encoder":
            raise ValueError("Attention study requires a shared_encoder architecture")
        super().__init__(
            model_config,
            {"encoder": "isab128"},
            activation_checkpointing=activation_checkpointing,
        )
        self.backbone_name = backbone_name
        if backbone_name != "isab128":
            self.global_encoder.isabs = nn.ModuleList(
                SelfAttentionBlock(block)
                if backbone_name == "sab" or index % 2 == 1
                else block
                for index, block in enumerate(self.global_encoder.isabs)
            )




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

