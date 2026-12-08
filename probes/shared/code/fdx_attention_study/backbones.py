"""Matched-initialization attention backbones compatible with frozen probes.

Every candidate starts from the original study's ISAB128 master encoder. SAB
blocks reuse that block's second MAB, so shared embeddings, feed-forward layers,
attention projections and PMA retain the master's exact initial values. Removing
the inducing-point MAB reduces the parameter count; this is not parameter matched.
"""

import torch
from torch import nn

from fdx_pretraining_study.model import StudyBackbone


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
