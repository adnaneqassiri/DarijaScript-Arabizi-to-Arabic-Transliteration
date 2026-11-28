"""Trainable character embeddings for source and target token IDs."""

import torch
from torch import nn


class CharacterEmbeddings(nn.Module):
    """Embed source and target IDs with independent 64-dimensional tables.

    Vocabulary sizes must include the special tokens. Padding IDs default to
    zero, matching CharacterTokenizer; padding vectors do not receive gradients.
    Dropout is active in training mode and disabled in evaluation mode.
    """

    def __init__(
        self,
        source_vocab_size: int,
        target_vocab_size: int,
        *,
        source_pad_id: int = 0,
        target_pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.source_embedding = nn.Embedding(source_vocab_size, 64, padding_idx=source_pad_id)
        self.target_embedding = nn.Embedding(target_vocab_size, 64, padding_idx=target_pad_id)
        self.dropout = nn.Dropout(0.1)

    def embed_source(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return source embeddings with shape ``(*token_ids.shape, 64)``."""
        return self.dropout(self.source_embedding(token_ids))

    def embed_target(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return target embeddings with shape ``(*token_ids.shape, 64)``."""
        return self.dropout(self.target_embedding(token_ids))
