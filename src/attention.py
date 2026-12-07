"""Masked additive attention for a recurrent decoder."""

import torch
from torch import nn


class AdditiveAttention(nn.Module):
    """Compute a context vector and weights over valid encoder positions."""

    def __init__(self, encoder_size: int, decoder_size: int):
        super().__init__()
        self.encoder_projection = nn.Linear(encoder_size, decoder_size, bias=False)
        self.decoder_projection = nn.Linear(decoder_size, decoder_size, bias=False)
        self.score = nn.Linear(decoder_size, 1, bias=False)

    def forward(self, encoder_outputs, hidden, mask):
        scores = self.score(torch.tanh(self.encoder_projection(encoder_outputs)
                            + self.decoder_projection(hidden[-1]).unsqueeze(1))).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        return torch.bmm(weights.unsqueeze(1), encoder_outputs), weights
