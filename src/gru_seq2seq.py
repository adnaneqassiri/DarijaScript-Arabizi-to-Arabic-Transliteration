"""Character-level GRU encoder–decoder for transliteration."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .attention import AdditiveAttention
from .character_embeddings import CharacterEmbeddings


class GRUSeq2Seq(nn.Module):
    """GRU encoder–decoder with optional bidirectionality and additive attention.

    Inputs are batch-first, right-padded token IDs. Targets passed to ``loss``
    must start with BOS and end with EOS before any padding. The encoder's final
    hidden state initializes the decoder. Embedding dimensions and dropout are
    defined by CharacterEmbeddings; GRU width and depth are configurable.
    """

    def __init__(self, source_vocab_size: int, target_vocab_size: int, *,
                 hidden_size: int = 128, num_layers: int = 1,
                 bidirectional_encoder: bool = False, use_attention: bool = False,
                 source_pad_id: int = 0, target_pad_id: int = 0) -> None:
        super().__init__()
        self.source_pad_id = source_pad_id
        self.target_pad_id = target_pad_id
        self.bidirectional_encoder = bidirectional_encoder
        self.use_attention = use_attention
        self.embeddings = CharacterEmbeddings(source_vocab_size, target_vocab_size,
                                               source_pad_id=source_pad_id,
                                               target_pad_id=target_pad_id)
        self.encoder = nn.GRU(64, hidden_size, num_layers=num_layers, batch_first=True,
                              bidirectional=bidirectional_encoder)
        if bidirectional_encoder:
            self.encoder_bridge = nn.Linear(2 * hidden_size, hidden_size)
        encoder_size = hidden_size * (2 if bidirectional_encoder else 1)
        if use_attention:
            self.attention = AdditiveAttention(encoder_size, hidden_size)
        context_size = encoder_size if use_attention else 0
        self.decoder = nn.GRU(64 + context_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.output_projection = nn.Linear(hidden_size + context_size, target_vocab_size)

    def encode(self, source_ids: torch.Tensor) -> torch.Tensor:
        """Encode nonempty, right-padded source sequences into hidden states."""
        if source_ids.ndim != 2 or source_ids.size(0) == 0 or source_ids.size(1) == 0:
            raise ValueError("source_ids must have shape (batch, nonempty sequence)")
        mask = source_ids.ne(self.source_pad_id)
        lengths = mask.sum(dim=1)
        if (lengths == 0).any() or ((~mask[:, :-1]) & mask[:, 1:]).any():
            raise ValueError("source sequences must be nonempty and right-padded")
        embedded = self.embeddings.embed_source(source_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, hidden = self.encoder(packed)
        if self.bidirectional_encoder:
            # PyTorch interleaves forward and backward states for each layer.
            hidden = torch.tanh(self.encoder_bridge(torch.cat((hidden[0::2], hidden[1::2]), dim=-1)))
        if self.use_attention:
            outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=source_ids.size(1))
            return outputs, hidden, mask
        return hidden

    def attend(self, encoder_outputs, hidden, mask):
        """Return the attention context and masked source weights."""
        if not self.use_attention:
            raise ValueError("attention is not enabled")
        return self.attention(encoder_outputs, hidden, mask)

    def decode_step(self, token_ids, hidden, encoder_outputs, mask):
        context, weights = self.attend(encoder_outputs, hidden, mask)
        output, hidden = self.decoder(torch.cat((self.embeddings.embed_target(token_ids), context), dim=-1), hidden)
        logits = self.output_projection(torch.cat((output, context), dim=-1)).squeeze(1)
        return logits, hidden, weights

    def forward(self, source_ids: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        """Return teacher-forced logits of shape (batch, target length, vocabulary)."""
        if decoder_input_ids.ndim != 2 or decoder_input_ids.size(0) != source_ids.size(0) or decoder_input_ids.size(1) == 0:
            raise ValueError("decoder inputs must have shape (source batch, nonempty sequence)")
        encoded = self.encode(source_ids)
        if self.use_attention:
            encoder_outputs, hidden, mask = encoded
            logits = []
            for t in range(decoder_input_ids.size(1)):
                step, hidden, _ = self.decode_step(decoder_input_ids[:, t:t + 1], hidden, encoder_outputs, mask)
                logits.append(step)
            return torch.stack(logits, dim=1)
        outputs, _ = self.decoder(self.embeddings.embed_target(decoder_input_ids), encoded)
        return self.output_projection(outputs)

    def loss(self, source_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """Predict each next target token with cross-entropy, ignoring padding."""
        if target_ids.ndim != 2 or target_ids.size(1) < 2:
            raise ValueError("targets must have shape (batch, sequence) with at least two tokens")
        labels = target_ids[:, 1:]
        if not labels.ne(self.target_pad_id).any():
            raise ValueError("targets must contain at least one non-padding label")
        logits = self(source_ids, target_ids[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                               ignore_index=self.target_pad_id)

    @torch.no_grad()
    def greedy_decode(self, source_ids: torch.Tensor, *, bos_id: int, eos_id: int,
                      max_new_tokens: int) -> torch.Tensor:
        """Generate up to max_new_tokens IDs, excluding BOS and including EOS.

        Finished sequences are padded after EOS. Call eval() before inference
        to disable embedding dropout.
        """
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        encoded = self.encode(source_ids)
        if self.use_attention:
            encoder_outputs, hidden, mask = encoded
        else:
            hidden = encoded
        current = source_ids.new_full((source_ids.size(0), 1), bos_id)
        finished = torch.zeros(source_ids.size(0), dtype=torch.bool, device=source_ids.device)
        generated = []
        for _ in range(max_new_tokens):
            if self.use_attention:
                logits, hidden, _ = self.decode_step(current, hidden, encoder_outputs, mask)
            else:
                output, hidden = self.decoder(self.embeddings.embed_target(current), hidden)
                logits = self.output_projection(output[:, -1])
            predicted = logits.argmax(dim=-1)
            predicted = predicted.masked_fill(finished, self.target_pad_id)
            generated.append(predicted)
            finished |= predicted.eq(eos_id)
            if finished.all():
                break
            current = predicted.unsqueeze(1)
        return torch.stack(generated, dim=1)


class BiGRUAttention(GRUSeq2Seq):
    """Configure the shared model as a bidirectional GRU with attention."""

    def __init__(self, source_vocab_size: int, target_vocab_size: int, *,
                 hidden_size: int = 128, num_layers: int = 1,
                 source_pad_id: int = 0, target_pad_id: int = 0):
        super().__init__(source_vocab_size, target_vocab_size, hidden_size=hidden_size,
                         num_layers=num_layers, bidirectional_encoder=True, use_attention=True,
                         source_pad_id=source_pad_id, target_pad_id=target_pad_id)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Also accept checkpoints from the original BiGRUAttention class."""
        prefixes = {"bridge.": "encoder_bridge.",
                    "attention_encoder.": "attention.encoder_projection.",
                    "attention_decoder.": "attention.decoder_projection.",
                    "attention_score.": "attention.score."}
        converted = OrderedDict()
        for key, value in state_dict.items():
            for old, new in prefixes.items():
                if key.startswith(old):
                    key = new + key[len(old):]
                    break
            converted[key] = value
        return super().load_state_dict(converted, strict=strict, assign=assign)
