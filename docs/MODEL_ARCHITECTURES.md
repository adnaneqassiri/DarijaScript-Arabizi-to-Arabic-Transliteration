# Model architectures: implementation inventory

This inventory describes the current working-tree implementation and the configurations in the three neural-model notebooks. M0, M1, M2 and M3 label the models in the comparison. Neural dimensions and parameter counts below use the current notebook configurations and the checked-in vocabularies; they are not claims about every historical run. The classes are configurable, and their constructor defaults are hidden size 128 and one layer. For example, `runs/20261130T193610Z-4ab86c20/config.json` records an M3 configuration with hidden size 256, while `runs/20261128T225752Z-a5e8a620/config.json` records an M1 run with hidden size 128 and one layer. Use each run's own configuration and vocabulary when describing that run.

## M0 — Rule-based character mapping

Source: `ARABIZI_TO_ARABIC` and `naive_mapping_transliterate` in `notebooks/characterlevel_transliterate.ipynb`, cells 1–2. The complete dictionary is:

```python
{
    "2": "ء", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "ه", "9": "ق",
    "ch": "ش", "sh": "ش", "kh": "خ", "gh": "غ", "dh": "ذ", "th": "ث",
    "ou": "و", "oo": "و", "aa": "ا", "ee": "ي", "ii": "ي",
    "a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "", "f": "ف",
    "g": "گ", "h": "ه", "i": "ي", "j": "ج", "k": "ك", "l": "ل",
    "m": "م", "n": "ن", "o": "و", "p": "پ", "q": "ق", "r": "ر",
    "s": "س", "t": "ت", "u": "و", "v": "ڤ", "w": "و", "x": "كس",
    "y": "ي", "z": "ز"
}
```

Diagram flow: input text → lowercase → scan left to right → at each position test keys sorted by descending length → append the first matching value and advance by the key length, or copy the current character and advance by one → join the output. Thus digraphs take priority over individual characters; equal-length ties retain dictionary order. Unmatched characters, including spaces and punctuation, are copied after lowercasing. A standalone `e` is deleted, while `x` expands to two Arabic characters. There are no learned parameters.

Actual outputs from the function:

| Input | Output |
|---|---|
| `Salam` | `سالام` |
| `ch7al` | `شحال` |
| `3afak fin?` | `عافاك فين?` |

The mapping and application to validation data are implemented. The notebook's final evaluation cell imports `scripts.metrics`, which is absent in the current tree; the mapping itself does not depend on that cell.

## Shared neural-model conventions

Sources: `src/character_tokenizer.py` (`CharacterTokenizer`), `src/character_embeddings.py` (`CharacterEmbeddings`), `src/gru_seq2seq.py` (`GRUSeq2Seq`, `BiGRUAttention`), and the [M1](../notebooks/M1:gru_training_evaluation.ipynb), [M2](../notebooks/M2:bigru_training_evaluation.ipynb), and [M3](../notebooks/M3:bigru_attention_training_evaluation.ipynb) notebooks (configuration, data loader and model construction cells).

- The saved training-derived vocabularies `data/processed/source_vocab.json` and `data/processed/target_vocab.json` have **76** and **92** entries, respectively, including PAD=0, UNK=1, BOS=2 and EOS=3. Unseen characters map to UNK. Separate, trainable source and target embedding tables have width **64**, with padding index 0 and embedding dropout **0.1** during training. The GRUs use PyTorch's default recurrent dropout **0**, including between layers; evaluation disables embedding dropout.
- Notebook loaders append EOS to source characters and surround target characters with BOS and EOS; sequences are right-padded. `encode` packs source embeddings using non-padding lengths. Training `loss` sends `target_ids[:, :-1]` to `forward`, predicts `target_ids[:, 1:]` with teacher forcing, and ignores padding labels. `greedy_decode` starts with BOS, feeds each argmax back, stops when all sequences reach EOS or the configured length limit, and pads already finished sequences. The notebooks set the limit to 150.
- In shapes below, **B** = batch size, **S** = padded source length, and **T** = decoder input length (target length minus one in `loss`). Counts were computed by instantiating the current classes with these vocabulary sizes and notebook settings, summing all parameter elements and those with `requires_grad`; no training or checkpoint loading was needed. Embedding padding rows are included in these counts even though they do not receive embedding gradients.

## M1 — GRU encoder–decoder

Current notebook: `notebooks/M1:gru_training_evaluation.ipynb`, `CONFIG` sets `hidden_size=128`, `num_layers=2`, `bidirectional_encoder=False`; `use_attention` is omitted and defaults to false. The encoder and decoder are both unidirectional two-layer GRUs with hidden width 128.

Diagram / forward flow (`GRUSeq2Seq.encode` and `forward`):

1. Source IDs **(B, S)** → source embedding and dropout **(B, S, 64)** → length-based packing → encoder GRU. Its final hidden tensor is **(2, B, 128)**; intermediate encoder outputs are not passed to the decoder.
2. The encoder final hidden tensor directly initializes the corresponding decoder layers, with no bridge.
3. Teacher-forced decoder input IDs **(B, T)** → target embedding and dropout **(B, T, 64)** → decoder GRU initialized as above → decoder outputs **(B, T, 128)** and final hidden **(2, B, 128)**.
4. `output_projection`, a biased `Linear(128, 92)`, independently transforms decoder outputs into logits **(B, T, 92)**. Greedy inference instead applies this projection at each generated step.

Total parameters: **369,756**; trainable parameters: **369,756**.

## M2 — Bidirectional GRU encoder–decoder

Current notebook: `notebooks/M2:bigru_training_evaluation.ipynb`, `CONFIG` sets `hidden_size=128`, `num_layers=2`, `bidirectional_encoder=True`, and `use_attention=False`. Its training and decoding settings match M1 and M3.

`GRUSeq2Seq.encode` packs the embedded source and produces final states **(4, B, 128)**. For each layer it concatenates the two directions to **(2, B, 256)**, then applies the shared `Linear(256, 128)` bridge and `tanh`. The resulting **(2, B, 128)** tensor initializes the decoder. The decoder takes target embeddings **(B, T, 64)**, produces **(B, T, 128)** outputs, and projects them with a biased `Linear(128, 92)` to **(B, T, 92)** logits.

Total parameters: **674,524**; trainable parameters: **674,524**.

## M3 — Bidirectional GRU with additive attention

Current notebook: `notebooks/M3:bigru_attention_training_evaluation.ipynb`, `CONFIG` sets `hidden_size=128` and `num_layers=2`. `BiGRUAttention` enables the bidirectional encoder and attention in `GRUSeq2Seq`. The two-layer encoder has width **128 per direction**; the two-layer decoder has width **128**.

Diagram / forward flow (`GRUSeq2Seq.encode`, `decode_step`, `forward`; `AdditiveAttention.forward` in `src/attention.py`):

1. Source IDs **(B, S)** → source embedding and dropout **(B, S, 64)** → pack by non-padding length → bidirectional encoder GRU. Unpacked encoder outputs are **(B, S, 256)**, the concatenation of forward and backward outputs at each position. The raw final hidden tensor is **(4, B, 128)**, interleaved by layer and direction.
2. For each layer, concatenate its forward and backward final states → **(2, B, 256)** → shared biased `Linear(256, 128)` (`encoder_bridge`) → `tanh` → decoder initial hidden **(2, B, 128)**.
3. Before each decoder step, use the previous top-layer decoder hidden state **(B, 128)** as the attention query and all encoder outputs **(B, S, 256)** as values. Attention scores have shape **(B, S)**. The source mask is `source_ids != source_pad_id`; padding scores become negative infinity before softmax over S, giving padding weight zero. The weighted sum of encoder outputs yields context **(B, 1, 256)**; attention weights are **(B, S)**.
4. Current target token IDs **(B, 1)** → target embedding and dropout **(B, 1, 64)**; concatenate the context → decoder input **(B, 1, 320)** → decoder GRU → output **(B, 1, 128)** and updated hidden **(2, B, 128)**.
5. Concatenate the same context with the decoder output → **(B, 1, 384)** → biased `Linear(384, 92)` (`output_projection`) → step logits **(B, 92)**. Stack all T steps to obtain **(B, T, 92)**. During greedy inference the next token comes from the step logits.

The implemented attention is additive: for encoder output `h_i` and previous top decoder state `s`, `score_i = vᵀ tanh(W_enc h_i + W_dec s)`, followed by masked softmax and `context = Σ_i weight_i h_i`. `W_enc` is `Linear(256, 128, bias=False)`, `W_dec` is `Linear(128, 128, bias=False)`, and `vᵀ` is `Linear(128, 1, bias=False)`. Context is computed before the GRU step and concatenated both to its input and to its output.

Total parameters: **845,660**; trainable parameters: **845,660**.

## Comparison

| Property | M0 | M1: current notebook | M2: current notebook | M3: current notebook |
|---|---|---|---|---|
| Processing | Longest-key character mapping | Character GRU encoder–decoder | Bidirectional character GRU encoder–decoder | Bidirectional character GRU encoder–decoder with additive attention |
| Source / target vocabulary | Mapping keys / mapped strings | 76 / 92 | 76 / 92 | 76 / 92 |
| Source / target embeddings | None | 64 / 64 | 64 / 64 | 64 / 64 |
| Encoder / decoder layers | None | 2 / 2 | 2 / 2 | 2 / 2 |
| Encoder / decoder hidden widths | None | 128 / 128 | 128 per direction / 128 | 128 per direction / 128 |
| Encoder-to-decoder transfer | None | Final state directly | Concatenate directions, linear bridge, tanh | Concatenate directions, linear bridge, tanh |
| Attention / context | None | None | None | Masked additive / 256 |
| Output | Mapped text | Linear 128 → 92 logits | Linear 128 → 92 logits | Linear 384 → 92 logits |
| Parameters, total / trainable | 0 / 0 | 369,756 / 369,756 | 674,524 / 674,524 | 845,660 / 845,660 |

The architectures and greedy decoding described above are implemented, including the optional attention and bidirectionality paths. The notebook configurations specify executable model constructions; their presence alone does not establish that a particular configuration was trained or evaluated. Historical configurations can differ from the current notebooks.
