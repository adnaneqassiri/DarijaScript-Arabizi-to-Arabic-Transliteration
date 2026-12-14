# DarijaScript: Arabizi-to-Arabic transliteration

This project explores methods for transliterating Moroccan Darija written in
Arabizi into Arabic script. The character-level notebook contains a simple
mapping baseline. The shared evaluation protocol is described in
[Testing and Validation](Resources/TESTING_STRATEGY.md).

## Setup

From the project root, create an environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

## Data

`data/raw/` contains the DODa-10K data downloaded from
[MBZUAI-Paris/DODa-10K](https://huggingface.co/datasets/MBZUAI-Paris/DODa-10K).
The CSV is the input to the cleaning script; the Parquet file is an additional
copy of the downloaded data. Consult the source for dataset terms and details.
The tracked files in `data/processed/` are the fixed train, validation and test
splits and the split manifest. Use validation for development and reserve test
for final evaluation. Do not regenerate or change the tracked splits to improve
results.

To download the source again, run `python src/download_data.py`. This writes
to `data/raw/` and can overwrite the tracked raw files. To inspect how splits
would be generated without overwriting the fixed ones, run:

```bash
python src/data_cleaning.py --output-dir /tmp/darijascript-prepared
```

The script defaults to writing into `data/processed/`, so use the explicit
output directory above when checking the cleaning process. Its seed defaults to
42 and can be set with `--seed`. The cleaning notebook uses the same functions
and does not overwrite the splits.

## Character tokenizer

`CharacterTokenizer` builds a deterministic character vocabulary and supports
encoding, decoding, and saving it for later inference. The saved vocabularies in
`data/processed/source_vocab.json` and `data/processed/target_vocab.json` are
built from the fixed training split only. Rebuild them with:

```bash
python src/build_vocabularies.py
```

The command accepts `--train` and `--output-dir` for other datasets or output
locations. You can also build separate vocabularies directly in Python:

```python
import pandas as pd
from src.character_tokenizer import CharacterTokenizer

train = pd.read_csv("data/processed/train.csv")
source = CharacterTokenizer(train["Darija_latin"])
target = CharacterTokenizer(train["Darija_arabic"])
ids = source.encode("salam", add_bos=True, add_eos=True)
text = source.decode(ids)
source.save("source_vocab.json")
source = CharacterTokenizer.load("source_vocab.json")
```

The special IDs are `pad_id`, `unk_id`, `bos_id`, and `eos_id`. Unseen
characters encode as `unk_id`; decoding skips special tokens by default. Pass
`skip_special_tokens=False` to see their textual representations. Text is not
normalized automatically. Calling `fit` replaces the existing vocabulary.

## Character embeddings

`CharacterEmbeddings` provides independent, randomly initialized and trainable
64-dimensional source and target embedding tables, with 0.1 dropout. Padding
vectors are kept at zero. Load the saved training vocabularies to size the tables:

```python
import torch
from src.character_tokenizer import CharacterTokenizer
from src.character_embeddings import CharacterEmbeddings

source = CharacterTokenizer.load("data/processed/source_vocab.json")
target = CharacterTokenizer.load("data/processed/target_vocab.json")
embeddings = CharacterEmbeddings(len(source), len(target),
                                 source_pad_id=source.pad_id,
                                 target_pad_id=target.pad_id)
source_ids = torch.tensor([source.encode("salam", add_eos=True)])
target_ids = torch.tensor([target.encode("سلام", add_bos=True, add_eos=True)])
source_vectors = embeddings.embed_source(source_ids)
target_vectors = embeddings.embed_target(target_ids)
```

Each output has one 64-dimensional vector per input token. Call `embeddings.eval()`
to disable dropout for evaluation; training is enabled by default. These tables
are building blocks for a model and must be trained with that model.

## GRU encoder–decoder

`GRUSeq2Seq` combines the character embeddings with a unidirectional GRU
encoder and decoder, followed by a vocabulary projection. The default hidden
size is 128 with one layer; both are configurable. Set `bidirectional_encoder=True`
to use both encoder directions with a learned bridge to the decoder. It uses no attention. Source
and target tensors are batch-first and right-padded. Add EOS to each source;
targets must start with BOS and end with EOS before padding.

```python
import torch
from src.character_tokenizer import CharacterTokenizer
from src.gru_seq2seq import GRUSeq2Seq

source = CharacterTokenizer.load("data/processed/source_vocab.json")
target = CharacterTokenizer.load("data/processed/target_vocab.json")
model = GRUSeq2Seq(len(source), len(target), source_pad_id=source.pad_id,
                   target_pad_id=target.pad_id)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
source_ids = torch.tensor([source.encode("salam", add_eos=True)])
target_ids = torch.tensor([target.encode("سلام", add_bos=True, add_eos=True)])
model.train()
optimizer.zero_grad()
loss = model.loss(source_ids, target_ids)  # teacher forcing, ignores padding
loss.backward()
optimizer.step()

model.eval()
generated = model.greedy_decode(source_ids, bos_id=target.bos_id,
                                eos_id=target.eos_id, max_new_tokens=100)
print(target.decode(generated[0].tolist()))
```

This example demonstrates one training step; it does not train a useful model.
Greedy decoding returns IDs after BOS, including EOS when generated, and pads
finished sequences in a batch. Evaluate a trained model on the validation split
according to the testing strategy and record the decoding length limit.

The shared `GRUSeq2Seq` also supports `use_attention=True`, with either a
unidirectional or bidirectional encoder. Additive attention is implemented in
`src/attention.py`. `BiGRUAttention` in `src/gru_seq2seq.py` configures the
shared model with both bidirectionality and attention, and can load checkpoints
from the earlier BiGRU attention implementation.

## Training notebooks

Run the cells in order for the model you want to train.

- [M1 — GRU encoder–decoder](./notebooks/M1:gru_training_evaluation.ipynb)
- [M2 — Bidirectional GRU encoder–decoder](./notebooks/M2:bigru_training_evaluation.ipynb)
- [M3 — Bidirectional GRU with attention](./notebooks/M3:bigru_attention_training_evaluation.ipynb)

Each notebook selects a checkpoint using validation CER and evaluates it on the
test split. Each run saves its configuration, vocabulary copies, training
history, checkpoint, test predictions, and metrics under `runs/`.

## Evaluation and tests

Open `notebooks/characterlevel_transliterate.ipynb` to run the baseline on the
validation split. `src/metrics.py` provides DataFrame and CSV interfaces for
CER, WER, and exact match; see the testing strategy for examples and scoring
rules. Run the tests from the project root with:

```bash
python -m unittest discover -s tests -v
```
