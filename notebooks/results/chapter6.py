"""Shared artifact loading, verification and plotting for the Chapter 6 notebooks."""

import json
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from math import isclose
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from IPython.display import Image, display
from torch.nn.utils.rnn import pad_sequence

from src.character_tokenizer import CharacterTokenizer
from src.gru_seq2seq import BiGRUAttention, GRUSeq2Seq
from src.metrics import calculate_metrics


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
FIGURES = ROOT / "figures" / "chapter6"
RUN_IDS = {
    "M1": "20261214T163432Z-d722c7f0",
    "M2": "20261213T181453Z-916336d3",
    "M3": "20261130T193633Z-98774137",
}
COLORS = dict(zip(("M0", *RUN_IDS), ("#888888", "#6486AD", "#61967C", "#9877BD")))
NAMES = {"M0": "Rule-based", "M1": "GRU", "M2": "BiGRU", "M3": "BiGRU with attention"}
MODEL_IDS = {"M1": "character_gru_seq2seq", "M2": "character_bigru_seq2seq",
             "M3": "character_bigru_attention"}
EXPECTED_PARAMETERS = {"M0": 0, "M1": 369756, "M2": 674524, "M3": 845660}
EXPECTED_CONFIG = {
    "seed": 42, "epochs": 40, "batch_size": 32, "learning_rate": 0.001,
    "scheduler_factor": 0.5, "scheduler_patience": 2, "min_learning_rate": 1e-6,
    "hidden_size": 128, "num_layers": 2, "max_new_tokens": 150, "decoding": "greedy",
}
METRICS = {"cer": "CER", "wer": "WER", "exact_match": "Exact Match"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    return pd.read_csv(path, dtype={"example_id": str}, keep_default_na=False)


def load_splits():
    manifest = read_json(DATA / "split_manifest.json")
    splits = {name: read_csv(DATA / f"{name}.csv") for name in ("train", "val", "test")}
    seen = set()
    for name, frame in splits.items():
        ids = set(frame["example_id"])
        inputs = set(frame["Darija_latin"])
        assert ids == set(map(str, manifest["splits"][name])) and len(ids) == len(frame), name
        assert seen.isdisjoint(inputs), f"Source text overlap in {name}"
        seen.update(inputs)
    return splits


def verify_learning_rates(history, config, name):
    """Check the recorded rates by replaying scheduler updates without training."""
    optimizer = torch.optim.Adam([torch.zeros(1)], lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config["scheduler_factor"],
        patience=config["scheduler_patience"], min_lr=config["min_learning_rate"],
    )
    for row in history.itertuples(index=False):
        assert isclose(scheduler.get_last_lr()[0], row.learning_rate, abs_tol=1e-12), (name, row.epoch)
        scheduler.step(row.cer)


@dataclass
class Run:
    path: Path
    config: dict
    history: pd.DataFrame
    best_epoch: int
    source: CharacterTokenizer
    target: CharacterTokenizer
    model: GRUSeq2Seq
    parameters: int

    def source_batch(self, texts):
        return pad_sequence(
            [torch.tensor(self.source.encode(text, add_eos=True)) for text in texts],
            batch_first=True, padding_value=self.source.pad_id,
        )

    @torch.inference_mode()
    def predict(self, texts):
        texts = list(texts)
        size = self.config["batch_size"]
        predictions = []
        for offset in range(0, len(texts), size):
            ids = self.model.greedy_decode(
                self.source_batch(texts[offset:offset + size]),
                bos_id=self.target.bos_id, eos_id=self.target.eos_id,
                max_new_tokens=self.config["max_new_tokens"],
            )
            predictions.extend(self.target.decode(row) for row in ids.tolist())
        return predictions

    @torch.inference_mode()
    def validation_loss(self, frame):
        loss_sum = tokens = 0
        size = self.config["batch_size"]
        for start in range(0, len(frame), size):
            batch = frame.iloc[start:start + size]
            labels = pad_sequence(
                [torch.tensor(self.target.encode(text, add_bos=True, add_eos=True))
                 for text in batch["Darija_arabic"]],
                batch_first=True, padding_value=self.target.pad_id,
            )
            count = labels[:, 1:].ne(self.target.pad_id).sum().item()
            loss_sum += self.model.loss(self.source_batch(batch["Darija_latin"]), labels).item() * count
            tokens += count
        return loss_sum / tokens


def load_runs(splits):
    runs = {}
    for name, run_id in RUN_IDS.items():
        path = ROOT / "runs" / run_id
        config = read_json(path / "config.json")
        checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        assert config == checkpoint["config"], name
        assert config["run_id"] == run_id and config["model_id"] == MODEL_IDS[name], name
        for key, expected in EXPECTED_CONFIG.items():
            assert config[key] == expected, (name, key, config[key])
        if name != "M3":
            assert config["bidirectional_encoder"] == (name == "M2"), name
            assert config.get("use_attention", False) is False, name
        source, target = (CharacterTokenizer.load(path / f"{side}_vocab.json")
                          for side in ("source", "target"))
        for side, tokenizer in (("source", source), ("target", target)):
            assert tokenizer.id_to_token == read_json(DATA / f"{side}_vocab.json"), (name, side)

        history = read_csv(path / "training_history.csv")
        assert history["epoch"].tolist() == list(range(1, config["epochs"] + 1)), name
        assert (history["example_count"] == len(splits["val"])).all(), name
        best = history.loc[history["cer"].idxmin()]
        assert int(best["epoch"]) == checkpoint["epoch"], name
        assert isclose(best["cer"], checkpoint["validation_cer"], abs_tol=1e-12), name
        verify_learning_rates(history, config, name)

        options = dict(hidden_size=config["hidden_size"], num_layers=config["num_layers"],
                       source_pad_id=source.pad_id, target_pad_id=target.pad_id)
        if name == "M3":
            model = BiGRUAttention(len(source), len(target), **options)
        else:
            model = GRUSeq2Seq(len(source), len(target),
                              bidirectional_encoder=config["bidirectional_encoder"], **options)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        assert model.encoder.bidirectional == (name != "M1") and model.use_attention == (name == "M3")
        assert model.embeddings.source_embedding.embedding_dim == model.embeddings.target_embedding.embedding_dim == 64
        assert model.embeddings.dropout.p == 0.1 and model.encoder.dropout == model.decoder.dropout == 0
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert parameters == EXPECTED_PARAMETERS[name], (name, parameters)
        assert parameters == sum(t.numel() for t in checkpoint["model_state_dict"].values()), name
        runs[name] = Run(path, config, history, checkpoint["epoch"], source, target, model, parameters)
    return runs


def load_baseline():
    """Load M0's definitions without running its validation and metrics cells."""
    notebook = read_json(ROOT / "notebooks" / "M0:characterlevel_transliterate.ipynb")
    namespace = {}
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith(
            ("ARABIZI_TO_ARABIC = ", "def naive_mapping_transliterate(")
        ):
            exec(compile(source, "M0 notebook definitions", "exec"), namespace)
    return partial(namespace["naive_mapping_transliterate"], mapping=namespace["ARABIZI_TO_ARABIC"])


def verify_test(runs, test, replay=True):
    assert len(test) == 986
    references = test["Darija_arabic"].tolist()
    rule = load_baseline()
    baseline = [rule(text) for text in test["Darija_latin"]]
    results = {"M0": calculate_metrics(references, baseline)}
    checks = [{"Model": "M0", "Test rows": len(test), "Predictions": "Generated from M0 rules",
               "Stored metrics agree": "Unavailable", "Checkpoint replay": "Rule-based"}]
    for name, run in runs.items():
        saved = read_csv(run.path / "test_predictions.csv")
        assert saved["example_id"].tolist() == test["example_id"].tolist(), name
        assert saved["reference"].tolist() == references, name
        assert set(saved["model_id"]) == {run.config["model_id"]}, name
        assert set(saved["run_id"]) == {run.config["run_id"]}, name
        scored = calculate_metrics(references, saved["prediction"])
        stored = read_json(run.path / "test_metrics.json")
        for key, value in scored.items():
            assert isclose(stored[key], value, abs_tol=1e-12), (name, key)
        replay_status = "Skipped"
        if replay:
            predicted = run.predict(test["Darija_latin"])
            matches = sum(a == b for a, b in zip(predicted, saved["prediction"], strict=True))
            replay_status = f"{matches:,}/{len(test):,} exact predictions"
        checks.append({"Model": name, "Test rows": len(saved), "Predictions": "Saved test CSV",
                       "Stored metrics agree": True, "Checkpoint replay": replay_status})
        results[name] = scored
    return results, pd.DataFrame(checks).set_index("Model")


def setup_plots():
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.2,
                         "grid.linewidth": 0.6, "legend.frameon": False})


def show_export(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=135, bbox_inches="tight")
    display(Image(data=buffer.getvalue()))
    plt.close(fig)
