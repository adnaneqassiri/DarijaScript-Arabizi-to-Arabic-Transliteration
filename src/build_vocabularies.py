"""Build source and target character vocabularies from a training CSV."""

import argparse
import csv
from pathlib import Path

try:
    from .character_tokenizer import CharacterTokenizer
except ImportError:  # Support running this file directly.
    from character_tokenizer import CharacterTokenizer

PROJECT_DIR = Path(__file__).resolve().parent.parent


def build_vocabularies(train_path: str | Path, output_dir: str | Path) -> tuple[CharacterTokenizer, CharacterTokenizer]:
    """Read training pairs and save their independent character vocabularies."""
    with Path(train_path).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required = {"Darija_latin", "Darija_arabic"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Training CSV must contain Darija_latin and Darija_arabic columns")
        source_texts, target_texts = [], []
        for row in reader:
            if not row["Darija_latin"] or not row["Darija_arabic"]:
                raise ValueError("Training CSV contains an empty source or target")
            source_texts.append(row["Darija_latin"])
            target_texts.append(row["Darija_arabic"])
    if not source_texts:
        raise ValueError("Training CSV contains no examples")
    source = CharacterTokenizer(source_texts)
    target = CharacterTokenizer(target_texts)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source.save(output_dir / "source_vocab.json")
    target.save(output_dir / "target_vocab.json")
    return source, target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROJECT_DIR / "data/processed/train.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "data/processed")
    args = parser.parse_args()
    source, target = build_vocabularies(args.train, args.output_dir)
    print(f"Source vocabulary: {len(source)} tokens; target vocabulary: {len(target)} tokens (including special tokens).")


if __name__ == "__main__":
    main()
