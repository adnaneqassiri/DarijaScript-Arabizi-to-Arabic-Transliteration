import tempfile
import unittest
from pathlib import Path

from scripts.build_vocabularies import build_vocabularies
from scripts.character_tokenizer import CharacterTokenizer


class BuildVocabulariesTests(unittest.TestCase):
    def test_builds_separate_saved_vocabularies_from_training_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.csv"
            train.write_text("Darija_latin,Darija_arabic\nsalam,سلام\n", encoding="utf-8")
            (root / "val.csv").write_text("Darija_latin,Darija_arabic\nz,ظ\n", encoding="utf-8")
            source, target = build_vocabularies(train, root / "vocab")
            self.assertEqual(source.encode("z"), [source.unk_id])
            self.assertEqual(target.encode("ظ"), [target.unk_id])
            self.assertEqual(source.encode("س"), [source.unk_id])
            self.assertEqual(target.encode("s"), [target.unk_id])
            for name, tokenizer in (("source", source), ("target", target)):
                loaded = CharacterTokenizer.load(root / "vocab" / f"{name}_vocab.json")
                self.assertEqual(loaded.id_to_token, tokenizer.id_to_token)

    def test_rejects_missing_columns_and_empty_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.csv"
            for content in ("other\nvalue\n", "Darija_latin,Darija_arabic\n"):
                train.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_vocabularies(train, root / "vocab")


if __name__ == "__main__":
    unittest.main()
