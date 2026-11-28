import json
import tempfile
import unittest
from pathlib import Path

from scripts.character_tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def test_round_trip_and_deterministic_vocabulary(self):
        tokenizer = CharacterTokenizer(["salam 3lik", "سلام!"])
        other = CharacterTokenizer(["سلام!", "salam 3lik"])
        self.assertEqual(tokenizer.id_to_token, other.id_to_token)
        ids = tokenizer.encode("سلام!", add_bos=True, add_eos=True)
        self.assertEqual(ids[0], tokenizer.bos_id)
        self.assertEqual(ids[-1], tokenizer.eos_id)
        self.assertEqual(tokenizer.decode(ids), "سلام!")
        self.assertEqual(tokenizer.decode(ids, skip_special_tokens=False), "<bos>سلام!<eos>")

    def test_unknown_empty_and_invalid_id(self):
        tokenizer = CharacterTokenizer(["ab"])
        self.assertEqual(tokenizer.encode("az"), [tokenizer.token_to_id["a"], tokenizer.unk_id])
        self.assertEqual(tokenizer.decode([tokenizer.unk_id], skip_special_tokens=False), "<unk>")
        self.assertEqual(tokenizer.encode(""), [])
        with self.assertRaises(ValueError):
            tokenizer.decode([-1])

    def test_save_load_and_invalid_vocabulary(self):
        tokenizer = CharacterTokenizer(["darija دارجة"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"
            tokenizer.save(path)
            loaded = CharacterTokenizer.load(path)
            self.assertEqual(loaded.encode("دارجة"), tokenizer.encode("دارجة"))
            path.write_text(json.dumps(["<pad>", "<unk>", "<bos>", "<eos>", "a", "a"]))
            with self.assertRaises(ValueError):
                CharacterTokenizer.load(path)

    def test_fit_replaces_vocabulary_and_validates_input(self):
        tokenizer = CharacterTokenizer(["abc"])
        tokenizer.fit(["x"])
        self.assertEqual(tokenizer.encode("a"), [tokenizer.unk_id])
        with self.assertRaises(TypeError):
            tokenizer.fit("abc")


if __name__ == "__main__":
    unittest.main()
