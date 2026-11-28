"""A small, reusable character tokenizer for transliteration models."""

import json
from pathlib import Path
from typing import Iterable


class CharacterTokenizer:
    """Map Unicode characters to IDs using a vocabulary built from training text.

    Special IDs are fixed: padding (0), unknown (1), beginning (2), and end
    (3). Text is used as provided; normalize it before fitting and encoding if
    your application requires normalization.
    """

    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"
    SPECIAL_TOKENS = (PAD, UNK, BOS, EOS)

    def __init__(self, texts: Iterable[str] | None = None):
        self.id_to_token = list(self.SPECIAL_TOKENS)
        self.token_to_id = {token: i for i, token in enumerate(self.id_to_token)}
        if texts is not None:
            self.fit(texts)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    @property
    def bos_id(self) -> int:
        return 2

    @property
    def eos_id(self) -> int:
        return 3

    def __len__(self) -> int:
        return len(self.id_to_token)

    def fit(self, texts: Iterable[str]) -> "CharacterTokenizer":
        """Replace the vocabulary with characters found in the supplied texts."""
        if isinstance(texts, str):
            raise TypeError("texts must be an iterable of strings, not a single string")
        characters = set()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("each text must be a string")
            characters.update(text)
        self.id_to_token = list(self.SPECIAL_TOKENS) + sorted(characters)
        self.token_to_id = {token: i for i, token in enumerate(self.id_to_token)}
        return self

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encode text, mapping unseen characters to the unknown ID."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = [self.token_to_id.get(char, self.unk_id) for char in text]
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """Decode IDs; unknown tokens are shown as <unk> when not skipped."""
        tokens = []
        for index in ids:
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self):
                raise ValueError(f"Invalid token ID: {index!r}")
            if not skip_special_tokens or index >= len(self.SPECIAL_TOKENS):
                tokens.append(self.id_to_token[index])
        return "".join(tokens)

    def save(self, path: str | Path) -> None:
        """Save the ordered vocabulary as UTF-8 JSON."""
        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(self.id_to_token, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "CharacterTokenizer":
        """Load a vocabulary saved by :meth:`save`."""
        with Path(path).open(encoding="utf-8") as file:
            tokens = json.load(file)
        if (not isinstance(tokens, list)
                or tokens[:len(cls.SPECIAL_TOKENS)] != list(cls.SPECIAL_TOKENS)
                or any(not isinstance(token, str) or len(token) != 1
                       for token in tokens[len(cls.SPECIAL_TOKENS):])
                or len(tokens) != len(set(tokens))):
            raise ValueError("Invalid character tokenizer vocabulary")
        tokenizer = cls()
        tokenizer.id_to_token = tokens
        tokenizer.token_to_id = {token: i for i, token in enumerate(tokens)}
        return tokenizer
