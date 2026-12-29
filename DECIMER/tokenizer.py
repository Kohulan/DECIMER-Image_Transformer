"""A small stand-in for the Keras Tokenizer that decimer 2.x loaded from a pickle.

decimer 2.x unpickled a keras.preprocessing.text.Tokenizer, which needs TensorFlow.
decimer 3 reads the same vocabulary from tokenizer.json and keeps the attributes and
methods that code used: index_word, word_index, texts_to_sequences() and
sequences_to_texts().
"""
import json
from typing import Dict, Iterable, List, Optional


class Tokenizer:
    """Word-level tokenizer with the attributes of the Keras Tokenizer of decimer 2.x."""

    def __init__(
        self,
        index_word: Dict[int, str],
        num_words: Optional[int] = None,
        oov_token: Optional[str] = None,
        split: str = " ",
        lower: bool = False,
        filters: str = "",
        char_level: bool = False,
        document_count: int = 0,
    ):
        self.index_word = {int(index): word for index, word in index_word.items()}
        self.word_index = {word: index for index, word in self.index_word.items()}
        self.num_words = num_words
        self.oov_token = oov_token
        self.split = split
        self.lower = lower
        self.filters = filters
        self.char_level = char_level
        self.document_count = document_count

    @classmethod
    def from_json(cls, path) -> "Tokenizer":
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return cls(**data)

    def to_json(self, path) -> None:
        data = {
            "index_word": {str(index): word for index, word in sorted(self.index_word.items())},
            "num_words": self.num_words,
            "oov_token": self.oov_token,
            "split": self.split,
            "lower": self.lower,
            "filters": self.filters,
            "char_level": self.char_level,
            "document_count": self.document_count,
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=1)

    def _usable(self, index: int) -> bool:
        return self.num_words is None or index < self.num_words

    def texts_to_sequences(self, texts: Iterable[str]) -> List[List[int]]:
        """Split each text into words and map them to indices, like Keras."""
        oov = self.word_index.get(self.oov_token) if self.oov_token else None
        sequences = []
        for text in texts:
            words = list(text) if self.char_level else text.split(self.split)
            sequence = []
            for word in words:
                if word == "":
                    continue
                word = word.lower() if self.lower else word
                index = self.word_index.get(word)
                if index is not None and self._usable(index):
                    sequence.append(index)
                elif oov is not None:
                    sequence.append(oov)
            sequences.append(sequence)
        return sequences

    def sequences_to_texts(self, sequences: Iterable[Iterable[int]]) -> List[str]:
        """Map indices back to words and join them, like Keras."""
        oov_word = self.oov_token
        texts = []
        for sequence in sequences:
            words = []
            for index in sequence:
                index = int(index)
                word = self.index_word.get(index)
                if word is not None and self._usable(index):
                    words.append(word)
                elif oov_word is not None:
                    words.append(oov_word)
            texts.append(("" if self.char_level else " ").join(words))
        return texts
