import os
import unicodedata
from collections import deque
from pathlib import Path

import mmh3


class Document(object):

    def __init__(self, path: os.PathLike, ngram: int, num_hashes: int):
        self.path = path
        self.ngram = ngram
        self.num_hashes = num_hashes
        self.normalized_word = self._normalized_words(Path(path))
        self.ngrams = self._get_ngrams(self.normalized_word)
        self.minhash = self._minhash(self.ngrams)

    def _normalized_words(self, path: Path) -> list[str]:
        text = path.read_text(encoding="utf-8").lower()
        text = unicodedata.normalize("NFD", text)

        characters = []
        for char in text:
            category = unicodedata.category(char)
            if category == "Mn":
                continue
            if category.startswith("P"):
                characters.append(" ")
            else:
                characters.append(char)

        return "".join(characters).split()

    def _get_ngrams(self, words: list[str]) -> list[tuple]:
        if len(words) <= self.ngram:
            return [tuple(words)]

        window = deque(words[:self.ngram])
        result = [tuple(window)]
        for i in range(self.ngram, len(words)):
            window.append(words[i])
            window.popleft()
            result.append(tuple(window))

        return result

    def _minhash(self, ngrams: list[tuple]) -> list[int]:
        # x is an n-gram list
        hash_functions = [
            lambda x, seed=i: mmh3.hash(" ".join(x), seed=seed)
            for i in range(self.num_hashes)
        ]
        result = []
        for hash_function in hash_functions:
            minhash = min(map(hash_function, ngrams))
            result.append(minhash)
        return result


    def jaccard(self, other) -> float:
        set_s = set(self.ngrams)
        set_t = set(other.ngrams)
        return len(set_s & set_t) / len(set_s | set_t)
