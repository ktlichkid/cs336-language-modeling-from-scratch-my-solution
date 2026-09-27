import itertools
import pickle
from functools import lru_cache
from typing import Iterable, Iterator


from cs336_basics.bpe.pretokenize import pretokenize_text
from cs336_basics.bpe.word_utils import merge_byte_pairs


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None):
        self.vocab = vocab
        self.merges = merges
        self.merge_ranks = {
            pair: rank
            for rank, pair in enumerate(merges)
        }
        self.special_tokens = special_tokens if special_tokens else []
        self.token_to_index = {
            token: index for index, token in vocab.items()
        }

        index = len(self.token_to_index)
        for special_token in self.special_tokens:
            if special_token.encode("utf-8") not in self.token_to_index:
                self.vocab[index] = special_token.encode("utf-8")
                self.token_to_index[special_token.encode("utf-8")] = index
                index += 1


    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens):
        vocab = {}
        merges = {}
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)


    def encode(self, text: str) -> list[int]:
        result: list[int] = []
        pretokenized_text = pretokenize_text(text, self.special_tokens)
        for word in pretokenized_text:
            if len(word) == 1 and word[0].decode() in self.special_tokens:
                result.append(self.token_to_index[word[0]])
                continue
            tokens = self._word_to_tokens(word)
            result.extend(tokens)

        return result

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        # should throw the error if illegal id in the input
        return b''.join(self.vocab[key] for key in ids).decode("utf-8", errors="replace")

    @lru_cache(maxsize = 4096)
    def _word_to_tokens(self, word: tuple[bytes, ...]) -> tuple[int, ...]:
        result = []

        merged_word = self._apply_merges(word)
        for token in merged_word:
            result.append(self.token_to_index[token])
        return tuple(result)

    def _apply_merges(self, word: tuple[bytes, ...]) -> tuple[bytes, ...]:
        while len(word) > 1:
            best_pair = min(
                (
                    pair
                    for pair in itertools.pairwise(word)
                    if pair in self.merge_ranks
                ),
                key=self.merge_ranks.__getitem__,
                default=None,
            )

            if best_pair is None:
                break

            word = merge_byte_pairs(word, best_pair, best_pair[0] + best_pair[1])

        return word
