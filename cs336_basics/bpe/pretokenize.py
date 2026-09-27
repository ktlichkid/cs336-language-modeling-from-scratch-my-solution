import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Iterator

import regex as re

from cs336_basics.bpe.word_utils import word_to_byte_tuple
from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
NUM_PROCESSES = 20


def pretokenize(input_path: str | os.PathLike, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    # Pretokenize for training, parallelized
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, NUM_PROCESSES, "<|endoftext|>".encode("utf-8"))

        pretoken_counts = Counter()
        with ProcessPoolExecutor(max_workers=NUM_PROCESSES) as executor:
            futures = [
                executor.submit(process_chunk, input_path, start, end, special_tokens)
                for start, end in zip(boundaries[:-1], boundaries[1:])
            ]
            for future in futures:
                pretoken_counts.update(future.result())

        return pretoken_counts


def pretokenize_text(
    text: str,
    special_tokens: list[str],
) -> Iterator[tuple[bytes, ...]]:
    word_cache = {}
    return iter_words_from_text(text, special_tokens, word_cache, keep_special=True)


def process_chunk(
    input_path: str | os.PathLike,
    start: int,
    end: int,
    special_tokens: list[str],
) -> Counter:
    counts = Counter()
    word_cache = {}

    with open(input_path, "rb") as chunk_file:
        chunk_file.seek(start)
        chunk = chunk_file.read(end - start).decode("utf-8", errors="ignore")

    for byte_word in iter_words_from_text(chunk, special_tokens, word_cache, keep_special=False):
        counts[byte_word] += 1

    return counts


def iter_words_from_text(
    text: str,
    special_tokens: list[str],
    word_cache: dict[str, tuple[bytes, ...]],
    keep_special: bool,
) -> Iterator[tuple[bytes, ...]]:
    split_pattern = None
    special_token_set = set()
    if special_tokens:
        special_tokens = sorted(special_tokens, key=len, reverse=True)
        pattern = "|".join(re.escape(token) for token in special_tokens)
        if keep_special:
            pattern = f"({pattern})"
            special_token_set = set(special_tokens)
        split_pattern = re.compile(pattern)

    pretoken_pattern = re.compile(PAT)
    parts = split_pattern.split(text) if split_pattern else [text]

    for part in parts:
        if keep_special and part in special_token_set:
            yield (part.encode("utf-8"),)
            continue

        for match in pretoken_pattern.finditer(part):
            yield word_to_byte_tuple(match.group(0), word_cache)
