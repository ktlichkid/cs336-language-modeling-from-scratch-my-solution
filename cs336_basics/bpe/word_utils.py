from collections import Counter


BYTE_WORD_PARTS = tuple(bytes([byte]) for byte in range(256))


def get_all_pair_counts(word: tuple[bytes, ...]) -> Counter:
    result = Counter(zip(word, word[1:]))
    return result


def merge_byte_pairs(t: tuple[bytes, ...], old: tuple[bytes, bytes], new: bytes) -> tuple:

    result = []
    i = 0
    n = len(old)

    while i < len(t):
        if t[i : i + n] == old:
            result.append(new)
            i += n
        else:
            result.append(t[i])
            i += 1

    return tuple(result)


def word_to_byte_tuple(word: str, word_cache: dict[str, tuple[bytes, ...]]) -> tuple[bytes, ...]:
    byte_tuple = word_cache.get(word)
    if byte_tuple is None:
        byte_tuple = tuple(BYTE_WORD_PARTS[byte] for byte in word.encode("utf-8"))
        word_cache[word] = byte_tuple
    return byte_tuple
