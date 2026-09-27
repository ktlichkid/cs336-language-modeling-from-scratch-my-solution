import os

from cs336_basics.bpe.pair_index import PairIndex
from cs336_basics.bpe.pretokenize import pretokenize
from cs336_basics.bpe.word_store import WordStore
from cs336_basics.bpe.word_utils import merge_byte_pairs


def quick_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # result: vocab, a dict of token and original bytes; and all the merges we did, in chronological order

    all_merges: list[tuple[bytes, bytes]] = []
    pretoken_counts = pretokenize(input_path, special_tokens)
    word_store = WordStore(pretoken_counts)
    pair_index = PairIndex(word_store)
    vocab = {x: bytes([x]) for x in range(256)}
    current_vocab_size = len(vocab)

    while current_vocab_size < vocab_size - len(special_tokens):
        largest_pair = pair_index.get_largest_pair()

        if largest_pair is None or pair_index.get_pair_count(largest_pair) < 1:
            break

        all_merges.append(largest_pair)
        vocab[current_vocab_size] = largest_pair[0] + largest_pair[1]
        current_vocab_size += 1

        word_ids = pair_index.get_pair_word_ids(largest_pair)

        for word_id in word_ids:
            old_word = word_store.get_word(word_id)
            new_word = merge_byte_pairs(old_word, largest_pair, largest_pair[0] + largest_pair[1])
            word_count = word_store.get_word_count(word_id)
            pair_index.update_word(word_id, old_word, new_word, word_count)
            word_store.update_word(word_id, new_word)


    for special_token in special_tokens:
        vocab[current_vocab_size] = special_token.encode('utf-8')
        current_vocab_size += 1

    return vocab, all_merges
