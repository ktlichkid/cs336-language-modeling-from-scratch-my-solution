import heapq
from collections import defaultdict, Counter

from cs336_basics.bpe.word_store import WordStore
from cs336_basics.bpe.word_utils import get_all_pair_counts


class ReversePair:
    def __init__(self, pair: tuple[bytes, bytes]):
        self.pair = pair

    def __lt__(self, other: "ReversePair") -> bool:
        return self.pair > other.pair


class PairIndex:
    def __init__(self, word_store: WordStore):
        self.pair_count = Counter()
        self.pair_words: dict[tuple[bytes, bytes], set[int]] = defaultdict(set)
        self.pair_count_heap: list[tuple[int, ReversePair]] = []

        for word_id in word_store.ids():
            word = word_store.get_word(word_id)
            word_count = word_store.get_word_count(word_id)
            all_pairs_count = get_all_pair_counts(word)

            for pair, count in all_pairs_count.items():
                self.pair_count[pair] += word_count * count
                self.pair_words[pair].add(word_id)

        for pair, count in self.pair_count.items():
            self.pair_count_heap.append((-count, ReversePair(pair)))
        heapq.heapify(self.pair_count_heap)

    def _heap_push(self, pair: tuple[bytes, bytes], count: int):
        if count > 0:
            heapq.heappush(self.pair_count_heap, (-count, ReversePair(pair)))

    def get_pair_count(self, pair) -> int:
        return self.pair_count[pair]

    def get_pair_word_ids(self, pair) -> list[int]:
        return list(self.pair_words.get(pair, set()))

    def remove_word(self, word_id, word, word_count):
        # remove all the effect of the word_id
        # 3 input params can all be got from word store
        all_pairs_count = get_all_pair_counts(word)
        for pair, count in all_pairs_count.items():
            self.pair_count[pair] -= count * word_count
            self.pair_words[pair].remove(word_id)

            if self.pair_count[pair] == 0:
                del self.pair_count[pair]
            if len(self.pair_words[pair]) == 0:
                del self.pair_words[pair]

            self._heap_push(pair, self.pair_count[pair])

    def add_word(self, word_id, word, word_count):
        all_pairs_count = get_all_pair_counts(word)
        for pair, count in all_pairs_count.items():
            self.pair_count[pair] += count * word_count
            self.pair_words[pair].add(word_id)

            self._heap_push(pair, self.pair_count[pair])

    def update_word(self, word_id, old_word, new_word, word_count):
        self.remove_word(word_id, old_word, word_count)
        self.add_word(word_id, new_word, word_count)

    def get_largest_pair(self) -> tuple[bytes, bytes] | None:
        while self.pair_count_heap:
            neg_count, reversed_pair = heapq.heappop(self.pair_count_heap)
            if self.pair_count.get(reversed_pair.pair, 0) == -neg_count:
                return reversed_pair.pair
        return None
