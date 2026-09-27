
class WordStore:

    def __init__(self, pretoken_counts: dict[tuple[bytes, ...], int]):
        self.word = {
            word_id: words
            for word_id, words in enumerate(pretoken_counts)
        }

        self.word_counts = {
            word_id: count
            for word_id, (_, count) in enumerate(pretoken_counts.items())
        }

    def get_word(self, word_id: int) -> tuple[bytes, ...]:
        return self.word[word_id]

    def get_word_count(self, word_id: int) -> int:
        return self.word_counts[word_id]

    def update_word(self, word_id: int, new_word: tuple[bytes, ...]) -> None:
        self.word[word_id] = new_word

    def ids(self):
        return self.word.keys()

