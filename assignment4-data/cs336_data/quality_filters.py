from pathlib import Path

import fasttext
import nltk
import numpy as np


def gopher_quality_filters(text) -> bool:
    bag_of_words = nltk.word_tokenize(text)

    words = [token for token in bag_of_words if any(char.isalpha() for char in token)]

    lengths = list(map(len, bag_of_words))
    mean_word_length = float(np.mean(np.array(lengths)))

    lines = text.splitlines()
    count = sum(line.rstrip().endswith(("...", "…")) for line in lines)


    rule_1 = len(bag_of_words) < 50 or len(bag_of_words) > 100000
    rule_2 = mean_word_length < 3 or mean_word_length > 10
    rule_3 = lines and count / len(lines) > 0.30
    rule_4 = bag_of_words and len(words) / len(bag_of_words) < 0.8

    return not (rule_1 or rule_2 or rule_3 or rule_4)


def classify_quality_filters(text) -> tuple[str, float]:
    base_path = Path(__file__).resolve().parents[1]
    model_path = base_path / "local-shared-data/classifiers/quality_classifier.bin"
    model = fasttext.load_model(str(model_path))
    processed_text = " ".join(text.split())
    labels, scores = model.predict(processed_text, k=1)
    quality = labels[0].removeprefix("__label__")
    return quality, float(scores[0])
