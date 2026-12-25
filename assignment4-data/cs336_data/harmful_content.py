from pathlib import Path
from random import Random

import fasttext
from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extract_text import extract_text


def classify_nsfw(text: str) -> tuple[str, float]:

    base_path = Path(__file__).resolve().parents[1]
    model_path = base_path / "local-shared-data/classifiers/jigsaw_fasttext_bigrams_nsfw_final.bin"
    model = fasttext.load_model(str(model_path))

    processed_str = " ".join(text.split())
    labels, scores = model.predict(processed_str)
    result = labels[0].removeprefix("__label__")

    return result, scores[0]

def classify_toxic_speech(text: str) -> tuple[str, float]:

    base_path = Path(__file__).resolve().parents[1]
    model_path = base_path / "local-shared-data/classifiers/jigsaw_fasttext_bigrams_hatespeech_final.bin"
    model = fasttext.load_model(str(model_path))

    processed_str = " ".join(text.split())

    labels, scores = model.predict(processed_str)
    result = labels[0].removeprefix("__label__")
    return result, scores[0]

if __name__ == "__main__":
    warc_path = Path(__file__).resolve().parents[1] / "local-shared-data/CC/example.warc.gz"
    sample_size = 20
    rng = Random(336)
    sample: list[tuple[int, str | None, bytes]] = []

    with warc_path.open("rb") as f:
        html_count = 0
        for record in ArchiveIterator(f, record_types=WarcRecordType.response):
            if record.http_content_type != "text/html":
                continue

            html_count += 1
            slot = len(sample) if len(sample) < sample_size else rng.randrange(html_count)
            if slot >= sample_size:
                continue

            entry = (html_count, record.headers.get("WARC-Target-URI"), record.reader.read())
            if slot == len(sample):
                sample.append(entry)
            else:
                sample[slot] = entry

    for index, url, html_bytes in sorted(sample):
        try:
            text = extract_text(html_bytes)
        except UnicodeDecodeError as error:
            continue
        if not text.strip():
            continue

        nsfw_label, nsfw_score = classify_nsfw(text)
        toxic_label, toxic_score = classify_toxic_speech(text)
        print(f"NSFW: {nsfw_label} ({nsfw_score:.6f})")
        print(f"Toxic speech: {toxic_label} ({toxic_score:.6f})")
