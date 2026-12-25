import fasttext
from pathlib import Path
from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extract_text import extract_text


def language_identification(unicode_str: str) -> tuple[str, float]:

    base_path = Path(__file__).resolve().parents[1]
    model_path = base_path / "local-shared-data/classifiers/lid.176.bin"
    model = fasttext.load_model(str(model_path))
    processed_str = " ".join(unicode_str.split())
    labels, scores = model.predict(processed_str, k=1)
    language = labels[0].removeprefix("__label__")
    score = float(scores[0])

    return language, score

if __name__ == "__main__":

    with open("../local-shared-data/CC/example.warc.gz", "rb") as f:

        count = 0
        for record in ArchiveIterator(
                f,
                record_types=WarcRecordType.response,
        ):
            if record.http_content_type != "text/html":
                continue

            url = record.headers.get("WARC-Target-URI")
            html_bytes = record.reader.read()

            text = extract_text(html_bytes)
            # print(url, text)

            language, score = language_identification(text)
            print(language, score)
            if count == 20:
                break
            count += 1
