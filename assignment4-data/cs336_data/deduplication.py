import os

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from shutil import copyfile

from cs336_data.document import Document
from cs336_data.union_find import UnionFind


def exact_line_deduplication(
    input_files: list[os.PathLike], output_directory: os.PathLike
):
    count = Counter()
    for file in input_files:
        with open(file, "r") as f:
            lines = f.readlines()
            hashed = map(hash, lines)
            count.update(hashed)

    for file in input_files:
        with open(file, "r") as f:
            output_file = Path(output_directory) / Path(file).name
            with open(output_file, "w") as out:
                for line in f.readlines():
                    if count[hash(line)] <= 1:
                        out.write(line)

def sort_buckets(documents: list[Document], num_hashes: int, num_bands: int) -> dict[tuple, list]:
    buckets = defaultdict(list)
    elements_per_band = num_hashes // num_bands

    for document_id, document in enumerate(documents):
        for band_id in range(num_bands):
            band = document.minhash[band_id * elements_per_band: (band_id + 1) * elements_per_band]
            buckets[(band_id, tuple(band))].append(document_id)

    return buckets

def copy_file(input_file: os.PathLike, output_directory: os.PathLike):
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_file = Path(input_file)
    copyfile(source_file, output_dir / source_file.name)

def minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
):

    documents = [Document(file, ngrams, num_hashes) for file in input_files]
    buckets = sort_buckets(documents, num_hashes, num_bands)
    union_find = UnionFind(documents)
    seen_pairs = set()

    for bucket in buckets.values():
        for doc_id1, doc_id2 in combinations(bucket, 2):
            pair = (min(doc_id1, doc_id2), max(doc_id1, doc_id2))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            doc1 = documents[doc_id1]
            doc2 = documents[doc_id2]
            if doc1.jaccard(doc2) > jaccard_threshold:
                union_find.union(doc_id1, doc_id2)

    # keep only root node in the union find
    for i, input_file in enumerate(input_files):
        if union_find.find(i) == i:
            copy_file(input_file, output_directory)


