"""CPU-only WET preparation for the Section 4 notebook."""

from collections import Counter
from hashlib import blake2b
from itertools import islice
from random import Random
from time import perf_counter
import gzip
import json
import re

import fasttext
from warcio.archiveiterator import ArchiveIterator

from cs336_data.mask_pii import mask_emails, mask_ip_addresses, mask_phone_numbers

ENGLISH_THRESHOLD = 0.7
THREE_DIGITS = re.compile(r"[0-9]{3}")

WORD = re.compile(r"[^\W_]+")
SHINGLE_WORDS = 32
SHINGLE_STRIDE = 16
MIN_WORDS = 25

def words(text):
    return WORD.findall(text.casefold())

def fingerprint(tokens):
    return blake2b(" ".join(tokens).encode("utf-8"), digest_size=16).digest()

def overlaps_validation(tokens, index):
    exact, anchors = index
    if fingerprint(tokens) in exact:
        return True
    windows = zip(islice(tokens, max(0, len(tokens) - SHINGLE_WORDS + 1)),
                  islice(tokens, 1, None), islice(tokens, 2, None), islice(tokens, 3, None))
    for start, anchor in enumerate(windows):
        tails = anchors.get(anchor)
        if tails and tuple(tokens[start + 4:start + SHINGLE_WORDS]) in tails:
            return True
    return False

def read_wet(path):
    with gzip.open(path, "rb") as stream:
        for record in ArchiveIterator(stream):
            if record.rec_type == "conversion":
                url = record.rec_headers.get_header("WARC-Target-URI")
                text = record.content_stream().read().decode("utf-8", errors="replace")
                yield url, text

def hard_filter(url, raw, counts):
    if not url or not raw.strip():
        return None, "missing_url_or_empty"
    if raw.count("\ufffd") / len(raw) > 0.02 or sum(c.isalnum() for c in raw) / len(raw) < 0.25:
        return None, "corrupted"
    raw_words = words(raw)
    if len(raw_words) < MIN_WORDS:
        return None, "too_short"

    seen = set()
    lines = []
    for line in raw.splitlines():
        line = " ".join(line.split())
        key = line.casefold()
        if line and (len(line) < 16 or key not in seen):
            lines.append(line)
            seen.add(key)
    text = "\n".join(lines)
    if text != raw.strip():
        counts["modified_whitespace_or_repeated_lines"] += 1

    masked = text
    if "@" in masked:
        masked, _ = mask_emails(masked)
    if THREE_DIGITS.search(masked):
        masked, _ = mask_phone_numbers(masked)
    if masked.count(".") >= 3:
        masked, _ = mask_ip_addresses(masked)
    if masked != text:
        counts["modified_pii"] += 1
    if next(islice(WORD.finditer(masked.casefold()), MIN_WORDS - 1, None), None) is None:
        return None, "too_short_after_rules"
    if masked != raw.strip():
        counts["modified_by_rules"] += 1
    return (masked, raw_words), None

def is_english(model, text):
    labels, scores = model.predict(" ".join(text.split()), k=1)
    return labels[0] == "__label__en" and float(scores[0]) >= ENGLISH_THRESHOLD



def excerpt(text):
    text, _ = mask_emails(text[:1200])
    text, _ = mask_phone_numbers(text)
    text, _ = mask_ip_addresses(text)
    return text[:600]


def audit_entry(priority, source, number, url, reason, before, after=""):
    return {
        "priority": priority, "wet": source, "record": number, "url": url,
        "reason": reason, "before": excerpt(before), "after": excerpt(after),
    }

def add_audit(sample, entry):
    sample.append(entry)
    sample.sort(key=lambda row: row["priority"])
    del sample[5:]

def sample_audit(sample, rng, source, number, url, reason, before, after=""):
    priority = rng.random()
    if len(sample) < 5 or priority < sample[-1]["priority"]:
        add_audit(sample, audit_entry(priority, source, number, url, reason, before, after))


def init_wet_worker(index, language_path):
    global PALOMA_INDEX, LANGUAGE_ID
    PALOMA_INDEX = index
    LANGUAGE_ID = fasttext.load_model(str(language_path))



def prepare_wet(path, ordinal, out, seed):
    """Filter one file and stage its retained documents in source order."""
    counts = Counter()
    timings = Counter()
    audits = []
    audit_rng = Random(seed + ordinal)
    prepared = out / f"{ordinal:04d}.prepared.jsonl.gz"
    started = perf_counter()

    with gzip.open(prepared, "wt", encoding="utf-8") as stream:
        records = iter(read_wet(path))
        number = 0
        while True:
            stage_start = perf_counter()
            record = next(records, None)
            timings["wet_read_seconds"] += perf_counter() - stage_start
            if record is None:
                break
            number += 1
            url, raw = record
            counts["read"] += 1

            stage_start = perf_counter()
            result, reason = hard_filter(url, raw, counts)
            timings["hard_rules_seconds"] += perf_counter() - stage_start
            if reason:
                counts[f"discard/{reason}"] += 1
                sample_audit(audits, audit_rng, path.name, number, url, reason, raw)
                continue

            text, raw_words = result
            counts["rule_candidates"] += 1
            stage_start = perf_counter()
            english = is_english(LANGUAGE_ID, text)
            timings["fasttext_seconds"] += perf_counter() - stage_start
            if not english:
                reason = "fasttext_language"
            else:
                counts["fasttext_passed"] += 1
                counts["paloma_input_checks"] += 1
                stage_start = perf_counter()
                input_match = overlaps_validation(raw_words, PALOMA_INDEX)
                timings["paloma_input_seconds"] += perf_counter() - stage_start
                if input_match:
                    reason = "validation_overlap_input"
            if reason:
                counts[f"discard/{reason}"] += 1
                sample_audit(audits, audit_rng, path.name, number, url, reason, raw)
                continue

            counts["language_candidates"] += 1
            counts["paloma_output_checks"] += 1
            stage_start = perf_counter()
            tokens = words(text)
            output_match = overlaps_validation(tokens, PALOMA_INDEX)
            timings["paloma_output_seconds"] += perf_counter() - stage_start
            if output_match:
                reason = "validation_overlap_output"
                counts[f"discard/{reason}"] += 1
                sample_audit(audits, audit_rng, path.name, number, url, reason, raw)
                continue

            row = {
                "record": number, "url": url, "text": text, "word_count": len(tokens),
                "fingerprint": fingerprint(tokens).hex(),
            }
            if text != raw.strip():
                row["audit"] = audit_entry(
                    audit_rng.random(), path.name, number, url, "modified_by_rules", raw, text,
                )
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return prepared, counts, audits, dict(timings), perf_counter() - started
