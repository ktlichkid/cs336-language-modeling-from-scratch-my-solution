import re

from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extract_text import extract_text


def _count_and_replace(text: str, regular_expression: re.Pattern[str], mask: str) -> tuple[str, int]:
    count = len(regular_expression.findall(text))
    masked = regular_expression.sub(mask, text)
    return masked, count

def mask_emails(text: str) -> tuple[str, int]:
    EMAIL_RE = re.compile(
        r"(?<![\w.+%-])"
        r"[A-Z0-9._%+-]+"
        r"@"
        r"(?:[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?\.)+"
        r"[A-Z]{2,}"
        r"(?![\w-])",
        re.IGNORECASE,
    )
    return _count_and_replace(text, EMAIL_RE, "|||EMAIL_ADDRESS|||")

def mask_phone_numbers(text: str) -> tuple[str, int]:
    PHONE_RE = re.compile(r"""
        (?<!\w)                       
        (?:\+?1[ .-]?)?               
        (?:\([2-9][0-9]{2}\)|[2-9][0-9]{2})
        [ .-]?                        
        [1-9][0-9]{2}                 
        [ .-]?
        [0-9]{4}                      
        (?!\w)
    """, re.VERBOSE)
    return _count_and_replace(text, PHONE_RE, "|||PHONE_NUMBER|||")

def mask_ip_addresses(text: str) -> tuple[str, int]:
    OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"

    IP_RE = re.compile(
        rf"(?<![\w.])(?:{OCTET}\.){{3}}{OCTET}(?!\w|\.[0-9])"
    )

    return _count_and_replace(text, IP_RE, "|||IP_ADDRESS|||")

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

            masked, count_emails = mask_phone_numbers(text)
            if count_emails != 0:
                count += 1
                print(masked)

            if count == 1:
                break
