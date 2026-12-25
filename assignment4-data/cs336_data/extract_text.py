from codecs import BOM_UTF8

from resiliparse.parse.encoding import detect_encoding
from resiliparse.extract.html2text import extract_plain_text

def extract_text(bstring: bytes) -> str:
    if bstring.startswith(BOM_UTF8):
        text = bstring.decode("utf-8-sig")
    else:
        encoding = detect_encoding(bstring, from_html_meta=True)
        try:
            text = bstring.decode(encoding)
        except UnicodeDecodeError:
            text = bstring.decode(detect_encoding(bstring))

    return extract_plain_text(text)
