"""High-precision pattern detectors with checksum validation.

These complement the model: anything matched here is near-certainly PII, so
rule spans take precedence over overlapping model spans.
"""
import re

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"')\]]+[^\s<>\"')\].,;:!?]")
_IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.]|\.\d)")
_MAC = re.compile(r"(?<![\w:-])(?:[0-9A-Fa-f]{2}([:-]))(?:[0-9A-Fa-f]{2}\1){4}[0-9A-Fa-f]{2}(?![\w:-])")
_CPF = re.compile(r"(?<![\d.\-/])\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?![\d\-/]|\.\d)")
_CNPJ = re.compile(r"(?<![\d.\-/])\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}(?![\d\-/]|\.\d)")
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,4})?\b")


def _digits(s):
    return [int(c) for c in s if c.isdigit()]


def cpf_ok(s):
    d = _digits(s)
    if len(d) != 11 or len(set(d)) == 1:
        return False
    for n in (9, 10):
        v = sum(d[i] * (n + 1 - i) for i in range(n)) * 10 % 11 % 10
        if v != d[n]:
            return False
    return True


def cnpj_ok(s):
    d = _digits(s)
    if len(d) != 14 or len(set(d)) == 1:
        return False
    for n, w in ((12, [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]), (13, [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2])):
        r = sum(a * b for a, b in zip(d, w)) % 11
        if (0 if r < 2 else 11 - r) != d[n]:
            return False
    return True


def luhn_ok(s):
    d = _digits(s)
    if not 13 <= len(d) <= 19 or len(set(d)) == 1:
        return False
    tot = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x *= 2
            if x > 9:
                x -= 9
        tot += x
    return tot % 10 == 0


def iban_ok(s):
    s = s.replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    r = s[4:] + s[:4]
    try:
        return int("".join(str(int(c, 36)) for c in r)) % 97 == 1
    except ValueError:
        return False


RULES = [
    (_EMAIL, "EMAIL", None),
    (_URL, "URL", None),
    (_IPV4, "NETWORK", None),
    (_MAC, "NETWORK", None),
    (_CNPJ, "ID", cnpj_ok),
    (_CPF, "ID", cpf_ok),
    (_CARD, "CARD", luhn_ok),
    (_IBAN, "BANK", iban_ok),
]


def find(text):
    """-> list of (start, end, label) non-overlapping rule matches."""
    out = []
    for rx, label, check in RULES:
        if label == "EMAIL" and "@" not in text:
            continue
        for m in rx.finditer(text):
            if check is None or check(m.group()):
                out.append((m.start(), m.end(), label))
    out.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    res = []
    for s, e, l in out:
        if res and s < res[-1][1]:
            continue
        res.append((s, e, l))
    return res
