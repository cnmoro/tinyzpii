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


# --- secrets --------------------------------------------------------------
_KEY_PREFIX = re.compile(
    r"(?<![\w-])(?:"
    r"sk-(?:proj-|ant-(?:api|admin)\d{2}-|svcacct-)?[A-Za-z0-9_\-]{20,}"   # OpenAI / Anthropic
    r"|(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}"                         # Stripe
    r"|(?:AKIA|ASIA|AGPA|AIDA|AROA)[0-9A-Z]{16}"                           # AWS access key id
    r"|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{40,}"                      # GitHub
    r"|glpat-[A-Za-z0-9_\-]{20,}"                                           # GitLab
    r"|xox[abposr]-[A-Za-z0-9\-]{10,}"                                      # Slack
    r"|AIza[0-9A-Za-z_\-]{35}"                                              # Google
    r"|hf_[A-Za-z0-9]{30,}"                                                 # HuggingFace
    r"|npm_[A-Za-z0-9]{36}"                                                 # npm
    r"|SG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{16,}"                         # SendGrid
    r"|eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"       # JWT
    r")(?![\w-])")
_PEM = re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----[\s\S]+?-----END (?:[A-Z]+ )?PRIVATE KEY-----")
# keyword = value / keyword: value / Bearer value  -> group 1 is the secret
_KEY_ASSIGN = re.compile(
    r"(?i)(?:api[_\-. ]?key|apikey|access[_\-]?key(?:[_\-]?id)?|secret(?:[_\-]?key)?|client[_\-]?secret|"
    r"auth[_\-]?token|access[_\-]?token|refresh[_\-]?token|token|password|passwd|pwd|senha|"
    r"chave(?: (?:da|de) api)?|private[_\-]?key)"
    r"[\w\-]*[\"']?\s*(?:[:=]|=>|\bé\b|\bis\b)\s*[\"'`]?([^\s\"'`,;]{8,})"
    r"|(?i:bearer|basic)\s+([A-Za-z0-9_\-.~+/=]{16,})")
_HIGH_ENTROPY = re.compile(r"(?<![\w/+=.\-])[A-Za-z0-9_\-+/]{32,}={0,2}(?![\w/+=\-])")


def _entropy(s):
    from collections import Counter
    from math import log2
    n = len(s)
    return -sum(c / n * log2(c / n) for c in Counter(s).values())


def high_entropy_ok(s):
    """Long random-looking token: letters and digits mixed, high entropy
    (pure hex tops out at 4 bits/char and is left alone: hashes, UUIDs)."""
    has_d = any(c.isdigit() for c in s)
    has_u = any(c.isupper() for c in s)
    has_l = any(c.islower() for c in s)
    return has_d and has_u and has_l and _entropy(s) >= 4.2


def assign_ok(v):
    """Value after "password:", "api key is", "Bearer"...: must look like a
    credential, not a word ("your password is correct")."""
    if v.startswith(("http://", "https://")) or v.lower() in _NOT_SECRET:
        return False
    has_d = any(c.isdigit() for c in v)
    mixed = any(c.isupper() for c in v) and any(c.islower() for c in v)
    sym = any(not c.isalnum() for c in v)
    return has_d or mixed or sym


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
    (_PEM, "SECRET", None),
    (_KEY_PREFIX, "SECRET", None),
    (_KEY_ASSIGN, "SECRET", assign_ok),
    (_EMAIL, "EMAIL", None),
    (_URL, "URL", None),
    (_IPV4, "NETWORK", None),
    (_MAC, "NETWORK", None),
    (_CNPJ, "ID", cnpj_ok),
    (_CPF, "ID", cpf_ok),
    (_CARD, "CARD", luhn_ok),
    (_IBAN, "BANK", iban_ok),
    (_HIGH_ENTROPY, "SECRET", high_entropy_ok),
]
_NOT_SECRET = {"required", "optional", "undefined", "null", "none", "your_api_key", "<redacted>", "********"}


_GROUPED = {_KEY_ASSIGN}  # rules whose capture group (not the whole match) is the value


def find(text):
    """-> list of (start, end, label) non-overlapping rule matches.
    Earlier rules in RULES win overlaps (specific formats before generic ones)."""
    taken = []
    for rx, label, check in RULES:
        if label == "EMAIL" and "@" not in text:
            continue
        for m in rx.finditer(text):
            g = 0
            if rx in _GROUPED:
                g = next(i for i in range(1, rx.groups + 1) if m.group(i) is not None)
            if check is not None and not check(m.group(g)):
                continue
            s, e = m.start(g), m.end(g)
            if rx in _GROUPED:  # drop sentence punctuation: "password is River54#."
                while e > s and text[e - 1] in ".,;:!?)]}" and (e == len(text) or text[e].isspace()):
                    e -= 1
                if e - s < 6 or not check(text[s:e]):
                    continue
            if any(s < te and ts < e for ts, te, _ in taken):
                continue
            taken.append((s, e, label))
    taken.sort()
    return taken
