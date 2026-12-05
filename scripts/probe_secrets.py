"""Probe API-key / secret detection across formats and contexts, plus look-alikes that must NOT be flagged."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinyzpii import PIIDetector

KEYS = {
    "openai": "sk-" + "proj-4fT9xQ2mLp8vR3nZ7wYk1HcB6sJd0aEuGiOt5",
    "anthropic": "sk-" + "ant-api03-Xy7Kp2QwErTy9UiOpAsDfGhJkLzXcVbNm1234567890abcd",
    "aws_akid": "AK" + "IAIOSFODNN7EXAMPLE",
    "aws_secret": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    "github": "gh" + "p_16C7e42F292c6912E7710c838347Ae178B4a",
    "github_pat": "github" + "_pat_11ABCDEFG0123456789_abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOP",
    "gitlab": "gl" + "pat-xR4n9Kq2Lm8Vb3Zt7Wy1",
    "slack": "xo" + "xb-2048-1234567890-AbCdEfGhIjKlMnOpQrStUvWx",
    "stripe": "sk_" + "live_51HqLyjWDarjtT1zdp7dcXYZabc123",
    "google": "AI" + "zaSyD-9tSrke72PouQMnMX-a7eZSW0jkFMBWY",
    "jwt": "ey" + "JhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    "hf": "h" + "f_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789",
    "generic32": "Zq8Rk2Lp9Xv4Tn7Wm1Bc6Hd3Fs5Gj0Ay",
    "hex_key": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
}
CTX = ["Here is my key: {}", 'api_key = "{}"', "export TOKEN={}", "Authorization: Bearer {}",
       "Minha chave da API é {} , não compartilhe.", "{}", "config: {{\"secret\": \"{}\"}}", "use {} for prod"]
NEG = [
    "Fixed in commit 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b, see the changelog.",
    "Request id 3f2b8c1e-7a4d-4e9b-9c2a-1d5e6f7a8b9c failed with 500.",
    "Docs at https://example.com/docs/getting-started/installation/linux-and-macos",
    "File saved to /home/user/projects/very_long_directory_name/another_subfolder/file.txt",
    "The token field is required. Set password to your own value.",
    "Use the internationalization_configuration_manager_factory class.",
    "Install with pip install tinyzpii==0.1.0 and run it.",
    "A senha deve ter no mínimo 8 caracteres.",
    "Set API_KEY=your_api_key in the .env file.",
]
d = PIIDetector()
print(f"{'':11s}", " ".join(f"c{i}" for i in range(len(CTX))))
full = tot = 0
for n, k in KEYS.items():
    row = []
    for c in CTX:
        t = c.format(k); i = t.index(k)
        es = d.detect(t)
        ok = any(e.start <= i and e.end >= i + len(k) and e.label == "SECRET" for e in es)
        part = any(e.start < i + len(k) and e.end > i for e in es)
        row.append(" Y" if ok else (" p" if part else " ."))
        full += ok; tot += 1
    print(f"{n:11s}", " ".join(row))
print(f"full SECRET coverage: {full}/{tot}")
fp = 0
for t in NEG:
    es = [e for e in d.detect(t) if e.label == "SECRET"]
    fp += bool(es)
    if es:
        print("  FP:", t, [e.text for e in es])
print(f"look-alikes flagged as SECRET: {fp}/{len(NEG)}")
