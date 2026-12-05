# tinyzpii

A **GPU-free, tokenizer-free PII detector** for English and Brazilian
Portuguese. A sibling of [tinyzchunk](https://github.com/cnmoro/tinyzchunk):
trained once on a GPU, shipped as **numpy-only** inference with **8 MB of
bundled weights**. No torch, no transformers, no tokenizer, no download.

```bash
pip install git+https://github.com/cnmoro/tinyzpii
```

```python
from tinyzpii import PIIDetector

det = PIIDetector()
text = "Meu nome é Carlos Eduardo Pereira, CPF 529.982.247-25, tel (31) 99876-5432."

for e in det.detect(text):
    print(e.label, e.text, f"{e.confidence}%")
# PERSON  Carlos Eduardo Pereira  99.5%
# ID      529.982.247-25          99.0%
# PHONE   (31) 99876-5432         99.5%

det.redact(text)
# 'Meu nome é [PERSON], CPF [ID], tel [PHONE].'
```

```bash
python -m tinyzpii document.txt            # redacted text
python -m tinyzpii document.txt --json     # entities with offsets and confidence
cat log.txt | python -m tinyzpii --mask    # **** instead of [LABEL]
```

## Speed

~**2.3 µs per character on a single CPU core** end to end (featurization,
network, decoding, regex rules), i.e. ~0.44 MB/s per core. A 1 kB message is
~2 ms.

For comparison, the GLiNER2-PII model (205M params) needs ~1,070 µs/char on
one CPU thread and ~50 µs/char on an RTX 2070 GPU: tinyzpii on one CPU core is
**~475× faster than it on CPU** and ~20× faster than it on GPU.

## Entity types

| label | covers |
|---|---|
| `PERSON` | first, last and full names |
| `ORG` | company / organisation names |
| `EMAIL` | e-mail addresses |
| `PHONE` | phone and fax numbers (BR, US and international formats) |
| `ADDRESS` | street + number (+ complement: apto, sala, Apt 12B) |
| `LOCATION` | city, state/UF, county, coordinates |
| `POSTCODE` | ZIP / CEP |
| `DATE` | dates, dates of birth |
| `AGE` | ages |
| `ID` | CPF, CNPJ, RG, CNH, SSN, passport, licences, PIS, CNS, plates, record numbers... |
| `CARD` | credit/debit card numbers, CVV |
| `BANK` | account, agency, routing, IBAN, SWIFT, PIX keys |
| `URL` | URLs |
| `NETWORK` | IPv4, IPv6, MAC |
| `USERNAME` | user names / handles |
| `SECRET` | passwords, PINs, API keys, cookies |

## API keys and secrets

Secrets get a dedicated deterministic layer on top of the model, because a
missed key is costly:

- **Known provider formats**: OpenAI / Anthropic (`sk-…`), AWS access key ids
  (`AKIA…`), GitHub (`ghp_…`, `github_pat_…`), GitLab (`glpat-…`), Slack
  (`xox?-…`), Stripe (`sk_live_…`), Google (`AIza…`), HuggingFace (`hf_…`),
  npm, SendGrid, JWTs and PEM private-key blocks. Detected anywhere, including
  with no context at all.
- **Keyword assignments**: `api_key = "…"`, `TOKEN=…`, `password: …`,
  `Authorization: Bearer …`, `senha: …`, `minha chave da API é …`. Only the
  value is tagged, and it must look like a credential (has a digit, mixed
  case or a symbol), so "your password is correct" is not flagged.
- **High-entropy strings**: 32+ chars of mixed upper/lower/digits with
  ≥4.2 bits/char of entropy (e.g. AWS secret keys) are flagged even without context.
- The model itself also tags passwords, PINs, cookies and keys from context.

`scripts/probe_secrets.py` checks 14 key formats in 8 contexts (EN/PT, bare,
`export X=`, JSON, Bearer): **109/112 detected in full**, and **0/9**
look-alikes (git SHAs, UUIDs, long URLs and paths, placeholders) flagged. The
3 misses are deliberate: a bare 64-char hex string with no keyword nearby is
indistinguishable from a SHA-256 hash. With any keyword (`key=`, `token:`,
`Bearer`) it is detected.

## Confidence

Every entity has a `confidence` (percent) that is **calibrated**: it is the
probability that the *exact span and label* are right, fitted with isotonic
regression on a held-out split. On the test split the expected calibration
error is **0.003**: of the spans reported at ≥90%, 99% are exactly right,
and of those reported around 75%, about 70% are.

Use it to trade recall for precision without retraining:

```python
[e for e in det.detect(text) if e.confidence >= 80]
PIIDetector(threshold=0.3)       # lower piece threshold = higher recall
PIIDetector(labels=["PERSON", "ID", "EMAIL"])
PIIDetector(use_rules=False)     # model only
```

## How it works

```
text ─► pieces ─► hashed features ─► embeddings ─► 6 dilated residual convs ─► BIO tags ─► spans
        (\w+ runs       word, shape,       (int8)        (96 wide, receptive              │
         and symbols)   prefix, suffix,                   field ±18 pieces)               ▼
                        gap, char trigrams                                     + checksum rules
```

- **Pieces, not characters.** The text is split into maximal word-character
  runs and single symbols. PII boundaries fall on piece boundaries, and
  there are ~4.5× fewer pieces than characters, so the network runs ~4.5×
  less often than a char model would.
- **Tokenizer-free features.** Each piece is described only by hashed
  features (lower-cased word, case/digit shape like `ddd.ddd.ddd-dd`, 3-char
  prefix/suffix, whitespace gap before it, and a bag of character trigrams),
  so unseen names, typos and accents still get sensible embeddings. All of
  them index a single table, so embedding is one gather.
- **Network.** 6 dilated residual 1-D convolutions (dilations 1,2,4,8,1,2)
  over the piece sequence, then a softmax over 33 BIO tags. The whole
  document is processed in one pass with no windowing.
- **Decoding.** Spans are grouped by B/I mass, labelled by summed
  probability (so "Belo Horizonte" never splits into ADDRESS + LOCATION),
  grown over glued alphanumeric pieces (a value never ends mid-word:
  `123-45-6789`, `sk-live-9f8a…`), and trimmed of boundary punctuation.
- **Rules.** Checksum-validated regexes for CPF, CNPJ, Luhn card numbers and
  IBAN, plus e-mail, URL, IPv4 and MAC, override overlapping model spans.

## Evaluation

All numbers are from the shipped numpy pipeline (`scripts/eval.py`) on
held-out documents never seen in training (1,500 per bucket). *Span-F1* needs
the exact `(start, end, label)`; *char-F1* measures redaction quality: is each
non-space character inside some PII span, whatever the label.

| bucket | span-F1 | char-P | char-R | char-F1 |
|---|---|---|---|---|
| ai4privacy openpii, English | 0.974 | 0.992 | 0.998 | 0.995 |
| ai4privacy openpii, Portuguese | 0.986 | 0.996 | 0.999 | 0.997 |
| Nemotron-PII (English) | 0.954 | 0.987 | 0.975 | 0.981 |
| synthetic PT-BR (CPF/RG/PIX/...)\* | 0.985 | 0.998 | 0.999 | 0.998 |

\* generated by the same templates as the training synth data (different
seed), so this bucket is optimistic.

Both public datasets are LLM-generated, so there is also a small hand-written
gold set (`tests/handwritten.txt`) in styles none of the sources use: support
tickets, court notices, chat messages, logs, medical notes, and plain text with
many non-PII numbers.

| hand-written | span-F1 | char-F1 |
|---|---|---|
| Portuguese (20 texts) | 0.927 | 0.975 |
| English (14 texts) | 0.769 | 0.902 |

The remaining errors are mostly debatable conventions (years tagged as DATE,
`MRN 7734120` vs `7734120`) and a few false positives on bare numbers. Per-label span F1 on
the main test set: PERSON 0.99, ID 0.99, EMAIL 0.99, POSTCODE 1.00, DATE 0.99,
LOCATION 0.98, ADDRESS 0.97, CARD 0.97, PHONE 0.96, SECRET 0.95, AGE 0.94,
BANK 0.91, NETWORK 0.90, **ORG 0.87** (the weakest).

### vs. GLiNER2-PII

[fastino/gliner2-privacy-filter-PII-multi](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi)
was evaluated as a potential teacher (`scripts/eval_teacher.py`, 150 docs per
bucket, labels mapped to ours):

| bucket | GLiNER2 char-F1 | tinyzpii char-F1 |
|---|---|---|
| ai4privacy EN | 0.929 | 0.994 |
| ai4privacy PT | 0.945 | 0.998 |
| Nemotron EN | 0.682 | 0.982 |

This is not a neutral benchmark: tinyzpii was trained on these datasets'
label conventions and GLiNER2 was not. It is why the teacher was not used for
distillation: the ~300k gold-labelled documents are a stronger signal than its
predictions.

## Training data

- [nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII): 100k English documents (train split).
- [ai4privacy/pii-masking-openpii-1.5m](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m): English + Portuguese subset (164k EN, 35k PT).
- 80k synthetic PT-BR documents (`scripts/build_synth_pt.py`) covering
  Brazilian formats (CPF/CNPJ with valid check digits, RG, CEP, CNH, PIS, CNS,
  Mercosul plates, PIX keys, agência/conta), registration forms, letters,
  chats, legal and medical prose, and **hard negatives**: prices, percentages,
  law numbers, order/protocol numbers, extensions, verification codes.

Source labels are mapped into the 16 types in `tinyzpii/labels.py`.
Non-identifying attributes (occupation, gender, religion, and so on) are
treated as non-PII.

## Reproducing

```bash
pip install -e ".[train]"
python scripts/prepare_data.py                     # -> data/unified/{train,dev,test}.jsonl
python scripts/build_synth_pt.py 80000 data/unified/synth_pt.jsonl
python scripts/build_synth_pt.py 2000 data/unified/synth_pt_test.jsonl 99
for s in train dev; do python scripts/build_features.py data/unified/$s.jsonl data/feat/$s.npz; done
python scripts/build_features.py data/unified/synth_pt.jsonl data/feat/synth_pt.npz
python scripts/train.py --train data/feat/train.npz data/feat/synth_pt.npz \
    --weights 0.85 0.15 --steps 40000 --hidden 96 --out data/w.npz   # ~10 min on an RTX 2070
python scripts/calibrate.py data/w.npz
python scripts/quantize.py data/w.npz tinyzpii/weights.npz
python scripts/eval.py --weights tinyzpii/weights.npz --per_label
python scripts/eval_handwritten.py -v
pytest tests/
```

## Limitations

- English and Portuguese only. Other Latin-script languages will partly work
  through the shared formats, but are untested.
- The training text is mostly LLM-generated. Real-world text, especially
  number-dense business prose, produces more false positives than the
  benchmark numbers suggest. Filter by `confidence` if precision matters.
- `ORG` is the weakest type. Public institutions are only partly covered.
- It detects PII; it does not guarantee anonymisation. Review before relying
  on it for compliance (LGPD/GDPR).

License: Apache-2.0.
