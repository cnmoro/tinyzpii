import os
import random
import string

import pytest

from tinyzpii import PIIDetector, rules

W = os.environ.get("TINYZPII_WEIGHTS")


@pytest.fixture(scope="module")
def det():
    return PIIDetector(weights=W)


def labels(ents):
    return {(e.text, e.label) for e in ents}


def test_degenerate_inputs(det):
    for t in ["", " ", "\n\n\t", "a", "@", "x" * 200000, "😀" * 50, "\x00abc"]:
        for e in det.detect(t):
            assert t[e.start:e.end] == e.text


def test_offsets_are_exact_substrings(det):
    rng = random.Random(0)
    alphabet = string.printable + "áéíóúãõçÁÉÍÓÚÃÕÇ€£"
    for _ in range(50):
        t = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 400)))
        ents = det.detect(t)
        last = 0
        for e in ents:
            assert 0 <= e.start < e.end <= len(t)
            assert e.start >= last  # sorted, non-overlapping
            assert t[e.start:e.end] == e.text
            last = e.end


def test_redact_roundtrip_shape(det):
    t = "Meu nome é Maria Oliveira e meu CPF é 529.982.247-25."
    r = det.redact(t)
    assert "Maria" not in r and "529.982.247-25" not in r
    assert r.startswith("Meu nome é ")


def test_rules_checksums():
    assert rules.cpf_ok("529.982.247-25")
    assert not rules.cpf_ok("529.982.247-26")
    assert not rules.cpf_ok("111.111.111-11")
    assert rules.cnpj_ok("11.222.333/0001-81")
    assert rules.luhn_ok("4111 1111 1111 1111")
    assert not rules.luhn_ok("4111 1111 1111 1112")
    assert rules.iban_ok("GB82 WEST 1234 5698 7654 32")


@pytest.mark.parametrize("text,expected", [
    ("Contact John Smith at john.smith@acme.com or +1 (415) 555-0132.",
     {("John Smith", "PERSON"), ("john.smith@acme.com", "EMAIL"), ("+1 (415) 555-0132", "PHONE")}),
    ("Olá, sou a Ana Paula Souza, meu CPF é 529.982.247-25 e moro em Curitiba.",
     {("Ana Paula Souza", "PERSON"), ("529.982.247-25", "ID"), ("Curitiba", "LOCATION")}),
    ("Pode me ligar no (11) 98765-4321 ou mandar e-mail para ana@gmail.com",
     {("(11) 98765-4321", "PHONE"), ("ana@gmail.com", "EMAIL")}),
    ("Card 4111 1111 1111 1111 was charged; server 192.168.0.12 logged it.",
     {("4111 1111 1111 1111", "CARD"), ("192.168.0.12", "NETWORK")}),
])
def test_examples(det, text, expected):
    got = labels(det.detect(text))
    assert expected <= got, got


def test_no_pii_in_plain_text(det):
    t = ("The quarterly report shows revenue grew 12% to $4.5 million. "
         "O relatório mostra que a receita cresceu 12% no trimestre.")
    assert det.detect(t) == []


def test_label_filter():
    d = PIIDetector(weights=W, labels=["EMAIL"])
    got = d.detect("John Smith, john@x.com")
    assert [e.label for e in got] == ["EMAIL"]


def test_confidence_is_percentage(det):
    ents = det.detect("Contact Maria Silva at maria@example.com")
    assert ents and all(0.0 <= e.confidence <= 100.0 for e in ents)
    assert all("confidence" in e.to_dict() for e in ents)


@pytest.mark.parametrize("key", [
    "sk-" + "proj-4fT9xQ2mLp8vR3nZ7wYk1HcB6sJd0aEuGiOt5", "AK" + "IAIOSFODNN7EXAMPLE",
    "gh" + "p_16C7e42F292c6912E7710c838347Ae178B4a", "xo" + "xb-2048-1234567890-AbCdEfGhIjKlMnOpQrStUvWx",
    "AI" + "zaSyD-9tSrke72PouQMnMX-a7eZSW0jkFMBWY", "h" + "f_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789",
    "ey" + "JhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
])
@pytest.mark.parametrize("ctx", ["{}", "export TOKEN={}", "Minha chave da API é {} , não compartilhe."])
def test_api_keys(det, key, ctx):
    t = ctx.format(key)
    i = t.index(key)
    assert any(e.label == "SECRET" and e.start <= i and e.end >= i + len(key) for e in det.detect(t))


@pytest.mark.parametrize("t", [
    "Fixed in commit 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b, see the changelog.",
    "The token field is required. Set password to your own value.",
    "Please ensure your password is correct.",
])
def test_secret_lookalikes(det, t):
    assert not [e for e in det.detect(t) if e.label == "SECRET"]
