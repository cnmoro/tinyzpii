"""Qualitative check on hand-written EN/PT text."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tinyzpii import PIIDetector

SAMPLES = [
    "Hi team, please send the contract to Rebecca Thornton (rebecca.t@northwind.io). Her cell is 917-555-0148 and she lives at 22 Baker Street, Boston, MA 02116.",
    "Patient Michael O'Connor, DOB 03/14/1982, SSN 123-45-6789, was admitted on Jan 5, 2024. MRN: 00482913.",
    "Login: jdoe_88 / password: Hunter2!xyz — server 10.0.4.17, key sk-live-9f8a7b6c5d4e3f2a1b0c.",
    "Bom dia! Meu nome é Carlos Eduardo Pereira, tenho 34 anos e moro na Rua das Acácias, 120, apto 52, em Belo Horizonte - MG, CEP 30140-071.",
    "Segue meu CPF 529.982.247-25 e RG 12.345.678-9 para o cadastro. Telefone: (31) 99876-5432.",
    "A empresa Construtora Alvorada Ltda., CNPJ 11.222.333/0001-81, contratou o engenheiro Rafael Lins em 12/03/2021.",
    "Faz o pix pra mim? chave: fernanda.souza@gmail.com, banco Nubank agência 0001 conta 1234567-8",
    "O Brasil exportou 3,2 milhões de toneladas de soja em março, segundo o Ministério da Agricultura.",
    "The meeting is scheduled for next Tuesday at 3pm in conference room B. Revenue grew 14% year over year.",
]
d = PIIDetector(weights=sys.argv[1] if len(sys.argv) > 1 else None)
for s in SAMPLES:
    print(d.redact(s))
    print("   ", [(e.text, e.label, f"{e.confidence}%") for e in d.detect(s)])
