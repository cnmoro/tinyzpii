"""Unified PII label set and the mappings from each source dataset into it."""

LABELS = [
    "PERSON",    # given names, surnames, full names
    "ORG",       # company / organisation names
    "EMAIL",
    "PHONE",     # phone and fax numbers
    "ADDRESS",   # street + building number
    "LOCATION",  # city, county, state, coordinates
    "POSTCODE",  # ZIP / CEP
    "DATE",      # dates and dates of birth
    "AGE",
    "ID",        # SSN, CPF, RG, passport, licence, tax ids, record numbers...
    "CARD",      # credit / debit card numbers, CVV
    "BANK",      # account, routing, IBAN, SWIFT
    "URL",
    "NETWORK",   # IPv4 / IPv6 / MAC
    "USERNAME",
    "SECRET",    # passwords, PINs, API keys, cookies
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
N_LABELS = len(LABELS)
# BIO tags: 0 = O, 1 + 2*i = B-label_i, 2 + 2*i = I-label_i
N_TAGS = 1 + 2 * N_LABELS

NEMOTRON = {
    "first_name": "PERSON", "last_name": "PERSON", "name": "PERSON",
    "company_name": "ORG",
    "email": "EMAIL",
    "phone_number": "PHONE", "fax_number": "PHONE",
    "street_address": "ADDRESS",
    "city": "LOCATION", "county": "LOCATION", "state": "LOCATION", "coordinate": "LOCATION",
    "postcode": "POSTCODE",
    "date": "DATE", "date_of_birth": "DATE", "date_time": "DATE",
    "age": "AGE",
    "ssn": "ID", "tax_id": "ID", "customer_id": "ID", "employee_id": "ID",
    "certificate_license_number": "ID", "medical_record_number": "ID",
    "health_plan_beneficiary_number": "ID", "unique_id": "ID",
    "vehicle_identifier": "ID", "license_plate": "ID", "device_identifier": "ID",
    "biometric_identifier": "ID",
    "credit_debit_card": "CARD", "cvv": "CARD",
    "account_number": "BANK", "bank_routing_number": "BANK", "swift_bic": "BANK",
    "url": "URL",
    "ipv4": "NETWORK", "ipv6": "NETWORK", "mac_address": "NETWORK",
    "user_name": "USERNAME",
    "password": "SECRET", "pin": "SECRET", "api_key": "SECRET", "http_cookie": "SECRET",
}

AI4PRIVACY = {
    "GIVENNAME": "PERSON", "SURNAME": "PERSON",
    "EMAIL": "EMAIL",
    "TELEPHONENUM": "PHONE",
    "STREET": "ADDRESS", "BUILDINGNUM": "ADDRESS",
    "CITY": "LOCATION",
    "ZIPCODE": "POSTCODE",
    "DATE": "DATE",
    "AGE": "AGE",
    "IDCARDNUM": "ID", "DRIVERLICENSENUM": "ID", "PASSPORTNUM": "ID",
    "TAXNUM": "ID", "SOCIALNUM": "ID",
    "CREDITCARDNUMBER": "CARD",
    "USERNAME": "USERNAME", "URL": "URL", "ORGANISATION": "ORG", "ACCOUNTNUM": "BANK",
}

# labels whose adjacent fragments are merged into one span when separated only
# by a short connector (e.g. "Maria" + " " + "Silva", "Rua X" + ", " + "123")
MERGEABLE = {"PERSON": {" "}, "ADDRESS": {" ", ", ", ",", " nº ", ", nº ", " n. "}}


def merge_spans(text, spans):
    """spans: sorted list of [start, end, label]; merges adjacent fragments."""
    out = []
    for s, e, l in sorted(spans):
        if out and out[-1][2] == l and l in MERGEABLE:
            ps, pe, _ = out[-1]
            if s >= pe and text[pe:s] in MERGEABLE[l]:
                out[-1][1] = e
                continue
        if out and s < out[-1][1]:  # overlapping: keep the first
            continue
        out.append([s, e, l])
    return out
