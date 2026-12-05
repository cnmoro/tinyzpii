"""python -m tinyzpii [file] [--json] [--mask] [--threshold 0.5]"""
import argparse
import json
import sys

from . import PIIDetector


def main():
    ap = argparse.ArgumentParser(prog="tinyzpii")
    ap.add_argument("file", nargs="?")
    ap.add_argument("--json", action="store_true", help="print detected entities as JSON")
    ap.add_argument("--mask", action="store_true", help="mask with **** instead of [LABEL]")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--weights", default=None)
    a = ap.parse_args()
    text = open(a.file, encoding="utf-8").read() if a.file else sys.stdin.read()
    det = PIIDetector(weights=a.weights, threshold=a.threshold)
    if a.json:
        print(json.dumps([e.to_dict() for e in det.detect(text)], ensure_ascii=False, indent=2))
    else:
        sys.stdout.write(det.redact(text, style="mask" if a.mask else "label"))


if __name__ == "__main__":
    main()
