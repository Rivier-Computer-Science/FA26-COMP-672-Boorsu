"""Download, check, clean and load the SST-2 sentence-level splits."""
import csv
import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path

from .text import negation_info, tokenize

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ("train", "dev", "test")


def load_config():
    return json.loads((ROOT / "config.json").read_text())


def download(config):
    RAW.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = RAW / f"{split}.tsv"
        if not path.exists():
            with urllib.request.urlopen(f"{config['data']['base_url']}/{split}.tsv") as r:
                path.write_bytes(r.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != config["data"]["sha256"][split]:
            raise RuntimeError(f"{path} does not match the expected checksum. Delete it and retry.")


def read_raw(split):
    rows = []
    with open(RAW / f"{split}.tsv", encoding="utf-8", newline="") as f:
        for n, line in enumerate(f.read().split("\n")):
            if line.strip():
                text, label = line.rsplit("\t", 1)
                rows.append({"id": f"{split}-{n:04d}", "text": text, "label": int(label)})
    return rows


def clean_splits():
    """Keep the official splits, but remove repeated sentences.

    Test is never changed. A dev sentence that also appears in test is dropped, and
    a train sentence is dropped if it appears in dev, test, or earlier in train.
    """
    seen, out, dropped = set(), {}, {}
    for split in ("test", "dev", "train"):
        keep, lost = [], []
        own = set()
        for row in read_raw(split):
            key = " ".join(tokenize(row["text"]))
            duplicate = key in seen or (split == "train" and key in own)
            (lost if duplicate else keep).append(row)
            own.add(key)
        seen |= own
        out[split], dropped[split] = keep, [r["id"] for r in lost]
    for rows in out.values():
        for row in rows:
            row.update(negation_info(row["text"]))
    return out, dropped


def load(split):
    """Rows for one split, as fixed by scripts/01_prepare_data.py."""
    texts = {r["id"]: r for r in read_raw(split)}
    with open(ROOT / "data" / "splits" / f"{split}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["text"] = texts[row["id"]]["text"]
        row["label"] = int(row["label"])
        row["n_cues"] = int(row["n_cues"])
        row["distance"] = int(row["distance"]) if row["distance"] else None
    return rows


def balance(rows):
    c = Counter(r["label"] for r in rows)
    return {"n": len(rows), "positive": c[1], "negative": c[0],
            "percent_positive": round(100 * c[1] / len(rows), 1) if rows else None}
