"""Fetch missing source CSVs and verify original bytes before saving them."""

from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
INPUTS = (
    (
        "data/RawData.csv",
        "9fa76583129db58af44adb21a0612217b207120fb61d478fb343a61291732a89",
        (
            ("Marquette", "https://epublications.marquette.edu/cgi/viewcontent.cgi"
             "?article=1007&context=data_nfp&filename=0&type=additional"),
            ("Author's archived copy", "https://raw.githubusercontent.com/dvirross/PhD/"
             "1a6981220977ff50337351cc4c01899543707a00/datasets/RawData.csv"),
        ),
    ),
    (
        "external_replication/data/raw/CrMcyclelength_share.csv",
        "ad67a3eed731a038d6502a1eb42a9dcddf8f6c69a607a61b85f3798198043dac",
        (
            ("The Hive, Utah", "https://hive.utah.edu/records/3zhb1-48n69/files/"
             "CrMcyclelength_share.csv?download=1"),
        ),
    ),
)


def ensure_input(path, digest, sources):
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path.name}: SHA-256 mismatch. Existing file left untouched. "
                             "Move it aside and retry, or supply the original CSV.")
        print(f"{path.name}: verified existing file")
        return

    for label, url in sources:
        print(f"{path.name}: trying {label}", flush=True)
        try:
            with urlopen(url, timeout=30) as response:
                # Both original CSVs are smaller than 300 KiB.
                data = response.read(1024 * 1024)
            if sha256(data).hexdigest() != digest:
                raise ValueError("unexpected SHA-256 (wrong file or an HTML response)")
        except (OSError, HTTPException, ValueError) as exc:
            print(f"{label}: {exc}", file=sys.stderr, flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)
        print(f"{path.name}: verified download from {label}")
        return
    raise ValueError(f"Could not retrieve {path.name}. Follow the manual download "
                     "instructions in README.md and rerun the same command.")


if __name__ == "__main__":
    try:
        for name, expected, links in INPUTS:
            ensure_input(ROOT / name, expected, links)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
