"""Validate the distributed inputs and numerical tables without network access."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(folder):
    root = ROOT / folder
    seen = set()
    for row in (root/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, filename = row.split(maxsplit=1)
        path = (root/filename).resolve()
        if not path.is_relative_to(root) or filename in seen:
            raise ValueError(f"invalid manifest entry {filename}")
        seen.add(filename)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"checksum mismatch in {folder}/{filename}")
    if not seen:
        raise ValueError(f"empty manifest for {folder}")
    print(f"PASS {folder} ({len(seen)} files)")


if __name__ == "__main__":
    for directory in ("data/CSCN-V2", "results/cscn/validation", "results/cscn", "results", "paper"):
        verify(directory)
