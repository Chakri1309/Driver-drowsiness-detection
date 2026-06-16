#!/usr/bin/env python3
# scripts/download_model.py
"""
Downloads the dlib 68-point facial landmark model.

The file is ~100 MB compressed.  After decompression the .dat file
is ~99 MB and placed in  models/shape_predictor_68_face_landmarks.dat
"""

import bz2
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

MODEL_URL  = ("http://dlib.net/files/"
              "shape_predictor_68_face_landmarks.dat.bz2")
BZ2_PATH   = Path("models/shape_predictor_68_face_landmarks.dat.bz2")
MODEL_PATH = Path("models/shape_predictor_68_face_landmarks.dat")

# SHA-256 of the uncompressed .dat file (for integrity check)
EXPECTED_SHA256 = (
    "fbdc2cb90c9d9f4d38a72f68bd2a1dada3f5bb22e4c3356b66f8bc64d1d57e7b"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_progress(url: str, dest: Path):
    print(f"Downloading {url} …")
    dest.parent.mkdir(parents=True, exist_ok=True)

    def progress(count, block_size, total_size):
        if total_size > 0:
            pct = min(count * block_size * 100 / total_size, 100)
            bar = "█" * int(pct // 2) + "░" * (50 - int(pct // 2))
            print(f"\r  [{bar}] {pct:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=progress)
    print()   # newline after progress bar


def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists():
        print(f"Model already exists at {MODEL_PATH}")
        digest = sha256_file(MODEL_PATH)
        if digest == EXPECTED_SHA256:
            print("  ✓ Checksum OK – nothing to do.")
        else:
            print(f"  ✗ Checksum mismatch! Expected {EXPECTED_SHA256[:16]}… "
                  f"got {digest[:16]}…")
            print("  Re-downloading …")
            MODEL_PATH.unlink()
        if MODEL_PATH.exists():
            return

    # Download compressed
    if not BZ2_PATH.exists():
        download_with_progress(MODEL_URL, BZ2_PATH)
    else:
        print(f"Using cached bz2 at {BZ2_PATH}")

    # Decompress
    print("Decompressing …", end=" ", flush=True)
    with bz2.open(BZ2_PATH, "rb") as src, open(MODEL_PATH, "wb") as dst:
        while True:
            chunk = src.read(65536)
            if not chunk:
                break
            dst.write(chunk)
    print("done.")

    # Verify
    digest = sha256_file(MODEL_PATH)
    if digest == EXPECTED_SHA256:
        print(f"✓ Model saved to {MODEL_PATH} (checksum OK)")
    else:
        print(f"⚠ Checksum mismatch (got {digest[:16]}…) – "
              "file may still work but could be corrupt.")

    # Clean up bz2
    BZ2_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
