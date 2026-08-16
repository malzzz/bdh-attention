"""P8 8Z corpus prep: TinyStoriesV2-GPT4 -> uint8 byte memmaps.

Pre-registration: results/p8/prereg/bytes_corpus.md. Rules, exactly:
  - sources: roneneldan/TinyStories TinyStoriesV2-GPT4-{train,valid}.txt
    (hf CLI, pinned by sha256 in meta.json);
  - every literal b"<|endoftext|>" -> single byte 0x00; all other source
    bytes verbatim (UTF-8 kept as raw bytes); sources asserted 0x00-free;
  - train = the train file, val = the valid file (natural contiguous
    split, no leakage by construction);
  - idempotent: build skipped when meta.json matches source sha256s and
    bin sizes; atomic (.tmp + os.replace).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

REPO = "roneneldan/TinyStories"
SOURCES = {"train": "TinyStoriesV2-GPT4-train.txt",
           "val": "TinyStoriesV2-GPT4-valid.txt"}
DELIM = b"<|endoftext|>"
DATA_DIR = "/data/corpora/tinystories"
CHUNK = 1 << 26


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blk := f.read(CHUNK):
            h.update(blk)
    return h.hexdigest()


def download(data_dir: str) -> dict[str, str]:
    raw = os.path.join(data_dir, "raw")
    need = [f for f in SOURCES.values()
            if not os.path.exists(os.path.join(raw, f))]
    if need:
        os.makedirs(raw, exist_ok=True)
        hf = shutil.which("hf")
        if hf:
            subprocess.run([hf, "download", REPO, *need, "--type", "dataset",
                            "--local-dir", raw], check=True)
        else:
            # hf CLI absent (fresh pods; pip may refuse under PEP 668) —
            # sha256 pins in meta.json still gate integrity either way.
            import urllib.request
            for f in need:
                url = (f"https://huggingface.co/datasets/{REPO}"
                       f"/resolve/main/{f}")
                tmp = os.path.join(raw, f + ".tmp")
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, os.path.join(raw, f))
    return {k: os.path.join(raw, f) for k, f in SOURCES.items()}


def build_split(src: str, dst: str) -> dict:
    """Stream src -> dst.tmp with DELIM -> 0x00; return split stats.
    Straddle-safe: the last len(DELIM)-1 bytes of each replaced chunk are
    carried into the next (a full match was already replaced, so any
    delimiter prefix left at a chunk edge is still raw and completes
    against the next chunk; 0x00 never matches inside DELIM)."""
    hold = len(DELIM) - 1
    n_delim = n_bytes = 0
    last_zero = -1                        # offset of last 0x00 written
    tmp = dst + ".tmp"

    def write(fout, out: bytes) -> None:
        nonlocal n_bytes, last_zero
        z = out.rfind(b"\x00")
        if z >= 0:
            last_zero = n_bytes + z
        fout.write(out)
        n_bytes += len(out)

    with open(src, "rb") as fin, open(tmp, "wb") as fout:
        carry = b""
        while blk := fin.read(CHUNK):
            assert b"\x00" not in blk, "source contains 0x00"
            buf = carry + blk
            n_delim += buf.count(DELIM)
            out = buf.replace(DELIM, b"\x00")
            carry = out[-hold:] if len(out) > hold else out
            if len(out) > hold:
                write(fout, out[:-hold])
        write(fout, carry)
    # a trailing un-terminated document, if any (whitespace-only tail = none)
    with open(tmp, "rb") as f:
        f.seek(last_zero + 1)
        tail_doc = int(bool(f.read().strip()))
    os.replace(tmp, dst)
    return {"bytes": n_bytes, "n_delim": n_delim, "tail_doc": tail_doc,
            "n_docs": n_delim + tail_doc, "bin_sha256": sha256_file(dst)}


def up_to_date(meta_path: str, data_dir: str, src_sha: dict[str, str]) -> bool:
    if not os.path.exists(meta_path):
        return False
    with open(meta_path) as f:
        meta = json.load(f)
    for split, sha in src_sha.items():
        sp = meta.get("splits", {}).get(split)
        binp = os.path.join(data_dir, f"{split}.bin")
        if sp is None or sp["source_sha256"] != sha \
                or not os.path.exists(binp) \
                or os.path.getsize(binp) != sp["bytes"]:
            return False
    return True


def main(data_dir: str = DATA_DIR) -> None:
    os.makedirs(os.path.join(data_dir, "raw"), exist_ok=True)
    srcs = download(data_dir)
    src_sha = {k: sha256_file(p) for k, p in srcs.items()}
    meta_path = os.path.join(data_dir, "meta.json")
    if up_to_date(meta_path, data_dir, src_sha):
        print(f"up to date: {meta_path} matches sources; skipping build")
        return
    meta = {"version": 1, "source_repo": REPO, "dtype": "uint8",
            "vocab_size": 256,
            "delimiter_rule": "literal b'<|endoftext|>' -> 0x00; all other "
                              "source bytes verbatim; source asserted "
                              "0x00-free; doc count = n_delim + tail_doc",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "splits": {}}
    for split, src in srcs.items():
        t0 = time.time()
        st = build_split(src, os.path.join(data_dir, f"{split}.bin"))
        st["source"] = SOURCES[split]
        st["source_sha256"] = src_sha[split]
        meta["splits"][split] = st
        print(f"{split}: {st['bytes']:,} bytes, {st['n_docs']:,} docs "
              f"(tail_doc={st['tail_doc']}) in {time.time() - t0:.1f}s",
              flush=True)
    tmp = meta_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, meta_path)
    # verification pass: memmap opens, 0x00 count matches the stream count
    for split in SOURCES:
        arr = np.memmap(os.path.join(data_dir, f"{split}.bin"),
                        dtype=np.uint8, mode="r")
        n0 = sum(int((arr[i:i + CHUNK] == 0).sum())
                 for i in range(0, len(arr), CHUNK))
        assert n0 == meta["splits"][split]["n_delim"], \
            f"{split}: 0x00 count {n0} != n_delim"
    print(f"done: {meta_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR)
