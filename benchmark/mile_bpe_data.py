"""Prepare a train-only byte BPE and little-endian uint16 streams from two local Parquets.

python benchmark/mile_bpe_data.py TRAIN.parquet VALID.parquet --out DATA
Requires pyarrow and tokenizers. Only the vocabulary fit is capped by --rows.
The streams concatenate separately encoded, unmodified text rows with no separators.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _batches(path, limit=None):
    with pq.ParquetFile(path) as table:
        if table.schema_arrow.get_field_index("text") < 0:
            raise ValueError("Expected one text column")
        for batch in table.iter_batches(batch_size=1024, columns=["text"], use_threads=False):
            col = batch.column(0)
            if limit is not None:
                col = col.slice(0, min(limit, len(col)))
                limit -= len(col)
            texts = col.to_pylist()
            if not all(isinstance(s, str) for s in texts):
                raise ValueError("Expected non-null strings in text")
            yield texts
            if limit == 0:
                return


def _fit(train, vocab, rows):
    with pq.ParquetFile(train) as table:
        count = min(rows, table.metadata.num_rows)
    if not count:
        raise ValueError("Empty training shard")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, trim_offsets=False, use_regex=True
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=[],
        show_progress=False,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
    )
    tokenizer.train_from_iterator(_batches(train, count), trainer=trainer, length=count)
    if tokenizer.get_vocab_size() != vocab:
        raise ValueError("Training prefix too small for requested vocabulary")
    return tokenizer, count


def _encode(tokenizer, source, destination):
    rows = size = count = 0
    digest = hashlib.sha256()
    with destination.open("xb") as f:
        for texts in _batches(source):
            rows += len(texts)
            text = "".join(texts).encode("utf-8")
            digest.update(text)
            size += len(text)
            ids = array("H")
            for result in tokenizer.encode_batch(texts, add_special_tokens=False):
                ids.extend(result.ids)
            if ids.itemsize != 2:
                raise RuntimeError("Expected a 16-bit unsigned short")
            if sys.byteorder != "little":
                ids.byteswap()
            ids.tofile(f)
            count += len(ids)
    if not count:
        raise ValueError("Empty encoded stream")
    return dict(
        parquet_sha256=_digest(source),
        parquet_bytes=source.stat().st_size,
        rows=rows,
        text_bytes=size,
        text_sha256=digest.hexdigest(),
        tokens=count,
        bytes=destination.stat().st_size,
        sha256=_digest(destination),
    )


def prepare(train: Path, valid: Path, out: Path, *, vocab: int = 8192, rows: int = 100000):
    """Write a fresh dataset after both splits have been encoded successfully."""
    if not 256 <= vocab <= 65536 or rows < 1:
        raise ValueError("Use a vocabulary of 256 to 65536 and a positive training row limit")
    if not train.is_file() or not valid.is_file() or train.samefile(valid):
        raise ValueError("Supply two distinct local Parquet files")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a fresh or empty output directory")
    tokenizer, fitted = _fit(train, vocab, rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        tok = work / "tokenizer.json"
        tokenizer.save(str(tok), pretty=False)
        manifest = dict(
            format="uint16-le",
            vocab=vocab,
            fit_rows=fitted,
            requested_rows=rows,
            versions=dict(
                python=platform.python_version(),
                pyarrow=pa.__version__,
                tokenizers=tokenizers.__version__,
            ),
            tokenizer=dict(sha256=_digest(tok), bytes=tok.stat().st_size),
            train=_encode(tokenizer, train, work / "train.bin"),
            valid=_encode(tokenizer, valid, work / "valid.bin"),
        )
        (work / "manifest.json").write_bytes(
            (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
        )
        out.mkdir(exist_ok=True)
        for name in ("train.bin", "valid.bin", "tokenizer.json", "manifest.json"):
            (work / name).rename(out / name)
    return manifest


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("valid", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--rows", type=int, default=100000)
    args = parser.parse_args()
    try:
        print(
            json.dumps(prepare(args.train, args.valid, args.out, vocab=args.vocab, rows=args.rows))
        )
    except ValueError as exc:
        parser.error(str(exc))
