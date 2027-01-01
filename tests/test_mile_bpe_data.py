"""Tiny local Parquets only. No dataset, tokenizer or network access is required."""

import hashlib
import json
import struct

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
tokenizers = pytest.importorskip("tokenizers")


@pytest.fixture
def prepare(monkeypatch):
    monkeypatch.setenv("RAYON_NUM_THREADS", "1")
    from benchmark.mile_bpe_data import prepare

    return prepare


def _write(path, texts):
    pq.write_table(
        pa.table({"text": texts, "unused": ["ignored"] * len(texts)}), path, row_group_size=17
    )
    return path


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def test_roundtrip_and_manifest_preserve_byte_and_row_boundaries(prepare, tmp_path):
    sentences = ["foobar"] * 1025 + ["fo", "obar", "  é \tß\n", "", "图🌿\r\n", "\x00"]
    heldout = ["fo", "obar", "", "  accents e\u0301 != é\r\n", "🪶\n\n"]
    train = _write(tmp_path / "train.parquet", sentences)
    valid = _write(tmp_path / "valid.parquet", heldout)
    root = tmp_path / "data"
    metadata = prepare(train, valid, root, vocab=261, rows=1025)
    assert metadata == json.loads((root / "manifest.json").read_bytes())
    assert metadata["format"] == "uint16-le"
    assert metadata["vocab"] == 261 and metadata["fit_rows"] == 1025
    saved = (root / "tokenizer.json").read_bytes()
    assert metadata["tokenizer"] == {"bytes": len(saved), "sha256": _hash(saved)}
    tokenizer = tokenizers.Tokenizer.from_str(saved.decode())
    config = json.loads(saved)
    assert not config["added_tokens"] and config["normalizer"] is None
    assert not config["pre_tokenizer"]["add_prefix_space"]
    assert set(tokenizers.pre_tokenizers.ByteLevel.alphabet()) <= set(tokenizer.get_vocab())
    # A learned single token must not form across the first two validation rows.
    assert tokenizer.encode("foobar").ids == [260]
    for name, source, texts in (("train", train, sentences), ("valid", valid, heldout)):
        stream = (root / (name + ".bin")).read_bytes()
        ids = [item[0] for item in struct.iter_unpack("<H", stream)]
        assert ids == [i for text in texts for i in tokenizer.encode(text).ids]
        assert tokenizer.decode(ids, skip_special_tokens=False) == "".join(texts)
        assert max(ids) < metadata["vocab"]
        raw = "".join(texts).encode()
        assert metadata[name] == dict(
            parquet_sha256=_hash(source.read_bytes()),
            parquet_bytes=source.stat().st_size,
            rows=len(texts),
            text_bytes=len(raw),
            text_sha256=_hash(raw),
            tokens=len(ids),
            bytes=2 * len(ids),
            sha256=_hash(stream),
        )


def test_repeatability_and_train_prefix_isolation(prepare, tmp_path):
    prefix = ["aabbcc dd ee ff", "abba zzz", "  double  spaces"]
    train = _write(tmp_path / "train.parquet", prefix + ["A" * 2000])
    valid = _write(tmp_path / "valid.parquet", ["B" * 2000])

    def files(name):
        out = tmp_path / name
        prepare(train, valid, out, vocab=264, rows=3)
        return {p.name: p.read_bytes() for p in out.iterdir()}

    original = files("original")
    assert files("repeat") == original
    _write(valid, ["C" * 2000])
    changed = files("new-valid")
    assert changed["tokenizer.json"] == original["tokenizer.json"]
    assert changed["train.bin"] == original["train.bin"]
    assert changed["valid.bin"] != original["valid.bin"]
    _write(train, prefix + ["D" * 2000])
    changed_tail = files("new-train")
    assert changed_tail["tokenizer.json"] == original["tokenizer.json"]
    assert changed_tail["train.bin"] != original["train.bin"]
    assert changed_tail["valid.bin"] == changed["valid.bin"]


@pytest.mark.parametrize("vocab,rows", [(255, 1), (65537, 1), (256, 0), (8192, 1)])
def test_invalid_bounds_or_unattainable_vocabulary(prepare, tmp_path, vocab, rows):
    train = _write(tmp_path / "a", ["a"])
    valid = _write(tmp_path / "b", ["b"])
    with pytest.raises(ValueError, match="vocabulary"):
        prepare(train, valid, tmp_path / "out", vocab=vocab, rows=rows)


@pytest.mark.parametrize("bad", [["valid", None], [""], [1, 2]])
def test_no_partial_streams_after_bad_input(prepare, tmp_path, bad):
    train = _write(tmp_path / "train", ["a b c"])
    valid = _write(tmp_path / "valid", bad)
    out = tmp_path / "data"
    with pytest.raises(ValueError):
        prepare(train, valid, out, vocab=256)
    assert not out.exists()


def test_distinct_sources_and_no_overwrite(prepare, tmp_path):
    train = _write(tmp_path / "train", ["a"])
    valid = _write(tmp_path / "valid", ["b"])
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="distinct"):
        prepare(train, train, out, vocab=256)
    data = prepare(train, valid, out, vocab=256)
    assert data["fit_rows"] == 1
    with pytest.raises(ValueError, match="empty output"):
        prepare(valid, train, out, vocab=256)
    assert _hash((out / "train.bin").read_bytes()) == data["train"]["sha256"]
