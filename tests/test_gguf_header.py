"""The shared GGUF header read (B1409): values, tensor sizes, one parse per file, and the cache kept on disk."""

from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.helpers import gguf_header
from backend_service.helpers.formatting import _read_gguf_context_length
from backend_service.helpers.gguf_header import read_gguf_header
from backend_service.helpers.model_arch import _read_gguf_metadata


def _s(text: str | bytes) -> bytes:
    raw = text.encode() if isinstance(text, str) else text
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, value_type: int, payload: bytes) -> bytes:
    return _s(key) + struct.pack("<I", value_type) + payload


def write_gguf(path: Path, *, alignment: int = 64) -> None:
    """A GGUF holding every kind of value the reader meets, and two tensors of 128 and 300 bytes."""
    kvs = [
        _kv("general.architecture", 8, _s("qwen3")),
        _kv("general.alignment", 4, struct.pack("<I", alignment)),
        _kv("qwen3.context_length", 4, struct.pack("<I", 40960)),
        _kv("qwen3.rope.scaling.original_context_length", 10, struct.pack("<Q", 32768)),
        _kv("qwen3.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 0.5)),
        _kv("tokenizer.ggml.add_bos_token", 7, struct.pack("<?", True)),
        _kv("qwen3.attention.head_count_kv", 9, struct.pack("<IQ", 4, 3) + struct.pack("<3I", 0, 8, 8)),
        # A word list, with a word that is not valid UTF-8: skipped, never decoded.
        _kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + _s("a") + _s(b"\xff\xfe") + _s("bc")),
        # A numeric array as long as a vocabulary: left out.
        _kv("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 0, 70_000) + b"\x01" * 70_000),
        # An array of arrays.
        _kv("custom.nested", 9, struct.pack("<IQ", 9, 2) + struct.pack("<IQ", 4, 1) + struct.pack("<I", 7)
            + struct.pack("<IQ", 8, 1) + _s("x")),
    ]
    tensors = [("token_embd.weight", [16, 151936], 0), ("blk.0.attn_q.weight", [16, 16], 128)]
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kvs)) + b"".join(kvs)
    for name, dims, offset in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", 0, offset)
    out += b"\0" * ((alignment - len(out) % alignment) % alignment)
    out += b"\0" * 428  # data: the second tensor starts at 128 and runs to the end (300 bytes)
    path.write_bytes(out)


class HeaderValuesTests(unittest.TestCase):
    def setUp(self) -> None:
        gguf_header.clear_memory_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "model.gguf"
        write_gguf(self.path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_metadata_keeps_scalars_strings_and_short_numeric_arrays(self):
        meta = read_gguf_header(self.path).metadata
        self.assertEqual(meta["general.architecture"], "qwen3")
        self.assertEqual(meta["qwen3.context_length"], 40960)
        self.assertEqual(meta["qwen3.attention.layer_norm_rms_epsilon"], 0.5)
        self.assertIs(meta["tokenizer.ggml.add_bos_token"], True)
        self.assertEqual(meta["qwen3.attention.head_count_kv"], [0, 8, 8])
        self.assertIsNone(meta["tokenizer.ggml.tokens"])
        self.assertIsNone(meta["tokenizer.ggml.token_type"])
        self.assertIsNone(meta["custom.nested"])

    def test_tensor_sizes_come_from_the_offsets_and_the_alignment(self):
        tensors = read_gguf_header(self.path).tensors
        self.assertEqual(tensors, (("token_embd.weight", (16, 151936), 128), ("blk.0.attn_q.weight", (16, 16), 300)))

    def test_the_callers_read_the_same_header(self):
        self.assertEqual(_read_gguf_context_length(self.path), 40960)  # the largest *.context_length
        meta = _read_gguf_metadata(self.path)
        self.assertEqual(meta["qwen3.attention.head_count_kv"], [0, 8, 8])
        meta["general.architecture"] = "changed"  # a copy: the shared header stays as read
        self.assertEqual(read_gguf_header(self.path).metadata["general.architecture"], "qwen3")

    def test_files_that_are_not_readable_ggufs_give_none(self):
        data = self.path.read_bytes()
        cases = {"empty.gguf": b"", "other.gguf": b"NOPE" + data[4:], "short.gguf": data[:200]}
        for name, content in cases.items():
            target = Path(self.tmp.name) / name
            target.write_bytes(content)
            self.assertIsNone(read_gguf_header(target), name)
            self.assertIsNone(_read_gguf_context_length(target), name)
        self.assertIsNone(read_gguf_header(Path(self.tmp.name) / "missing.gguf"))


class HeaderCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        gguf_header.clear_memory_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "model.gguf"
        write_gguf(self.path)
        self.cache = Path(self.tmp.name) / "cache" / "gguf_header_cache.json"

    def tearDown(self) -> None:
        gguf_header.use_disk_cache(None)
        gguf_header.clear_memory_cache()
        self.tmp.cleanup()

    def _counting_parse(self):
        return mock.patch.object(gguf_header, "_parse_file", side_effect=gguf_header._parse_file)

    def test_a_file_is_parsed_once_until_it_changes(self):
        with self._counting_parse() as parse:
            first = read_gguf_header(self.path)
            self.assertIs(read_gguf_header(self.path), first)
            self.assertEqual(parse.call_count, 1)
            stat = self.path.stat()
            os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
            read_gguf_header(self.path)
            self.assertEqual(parse.call_count, 2)

    def test_the_disk_cache_serves_the_next_launch_without_a_parse(self):
        gguf_header.use_disk_cache(self.cache)
        first = read_gguf_header(self.path)
        gguf_header.flush_disk_cache()
        self.assertTrue(self.cache.is_file())
        gguf_header.clear_memory_cache()  # a new launch
        with mock.patch.object(gguf_header, "_parse_file", side_effect=AssertionError("parsed again")):
            again = read_gguf_header(self.path)
        self.assertEqual(again, first)

    def test_a_changed_file_is_read_again_despite_the_disk_cache(self):
        gguf_header.use_disk_cache(self.cache)
        read_gguf_header(self.path)
        gguf_header.flush_disk_cache()
        gguf_header.clear_memory_cache()
        write_gguf(self.path, alignment=32)  # same tensors, another alignment
        stat = self.path.stat()
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        with self._counting_parse() as parse:
            header = read_gguf_header(self.path)
        self.assertEqual(parse.call_count, 1)
        self.assertEqual(header.metadata["general.alignment"], 32)

    def test_an_unreadable_cache_file_is_ignored(self):
        self.cache.parent.mkdir(parents=True)
        self.cache.write_text("{not json", encoding="utf-8")
        gguf_header.use_disk_cache(self.cache)
        self.assertEqual(read_gguf_header(self.path).metadata["qwen3.context_length"], 40960)
        gguf_header.flush_disk_cache()
        gguf_header.clear_memory_cache()
        with mock.patch.object(gguf_header, "_parse_file", side_effect=AssertionError("parsed again")):
            self.assertIsNotNone(read_gguf_header(self.path))


if __name__ == "__main__":
    unittest.main()
