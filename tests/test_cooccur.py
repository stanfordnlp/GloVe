"""Build with make, then run python3 tests/test_cooccur.py."""

from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


COOCCUR = Path(__file__).resolve().parents[1] / "build" / "cooccur"


class TestCooccur(unittest.TestCase):
    def count(self, text, max_product):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "vocab.txt").write_text("a 3\nb 2\nc 1\n")
            result = subprocess.run(
                [str(COOCCUR), "-vocab-file", "vocab.txt", "-window-size", "1",
                 "-max-product", str(max_product), "-overflow-length", "16",
                 "-verbose", "0"],
                cwd=tmp, input=text.encode(), stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, check=True,
            )
            self.assertFalse(list(Path(tmp).glob("overflow_*.bin")))
            return list(struct.iter_unpack("iid", result.stdout))

    def test_no_pairs(self):
        self.assertEqual(len(self.count("a\nb\n", 100)), 0)

    def test_empty_overflow_file(self):
        self.assertEqual(self.count("a b\n", 100), [(1, 2, 1.0), (2, 1, 1.0)])

    def test_empty_dense_file(self):
        self.assertEqual(self.count("b c\n", 1), [(2, 3, 1.0), (3, 2, 1.0)])

    def test_merge_repeated_pairs_across_chunks(self):
        text = "a b\nb c\n" * 32
        expected = [(1, 2, 32.0), (2, 1, 32.0), (2, 3, 32.0), (3, 2, 32.0)]
        self.assertEqual(self.count(text, 6), expected)


if __name__ == "__main__":
    unittest.main()
