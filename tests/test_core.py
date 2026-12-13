import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vector_lite.core import VectorIndex, cosine

class VectorTests(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)

    def test_index_search_and_dimension(self):
        index = VectorIndex()
        index.add("a", [1, 0])
        index.add("b", [0, 1])
        self.assertEqual(index.search([1, 0])[0]["key"], "a")
        with self.assertRaises(ValueError):
            index.add("bad", [1, 2, 3])

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "index.json")
            index = VectorIndex()
            index.add("a", [1, 0], {"source":"x"})
            index.save(str(path))
            self.assertEqual(VectorIndex.load(str(path)).search([1, 0])[0]["metadata"]["source"], "x")

if __name__ == "__main__":
    unittest.main()
