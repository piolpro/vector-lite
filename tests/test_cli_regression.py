from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vector_lite.cli import main
from contextlib import redirect_stderr

class IdentityTests(unittest.TestCase):
    def test_zero_and_missing_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp, "input"), Path(tmp, "index")
            args = ["build", str(src), "--index", str(dst)]
            src.write_text('{"key":0,"id":"fallback","embedding":[1]}')
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            previous = dst.read_bytes()
            self.assertIn("0", json.loads(previous)["items"])
            src.write_text('{"embedding":[1]}')
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(args)
            self.assertEqual(dst.read_bytes(), previous)
