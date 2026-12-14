import subprocess
import sys
import unittest


class LazyImportTests(unittest.TestCase):
    def run_in_subprocess(self, code):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", code],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_import_does_not_load_recognition_chain(self):
        self.run_in_subprocess("""
import sys
import ocr
assert 'ocr.pipeline' not in sys.modules
assert 'ocr.recognize' not in sys.modules
assert 'run_ocr' not in vars(ocr)
try:
    ocr.unknown_attribute
except AttributeError as exc:
    assert 'unknown_attribute' in str(exc)
else:
    raise AssertionError('unknown attribute did not raise AttributeError')
assert 'ocr.pipeline' not in sys.modules
""")

    def test_lazy_export_returns_and_caches_original(self):
        self.run_in_subprocess("""
import sys
import types
import ocr
pipeline = types.ModuleType('ocr.pipeline')
def original():
    pass
pipeline.run_ocr = original
sys.modules['ocr.pipeline'] = pipeline
from ocr import run_ocr
assert run_ocr is original
assert vars(ocr)['run_ocr'] is original
pipeline.run_ocr = object()
assert ocr.run_ocr is original
namespace = {}
exec('from ocr import *', namespace)
assert namespace['run_ocr'] is original
assert 'ocr.recognize' not in sys.modules
""")


if __name__ == "__main__":
    unittest.main()
