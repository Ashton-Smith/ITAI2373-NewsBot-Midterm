import unittest
from src.data_processing.text_preprocessor import preprocess_text
from src.data_processing.data_validator import validate_text

class PreprocessingTests(unittest.TestCase):
    def test_whitespace(self):
        self.assertEqual(preprocess_text("  news   article  "), "news article")
    def test_invalid(self):
        self.assertFalse(validate_text(None))
        self.assertFalse(validate_text(" "))
