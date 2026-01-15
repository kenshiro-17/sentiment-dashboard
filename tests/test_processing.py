import unittest
from src.processing.cleaner import clean_text
from src.processing.sentiment import SentimentAnalyzer

class TestProcessing(unittest.TestCase):
    def test_clean_text(self):
        raw = "Hello World! http://example.com"
        expected = "Hello World!"
        self.assertEqual(clean_text(raw), expected)

    def test_clean_text_spaces(self):
        raw = "Hello    World"
        expected = "Hello World"
        self.assertEqual(clean_text(raw), expected)

class TestSentiment(unittest.TestCase):
    def setUp(self):
        # Disable transformer for speed in basic unit tests
        self.analyzer = SentimentAnalyzer(use_transformer=False)

    def test_vader_positive(self):
        label, score, _ = self.analyzer.analyze("I love this!")
        self.assertEqual(label, "Positive")
        self.assertGreater(score, 0)

    def test_vader_negative(self):
        label, score, _ = self.analyzer.analyze("I hate this!")
        self.assertEqual(label, "Negative")
        self.assertLess(score, 0)

if __name__ == '__main__':
    unittest.main()
