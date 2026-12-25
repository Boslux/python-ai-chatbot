import unittest
from unittest.mock import patch

from sentiment_analysis import Analyzer


class AnalyzerTests(unittest.TestCase):

    @patch("sentiment_analysis.pipeline")
    def test_positive_sentiment(self, mock_pipeline):
        analyzer = Analyzer()

        mock_pipeline.return_value.return_value = {
            "labels": ["positive", "neutral", "negative"],
            "scores": [0.95, 0.03, 0.02]
        }

        result = analyzer.sentiment_analysis("I love this game!")

        self.assertEqual(result["sentiment"], "positive")
        self.assertEqual(result["score"], 0.95)

    @patch("sentiment_analysis.pipeline")
    def test_negative_sentiment(self, mock_pipeline):
        analyzer = Analyzer()

        mock_pipeline.return_value.return_value = {
            "labels": ["negative", "neutral", "positive"],
            "scores": [0.92, 0.05, 0.03]
        }

        result = analyzer.sentiment_analysis("I hate this game!")

        self.assertEqual(result["sentiment"], "negative")

    @patch("sentiment_analysis.pipeline")
    def test_low_confidence(self, mock_pipeline):
        analyzer = Analyzer()

        mock_pipeline.return_value.return_value = {
            "labels": ["positive", "neutral", "negative"],
            "scores": [0.45, 0.35, 0.20]
        }

        result = analyzer.sentiment_analysis("It was okay.")

        self.assertEqual(result["sentiment"], "uncertain")


if __name__ == "__main__":
    unittest.main()
