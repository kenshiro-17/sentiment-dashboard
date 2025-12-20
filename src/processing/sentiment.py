import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from typing import Tuple
from src.processing.transformer_model import TransformerAnalyzer
import logging

logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    def __init__(self, use_transformer=True):
        # Initialize VADER (Fallback)
        try:
            self.vader = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download('vader_lexicon')
            self.vader = SentimentIntensityAnalyzer()
            
        # Initialize Transformer (Primary)
        self.use_transformer = use_transformer
        self.transformer = None
        if self.use_transformer:
            try:
                self.transformer = TransformerAnalyzer()
            except Exception as e:
                logger.error(f"Failed to load Transformer model: {e}. Falling back to VADER.")
                self.use_transformer = False

    def analyze(self, text: str) -> Tuple[str, float, float]:
        """
        Hybrid analysis:
        1. Try Transformer
        2. If confidence < 0.6 or error, use VADER
        """
        if self.use_transformer:
            try:
                label, score, confidence = self.transformer.analyze(text)
                if confidence > 0.6:
                    return label, score, confidence
            except Exception as e:
                logger.warning(f"Transformer analysis failed for '{text}': {e}")
        
        return self._analyze_vader(text)

    def _analyze_vader(self, text: str) -> Tuple[str, float, float]:
        scores = self.vader.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"
            
        confidence = abs(compound)
        if label == "Neutral":
            confidence = scores['neu']
            
        return label, compound, confidence

if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    test_texts = [
        "I love this new feature! It's amazing.",
        "This is terrible.",
        "It is what it is."
    ]
    for text in test_texts:
        print(f"Text: {text} -> {analyzer.analyze(text)}")
