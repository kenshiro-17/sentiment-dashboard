from transformers import pipeline
import torch
from typing import Tuple

class TransformerAnalyzer:
    def __init__(self, model_name="distilbert-base-uncased-finetuned-sst-2-english"):
        self.pipeline = pipeline("sentiment-analysis", model=model_name)

    def analyze(self, text: str) -> Tuple[str, float, float]:
        """
        Analyze sentiment using Transformer model.
        Returns: (label, score, confidence)
        """
        # Truncate text to 512 tokens to avoid errors (DistilBERT limit)
        # Simple truncation by characters as a safe approximation (tokens are usually words/subwords)
        truncated_text = text[:512*4] 
        
        result = self.pipeline(truncated_text)[0]
        
        label = result['label'] # POSITIVE / NEGATIVE
        confidence = result['score']
        
        # Normalize label to Title Case
        if label == "POSITIVE":
            label = "Positive"
            score = confidence
        elif label == "NEGATIVE":
            label = "Negative"
            score = -confidence
        else:
            label = "Neutral"
            score = 0.0
            
        return label, score, confidence
