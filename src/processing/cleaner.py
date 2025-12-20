import re

def clean_text(text: str) -> str:
    """
    Basic text cleaning:
    - Remove URLs
    - Remove extra spaces
    """
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text
