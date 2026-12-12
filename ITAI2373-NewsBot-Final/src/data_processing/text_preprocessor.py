def preprocess_text(text):
    """Normalize whitespace while preserving text content."""
    if not isinstance(text, str):
        raise ValueError("Expected text")
    return " ".join(text.split())
