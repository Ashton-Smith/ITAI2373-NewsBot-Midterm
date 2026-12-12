def validate_text(text):
    """Check that text is a nonempty string."""
    return isinstance(text, str) and bool(text.strip())
