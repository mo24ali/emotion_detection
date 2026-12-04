import re
import html
import pandas as pd


def clean_text(text):
    """
    Normalize customer messages.
    Preserve negations, punctuation and emojis.
    """

    if pd.isna(text):
        return ""

    text = str(text)
    text = html.unescape(text)
    text = text.lower()

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()