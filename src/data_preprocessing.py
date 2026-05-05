import re
import pandas as pd


def load_dataset(file_path):
    df = pd.read_csv(file_path)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_text(text):
    """Lowercase, remove URLs and punctuation, collapse whitespace."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def combine_text_columns(df, roadmap_col="roadmap_text", whitepaper_col="whitepaper_text"):
    """Merge cleaned roadmap and whitepaper text into a single combined_text column."""
    df = df.copy()
    df["clean_roadmap"]    = df[roadmap_col].apply(clean_text)
    df["clean_whitepaper"] = df[whitepaper_col].apply(clean_text)
    df["combined_text"]    = (df["clean_roadmap"] + " " + df["clean_whitepaper"]).str.strip()
    return df
