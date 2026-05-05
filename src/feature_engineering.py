import re
import pandas as pd


HYPE_WORDS = [
    "revolutionary", "disruptive", "moon", "100x", "massive",
    "next-generation", "world-changing", "game-changing",
]

RISK_PROMISE_WORDS = [
    "guaranteed return", "passive income", "no loss", "high yield",
    "risk-free", "profit guaranteed", "instant profit",
]

TECHNICAL_KEYWORDS = [
    "smart contract", "audit", "testnet", "mainnet", "api",
    "wallet", "tokenomics", "consensus", "protocol", "github",
    "security", "blockchain", "defi",
]

CONCRETENESS_INDICATORS = [
    "q1", "q2", "q3", "q4",
    "2023", "2024", "2025",
    "beta", "launched", "released", "completed",
    "users", "audit completed", "mainnet release", "version",
]


def count_keywords(text, keyword_list):
    if not isinstance(text, str):
        return 0
    text_lower = text.lower()
    return sum(len(re.findall(re.escape(kw.lower()), text_lower)) for kw in keyword_list)


def _word_count(text):
    return len(text.split()) if isinstance(text, str) and text.strip() else 0

def _sentence_count(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    return len([s for s in re.split(r"[.!?]+", text) if s.strip()])

def _avg_word_length(text):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    words = text.split()
    return round(sum(len(w) for w in words) / len(words), 2) if words else 0.0


def create_linguistic_features(df, text_column="combined_text"):
    """
    Adds seven linguistic feature columns derived from text_column:
      word_count, sentence_count, average_word_length,
      hype_word_count, risk_promise_count, technical_keyword_count, concreteness_score
    """
    df = df.copy()
    df["word_count"]              = df[text_column].apply(_word_count)
    df["sentence_count"]          = df[text_column].apply(_sentence_count)
    df["average_word_length"]     = df[text_column].apply(_avg_word_length)
    df["hype_word_count"]         = df[text_column].apply(lambda t: count_keywords(t, HYPE_WORDS))
    df["risk_promise_count"]      = df[text_column].apply(lambda t: count_keywords(t, RISK_PROMISE_WORDS))
    df["technical_keyword_count"] = df[text_column].apply(lambda t: count_keywords(t, TECHNICAL_KEYWORDS))
    df["concreteness_score"]      = df[text_column].apply(lambda t: count_keywords(t, CONCRETENESS_INDICATORS))
    return df
