# Owner: Person 1
# Prompt difficulty: a small ML classifier (TF-IDF + logistic regression) trained on prompts_train.csv.
# The old keyword rules (classify_v1) stay as a safety net if the CSV is missing.
import os
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

VALID_LABELS = {"easy", "medium", "hard"}
TRAIN_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts_train.csv")

HARD_KEYWORDS = {
    "algorithm", "algorithms", "time complexity", "big o", "o(n", "dynamic programming",
    "binary tree", "graph traversal", "dijkstra", "proof", "prove that", "theorem",
    "lemma", "induction", "integral", "differential equation", "eigenvalue",
    "multi-step", "step-by-step analysis", "architecture", "distributed system",
    "race condition", "deadlock", "sql query", "optimize", "debug", "refactor",
    "implement", "write a python", "write a function", "write code", "regex",
    "unit test", "benchmark", "trade-offs", "comprehensive analysis", "in-depth",
    "compare and contrast", "critique", "derive", "formal verification",
}

MEDIUM_KEYWORDS = {
    "email", "draft an email", "write an email", "cover letter", "summarize",
    "summary", "tl;dr", "explain", "how does", "why does", "overview",
    "outline", "bullet points", "pros and cons", "blog post", "paragraph",
    "rewrite", "paraphrase", "tone", "meeting notes", "agenda", "study plan",
    "itinerary", "recipe", "describe", "difference between", "product description",
    "write a short",
}

EASY_KEYWORDS = {
    "hi", "hello", "hey", "good morning", "good evening", "how are you",
    "thanks", "thank you", "translate", "translation", "in spanish", "in french",
    "in german", "in arabic", "in japanese", "define", "definition of",
    "what is the capital", "who is", "when was", "what year", "convert",
    "synonym", "antonym", "spell", "meaning of",
}


def classify_v1(prompt: str) -> str:
    if not prompt or not prompt.strip():
        return "easy"

    text = prompt.strip()
    lower = text.lower()
    word_count = len(text.split())

    has_code = "```" in text or bool(re.search(r"\b(def |class |SELECT |import |#include)", text))
    has_math = bool(re.search(r"(\\frac|\\sum|\\int|\$\$|O\(n)", text))
    multi_part = text.count("?") >= 3 or bool(re.search(r"(^|\n)\s*(1\.|2\.|3\.)", text))

    if has_code or has_math or any(kw in lower for kw in HARD_KEYWORDS) or word_count >= 55 or multi_part:
        return "hard"

    if any(kw in lower for kw in MEDIUM_KEYWORDS) or 18 <= word_count < 55:
        return "medium"

    if any(kw in lower for kw in EASY_KEYWORDS) or word_count < 18:
        return "easy"

    return "medium"

def build_pipeline() -> Pipeline:
    """Words (1-2 grams) + character n-grams, then logistic regression."""
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])
    return Pipeline([("tfidf", feats),
                     ("clf", LogisticRegression(C=30, max_iter=3000, class_weight="balanced"))])


def _fit_model():
    # Trained at import time (about 1 second). No saved file, so no scikit-learn version problems.
    try:
        d = pd.read_csv(TRAIN_CSV)
        return build_pipeline().fit(d["prompt"], d["label"])
    except Exception:
        return None


_MODEL = _fit_model()


def classify(prompt: str, use_llm: bool = False) -> str:
    # No API call, no external service (dataset-only project). use_llm is kept so old calls still work.
    if not prompt or not prompt.strip():
        return "easy"
    text = prompt.strip()
    if "```" in text:                      # a code block is always hard
        return "hard"
    if _MODEL is None:
        return classify_v1(prompt)
    label = str(_MODEL.predict([text])[0])
    return label if label in VALID_LABELS else classify_v1(prompt)
