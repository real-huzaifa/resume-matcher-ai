"""Fit the TF-IDF text model once and save it for the API.

    python scripts/build_text_model.py

Uses the same corpus as the benchmark, so the API serves the model that was evaluated.
"""

from compare_rankers import tfidf_corpus

from matcher.ranking import HybridMatcher
from matcher.ranking.hybrid_matcher import DEFAULT_TEXT_MODEL_PATH

if __name__ == "__main__":
    HybridMatcher.from_config().fit(tfidf_corpus()).save_text_model()
    print(f"Saved {DEFAULT_TEXT_MODEL_PATH}")
