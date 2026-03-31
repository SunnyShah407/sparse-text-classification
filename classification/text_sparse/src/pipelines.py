"""Scikit-learn pipelines for sparse text classification."""

from __future__ import annotations

from typing import Dict, Tuple

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Shared text settings: unigrams + bigrams, light frequency trimming
_VECTOR_KW: Dict[str, object] = {
    "ngram_range": (1, 2),
    "min_df": 1,
    "max_df": 0.95,
}


def make_naive_bayes_pipeline(*, alpha: float = 0.1) -> Pipeline:
    """Multinomial NB on word counts — strong sparse baseline for text."""
    return Pipeline(
        [
            ("vect", CountVectorizer(**_VECTOR_KW)),
            ("clf", MultinomialNB(alpha=alpha)),
        ]
    )


def make_logistic_regression_tfidf_pipeline(
    *,
    C: float = 1.0,
    max_iter: int = 3000,
    solver: str = "saga",
    random_state: int = 42,
) -> Pipeline:
    """TF-IDF + L2 logistic regression — common production choice for text."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(**_VECTOR_KW, sublinear_tf=True),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=max_iter,
                    C=C,
                    solver=solver,
                    random_state=random_state,
                ),
            ),
        ]
    )


def make_linear_svm_tfidf_pipeline(*, dual: bool = True, random_state: int = 42) -> Pipeline:
    """TF-IDF + linear SVM — strong margin-based classifier for high-d sparse text."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**_VECTOR_KW, sublinear_tf=True)),
            ("clf", LinearSVC(dual=dual, random_state=random_state)),
        ]
    )
