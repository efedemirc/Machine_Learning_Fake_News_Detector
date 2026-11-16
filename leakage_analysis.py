"""
Leakage analysis for the Kaggle "Fake and Real News" dataset (ISOT).

Question: does a model trained on this dataset learn to detect fake news,
or does it learn something simpler, such as where the article was published?

The script runs four experiments with the same simple, fast baseline
(TF-IDF + Logistic Regression) so results can be compared directly:

  1. A one-line rule: "does the text contain '(Reuters)'?"
  2. Raw text (what most notebooks on this dataset do)
  3. Text with the Reuters dateline, URLs, Twitter handles and image credits removed
  4. Step 3 plus common blog phrases ("read more", "watch", "via", ...) removed

In every experiment exact duplicate articles are removed before the
train/test split, so the same article cannot appear in both sets.

Usage:
    python leakage_analysis.py            # expects True.csv and Fake.csv in the repo root
    python leakage_analysis.py path/to/data
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def load(data_dir: Path) -> tuple[list[str], np.ndarray]:
    real = pd.read_csv(data_dir / "True.csv")["text"].fillna("").tolist()
    fake = pd.read_csv(data_dir / "Fake.csv")["text"].fillna("").tolist()
    texts = real + fake
    labels = np.array([1] * len(real) + [0] * len(fake))  # 1 = real, 0 = fake
    return texts, labels


def remove_source_artifacts(text: str) -> str:
    """Remove markers that reveal the publisher rather than the content."""
    text = re.sub(r"^.{0,120}?\(Reuters\)\s*-\s*", "", text)  # "WASHINGTON (Reuters) - "
    text = re.sub(r"(?i)reuters", "", text)
    text = re.sub(r"https?://\S+|pic\.twitter\.com/\S+|@\w+", "", text)
    text = re.sub(r"(?i)(featured image|photo|image) (via|by)[^\n]*$", "", text)
    text = re.sub(r"(?i)\b(getty images|21st century wire|21wire)\b", "", text)
    return text.strip()


def remove_blog_phrases(text: str) -> str:
    text = remove_source_artifacts(text)
    return re.sub(r"(?i)\b(read more|watch|via|featured|image)\b", "", text)


def deduplicate(texts: list[str], labels: np.ndarray) -> tuple[list[str], np.ndarray]:
    seen, keep = set(), []
    for i, t in enumerate(texts):
        key = t.strip().lower()
        if key and key not in seen:
            seen.add(key)
            keep.append(i)
    return [texts[i] for i in keep], labels[keep]


def evaluate(name: str, texts: list[str], labels: np.ndarray, top_n: int = 10) -> None:
    texts, labels = deduplicate(texts, labels)
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
    )
    vectorizer = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    model = LogisticRegression(max_iter=2000, C=4)
    model.fit(vectorizer.fit_transform(x_train), y_train)
    pred = model.predict(vectorizer.transform(x_test))

    print(f"\n{name}")
    print(f"  articles after dedup: {len(texts)}")
    print(f"  accuracy: {accuracy_score(y_test, pred):.4f}   F1: {f1_score(y_test, pred):.4f}")

    names = vectorizer.get_feature_names_out()
    order = np.argsort(model.coef_[0])
    print(f"  strongest 'real' features: {list(names[order[-top_n:]][::-1])}")
    print(f"  strongest 'fake' features: {list(names[order[:top_n]])}")


def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    texts, labels = load(data_dir)
    print(f"Loaded {len(texts)} articles ({labels.sum()} real, {(labels == 0).sum()} fake)")

    rule = np.array(["(Reuters)" in t[:200] for t in texts])
    print(f"\nRule 'text contains (Reuters)' accuracy: {(rule == labels).mean():.4f}")

    evaluate("1) Raw text", texts, labels)
    evaluate("2) Source artifacts removed", [remove_source_artifacts(t) for t in texts], labels)
    evaluate("3) Source artifacts + blog phrases removed", [remove_blog_phrases(t) for t in texts], labels)


if __name__ == "__main__":
    main()
