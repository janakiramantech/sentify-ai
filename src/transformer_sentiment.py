
import re

from functools import lru_cache
from time import perf_counter


MODEL_NAME = (
    "cardiffnlp/twitter-roberta-base-sentiment-latest"
)


# ==========================================
# LOAD ROBERTA MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_transformer():

    from transformers import pipeline

    return pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=-1,
        top_k=None
    )


# ==========================================
# TRANSFORMER SENTIMENT PREDICTION
# ==========================================

def predict_transformer(text):

    if not isinstance(text, str) or not text.strip():

        raise ValueError(
            "Please enter valid review text."
        )

    # Normalize URLs and user mentions
    prepared = re.sub(
        r"https?://\S+|www\.\S+",
        "http",
        text
    )

    prepared = re.sub(
        r"@\w+",
        "@user",
        prepared
    )

    classifier = load_transformer()

    start = perf_counter()

    scores = classifier(
        prepared,
        truncation=True,
        max_length=512
    )

    elapsed = perf_counter() - start

    if scores and isinstance(scores[0], list):

        scores = scores[0]

    probabilities = {
        str(item["label"]).lower():
        float(item["score"]) * 100
        for item in scores
    }

    if set(probabilities) != {
        "positive",
        "negative",
        "neutral"
    }:

        raise ValueError(
            f"Unexpected model labels: "
            f"{list(probabilities)}"
        )

    sentiment = max(
        probabilities,
        key=probabilities.get
    )

    return {

        "sentiment": sentiment,

        "confidence": probabilities[sentiment],

        "probabilities": probabilities,

        "model": MODEL_NAME,

        "inference_seconds": elapsed

    }


# ==========================================
# TEST TRANSFORMER MODEL
# ==========================================

if __name__ == "__main__":

    examples = [

        "I love this amazing service!",

        "The flight was terrible.",

        "The flight departs at 10 AM."

    ]

    for text in examples:

        print("\nReview:", text)

        print(predict_transformer(text))
