
import joblib
import json

from pathlib import Path
from functools import lru_cache

from src.preprocessing import clean_text


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models/best_model.pkl"

METADATA_PATH = BASE_DIR / "models/model_metadata.json"


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Model not found. Run "
            "python src/train_model.py first."
        )

    return joblib.load(MODEL_PATH)


# ==========================================
# LOAD MODEL INFORMATION
# ==========================================

def load_metadata():

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ==========================================
# SENTIMENT PREDICTION FUNCTION
# ==========================================

def predict_sentiment(text):

    if not isinstance(text, str) or not text.strip():

        raise ValueError(
            "Please enter valid review text."
        )

    processed_text = clean_text(text)

    if not processed_text:

        raise ValueError(
            "No meaningful text remains after preprocessing."
        )

    model = load_model()

    # Check for recognized vocabulary
    features = model.named_steps["tfidf"].transform(
        [processed_text]
    )

    if features.nnz == 0:

        raise ValueError(
            "The model does not recognize enough "
            "words in this input."
        )

    # Predict sentiment
    prediction = model.predict(
        [processed_text]
    )[0]

    # Get class probability estimates
    probabilities = model.predict_proba(
        [processed_text]
    )[0]

    classes = model.classes_

    probability_scores = {

        label: round(float(probability) * 100, 2)

        for label, probability
        in zip(classes, probabilities)

    }

    confidence = probability_scores[prediction]

    # Sentiment emojis
    sentiment_emojis = {

        "positive": "😊",
        "negative": "😞",
        "neutral": "😐"

    }

    return {

        "original_text": text,

        "cleaned_text": processed_text,

        "sentiment": prediction,

        "confidence": confidence,

        "probabilities": probability_scores,

        "emoji": sentiment_emojis.get(
            prediction, "❓"
        )

    }


# ==========================================
# TEST PREDICTION ENGINE
# ==========================================

if __name__ == "__main__":

    examples = [

        "I absolutely love this product! Amazing quality.",

        "Worst experience ever. Very disappointing.",

        "The product arrived yesterday.",

        "Thank you for the excellent customer service!",

        "My flight was delayed for five hours.",

        "What time does the flight depart?",

        "The camera is great but the battery is terrible."

    ]

    metadata = load_metadata()

    print("\n===== SENTIFY AI PREDICTION ENGINE =====")

    print("Active Model:", metadata["best_model"])

    print(
        f"Model Accuracy: "
        f"{metadata['accuracy']:.2%}"
    )

    for review in examples:

        print("\n" + "-" * 60)

        print("Review:", review)

        try:

            result = predict_sentiment(review)

            print(
                "Sentiment:",
                result["sentiment"].upper()
            )

            print(
                "Confidence:",
                str(result["confidence"]) + "%"
            )

            print(
                "Probabilities:",
                result["probabilities"]
            )

        except ValueError as error:

            print("Prediction unavailable:", error)

    print("\nPrediction testing completed!")
