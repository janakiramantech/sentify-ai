
from functools import lru_cache
from transformers import pipeline


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_NAME = (
    "j-hartmann/emotion-english-distilroberta-base"
)

EMOTION_EMOJIS = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
    "neutral": "😐"
}

EMOTION_COLORS = {
    "joy": "#22C55E",
    "sadness": "#60A5FA",
    "anger": "#EF4444",
    "fear": "#A78BFA",
    "surprise": "#F59E0B",
    "disgust": "#84CC16",
    "neutral": "#94A3B8"
}


# ==========================================
# LOAD PRETRAINED EMOTION MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_emotion_model():

    classifier = pipeline(
        task="text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        top_k=None,
        device=-1
    )

    return classifier


# ==========================================
# EMOTION DETECTION FUNCTION
# ==========================================

def detect_emotion(text):

    if not isinstance(text, str) or not text.strip():

        raise ValueError(
            "Please enter valid review text."
        )

    classifier = load_emotion_model()

    # Use original text to preserve emotional context
    predictions = classifier(
        text,
        truncation=True,
        max_length=512
    )

    # Handle nested pipeline output
    if predictions and isinstance(
        predictions[0], list
    ):

        predictions = predictions[0]

    # Sort emotions by probability
    predictions = sorted(
        predictions,
        key=lambda item: item["score"],
        reverse=True
    )

    dominant = predictions[0]

    emotion = dominant["label"].lower()

    confidence = round(
        float(dominant["score"]) * 100,
        2
    )

    scores = {

        item["label"].lower():
            round(float(item["score"]) * 100, 2)

        for item in predictions

    }

    return {

        "emotion": emotion,

        "confidence": confidence,

        "emoji": EMOTION_EMOJIS.get(
            emotion, "❓"
        ),

        "color": EMOTION_COLORS.get(
            emotion, "#94A3B8"
        ),

        "scores": scores,

        "model": MODEL_NAME

    }


# ==========================================
# TEST EMOTION DETECTION
# ==========================================

if __name__ == "__main__":

    examples = [

        "I am extremely happy with this product!",

        "I feel so sad and disappointed.",

        "I am furious about the terrible service!",

        "I am scared something might go wrong.",

        "Wow! I never expected such a surprise!",

        "This food is absolutely disgusting.",

        "The package arrived yesterday."

    ]

    print("\n" + "=" * 55)
    print("SENTIFY AI - EMOTION DETECTION")
    print("=" * 55)

    for review in examples:

        print("\nReview:", review)

        result = detect_emotion(review)

        print(
            "Emotion:",
            result["emotion"].upper()
        )

        print(
            "Confidence:",
            str(result["confidence"]) + "%"
        )

        print("Emotion Scores:")

        for emotion, score in result["scores"].items():

            print(
                f"  {emotion.capitalize()}: "
                f"{score:.2f}%"
            )

        print("-" * 55)

    print("\nEmotion detection completed successfully!")
