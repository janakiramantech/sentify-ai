
import numpy as np

from lime.lime_text import LimeTextExplainer

from src.predict import (
    load_model,
    predict_sentiment
)

from src.preprocessing import clean_text


# ==========================================
# MODEL PREDICTION WRAPPER
# ==========================================

def prediction_wrapper(texts):

    model = load_model()

    cleaned_texts = [
        clean_text(text)
        for text in texts
    ]

    probabilities = model.predict_proba(
        cleaned_texts
    )

    return np.asarray(probabilities)


# ==========================================
# GENERATE LIME EXPLANATION
# ==========================================

def explain_sentiment(
    text,
    num_features=10,
    num_samples=1000
):

    if not isinstance(text, str) or not text.strip():

        raise ValueError(
            "Please enter valid review text."
        )

    if len(text.split()) < 2:

        raise ValueError(
            "Enter a review containing at least "
            "two words for a meaningful explanation."
        )

    model = load_model()

    result = predict_sentiment(text)

    classes = [
        str(label)
        for label in model.classes_
    ]

    predicted_class = result["sentiment"]

    class_index = classes.index(
        predicted_class
    )

    # Create LIME explainer
    explainer = LimeTextExplainer(

        class_names=classes,

        random_state=42

    )

    # Generate explanation
    explanation = explainer.explain_instance(

        text_instance=text,

        classifier_fn=prediction_wrapper,

        labels=(class_index,),

        num_features=num_features,

        num_samples=num_samples

    )

    # Extract word contributions
    contributions = explanation.as_list(
        label=class_index
    )

    word_contributions = []

    for word, weight in contributions:

        word_contributions.append({

            "word": word,

            "weight": float(weight),

            "impact": (
                "Supports prediction"
                if weight > 0
                else "Opposes prediction"
                if weight < 0
                else "No estimated impact"
            )

        })

    supporting_words = [

        item["word"]

        for item in word_contributions

        if item["weight"] > 0

    ]

    opposing_words = [

        item["word"]

        for item in word_contributions

        if item["weight"] < 0

    ]

    return {

        "text": text,

        "predicted_sentiment": predicted_class,

        "confidence": result["confidence"],

        "word_contributions": word_contributions,

        "supporting_words": supporting_words,

        "opposing_words": opposing_words,

        "explanation_score": float(
            explanation.score
        ),

        "method": "LIME",

        "num_samples": num_samples

    }


# ==========================================
# TEST EXPLAINABLE AI
# ==========================================

if __name__ == "__main__":

    examples = [

        "I love this amazing product and "
        "the excellent customer service.",

        "The service was terrible and "
        "I am extremely disappointed.",

        "The flight departs at 10 AM.",

        "The product is excellent but "
        "the delivery was terrible."

    ]

    print("\n" + "=" * 60)

    print("SENTIFY AI - EXPLAINABLE AI")

    print("=" * 60)

    for review in examples:

        print("\nReview:", review)

        try:

            result = explain_sentiment(
                review
            )

            print(
                "Predicted Sentiment:",
                result["predicted_sentiment"].upper()
            )

            print(
                "Confidence:",
                str(result["confidence"]) + "%"
            )

            print("\nWord Contributions:")

            for item in result["word_contributions"]:

                print(
                    f"{item['word']:20} "
                    f"{item['weight']:+.4f} "
                    f"{item['impact']}"
                )

            print(
                "\nSupporting Words:",
                result["supporting_words"]
            )

            print(
                "Opposing Words:",
                result["opposing_words"]
            )

            print(
                "Local Explanation Score:",
                round(
                    result["explanation_score"],
                    4
                )
            )

        except Exception as error:

            print("Explanation failed:", error)

        print("-" * 60)

    print("\nExplainable AI testing finished!")
