
import re
from src.predict import predict_sentiment


# ==========================================
# ASPECT KEYWORD DICTIONARY
# ==========================================

ASPECTS = {
    'Camera': ['camera', 'photo', 'photos', 'picture', 'lens'],
    'Battery': ['battery', 'charging', 'battery life'],
    'Price': ['price', 'cost', 'value', 'expensive', 'cheap'],
    'Quality': ['quality', 'build', 'durability'],
    'Delivery': ['delivery', 'shipping', 'shipment', 'package'],
    'Service': ['service', 'support', 'staff', 'crew'],
    'Performance': ['performance', 'speed', 'processor'],
    'Display': ['display', 'screen', 'brightness'],
    'Food': ['food', 'meal', 'taste'],
    'Comfort': ['comfort', 'seat', 'seats', 'legroom'],
    'Flight': ['flight', 'delay', 'cancellation', 'boarding'],
    'Cleanliness': ['cleanliness', 'clean', 'dirty'],
    'Design': ['design', 'appearance', 'style'],
}


# ==========================================
# ASPECT-BASED SENTIMENT ANALYSIS
# ==========================================

def analyze_aspects(text):

    if not isinstance(text, str) or not text.strip():
        raise ValueError('Please enter valid review text.')

    # Split review into smaller clauses
    clauses = re.split(
        r'[.!?;\n]+|,|\b(?:but|however|although|whereas|while|and)\b',
        text,
        flags=re.IGNORECASE
    )

    results = []

    for clause in clauses:

        clause = clause.strip()

        if not clause:
            continue

        # Identify aspects using keyword matching
        matches = [
            aspect
            for aspect, keywords in ASPECTS.items()
            if any(
                re.search(
                    r'\b' + re.escape(word) + r'\b',
                    clause,
                    re.IGNORECASE
                )
                for word in keywords
            )
        ]

        if not matches:
            continue

        # Predict sentiment of the matching clause
        try:

            prediction = predict_sentiment(clause)

            sentiment = prediction['sentiment']
            confidence = prediction['confidence']
            error = ''

        except ValueError as exc:

            sentiment = 'unavailable'
            confidence = None
            error = str(exc)

        # Store the result for each detected aspect
        for aspect in matches:

            results.append({
                'Aspect': aspect,
                'Evidence': clause,
                'Sentiment': sentiment,
                'Confidence (%)': confidence,
                'Error': error
            })

    return results


# ==========================================
# TEST ASPECT ANALYSIS
# ==========================================

if __name__ == '__main__':

    examples = [

        'The camera is excellent, but the battery is terrible.',

        'The flight was delayed but the staff were friendly.',

        'The food was delicious and the service was awful.',

        'I feel happy today.'

    ]

    for review in examples:

        print('\nReview:', review)

        rows = analyze_aspects(review)

        if not rows:
            print('No known aspects detected.')

        for row in rows:
            print(row)
