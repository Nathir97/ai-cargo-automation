
import joblib

model = joblib.load(
    "ml/models/cargo_email_classifier.joblib"
)

test_emails = [
    "Where is my shipment? Please check AWB 123-45678901.",
    "I want to arrange an air freight booking from Colombo to London.",
    "My cargo has been delayed for five days.",
    "My commercial invoice is missing.",
    "What are your cargo office working hours?"
]

for email in test_emails:
    prediction = model.predict([email])[0]
    probabilities = model.predict_proba([email])[0]
    confidence = max(probabilities)

    print("\nEmail:", email)
    print("Prediction:", prediction)
    print("Confidence:", round(float(confidence), 4))
