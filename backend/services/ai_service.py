
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# Fictional training examples for the practice project
training_emails = [
    # Shipment tracking
    "Where is my shipment?",
    "Please check my cargo tracking status",
    "I want to know the current location of my parcel",
    "Can you provide my shipment delivery status?",
    "Please track my air waybill",
    "Has my cargo arrived at the destination?",

    # Booking requests
    "I want to book a cargo shipment",
    "Please arrange a new air freight booking",
    "How can I schedule a cargo pickup?",
    "I need to send goods to London",
    "Please create a new shipment booking",
    "I want to reserve cargo space",

    # Cargo delay complaints
    "My shipment is delayed",
    "My cargo has not arrived on time",
    "I want to complain about a delayed shipment",
    "My delivery is late and I need an update",
    "Why has my cargo been delayed?",
    "My shipment has been stuck for several days",

    # Documentation issues
    "I have a problem with my shipping documents",
    "My invoice is missing from the shipment",
    "Please help me with the airway bill document",
    "I need to submit missing cargo documentation",
    "My customs clearance documents are incomplete",
    "Please correct the shipping invoice",

    # General enquiries
    "What are your office working hours?",
    "Where is your cargo office located?",
    "How can I contact customer service?",
    "Please provide your company contact details",
    "I need general information about your services",
    "Can you tell me about your cargo services?"
]

training_labels = (
    ["shipment_tracking"] * 6
    + ["booking_request"] * 6
    + ["cargo_delay_complaint"] * 6
    + ["documentation_issue"] * 6
    + ["general_enquiry"] * 6
)


# Provisional threshold; validate using unseen test data
CONFIDENCE_THRESHOLD = 0.50


# Machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

model.fit(training_emails, training_labels)


def classify_email(email_text: str):

    probabilities = model.predict_proba([email_text])[0]

    best_index = probabilities.argmax()

    predicted_category = model.classes_[best_index]
    confidence = float(probabilities[best_index])

    # AWB extraction
    awb_match = re.search(
        r"\b\d{3}-\d{8}\b",
        email_text
    )

    awb_number = awb_match.group(0) if awb_match else None

    # Confidence-based classification
    is_uncertain = confidence < CONFIDENCE_THRESHOLD

    category = (
        "uncertain" if is_uncertain
        else predicted_category
    )

    # Keep potential delay complaints visible for review
    priority = (
        "High"
        if predicted_category == "cargo_delay_complaint"
        else "Normal"
    )

    # Only perform shipment lookup for accepted categories
    requires_lookup = (
        not is_uncertain
        and awb_number is not None
        and category in [
            "shipment_tracking",
            "cargo_delay_complaint"
        ]
    )

    if is_uncertain:
        action = "Send to human review due to low confidence"

    elif category == "shipment_tracking":
        action = "Retrieve shipment information"

    elif category == "booking_request":
        action = "Forward booking request for review"

    elif category == "cargo_delay_complaint":
        action = "Escalate complaint to operations team"

    elif category == "documentation_issue":
        action = "Forward document issue for review"

    else:
        action = "Route to customer support"

    return {
        "category": category,
        "predicted_category": predicted_category,
        "confidence": round(confidence, 4),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "is_uncertain": is_uncertain,
        "awb_number": awb_number,
        "priority": priority,
        "requires_shipment_lookup": requires_lookup,
        "recommended_action": action
    }
