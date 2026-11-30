import re
import hashlib
from pathlib import Path

import pandas as pd

OUTPUT = Path("ml/data")
OUTPUT.mkdir(parents=True, exist_ok=True)

URL1 = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-retail-ecommerce-llm-chatbot-training-dataset/"
    "resolve/main/bitext-retail-ecommerce-llm-chatbot-training-dataset.csv"
)

URL2 = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/"
    "resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)

print("Downloading public datasets...")
df1 = pd.read_csv(URL1)
df2 = pd.read_csv(URL2)

records = []

def add_records(df, intents, label, source, filter_pattern=None):
    subset = df[df["intent"].isin(intents)].copy()

    subset["instruction"] = (
        subset["instruction"].fillna("").astype(str).str.strip()
    )

    if filter_pattern:
        subset = subset[
            subset["instruction"].str.contains(
                filter_pattern, case=False, regex=True, na=False
            )
        ]

    for _, row in subset.iterrows():
        records.append({
            "text": row["instruction"],
            "label": label,
            "source": source,
            "source_intent": row["intent"]
        })


# 1. Shipment tracking
add_records(
    df1, ["track_delivery"], "shipment_tracking",
    "Bitext Retail eCommerce"
)
add_records(
    df2, ["track_order"], "shipment_tracking",
    "Bitext Customer Support"
)

# 2. Booking requests
add_records(
    df2, ["place_order"], "booking_request",
    "Bitext Customer Support"
)

# 3. Delivery delay complaints
delay_pattern = (
    r"late|delay|delayed|not arrived|not on time|"
    r"overdue|taking too long|delivery date"
)

add_records(
    df1, ["delivery_issue", "delivery_time"],
    "cargo_delay_complaint",
    "Bitext Retail eCommerce",
    delay_pattern
)

add_records(
    df2, ["complaint"],
    "cargo_delay_complaint",
    "Bitext Customer Support",
    delay_pattern
)

# 4. Documentation and invoice issues
add_records(
    df1, ["request_invoice"],
    "documentation_issue",
    "Bitext Retail eCommerce"
)
add_records(
    df2, ["get_invoice", "check_invoice"],
    "documentation_issue",
    "Bitext Customer Support"
)

# 5. General enquiries
add_records(
    df1,
    ["customer_service", "store_location", "store_opening_hours"],
    "general_enquiry",
    "Bitext Retail eCommerce"
)
add_records(
    df2,
    ["contact_customer_service", "contact_human_agent"],
    "general_enquiry",
    "Bitext Customer Support"
)

data = pd.DataFrame(records)

# Basic text cleaning
def clean_text(value):
    value = value.lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip()

data["text"] = data["text"].map(clean_text)

# Remove empty rows and exact duplicate text.
data = data[data["text"].str.len() >= 8]
data = data.drop_duplicates(subset=["text"])

# Deterministic selection: 100 examples per category.
selected = []

for label in sorted(data["label"].unique()):
    category = data[data["label"] == label]

    print(f"{label}: {len(category)} eligible unique records")

    if len(category) < 100:
        raise ValueError(
            f"Not enough examples for {label}: "
            f"only {len(category)} available. "
            "Do not fabricate or duplicate examples."
        )

    selected.append(
        category.sample(n=100, random_state=42)
    )

dataset = pd.concat(selected, ignore_index=True)
dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

# Add a stable record ID.
dataset["record_id"] = dataset["text"].map(
    lambda x: hashlib.sha256(x.encode()).hexdigest()[:16]
)

dataset = dataset[
    ["record_id", "text", "label", "source", "source_intent"]
]

dataset.to_csv(OUTPUT / "cargo_email_dataset_500.csv", index=False)

# Preserve dataset provenance.
dataset.groupby(["source", "source_intent"]).size().reset_index(
    name="examples"
).to_csv(OUTPUT / "source_manifest.csv", index=False)

print("\nDataset created successfully.")
print("Total examples:", len(dataset))
print("\nClass distribution:")
print(dataset["label"].value_counts().to_string())

print("\nSource manifest:")
print(
    pd.read_csv(OUTPUT / "source_manifest.csv").to_string(index=False)
)
