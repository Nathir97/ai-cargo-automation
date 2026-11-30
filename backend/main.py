
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.database import Base, engine, get_db
from backend.models import Shipment as ShipmentModel
from backend.services.ai_service import classify_email
from backend.services.email_service import generate_customer_reply


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)

    # Insert sample shipments only when the table is empty.
    db = next(get_db())
    try:
        if db.query(ShipmentModel).count() == 0:
            sample_shipments = [
                {
                    "awb_number": "123-45678901",
                    "origin": "Colombo",
                    "destination": "London",
                    "shipment_status": "In Transit",
                    "expected_delivery": "2026-12-02"
                },
                {
                    "awb_number": "123-45678902",
                    "origin": "Dubai",
                    "destination": "Singapore",
                    "shipment_status": "Delivered",
                    "expected_delivery": "2026-11-27"
                },
                {
                    "awb_number": "123-45678903",
                    "origin": "Colombo",
                    "destination": "Dubai",
                    "shipment_status": "Pending",
                    "expected_delivery": "2026-12-05"
                }
            ]

            db.add_all([
                ShipmentModel(**shipment)
                for shipment in sample_shipments
            ])
            db.commit()
    finally:
        db.close()

    yield


app = FastAPI(
    title="AI Cargo Automation Platform",
    description="Cargo management and AI email intelligence API",
    version="2.0.0",
    lifespan=lifespan
)


class ShipmentRequest(BaseModel):
    awb_number: str
    origin: str
    destination: str
    shipment_status: str
    expected_delivery: str


class EmailRequest(BaseModel):
    subject: str
    email_body: str


def shipment_to_dict(shipment):
    return {
        "awb_number": shipment.awb_number,
        "origin": shipment.origin,
        "destination": shipment.destination,
        "shipment_status": shipment.shipment_status,
        "expected_delivery": shipment.expected_delivery
    }


@app.get("/")
def home():
    return {
        "message": "Welcome to AI Cargo Automation Platform",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/shipments")
def get_shipments(db: Session = Depends(get_db)):
    shipments = db.query(ShipmentModel).all()

    return {
        "total": len(shipments),
        "data": [shipment_to_dict(s) for s in shipments]
    }


@app.get("/shipments/{awb_number}")
def get_shipment(
    awb_number: str,
    db: Session = Depends(get_db)
):
    shipment = db.query(ShipmentModel).filter(
        ShipmentModel.awb_number == awb_number
    ).first()

    if shipment is None:
        raise HTTPException(
            status_code=404,
            detail="Shipment not found"
        )

    return shipment_to_dict(shipment)


@app.post("/shipments")
def create_shipment(
    shipment: ShipmentRequest,
    db: Session = Depends(get_db)
):
    existing = db.query(ShipmentModel).filter(
        ShipmentModel.awb_number == shipment.awb_number
    ).first()

    if existing:
        raise HTTPException(
            status_code=409,
            detail="AWB number already exists"
        )

    new_shipment = ShipmentModel(**shipment.model_dump())

    db.add(new_shipment)
    db.commit()
    db.refresh(new_shipment)

    return {
        "message": "Shipment created successfully",
        "data": shipment_to_dict(new_shipment)
    }


@app.post("/ai/classify-email")
def classify_customer_email(
    request: EmailRequest,
    db: Session = Depends(get_db)
):
    email_text = request.subject + " " + request.email_body

    result = classify_email(email_text)

    if result["requires_shipment_lookup"]:
        shipment = db.query(ShipmentModel).filter(
            ShipmentModel.awb_number == result["awb_number"]
        ).first()

        result["shipment_details"] = (
            shipment_to_dict(shipment) if shipment else None
        )

        result["shipment_lookup_status"] = (
            "Found" if shipment else "Not found"
        )

    reply = generate_customer_reply(
        category=result["category"],
        shipment_details=result.get("shipment_details")
    )

    result["reply_draft"] = reply
    result["requires_human_review"] = True
    result["email_status"] = "Pending Approval"

    return {
        "message": "Email classified successfully",
        "result": result
    }
