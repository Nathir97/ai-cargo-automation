
from sqlalchemy import Column, Integer, String
from backend.database import Base


class Shipment(Base):
    __tablename__ = "shipments"

    id = Column(Integer, primary_key=True, index=True)
    awb_number = Column(String(30), unique=True, nullable=False, index=True)
    origin = Column(String(100), nullable=False)
    destination = Column(String(100), nullable=False)
    shipment_status = Column(String(50), nullable=False)
    expected_delivery = Column(String(20), nullable=False)
