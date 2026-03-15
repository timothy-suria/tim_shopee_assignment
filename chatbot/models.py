from __future__ import annotations
from datetime import datetime, date
from sqlalchemy import Column, Integer, String, Float, Date, DateTime, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class Receipt(Base):
    __tablename__ = "receipts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    store_name = Column(String, nullable=True)
    purchase_date = Column(Date, nullable=True)
    total_amount = Column(Float, nullable=True)
    currency = Column(String, default="SGD")
    raw_text = Column(Text, nullable=True)          # OCR raw output
    items_json = Column(Text, nullable=True)         # JSON list of line items
    image_path = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


def get_engine(db_url: str = "sqlite:///receipts.db"):
    return create_engine(db_url, echo=False, future=True)


def init_db(db_url: str = "sqlite:///receipts.db"):
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    return engine


def get_session(engine):
    Session = sessionmaker(bind=engine)
    return Session()
