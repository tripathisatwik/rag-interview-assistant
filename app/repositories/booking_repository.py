from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models.booking import Booking

class BookingRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, booking: Booking) -> Booking:
        """Save a booking"""
        self.db.add(booking)
        self.db.commit()
        self.db.refresh(booking)
        return booking

    def get_by_id(self, booking_id: str) -> Booking | None:
        """Retrieve a booking byID"""
        statement = select(Booking).where(
            Booking.id == booking_id
        )
        return self.db.scalar(statement)

    def get_by_session_id(self, session_id: str) -> list[Booking]:
        """Retrieve bookings associated with a chat"""
        statement = (
            select(Booking)
            .where(Booking.session_id == session_id)
            .order_by(Booking.created_at.desc())
        )
        return list(self.db.scalars(statement).all())