from datetime import date
from uuid import uuid4
from sqlalchemy.orm import Session
from app.models.booking import Booking
from app.repositories.booking_repository import BookingRepository
from app.schemas.booking import BookingDetails

class BookingService:
    """Validate and manage confirmed intview """

    def __init__(self, db: Session) -> None:
        self.repository = BookingRepository(db)

    def create_booking(
        self,
        session_id: str,
        details: BookingDetails,
    ) -> Booking:
        """Create a booking"""

        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        if details.preferred_date <= date.today():
            raise ValueError("Interview date must be in the future.")

        booking = Booking(
            id=str(uuid4()),
            session_id=session_id,
            full_name=details.full_name,
            email=str(details.email),
            preferred_date=details.preferred_date,
            preferred_time=details.preferred_time,
        )

        return self.repository.create(booking)

    def get_booking(self, booking_id: str) -> Booking | None:
        """Retrieve a booking by ID"""
        return self.repository.get_by_id(booking_id)