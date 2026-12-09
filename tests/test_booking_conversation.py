from collections.abc import Sequence
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from app.services.conversation_service import ConversationService

def _extraction(
    *,
    booking_intent: bool = False,
    confirm_booking: bool = False,
    full_name: str | None = None,
    email: str | None = None,
    preferred_date: str | None = None,
    preferred_time: str | None = None,
) -> dict[str, Any]:
    return {
        "booking_intent": booking_intent,
        "confirm_booking": confirm_booking,
        "full_name": full_name,
        "email": email,
        "preferred_date": preferred_date,
        "preferred_time": preferred_time,
    }


def _complete_details() -> dict[str, Any]:
    return _extraction(
        booking_intent=True,
        full_name="Alex Example",
        email="alex@example.com",
        preferred_date=(date.today() + timedelta(days=7)).isoformat(),
        preferred_time="14:00",
    )

def _build_service(
    extractions: Sequence[dict[str, Any]],
) -> tuple[ConversationService, dict[str, dict[str, Any]], MagicMock, MagicMock]:
    drafts: dict[str, dict[str, Any]] = {}

    memory = MagicMock()
    memory.get_history.return_value = []
    memory.get_booking_draft.side_effect = drafts.get
    memory.save_booking_draft.side_effect = (
        lambda sid, draft: drafts.__setitem__(sid, draft.copy())
    )
    memory.clear_booking_draft.side_effect = lambda sid: drafts.pop(sid, None)

    retrieval = MagicMock()
    retrieval.retrieve.return_value = []

    llm = MagicMock()
    llm.extract_booking_details.side_effect = list(extractions)
    llm.generate_response.return_value = "Normal RAG response."

    created_count = 0

    def _create_booking(session_id: str, details: Any) -> SimpleNamespace:
        nonlocal created_count
        created_count += 1
        return SimpleNamespace(
            id=f"booking-{created_count}",
            session_id=session_id,
            full_name=details.full_name,
            email=str(details.email),
            preferred_date=details.preferred_date,
            preferred_time=details.preferred_time,
        )

    booking_service = MagicMock()
    booking_service.create_booking.side_effect = _create_booking

    service = ConversationService(
        memory_service=memory,
        retrieval_service=retrieval,
        llm_service=llm,
        booking_service=booking_service,
    )
    return service, drafts, retrieval, booking_service


def test_booking_collects_missing_details_across_turns() -> None:
    service, _, retrieval, booking_service = _build_service([
        _extraction(booking_intent=True, full_name="Alex Example"),
        _extraction(
            booking_intent=True,
            email="alex@example.com",
            preferred_date=(date.today() + timedelta(days=7)).isoformat(),
            preferred_time="14:00",
        ),
    ])

    first = service.ask("session-001", "I want to book an interview.")
    assert first.booking_status == "collecting"
    assert "email address" in first.answer
    booking_service.create_booking.assert_not_called()

    second = service.ask(
        "session-001",
        "My email is alex@example.com. I prefer next week at 2 PM.",
    )
    assert second.booking_status == "awaiting_confirmation"
    assert "Alex Example" in second.answer
    assert "alex@example.com" in second.answer
    booking_service.create_booking.assert_not_called()
    retrieval.retrieve.assert_not_called()

def test_booking_requires_confirmation_before_persistence() -> None:
    service, _, _, booking_service = _build_service([_complete_details()])

    result = service.ask("session-002", "Please book my interview with these details.")

    assert result.booking_status == "awaiting_confirmation"
    assert result.booking_id is None
    booking_service.create_booking.assert_not_called()

def test_booking_is_created_after_explicit_confirmation() -> None:
    service, drafts, _, booking_service = _build_service([
        _complete_details(),
        _extraction(confirm_booking=True),
    ])

    first = service.ask("session-003", "Please book my interview.")
    assert first.booking_status == "awaiting_confirmation"

    second = service.ask("session-003", "Yes, confirm the booking.")
    assert second.booking_status == "confirmed"
    assert second.booking_id == "booking-1"
    booking_service.create_booking.assert_called_once()
    assert drafts["session-003"]["_status"] == "completed"

def test_repeated_confirmation_does_not_create_duplicate() -> None:
    service, _, _, booking_service = _build_service([
        _complete_details(),
        _extraction(confirm_booking=True),
        _extraction(confirm_booking=True),
    ])

    service.ask("session-004", "Book my interview.")
    first_confirmation = service.ask("session-004", "Yes, confirm.")
    second_confirmation = service.ask("session-004", "Yes, confirm again.")

    assert first_confirmation.booking_id == "booking-1"
    assert second_confirmation.booking_id == "booking-1"
    assert second_confirmation.booking_status == "confirmed"
    booking_service.create_booking.assert_called_once()

def test_changed_details_require_new_confirmation() -> None:
    service, _, _, booking_service = _build_service([
        _complete_details(),
        _extraction(booking_intent=True, email="updated@example.com"),
        _extraction(confirm_booking=True),
    ])

    first = service.ask("session-005", "Book my interview.")
    assert first.booking_status == "awaiting_confirmation"

    changed = service.ask(
        "session-005",
        "Please change my email to updated@example.com.",
    )
    assert changed.booking_status == "awaiting_confirmation"
    assert "updated@example.com" in changed.answer
    booking_service.create_booking.assert_not_called()

    confirmed = service.ask("session-005", "Yes, confirm the updated details.")
    assert confirmed.booking_status == "confirmed"
    booking_service.create_booking.assert_called_once()
    assert (
        str(booking_service.create_booking.call_args.kwargs["details"].email)
        == "updated@example.com"
    )

def test_normal_rag_still_works_without_booking_intent() -> None:
    service, _, retrieval, booking_service = _build_service([
        _extraction(booking_intent=False),
    ])

    result = service.ask(
        "session-006",
        "What skills are evaluated in the interview?",
    )

    assert result.answer == "Normal RAG response."
    assert result.booking_status is None
    retrieval.retrieve.assert_called_once()
    booking_service.create_booking.assert_not_called()