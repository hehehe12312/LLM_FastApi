import uuid
from datetime import datetime, timezone

from sqlalchemy import BigInteger, DateTime, String, Text, delete, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from api.db import SessionLocal

DEFAULT_TITLE = "新对话"


class Base(DeclarativeBase):
    pass


class SessionRow(Base):
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False, default="default")
    title: Mapped[str] = mapped_column(String(255), nullable=False, default=DEFAULT_TITLE)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class MessageRow(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def clean_messages(messages: list) -> list[dict[str, str]]:
    cleaned = []
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content})
    return cleaned


def _title_from_messages(messages: list[dict[str, str]]) -> str:
    for item in messages:
        if item["role"] == "user":
            text = item["content"].strip().replace("\n", " ")
            if text:
                return text[:20] + ("…" if len(text) > 20 else "")
    return DEFAULT_TITLE


def _payload(row: SessionRow, messages: list[dict[str, str]]) -> dict:
    return {
        "session_id": row.session_id,
        "user_id": row.user_id,
        "title": row.title,
        "updated_at": row.updated_at.isoformat(),
        "messages": messages,
    }


def _messages_for(db, session_id: str) -> list[dict[str, str]]:
    rows = db.scalars(
        select(MessageRow).where(MessageRow.session_id == session_id).order_by(MessageRow.id)
    ).all()
    return [{"role": row.role, "content": row.content} for row in rows]


def list_sessions(user_id: str) -> list[dict]:
    with SessionLocal() as db:
        rows = db.scalars(
            select(SessionRow)
            .where(SessionRow.user_id == user_id)
            .order_by(SessionRow.updated_at.desc())
        ).all()
        return [
            {
                "session_id": row.session_id,
                "title": row.title,
                "updated_at": row.updated_at.isoformat(),
            }
            for row in rows
        ]


def create_session(user_id: str, messages: list | None = None) -> dict:
    cleaned = clean_messages(messages or [])
    now = _now()
    row = SessionRow(
        session_id=uuid.uuid4().hex,
        user_id=user_id or "default",
        title=_title_from_messages(cleaned),
        created_at=now,
        updated_at=now,
    )
    with SessionLocal() as db:
        db.add(row)
        db.flush()
        for item in cleaned:
            db.add(
                MessageRow(
                    session_id=row.session_id,
                    role=item["role"],
                    content=item["content"],
                    created_at=now,
                )
            )
        db.commit()
        db.refresh(row)
        return _payload(row, cleaned)


def get_session(session_id: str) -> dict | None:
    with SessionLocal() as db:
        row = db.scalar(select(SessionRow).where(SessionRow.session_id == session_id))
        if row is None:
            return None
        return _payload(row, _messages_for(db, session_id))


def save_messages(session_id: str, user_id: str, messages: list) -> dict | None:
    cleaned = clean_messages(messages)
    now = _now()
    with SessionLocal() as db:
        row = db.scalar(select(SessionRow).where(SessionRow.session_id == session_id))
        if row is None:
            row = SessionRow(
                session_id=session_id,
                user_id=user_id or "default",
                title=DEFAULT_TITLE,
                created_at=now,
                updated_at=now,
            )
            db.add(row)
            db.flush()
        if row.title == DEFAULT_TITLE:
            row.title = _title_from_messages(cleaned)
        row.updated_at = now
        db.execute(delete(MessageRow).where(MessageRow.session_id == session_id))
        for item in cleaned:
            db.add(
                MessageRow(
                    session_id=session_id,
                    role=item["role"],
                    content=item["content"],
                    created_at=now,
                )
            )
        db.commit()
        db.refresh(row)
        return _payload(row, cleaned)


def delete_session(session_id: str) -> bool:
    with SessionLocal() as db:
        row = db.scalar(select(SessionRow).where(SessionRow.session_id == session_id))
        if row is None:
            return False
        db.execute(delete(MessageRow).where(MessageRow.session_id == session_id))
        db.delete(row)
        db.commit()
        return True
