import re
import uuid
from datetime import datetime, timezone

from sqlalchemy import BigInteger, DateTime, String, Text, delete, inspect, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from api.db import SessionLocal, engine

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
    document_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    document_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    image_description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def ensure_message_document_columns() -> None:
    inspector = inspect(engine)
    if not inspector.has_table("messages"):
        Base.metadata.create_all(engine)
        return
    names = {column["name"] for column in inspector.get_columns("messages")}
    statements = []
    if "document_title" not in names:
        statements.append("ALTER TABLE messages ADD COLUMN document_title VARCHAR(255) NULL")
    if "document_markdown" not in names:
        statements.append("ALTER TABLE messages ADD COLUMN document_markdown TEXT NULL")
    if "image_url" not in names:
        statements.append("ALTER TABLE messages ADD COLUMN image_url VARCHAR(255) NULL")
    if "image_description" not in names:
        statements.append("ALTER TABLE messages ADD COLUMN image_description TEXT NULL")
    if not statements:
        return
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


def _rules_document(item) -> dict | None:
    document = item.get("rulesDocument") if isinstance(item, dict) else None
    if not isinstance(document, dict):
        return None
    markdown = document.get("markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        return None
    title = document.get("title")
    title = title.strip() if isinstance(title, str) else ""
    return {"title": title or "售后退换说明", "markdown": markdown.strip()}


def _stored_document(title: str | None, markdown: str | None) -> dict | None:
    if not isinstance(markdown, str) or not markdown.strip():
        return None
    cleaned_title = title.strip() if isinstance(title, str) else ""
    return {"title": cleaned_title or "售后退换说明", "markdown": markdown.strip()}


_IMAGE_URL = re.compile(r"^/images/[a-f0-9]{32}\.(?:jpg|jpeg|png|webp)$")


def _image_fields(item: dict) -> dict:
    url = item.get("imageUrl")
    description = item.get("imageDescription")
    url = url.strip() if isinstance(url, str) else ""
    description = description.strip() if isinstance(description, str) else ""
    fields = {}
    if _IMAGE_URL.fullmatch(url):
        fields["imageUrl"] = url
    if description:
        fields["imageDescription"] = description
    return fields


def clean_messages(messages: list) -> list[dict]:
    cleaned = []
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        content = content if isinstance(content, str) else ""
        image = _image_fields(item)
        if role in ("user", "assistant") and (content.strip() or image.get("imageUrl")):
            entry = {"role": role, "content": content, **image}
            document = _rules_document(item)
            if document:
                entry["rulesDocument"] = document
            cleaned.append(entry)
    return cleaned


def merge_documents(existing: list[dict], incoming: list[dict]) -> list[dict]:
    pool = [
        {
            "role": item["role"],
            "content": item["content"],
            "rulesDocument": item.get("rulesDocument"),
            "imageUrl": item.get("imageUrl"),
            "imageDescription": item.get("imageDescription"),
            "used": False,
        }
        for item in existing
    ]
    merged = []
    for item in incoming:
        document = item.get("rulesDocument")
        image_url = item.get("imageUrl")
        image_description = item.get("imageDescription")
        for saved in pool:
            if saved["used"]:
                continue
            if saved["role"] == item["role"] and saved["content"].strip() == item["content"].strip():
                saved["used"] = True
                document = document or saved["rulesDocument"]
                image_url = image_url or saved["imageUrl"]
                image_description = image_description or saved["imageDescription"]
                break
        entry = {"role": item["role"], "content": item["content"]}
        if document:
            entry["rulesDocument"] = document
        if image_url:
            entry["imageUrl"] = image_url
        if image_description:
            entry["imageDescription"] = image_description
        merged.append(entry)
    return merged


def _title_from_messages(messages: list[dict[str, str]]) -> str:
    for item in messages:
        if item["role"] == "user":
            text = item["content"].strip().replace("\n", " ")
            if text:
                return text[:20] + ("…" if len(text) > 20 else "")
            if item.get("imageUrl"):
                return "图片"
    return DEFAULT_TITLE


def _payload(row: SessionRow, messages: list[dict[str, str]]) -> dict:
    return {
        "session_id": row.session_id,
        "user_id": row.user_id,
        "title": row.title,
        "updated_at": row.updated_at.isoformat(),
        "messages": messages,
    }


def _public_message(row: MessageRow) -> dict:
    item = {"role": row.role, "content": row.content}
    document = _stored_document(row.document_title, row.document_markdown)
    if document:
        item["rulesDocument"] = document
    if row.image_url:
        item["imageUrl"] = row.image_url
    if row.image_description:
        item["imageDescription"] = row.image_description
    return item


def _message_row(session_id: str, item: dict, now: datetime) -> MessageRow:
    document = item.get("rulesDocument") or {}
    return MessageRow(
        session_id=session_id,
        role=item["role"],
        content=item["content"],
        document_title=document.get("title"),
        document_markdown=document.get("markdown"),
        image_url=item.get("imageUrl"),
        image_description=item.get("imageDescription"),
        created_at=now,
    )


def _messages_for(db, session_id: str) -> list[dict]:
    rows = db.scalars(
        select(MessageRow).where(MessageRow.session_id == session_id).order_by(MessageRow.id)
    ).all()
    return [_public_message(row) for row in rows]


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
            db.add(_message_row(row.session_id, item, now))
        db.commit()
        db.refresh(row)
        return _payload(row, _messages_for(db, row.session_id))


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
        merged = merge_documents(_messages_for(db, session_id), cleaned)
        db.execute(delete(MessageRow).where(MessageRow.session_id == session_id))
        for item in merged:
            db.add(_message_row(session_id, item, now))
        db.commit()
        db.refresh(row)
        return _payload(row, _messages_for(db, session_id))


def attach_rules_document(
    session_id: str,
    content: str,
    title: str,
    markdown: str,
    message_index: int,
) -> dict | None:
    content = content.strip()
    markdown = markdown.strip()
    title = title.strip() or "售后退换说明"
    if not content or not markdown or message_index < 0:
        return None
    with SessionLocal() as db:
        row = db.scalar(select(SessionRow).where(SessionRow.session_id == session_id))
        if row is None:
            return None
        messages = db.scalars(
            select(MessageRow).where(MessageRow.session_id == session_id).order_by(MessageRow.id)
        ).all()
        if message_index >= len(messages):
            return None
        target = messages[message_index]
        if target.role != "assistant" or target.content.strip() != content:
            return None
        target.document_title = title
        target.document_markdown = markdown
        db.commit()
        return _payload(row, _messages_for(db, session_id))


def delete_session(session_id: str) -> bool:
    with SessionLocal() as db:
        row = db.scalar(select(SessionRow).where(SessionRow.session_id == session_id))
        if row is None:
            return False
        db.execute(delete(MessageRow).where(MessageRow.session_id == session_id))
        db.delete(row)
        db.commit()
        return True
