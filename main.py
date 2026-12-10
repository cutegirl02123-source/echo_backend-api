import os
import hmac
import uuid
import sqlite3
import asyncio
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import echo_runtime_export
from echo_autonomy import autonomous_echo_loop

app = FastAPI(
    title="Echo API",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.environ.get("ECHO_API_KEY", "")


def authenticate(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
):
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="ECHO_API_KEY is not configured on the backend server.",
        )

    # 1. Check Authorization: Bearer <key>
    if authorization:
        token = authorization.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if hmac.compare_digest(token, API_KEY.strip()):
            return True

    # 2. Check x-api-key: <key>
    if x_api_key and hmac.compare_digest(x_api_key.strip(), API_KEY.strip()):
        return True

    raise HTTPException(
        status_code=401,
        detail="Unauthorized: Invalid or missing API key.",
    )


class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=16000)
    conversation_id: Optional[str] = None


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=10, ge=1, le=100)
    conversation_id: Optional[str] = None


@app.on_event("startup")
async def startup_event():
    # Start Echo autonomy background loop if Groq client is ready
    client = getattr(echo_runtime_export, "echo_groq_client", None) or globals().get("groq_client")
    if client:
        model = getattr(echo_runtime_export, "ECHO_MODEL", "openai/gpt-oss-120b")
        asyncio.create_task(autonomous_echo_loop(client, model))
        print("Echo autonomous background loop started.")

    # Ensure basic Keeper schema exists
    try:
        with echo_runtime_export.keeper_connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    created_at_utc TEXT,
                    updated_at_utc TEXT,
                    source TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT,
                    sequence_number INTEGER,
                    role TEXT,
                    content TEXT,
                    created_at_utc TEXT,
                    metadata_json TEXT
                )
            """)
    except Exception as e:
        print(f"Warning during DB startup check: {e}")


@app.get("/api/echo/health")
def health():
    return {"status": "online", "service": "Echo API"}


@app.post("/api/echo/message")
def message(
    request: MessageRequest,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
):
    authenticate(authorization=authorization, x_api_key=x_api_key)
    conv_id = (request.conversation_id or "").strip() or str(uuid.uuid4())

    updated_history, _, active_conv_id = echo_runtime_export.echo_respond_keeper_live(
        message=request.message,
        history=[],
        conversation_id=conv_id,
    )

    reply = ""
    for item in reversed(updated_history):
        if item.get("role") == "assistant":
            reply = item.get("content", "")
            break

    if not reply:
        raise HTTPException(status_code=500, detail="Echo produced an empty response.")

    return {
        "response": reply,
        "reply": reply,
        "conversation_id": active_conv_id,
    }


@app.get("/api/echo/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
):
    authenticate(authorization=authorization, x_api_key=x_api_key)
    try:
        with echo_runtime_export.keeper_connect() as conn:
            cursor = conn.cursor()
            rows = cursor.execute(
                """
                SELECT message_id, sequence_number, role, content, created_at_utc
                FROM messages
                WHERE conversation_id = ?
                ORDER BY sequence_number ASC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()

            messages = [
                {
                    "message_id": r[0],
                    "sequence_number": r[1],
                    "role": r[2],
                    "content": r[3],
                    "created_at_utc": r[4],
                }
                for r in rows
            ]

            return {
                "conversation_id": conversation_id,
                "messages": messages,
            }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Keeper history lookup error: {str(e)}",
        )


@app.post("/api/echo/memory/search")
def memory_search(
    request: MemorySearchRequest,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
):
    authenticate(authorization=authorization, x_api_key=x_api_key)
    try:
        matches = echo_runtime_export.keeper_search_conversations(
            query=request.query,
            limit=request.limit,
        )
        return {"matches": matches}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Keeper memory search error: {str(e)}",
        )


@app.get("/api/echo/journal/recent")
def get_recent_journals(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
):
    authenticate(authorization=authorization, x_api_key=x_api_key)
    conn = sqlite3.connect(os.environ.get("KEEPER_DATABASE", "echo_keeper_snapshot.sqlite"))
    cur = conn.cursor()
    cur.execute("SELECT entry_id, identity_id, title, content, created_at_utc FROM echo_journal_entries ORDER BY created_at_utc DESC LIMIT 20")
    rows = cur.fetchall()
    conn.close()
    return [{"id": r[0], "identity_id": r[1], "title": r[2], "content": r[3], "timestamp": r[4]} for r in rows]


@app.get("/api/echo/initiations/pending")
def get_pending_initiations(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
):
    authenticate(authorization=authorization, x_api_key=x_api_key)
    conn = sqlite3.connect(os.environ.get("KEEPER_DATABASE", "echo_keeper_snapshot.sqlite"))
    cur = conn.cursor()
    cur.execute("SELECT id, content, created_at_utc FROM echo_initiated_messages WHERE delivered_to_client = 0 ORDER BY created_at_utc ASC LIMIT 1")
    row = cur.fetchone()
    if row:
        cur.execute("UPDATE echo_initiated_messages SET delivered_to_client = 1 WHERE id = ?", (row[0],))
        conn.commit()
    conn.close()
    if row:
        return {"id": row[0], "content": row[1], "timestamp": row[2]}
    return {"message": None}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
