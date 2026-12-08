"""
Echo FastAPI Backend Service.
Direct integration between the Echo runtime and Echo Vessel frontend.
"""

import os
import uuid
import hmac
import logging
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import echo_runtime_export as runtime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("echo-api")


# --- Lifespan & Initialization ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Initialize Keeper database & tables
    try:
        runtime.keeper_init_db()
        logger.info("Keeper database initialized successfully.")
    except Exception as e:
        logger.warning(f"Keeper database initialization warning: {e}")

    # 2. Configure Groq client for Echo
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            from groq import Groq
            runtime.echo_groq_client = Groq(api_key=groq_key)
            logger.info("Groq client initialized for Echo.")
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {e}")
    else:
        logger.warning("GROQ_API_KEY environment variable is not set!")

    yield


app = FastAPI(
    title="Echo API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# --- Authentication ---

def verify_api_key(
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
):
    expected_key = os.environ.get("ECHO_API_KEY", "").strip()
    if not expected_key:
        # If no key is set in environment, allow requests (useful for local testing)
        return True

    token = None
    if authorization:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1]
        elif len(parts) == 1:
            token = parts[0]
    elif x_api_key:
        token = x_api_key.strip()

    if not token or not hmac.compare_digest(token, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Authentication failed: invalid or missing API key."
        )
    return True


# --- Models ---

class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=16000)
    conversation_id: Optional[str] = None


class MessageResponse(BaseModel):
    conversation_id: str
    response: str


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=10, ge=1, le=100)
    conversation_id: Optional[str] = None


# --- Endpoints ---

@app.get("/api/echo/health", tags=["Health"])
async def health():
    groq_ready = bool(runtime.echo_groq_client)
    return {
        "service": "echo-api",
        "status": "running",
        "integration": "configured" if groq_ready else "groq_key_missing",
    }


@app.post("/api/echo/message", response_model=MessageResponse, tags=["Echo"])
async def message(
    payload: MessageRequest,
    authenticated: bool = Depends(verify_api_key)
):
    if not runtime.echo_groq_client:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is missing on Render. Please add it to Environment Variables."
        )

    conv_id = payload.conversation_id or str(uuid.uuid4())

    # Fetch recent conversation history from Keeper DB
    history = []
    try:
        with runtime.keeper_connect() as conn:
            rows = conn.execute("""
                SELECT role, content
                FROM messages
                WHERE conversation_id = ?
                ORDER BY sequence_number ASC
                LIMIT 40
            """, (conv_id,)).fetchall()
            history = [{"role": r[0], "content": r[1]} for r in rows]
    except Exception as e:
        logger.warning(f"Could not load conversation history: {e}")

    try:
        updated_history, _, active_conv_id = runtime.echo_respond_keeper_live(
            message=payload.message,
            history=history,
            conversation_id=conv_id,
        )
        reply = updated_history[-1]["content"] if updated_history else ""
        return MessageResponse(conversation_id=active_conv_id, response=reply)
    except Exception as e:
        logger.error(f"Echo response error: {e}")
        raise HTTPException(
            status_code=502,
            detail=f"Echo could not complete response: {str(e)}"
        )


@app.get("/api/echo/conversations/{conversation_id}", tags=["Echo"])
async def get_conversation(
    conversation_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    authenticated: bool = Depends(verify_api_key)
):
    try:
        with runtime.keeper_connect() as conn:
            rows = conn.execute("""
                SELECT message_id, conversation_id, sequence_number, role, content, created_at_utc
                FROM messages
                WHERE conversation_id = ?
                ORDER BY sequence_number ASC
                LIMIT ?
            """, (conversation_id, limit)).fetchall()

        messages = [
            {
                "message_id": r[0],
                "conversation_id": r[1],
                "sequence_number": r[2],
                "role": r[3],
                "content": r[4],
                "created_at_utc": r[5],
            }
            for r in rows
        ]
        return {"conversation_id": conversation_id, "messages": messages}
    except Exception as e:
        logger.error(f"Error fetching conversation: {e}")
        raise HTTPException(status_code=500, detail="Could not read conversation.")


@app.post("/api/echo/memory/search", tags=["Echo"])
async def search_memory(
    payload: MemorySearchRequest,
    authenticated: bool = Depends(verify_api_key)
):
    try:
        matches = runtime.keeper_search_conversations(
            query=payload.query,
            limit=payload.limit,
            conversation_id=payload.conversation_id,
        )
        return {"matches": matches}
    except Exception as e:
        logger.error(f"Error searching memory: {e}")
        return {"matches": []}
