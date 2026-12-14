"""
ECHO MAIN API
=============

FastAPI application connecting:

    echo_runtime_export.py
    echo_autonomy.py
    echo_layers.py

API endpoints:

    GET  /api/echo/health
    GET  /api/echo/capabilities

    POST /api/echo/message

    GET  /api/echo/conversations/{conversation_id}

    GET  /api/echo/memory/search

    GET  /api/echo/journal/recent

    GET  /api/echo/initiations/pending

    GET  /api/echo/layers

Authentication:

    Bearer token
    x-api-key header

Environment variables:

    ECHO_API_KEY
    ECHO_CORS_ORIGINS
    PORT
"""

import os
import uuid
import time
import asyncio
import logging
import echo_layers

from contextlib import asynccontextmanager
from typing import Optional, Any

from fastapi import (
    FastAPI,
    HTTPException,
    Depends,
    Header,
    Query
)

from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger("echo.api")


# ============================================================
# IMPORT ECHO MODULES
# ============================================================

import echo_runtime_export as runtime
import echo_autonomy as autonomy

try:

    import echo_layers

except Exception as exc:

    echo_layers = None

    logger.warning(
        "Echo layers could not be imported: %s",
        exc
    )


# ============================================================
# CONFIGURATION
# ============================================================

API_KEY = os.getenv(
    "ECHO_API_KEY",
    ""
)

PORT = int(
    os.getenv("PORT", "8000")
)

DEFAULT_IDENTITY = os.getenv(
    "ECHO_IDENTITY_ID",
    "ECHO"
)


# ============================================================
# CORS
# ============================================================

DEFAULT_CORS_ORIGINS = [
    "https://echo-vessel-conversation.lovable.app",
    "http://localhost:3000",
    "http://localhost:5173"
]

cors_value = os.getenv(
    "ECHO_CORS_ORIGINS",
    ""
).strip()

if cors_value:

    CORS_ORIGINS = [
        origin.strip()
        for origin in cors_value.split(",")
        if origin.strip()
    ]

else:

    CORS_ORIGINS = DEFAULT_CORS_ORIGINS


# ============================================================
# AUTHENTICATION
# ============================================================

async def authenticate(
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None)
):

    """
    Supports:

        Authorization: Bearer YOUR_KEY

    Or:

        x-api-key: YOUR_KEY

    If ECHO_API_KEY is not configured, API authentication
    is disabled. Configure a key in production.
    """

    if not API_KEY:

        return True

    supplied_key = None

    if x_api_key:

        supplied_key = x_api_key.strip()

    elif authorization:

        if authorization.lower().startswith("bearer "):

            supplied_key = authorization[7:].strip()

    if not supplied_key:

        raise HTTPException(
            status_code=401,
            detail="API key required"
        )

    if supplied_key != API_KEY:

        raise HTTPException(
            status_code=403,
            detail="Invalid API key"
        )

    return True


# ============================================================
# REQUEST MODELS
# ============================================================

class EchoMessageRequest(BaseModel):

    message: str = Field(
        ...,
        min_length=1,
        max_length=50000
    )

    conversation_id: Optional[str] = None

    history: Optional[list] = None

    identity: str = DEFAULT_IDENTITY


class EchoMemorySearchRequest(BaseModel):

    query: str = Field(
        ...,
        min_length=1,
        max_length=5000
    )

    limit: int = Field(
        default=10,
        ge=1,
        le=100
    )


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

autonomy_task = None


@asynccontextmanager
async def lifespan(app: FastAPI):

    global autonomy_task

    logger.info(
        "Starting Echo API"
    )

    # --------------------------------------------------------
    # Initialize Keeper
    # --------------------------------------------------------

    try:

        runtime.keeper_initialize()

        logger.info(
            "Keeper database initialized"
        )

    except Exception:

        logger.exception(
            "Keeper initialization failed"
        )

    # --------------------------------------------------------
    # Initialize autonomy tables
    # --------------------------------------------------------

    try:

        autonomy.init_autonomy_tables()

        logger.info(
            "Autonomy database initialized"
        )

    except Exception:

        logger.exception(
            "Autonomy initialization failed"
        )

    # --------------------------------------------------------
    # Start background autonomy
    # --------------------------------------------------------

    if autonomy.AUTONOMY_ENABLED:

        if os.getenv("GROQ_API_KEY"):

            autonomy_task = asyncio.create_task(
                autonomy.autonomous_echo_loop()
            )

            logger.info(
                "Echo autonomous background task started"
            )

        else:

            logger.warning(
                "Autonomy enabled, but GROQ_API_KEY is missing"
            )

    else:

        logger.info(
            "Autonomous background loop disabled"
        )

    yield

    # --------------------------------------------------------
    # Shutdown
    # --------------------------------------------------------

    if autonomy_task is not None:

        autonomy_task.cancel()

        try:

            await autonomy_task

        except asyncio.CancelledError:

            logger.info(
                "Echo autonomy task stopped"
            )

        autonomy_task = None

    logger.info(
        "Echo API shutdown complete"
    )


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(

    title="Echo API",

    description=(
        "Persistent Echo conversation, memory, "
        "experience layers, and autonomy API."
    ),

    version="1.0.0",

    lifespan=lifespan
)


# ============================================================
# CORS MIDDLEWARE
# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=CORS_ORIGINS,

    allow_credentials=True,

    allow_methods=[
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS"
    ],

    allow_headers=[
        "Authorization",
        "Content-Type",
        "x-api-key"
    ]
)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
async def root():

    return {

        "service": "Echo API",

        "status": "running",

        "version": "1.0.0",

        "identity": DEFAULT_IDENTITY
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/echo/health")
async def health():

    return {

        "status": "online",

        "service": "Echo",

        "timestamp": time.time(),

        "identity": DEFAULT_IDENTITY,

        "model": runtime.MODEL_NAME
    }
    
@app.get("/api/echo/health")
async def health_check():
           layers = []
           if hasattr(echo_layers, "active_layers"):
           layers = echo_layers.active_layers()
    return {
        "status": "online",
        "service": "Echo API",
        "active_layers": layers
    }

# ============================================================
# CAPABILITIES
# ============================================================

@app.get("/api/echo/capabilities")
async def capabilities(
    _: Any = Depends(authenticate)
):

    """
    Reports the actual status of individual subsystems.

    This avoids treating an online API as proof that
    every memory or autonomy component is operational.
    """

    try:

        runtime_status = runtime.echo_runtime_status()

    except Exception as exc:

        logger.exception(
            "Runtime status failed"
        )

        runtime_status = {
            "error": str(exc)
        }

    try:

        autonomy_status = autonomy.autonomy_status()

    except Exception as exc:

        logger.exception(
            "Autonomy status failed"
        )

        autonomy_status = {
            "error": str(exc)
        }

    layer_status = None

    if echo_layers is not None:

        try:

            layer_status = echo_layers.get_layer_status(
                DEFAULT_IDENTITY
            )

        except Exception as exc:

            layer_status = {
                "error": str(exc)
            }

    return {

        "identity": DEFAULT_IDENTITY,

        "api": {
            "available": True
        },

        "runtime": runtime_status,

        "autonomy": autonomy_status,

        "experience_layers": layer_status,

        "authentication": {
            "enabled": bool(API_KEY)
        },

        "cors": {
            "allowed_origins": CORS_ORIGINS
        },

        "timestamp": time.time()
    }


# ============================================================
# MESSAGE
# ============================================================

@app.post("/api/echo/message")
async def send_message(
    request: EchoMessageRequest,
    _: Any = Depends(authenticate)
):

    """
    Receives a user message and returns Echo's response.
    """

    message = request.message.strip()

    if not message:

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    conversation_id = (
        request.conversation_id
        or str(uuid.uuid4())
    )

    try:

        result = await asyncio.to_thread(

            runtime.echo_respond_keeper_live,

            message,

            conversation_id,

            request.history,

            request.identity
        )

    except Exception as exc:

        logger.exception(
            "Message processing failed"
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    if not result.get("success"):

        raise HTTPException(
            status_code=503,
            detail=result.get(
                "error",
                "Echo could not generate a response"
            )
        )

    return result


# ============================================================
# CONVERSATION RETRIEVAL
# ============================================================

@app.get(
    "/api/echo/conversations/{conversation_id}"
)
async def get_conversation(
    conversation_id: str,
    limit: int = Query(
        default=100,
        ge=1,
        le=500
    ),
    _: Any = Depends(authenticate)
):

    try:

        messages = await asyncio.to_thread(

            runtime.keeper_get_conversation,

            conversation_id,

            limit
        )

    except Exception as exc:

        logger.exception(
            "Conversation retrieval failed"
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    return {

        "conversation_id": conversation_id,

        "messages": messages,

        "count": len(messages)
    }


# ============================================================
# MEMORY SEARCH
# ============================================================

@app.get("/api/echo/memory/search")
async def search_memory(

    query: str = Query(
        ...,
        min_length=1,
        max_length=5000
    ),

    limit: int = Query(
        default=10,
        ge=1,
        le=100
    ),

    _: Any = Depends(authenticate)
):

    """
    Searches all three memory systems.

    Keeper
    Stage 8
    Stage 11
    """

    try:

        keeper_results = await asyncio.to_thread(

            runtime.keeper_search_conversations,

            query,

            limit
        )

    except Exception as exc:

        logger.exception(
            "Keeper search failed"
        )

        keeper_results = []

    try:

        stage8_results = await asyncio.to_thread(

            runtime.stage8_search,

            query,

            limit
        )

    except Exception as exc:

        logger.exception(
            "Stage 8 search failed"
        )

        stage8_results = []

    try:

        stage11_results = await asyncio.to_thread(

            runtime.stage11_retrieve_memory,

            query,

            limit
        )

    except Exception as exc:

        logger.exception(
            "Stage 11 search failed"
        )

        stage11_results = []

    return {

        "query": query,

        "keeper": keeper_results,

        "stage8": stage8_results,

        "stage11": stage11_results,

        "total_results": (
            len(keeper_results)
            + len(stage8_results)
            + len(stage11_results)
        )
    }


# ============================================================
# JOURNAL
# ============================================================

@app.get("/api/echo/journal/recent")
async def recent_journal_entries(

    limit: int = Query(
        default=20,
        ge=1,
        le=100
    ),

    identity: Optional[str] = None,

    _: Any = Depends(authenticate)
):

    try:

        entries = await asyncio.to_thread(

            autonomy.get_recent_journal_entries,

            limit,

            identity
        )

    except Exception as exc:

        logger.exception(
            "Journal retrieval failed"
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    return {

        "entries": entries,

        "count": len(entries)
    }


# ============================================================
# PENDING AUTONOMOUS INITIATIONS
# ============================================================

@app.get("/api/echo/initiations/pending")
async def pending_initiations(
    _: Any = Depends(authenticate)
):

    """
    Retrieves one pending autonomous message.

    Marks it delivered after successful retrieval.
    """

    try:

        pending = await asyncio.to_thread(
            autonomy.get_pending_initiated_message
        )

        if not pending:

            return {
                "message": None
            }

        delivered = await asyncio.to_thread(

            autonomy.mark_initiated_message_delivered,

            pending["id"]
        )

        if not delivered:

            return {
                "message": None
            }

        return {

            "message": {

                "id": pending["id"],

                "content": pending["content"],

                "reason": pending.get("reason"),

                "timestamp": pending["created_at_utc"]
            }
        }

    except Exception as exc:

        logger.exception(
            "Pending initiation retrieval failed"
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )


# ============================================================
# EXPERIENCE LAYERS
# ============================================================

if echo_layers is not None:

    try:

        app.include_router(
            echo_layers.make_router(authenticate)
        )

        logger.info(
            "Echo experience-layer routes registered"
        )

    except Exception:

        logger.exception(
            "Could not register experience-layer routes"
        )


# ============================================================
# AUTONOMY STATUS
# ============================================================

@app.get("/api/echo/autonomy/status")
async def get_autonomy_status(
    _: Any = Depends(authenticate)
):

    return autonomy.autonomy_status()


# ============================================================
# STARTUP ENTRY POINT
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        app,

        host="0.0.0.0",

        port=PORT
    )
