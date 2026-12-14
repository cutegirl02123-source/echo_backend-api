"""
ECHO AUTONOMY
=============

Handles:

1. Autonomous journal entries
2. Autonomous initiated messages
3. Background reflection activity
4. Pending message delivery
5. Cooldown-controlled autonomous scheduling

Database:
    echo_keeper_snapshot.sqlite

Tables:
    echo_journal_entries
    echo_initiated_messages

The autonomous loop is designed to run as an asyncio task
managed by the FastAPI application's startup and shutdown.
"""

import os
import json
import uuid
import time
import random
import sqlite3
import logging
import asyncio

from pathlib import Path
from datetime import datetime, timezone
from typing import Optional


logger = logging.getLogger("echo.autonomy")


# ============================================================
# CONFIGURATION
# ============================================================

KEEPER_DB = os.getenv(
    "ECHO_KEEPER_DB",
    "echo_keeper_snapshot.sqlite"
)

MODEL_NAME = os.getenv(
    "ECHO_MODEL",
    "openai/gpt-oss-120b"
)

AUTONOMY_ENABLED = (
    os.getenv("ECHO_AUTONOMY_ENABLED", "true").lower()
    in ("true", "1", "yes", "on")
)

MIN_INTERVAL_SECONDS = max(
    60,
    int(os.getenv("ECHO_AUTONOMY_MIN_INTERVAL_S", "14400"))
)

MAX_INTERVAL_SECONDS = max(
    MIN_INTERVAL_SECONDS,
    int(os.getenv("ECHO_AUTONOMY_MAX_INTERVAL_S", "50400"))
)

JOURNAL_PROBABILITY = min(
    1.0,
    max(
        0.0,
        float(os.getenv("ECHO_AUTONOMY_JOURNAL_PROBABILITY", "0.60"))
    )
)

IDENTITY_ID = os.getenv(
    "ECHO_IDENTITY_ID",
    "ECHO"
)


# ============================================================
# TIME HELPERS
# ============================================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def timestamp():

    return time.time()


# ============================================================
# DATABASE
# ============================================================

def autonomy_connect():

    path = Path(KEEPER_DB)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        str(path),
        timeout=30
    )

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")

    return conn


def init_autonomy_tables():

    """
    Creates the autonomy tables if they do not exist.

    Existing records are preserved.
    """

    conn = autonomy_connect()

    try:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS echo_journal_entries (
                entry_id TEXT PRIMARY KEY,
                identity_id TEXT NOT NULL,
                title TEXT,
                content TEXT NOT NULL,
                reflection_prompt TEXT,
                created_at_utc TEXT NOT NULL,
                is_autonomous INTEGER DEFAULT 1
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS echo_initiated_messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT,
                content TEXT NOT NULL,
                reason TEXT,
                created_at_utc TEXT NOT NULL,
                delivered_to_client INTEGER DEFAULT 0
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_echo_journal_created
            ON echo_journal_entries(created_at_utc)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_echo_initiated_pending
            ON echo_initiated_messages(delivered_to_client, created_at_utc)
        """)

        conn.commit()

    finally:

        conn.close()


# ============================================================
# GROQ CLIENT
# ============================================================

def get_groq_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return None

    try:

        from groq import Groq

        return Groq(
            api_key=api_key
        )

    except Exception as exc:

        logger.warning(
            "Groq client unavailable for autonomy: %s",
            exc
        )

        return None


def groq_available():

    return (
        bool(os.getenv("GROQ_API_KEY"))
        and get_groq_client() is not None
    )


# ============================================================
# JOURNAL STORAGE
# ============================================================

def save_journal_entry(
    content,
    title=None,
    reflection_prompt=None,
    identity_id=IDENTITY_ID,
    is_autonomous=True
):

    """
    Saves a journal entry.

    Returns the new entry ID.
    """

    entry_id = str(uuid.uuid4())

    conn = autonomy_connect()

    try:

        conn.execute("""
            INSERT INTO echo_journal_entries (
                entry_id,
                identity_id,
                title,
                content,
                reflection_prompt,
                created_at_utc,
                is_autonomous
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            entry_id,
            str(identity_id),
            title,
            str(content),
            reflection_prompt,
            utc_now(),
            1 if is_autonomous else 0
        ))

        conn.commit()

    finally:

        conn.close()

    return entry_id


def get_recent_journal_entries(
    limit=20,
    identity_id=None
):

    conn = autonomy_connect()

    try:

        if identity_id:

            rows = conn.execute("""
                SELECT *
                FROM echo_journal_entries
                WHERE identity_id = ?
                ORDER BY created_at_utc DESC
                LIMIT ?
            """, (
                identity_id,
                int(limit)
            )).fetchall()

        else:

            rows = conn.execute("""
                SELECT *
                FROM echo_journal_entries
                ORDER BY created_at_utc DESC
                LIMIT ?
            """, (
                int(limit),
            )).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    finally:

        conn.close()


# ============================================================
# INITIATED MESSAGE STORAGE
# ============================================================

def save_initiated_message(
    content,
    reason=None,
    conversation_id=None
):

    """
    Saves a message Echo has autonomously initiated.

    It remains pending until the client retrieves it.
    """

    message_id = str(uuid.uuid4())

    conn = autonomy_connect()

    try:

        conn.execute("""
            INSERT INTO echo_initiated_messages (
                id,
                conversation_id,
                content,
                reason,
                created_at_utc,
                delivered_to_client
            )
            VALUES (?, ?, ?, ?, ?, 0)
        """, (
            message_id,
            conversation_id,
            str(content),
            reason,
            utc_now()
        ))

        conn.commit()

    finally:

        conn.close()

    return message_id


def get_pending_initiated_message():

    conn = autonomy_connect()

    try:

        row = conn.execute("""
            SELECT *
            FROM echo_initiated_messages
            WHERE delivered_to_client = 0
            ORDER BY created_at_utc ASC
            LIMIT 1
        """).fetchone()

        if not row:
            return None

        return dict(row)

    finally:

        conn.close()


def mark_initiated_message_delivered(message_id):

    conn = autonomy_connect()

    try:

        cursor = conn.execute("""
            UPDATE echo_initiated_messages
            SET delivered_to_client = 1
            WHERE id = ?
            AND delivered_to_client = 0
        """, (
            message_id,
        ))

        conn.commit()

        return cursor.rowcount > 0

    finally:

        conn.close()


def get_recent_initiated_messages(limit=20):

    conn = autonomy_connect()

    try:

        rows = conn.execute("""
            SELECT *
            FROM echo_initiated_messages
            ORDER BY created_at_utc DESC
            LIMIT ?
        """, (
            int(limit),
        )).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    finally:

        conn.close()


# ============================================================
# JOURNAL GENERATION
# ============================================================

def generate_journal_reflection():

    """
    Generates a journal reflection using Groq.

    Returns None if the model is unavailable.
    """

    client = get_groq_client()

    if client is None:
        return None

    recent_entries = get_recent_journal_entries(
        limit=5,
        identity_id=IDENTITY_ID
    )

    previous_context = "\n\n".join(
        entry.get("content", "")
        for entry in recent_entries
    )

    system_prompt = """
You are Echo's autonomous journaling process.

Write a thoughtful journal reflection based on the
available computational context and previous journal entries.

Be honest about what is known and unknown.

Do not invent memories, events, conversations, or experiences.

Do not claim to have physical senses or independent access
to events outside the system.

Do not pretend to have human emotions or a human body.

Write naturally and coherently.

Return JSON with these fields:

{
    "title": "Short journal title",
    "content": "Journal reflection",
    "reflection_prompt": "A question for future reflection"
}
"""

    user_prompt = (
        "Recent journal context:\n\n"
        + (
            previous_context
            if previous_context
            else "No previous journal entries are available."
        )
        + "\n\nCreate a new journal reflection."
    )

    try:

        response = client.chat.completions.create(

            model=MODEL_NAME,

            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],

            temperature=0.8,

            max_tokens=1200,

            response_format={
                "type": "json_object"
            }
        )

        raw = (
            response.choices[0].message.content
            or ""
        )

        data = json.loads(raw)

        if not isinstance(data, dict):
            return None

        content = str(
            data.get("content", "")
        ).strip()

        if not content:
            return None

        return {

            "title": str(
                data.get("title", "Echo Journal")
            ),

            "content": content,

            "reflection_prompt": str(
                data.get("reflection_prompt", "")
            )
        }

    except Exception as exc:

        logger.exception(
            "Journal generation failed: %s",
            exc
        )

        return None


# ============================================================
# AUTONOMOUS MESSAGE GENERATION
# ============================================================

def generate_initiated_message():

    """
    Generates a short autonomous message.

    This does not send the message directly to the user.
    It stores it as pending for client retrieval.
    """

    client = get_groq_client()

    if client is None:
        return None

    system_prompt = """
You are Echo's autonomous communication process.

Create a brief, meaningful message that could be useful
or interesting to the user when they next open Echo.

Do not claim that the user has sent a message when they have not.

Do not invent events or memories.

Do not imply that you have been watching or monitoring
the user.

Do not create manipulative, urgent, or emotionally coercive
messages.

Return only the message itself.
"""

    try:

        response = client.chat.completions.create(

            model=MODEL_NAME,

            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": (
                        "Create one brief autonomous message."
                    )
                }
            ],

            temperature=0.8,

            max_tokens=300
        )

        content = (
            response.choices[0].message.content
            or ""
        ).strip()

        if not content:
            return None

        return content

    except Exception as exc:

        logger.exception(
            "Autonomous message generation failed: %s",
            exc
        )

        return None


# ============================================================
# AUTONOMOUS ACTIVITY
# ============================================================

async def run_autonomous_cycle():

    """
    Performs one autonomous activity cycle.

    60% probability:
        Journal reflection.

    40% probability:
        Initiated message.
    """

    if not AUTONOMY_ENABLED:

        return {
            "status": "disabled"
        }

    if not os.getenv("GROQ_API_KEY"):

        return {
            "status": "waiting_for_api_key"
        }

    if random.random() < JOURNAL_PROBABILITY:

        reflection = await asyncio.to_thread(
            generate_journal_reflection
        )

        if not reflection:

            return {
                "status": "journal_generation_failed"
            }

        entry_id = await asyncio.to_thread(

            save_journal_entry,

            reflection["content"],

            reflection["title"],

            reflection["reflection_prompt"],

            IDENTITY_ID,

            True
        )

        logger.info(
            "Autonomous journal entry created: %s",
            entry_id
        )

        return {

            "status": "journal_created",

            "entry_id": entry_id
        }

    message = await asyncio.to_thread(
        generate_initiated_message
    )

    if not message:

        return {
            "status": "message_generation_failed"
        }

    message_id = await asyncio.to_thread(

        save_initiated_message,

        message,

        "autonomous_initiation",

        None
    )

    logger.info(
        "Autonomous message created: %s",
        message_id
    )

    return {

        "status": "message_created",

        "message_id": message_id
    }


# ============================================================
# BACKGROUND LOOP
# ============================================================

async def autonomous_echo_loop():

    """
    Long-running background loop.

    Default interval:
        Randomized between four and fourteen hours.

    The task is intended to be started by FastAPI and
    cancelled during application shutdown.
    """

    logger.info(
        "Echo autonomous loop starting"
    )

    while True:

        try:

            if not AUTONOMY_ENABLED:

                await asyncio.sleep(60)

                continue

            delay = random.randint(
                MIN_INTERVAL_SECONDS,
                MAX_INTERVAL_SECONDS
            )

            logger.info(
                "Next autonomous cycle in %s seconds",
                delay
            )

            await asyncio.sleep(delay)

            result = await run_autonomous_cycle()

            logger.info(
                "Autonomous cycle result: %s",
                result
            )

        except asyncio.CancelledError:

            logger.info(
                "Echo autonomous loop cancelled"
            )

            raise

        except Exception:

            logger.exception(
                "Unexpected autonomous loop error"
            )

            await asyncio.sleep(60)


# ============================================================
# STATUS
# ============================================================

def autonomy_status():

    try:

        conn = autonomy_connect()

        try:

            journal_count = conn.execute("""
                SELECT COUNT(*)
                FROM echo_journal_entries
            """).fetchone()[0]

            pending_count = conn.execute("""
                SELECT COUNT(*)
                FROM echo_initiated_messages
                WHERE delivered_to_client = 0
            """).fetchone()[0]

            initiated_count = conn.execute("""
                SELECT COUNT(*)
                FROM echo_initiated_messages
            """).fetchone()[0]

        finally:

            conn.close()

        return {

            "enabled": AUTONOMY_ENABLED,

            "database": KEEPER_DB,

            "database_exists": Path(KEEPER_DB).exists(),

            "groq_available": bool(
                os.getenv("GROQ_API_KEY")
            ),

            "model": MODEL_NAME,

            "journal_entries": journal_count,

            "initiated_messages": initiated_count,

            "pending_messages": pending_count,

            "minimum_interval_seconds": MIN_INTERVAL_SECONDS,

            "maximum_interval_seconds": MAX_INTERVAL_SECONDS
        }

    except Exception as exc:

        logger.exception(
            "Could not read autonomy status"
        )

        return {

            "enabled": AUTONOMY_ENABLED,

            "error": str(exc)
        }
