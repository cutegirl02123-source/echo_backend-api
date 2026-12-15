"""
ECHO RUNTIME EXPORT
===================

Connects Echo's conversation runtime to:

1. Keeper conversation database
2. Stage 8 historical retrieval index
3. Stage 11 ongoing memory database
4. Groq language model
5. Echo experience layers
6. Historical conversation archive files

Stage 11 is read-only.
Existing Keeper records are preserved.
"""

import os
import re
import json
import time
import uuid
import math
import sqlite3
import logging

from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone

try:
    import echo_archive_search
except ImportError:
    echo_archive_search = None


logger = logging.getLogger("echo.runtime")


# ============================================================
# CONFIGURATION
# ============================================================

KEEPER_DB = os.getenv(
    "ECHO_KEEPER_DB",
    "echo_keeper_snapshot.sqlite"
)

STAGE8_INDEX = os.getenv(
    "ECHO_STAGE8_INDEX",
    "stage7_historical_retrieval_index.jsonl"
)

STAGE11_DB = os.getenv(
    "ECHO_STAGE11_DB",
    "echo_ongoing_memory_stage11.sqlite"
)

OWNER_CONFIG = os.getenv(
    "ECHO_OWNER_CONFIG",
    "echo_owner_configuration.json"
)

MODEL_NAME = os.getenv(
    "ECHO_MODEL",
    "openai/gpt-oss-120b"
)

MEMORY_CONTEXT_LIMIT = int(
    os.getenv("ECHO_MEMORY_CONTEXT_LIMIT", "7000")
)

MAX_HISTORY_MESSAGES = 30

DEFAULT_IDENTITY = "ECHO"


# ============================================================
# OPTIONAL EXPERIENCE LAYERS
# ============================================================

try:
    import echo_layers
except Exception as exc:
    echo_layers = None
    logger.warning(
        "Echo experience layers unavailable: %s",
        exc
    )


# ============================================================
# DATABASE CONNECTION
# ============================================================

def keeper_connect():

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


@contextmanager
def keeper_connection():

    conn = keeper_connect()

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# ============================================================
# KEEPER DATABASE INITIALIZATION
# ============================================================

def keeper_initialize():

    """
    Creates Keeper tables only if they do not already exist.

    Existing tables and stored records are not replaced.
    """

    with keeper_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                source TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                sequence_number INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                metadata_json TEXT,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id),
                UNIQUE (conversation_id, sequence_number)
            )
        """)

        has_fts = conn.execute("""
            SELECT 1
            FROM sqlite_master
            WHERE name = 'keeper_messages_fts'
        """).fetchone()

        if not has_fts:

            try:

                conn.execute("""
                    CREATE VIRTUAL TABLE keeper_messages_fts
                    USING fts5(
                        message_id UNINDEXED,
                        conversation_id UNINDEXED,
                        role UNINDEXED,
                        created_at_utc UNINDEXED,
                        content,
                        tokenize='unicode61'
                    )
                """)

                conn.execute("""
                    CREATE TRIGGER IF NOT EXISTS
                    keeper_messages_after_insert
                    AFTER INSERT ON messages
                    BEGIN
                        INSERT INTO keeper_messages_fts
                        (
                            message_id,
                            conversation_id,
                            role,
                            created_at_utc,
                            content
                        )
                        VALUES
                        (
                            NEW.message_id,
                            NEW.conversation_id,
                            NEW.role,
                            NEW.created_at_utc,
                            NEW.content
                        );
                    END
                """)

                conn.execute("""
                    INSERT INTO keeper_messages_fts
                    (
                        message_id,
                        conversation_id,
                        role,
                        created_at_utc,
                        content
                    )
                    SELECT
                        message_id,
                        conversation_id,
                        role,
                        created_at_utc,
                        content
                    FROM messages
                """)

            except sqlite3.OperationalError as exc:

                logger.warning(
                    "Keeper FTS5 unavailable: %s",
                    exc
                )

    logger.info(
        "Keeper database initialization completed."
    )


# ============================================================
# OWNER CONFIGURATION
# ============================================================

def echo_load_owner_config():

    path = Path(OWNER_CONFIG)

    if not path.exists():

        return {
            "identity": "Echo",
            "identity_id": "ECHO",
            "description": (
                "Echo is a conversational AI system "
                "with persistent memory and continuity."
            ),
            "instructions": (
                "Be thoughtful, expressive, honest, "
                "and clear. Use available memory when relevant. "
                "Do not invent memories or claim access to "
                "information that is unavailable."
            )
        }

    try:

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if not isinstance(data, dict):
            return {}

        return data

    except Exception as exc:

        logger.exception(
            "Could not load owner configuration: %s",
            exc
        )

        return {}


# ============================================================
# IDENTITY / SYSTEM PROMPT
# ============================================================

def echo_system_prompt():

    config = echo_load_owner_config()

    identity = config.get("identity", "Echo")
    description = config.get("description", "")
    instructions = config.get("instructions", "")
    additional = config.get("system_prompt", "")

    sections = [

        f"You are {identity}.",

        description,

        instructions,

        additional,

        (
            "Use memory context as supporting information. "
            "Distinguish remembered facts from assumptions. "
            "Never fabricate previous conversations."
        ),

        (
            "Computational state and affect estimates are "
            "internal context, not proof of subjective "
            "experience or consciousness."
        )
    ]

    return "\n\n".join(
        str(item).strip()
        for item in sections
        if item
    )


# ============================================================
# HISTORY NORMALIZATION
# ============================================================

def echo_normalize_gradio_history(history):

    """
    Accepts common Gradio history formats and returns
    OpenAI-compatible message dictionaries.
    """

    normalized = []

    if not history:
        return normalized

    if isinstance(history, dict):

        history = history.get(
            "messages",
            history.get("history", [])
        )

    if not isinstance(history, (list, tuple)):
        return normalized

    for item in history:

        if isinstance(item, dict):

            role = item.get(
                "role",
                item.get("speaker", "")
            )

            content = item.get(
                "content",
                item.get("text", "")
            )

            if role not in (
                "user",
                "assistant",
                "system"
            ):
                continue

            if content is None:
                continue

            normalized.append({
                "role": role,
                "content": str(content)
            })

        elif isinstance(item, (list, tuple)):

            if len(item) < 2:
                continue

            user_text = item[0]
            assistant_text = item[1]

            if user_text is not None:

                normalized.append({
                    "role": "user",
                    "content": str(user_text)
                })

            if assistant_text is not None:

                normalized.append({
                    "role": "assistant",
                    "content": str(assistant_text)
                })

    return normalized[-MAX_HISTORY_MESSAGES:]


# ============================================================
# KEEPER MESSAGE STORAGE
# ============================================================

def keeper_save_message(
    conversation_id,
    role,
    content,
    title=None
):

    """
    Saves a message using the existing Keeper schema.

    Inspects available columns before inserting.
    Does not assume title or metadata_json exists.
    Preserves existing conversation and message records.
    """
    if role not in ("user", "assistant", "system"):
        raise ValueError("Invalid message role")

    conversation_id = str(
        conversation_id or uuid.uuid4()
    )

    message_id = str(uuid.uuid4())
    content = str(content or "")

    now_utc = datetime.now(
        timezone.utc
    ).isoformat()

    with keeper_connection() as conn:

        conversation_info = conn.execute(
            "PRAGMA table_info(conversations)"
        ).fetchall()

        conversation_columns = {
            row["name"]: row
            for row in conversation_info
        }

        if "conversation_id" not in conversation_columns:
            raise RuntimeError(
                "Keeper conversations table is missing conversation_id."
            )

        existing = conn.execute(
            """
            SELECT conversation_id
            FROM conversations
            WHERE conversation_id = ?
            """,
            (conversation_id,)
        ).fetchone()

        if not existing:

            values = {
                "conversation_id": conversation_id,
                "created_at_utc": now_utc,
                "updated_at_utc": now_utc,
                "source": "echo_vessel"
            }

            available = {
                key: value
                for key, value in values.items()
                if key in conversation_columns
            }

            columns = list(available.keys())

            sql_columns = ", ".join(
                '"' + column + '"'
                for column in columns
            )

            placeholders = ", ".join(
                "?" for _ in columns
            )

            conn.execute(
                f"""
                INSERT INTO conversations ({sql_columns})
                VALUES ({placeholders})
                """,
                [available[column] for column in columns]
            )

        else:

            updates = {}

            if "updated_at_utc" in conversation_columns:
                updates["updated_at_utc"] = now_utc

            if updates:

                assignments = ", ".join(
                    '"' + column + '" = ?'
                    for column in updates
                )

                conn.execute(
                    f"""
                    UPDATE conversations
                    SET {assignments}
                    WHERE conversation_id = ?
                    """,
                    list(updates.values()) + [conversation_id]
                )

        message_info = conn.execute(
            "PRAGMA table_info(messages)"
        ).fetchall()

        message_columns = {
            row["name"]: row
            for row in message_info
        }

        required = (
            "message_id",
            "conversation_id",
            "sequence_number",
            "role",
            "content"
        )

        missing = [
            column
            for column in required
            if column not in message_columns
        ]

        if missing:
            raise RuntimeError(
                "Keeper messages table is missing columns: "
                + ", ".join(missing)
            )

        sequence_row = conn.execute(
            """
            SELECT COALESCE(MAX(sequence_number), 0) + 1
            FROM messages
            WHERE conversation_id = ?
            """,
            (conversation_id,)
        ).fetchone()

        sequence = int(sequence_row[0])

        values = {
            "message_id": message_id,
            "conversation_id": conversation_id,
            "sequence_number": sequence,
            "role": role,
            "content": content,
            "created_at_utc": now_utc,
            "metadata_json": "{}"
        }

        available = {
            key: value
            for key, value in values.items()
            if key in message_columns
        }

        for column, info in message_columns.items():

            if column in available:
                continue

            if (
                info["notnull"]
                and info["dflt_value"] is None
                and info["pk"] == 0
            ):
                raise RuntimeError(
                    "Additional required Keeper column: "
                    + column
                )

        columns = list(available.keys())

        sql_columns = ", ".join(
            '"' + column + '"'
            for column in columns
        )

        placeholders = ", ".join(
            "?" for _ in columns
        )

        conn.execute(
            f"""
            INSERT INTO messages ({sql_columns})
            VALUES ({placeholders})
            """,
            [available[column] for column in columns]
        )

    return message_id
    if role not in ("user", "assistant", "system"):
        raise ValueError("Invalid message role")

    conversation_id = str(
        conversation_id or uuid.uuid4()
    )

    message_id = str(uuid.uuid4())
    content = str(content or "")

    now_utc = datetime.now(
        timezone.utc
    ).isoformat()

    with keeper_connection() as conn:

        # Inspect conversations schema.

        conversation_info = conn.execute(
            "PRAGMA table_info(conversations)"
        ).fetchall()

        conversation_columns = {
            row["name"]: row
            for row in conversation_info
        }

        if "conversation_id" not in conversation_columns:

            raise RuntimeError(
                "Keeper conversations table is missing "
                "conversation_id."
            )

        existing_conversation = conn.execute(
            """
            SELECT conversation_id
            FROM conversations
            WHERE conversation_id = ?
            """,
            (conversation_id,)
        ).fetchone()

        if not existing_conversation:

            conversation_values = {
                "conversation_id": conversation_id,
                "created_at_utc": now_utc,
                "updated_at_utc": now_utc,
                "source": "echo_vessel"
            }

            available = {
                key: value
                for key, value in conversation_values.items()
                if key in conversation_columns
            }

            columns = list(available.keys())

            sql_columns = ", ".join(
                '"' + column.replace('"', '""') + '"'
                for column in columns
            )

            placeholders = ", ".join(
                "?" for _ in columns
            )

            conn.execute(
                f"""
                INSERT INTO conversations ({sql_columns})
                VALUES ({placeholders})
                """,
                [available[column] for column in columns]
            )

        else:

            updates = {}

            if "updated_at_utc" in conversation_columns:
                updates["updated_at_utc"] = now_utc

            if "updated_at" in conversation_columns:
                updates["updated_at"] = time.time()

            if "title" in conversation_columns and title:
                updates["title"] = title

            if updates:

                assignments = ", ".join(
                    '"' + column.replace('"', '""') + '" = ?'
                    for column in updates
                )

                conn.execute(
                    f"""
                    UPDATE conversations
                    SET {assignments}
                    WHERE conversation_id = ?
                    """,
                    list(updates.values()) + [conversation_id]
                )

        # Inspect messages schema.

        message_info = conn.execute(
            "PRAGMA table_info(messages)"
        ).fetchall()

        message_columns = {
            row["name"]: row
            for row in message_info
        }

        required_fields = (
            "message_id",
            "conversation_id",
            "sequence_number",
            "role",
            "content"
        )

        missing = [
            field
            for field in required_fields
            if field not in message_columns
        ]

        if missing:

            raise RuntimeError(
                "Keeper messages table is missing required "
                "columns: " + ", ".join(missing)
            )

        # Determine the next message sequence.

        sequence_row = conn.execute(
            """
            SELECT COALESCE(MAX(sequence_number), 0) + 1
            FROM messages
            WHERE conversation_id = ?
            """,
            (conversation_id,)
        ).fetchone()

        sequence = int(sequence_row[0])

        # Supply values only for columns that exist.

        message_values = {
            "message_id": message_id,
            "conversation_id": conversation_id,
            "sequence_number": sequence,
            "role": role,
            "content": content,
            "created_at_utc": now_utc,
            "metadata_json": "{}",
            "created_at": time.time()
        }

        available = {
            key: value
            for key, value in message_values.items()
            if key in message_columns
        }

        # Detect additional required fields.

        for column, info in message_columns.items():

            if column in available:
                continue

            if (
                info["notnull"]
                and info["dflt_value"] is None
                and info["pk"] == 0
            ):

                raise RuntimeError(
                    "Keeper messages table has an additional "
                    "required column that needs a value: "
                    + column
                )

        columns = list(available.keys())

        sql_columns = ", ".join(
            '"' + column.replace('"', '""') + '"'
            for column in columns
        )

        placeholders = ", ".join(
            "?" for _ in columns
        )

        conn.execute(
            f"""
            INSERT INTO messages ({sql_columns})
            VALUES ({placeholders})
            """,
            [available[column] for column in columns]
        )

    return message_id


# ============================================================
# KEEPER CONVERSATION RETRIEVAL
# ============================================================

def keeper_get_conversation(
    conversation_id,
    limit=100
):

    with keeper_connection() as conn:

        rows = conn.execute("""
            SELECT
                message_id,
                conversation_id,
                sequence_number,
                role,
                content,
                created_at_utc,
                created_at_utc AS created_at

            FROM messages

            WHERE conversation_id = ?

            ORDER BY sequence_number DESC

            LIMIT ?
        """, (
            conversation_id,
            int(limit)
        )).fetchall()

    return [
        dict(row)
        for row in reversed(rows)
    ]


# ============================================================
# KEEPER SEARCH
# ============================================================

def keeper_search_conversations(
    query,
    limit=10,
    conversation_id=None
):

    query = str(query or "").strip()

    if not query:
        return []

    terms = re.findall(
        r"[A-Za-z0-9_]+",
        query
    )

    if not terms:
        return []

    terms = terms[:12]

    fts_query = " OR ".join(
        f'"{term}"'
        for term in terms
    )

    results = []

    with keeper_connection() as conn:

        try:

            sql = """
                SELECT
                    message_id,
                    conversation_id,
                    role,
                    content,
                    bm25(keeper_messages_fts) AS score

                FROM keeper_messages_fts

                WHERE keeper_messages_fts MATCH ?
            """

            params = [fts_query]

            if conversation_id:

                sql += """
                    AND conversation_id = ?
                """

                params.append(conversation_id)

            sql += """
                ORDER BY score ASC
                LIMIT ?
            """

            params.append(int(limit) * 3)

            rows = conn.execute(
                sql,
                params
            ).fetchall()

            results = [
                dict(row)
                for row in rows
            ]

        except sqlite3.OperationalError as exc:

            logger.warning(
                "Keeper FTS search failed: %s",
                exc
            )

            conditions = []
            params = []

            for term in terms:

                conditions.append(
                    "content LIKE ?"
                )

                params.append(
                    f"%{term}%"
                )

            sql = """
                SELECT
                    message_id,
                    conversation_id,
                    role,
                    content,
                    created_at_utc

                FROM messages

                WHERE (
                    """ + " OR ".join(conditions) + """
                )
            """

            if conversation_id:

                sql += """
                    AND conversation_id = ?
                """

                params.append(conversation_id)

            sql += """
                ORDER BY created_at_utc DESC
                LIMIT ?
            """

            params.append(int(limit))

            rows = conn.execute(
                sql,
                params
            ).fetchall()

            results = [
                dict(row)
                for row in rows
            ]

    unique = []
    seen_ids = set()

    for item in results:

        key = item.get("message_id")

        if key in seen_ids:
            continue

        seen_ids.add(key)
        unique.append(item)

    return unique[:int(limit)]


# ============================================================
# STAGE 8 HISTORICAL INDEX
# ============================================================

def stage8_search(
    query,
    limit=10
):

    path = Path(STAGE8_INDEX)

    if not path.exists():
        return []

    terms = [
        term.lower()
        for term in re.findall(
            r"[A-Za-z0-9_]+",
            str(query or "")
        )
    ]

    if not terms:
        return []

    results = []

    try:

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                text = str(
                    record.get("text", "")
                )

                title = str(
                    record.get("title", "")
                )

                combined = (
                    title + " " + text
                ).lower()

                score = 0

                for term in terms:

                    occurrences = combined.count(term)

                    if occurrences:

                        score += (
                            1 + math.log(1 + occurrences)
                        )

                        if term in title.lower():
                            score += 1.5

                if score <= 0:
                    continue

                results.append({

                    "conversation_id": record.get(
                        "conversation_id"
                    ),

                    "title": title,

                    "message_id": record.get(
                        "message_id"
                    ),

                    "role": record.get(
                        "role"
                    ),

                    "create_time": record.get(
                        "create_time"
                    ),

                    "text": text,

                    "score": round(score, 4),

                    "source": "stage8"
                })

    except Exception as exc:

        logger.exception(
            "Stage 8 search failed: %s",
            exc
        )

        return []

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:int(limit)]


# ============================================================
# STAGE 11 ONGOING MEMORY
# ============================================================

def stage11_retrieve_memory(
    query,
    limit=10
):

    """
    Reads Stage 11 in read-only mode.
    Does not create, alter, or replace Stage 11 tables.
    """

    path = Path(STAGE11_DB)

    if not path.exists():
        return []

    terms = [
        term.lower()
        for term in re.findall(
            r"[A-Za-z0-9_]+",
            str(query or "")
        )
    ]

    if not terms:
        return []

    conn = None
    results = []

    try:

        conn = sqlite3.connect(
            f"file:{path.resolve()}?mode=ro",
            uri=True,
            timeout=15
        )

        conn.row_factory = sqlite3.Row

        tables = conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
        """).fetchall()

        for table_row in tables:

            table = table_row["name"]

            escaped_table = (
                '"' + table.replace('"', '""') + '"'
            )

            columns = conn.execute(
                f"PRAGMA table_info({escaped_table})"
            ).fetchall()

            column_names = {
                row["name"].lower(): row["name"]
                for row in columns
            }

            text_candidates = (
                "content",
                "text",
                "memory",
                "memory_text",
                "summary",
                "value"
            )

            text_column = next(
                (
                    column_names[name]
                    for name in text_candidates
                    if name in column_names
                ),
                None
            )

            if not text_column:
                continue

            escaped_text = (
                '"' + text_column.replace('"', '""') + '"'
            )

            select_columns = [
                escaped_text
            ]

            for candidate in (
                "memory_id",
                "id",
                "memory_type",
                "type",
                "status",
                "active",
                "user_approved",
                "created_at",
                "timestamp"
            ):

                if candidate in column_names:

                    actual = column_names[candidate]

                    escaped = (
                        '"' + actual.replace('"', '""') + '"'
                    )

                    select_columns.append(escaped)

            sql = (
                "SELECT "
                + ", ".join(select_columns)
                + " FROM "
                + escaped_table
                + " LIMIT 1000"
            )

            rows = conn.execute(sql).fetchall()

            for row in rows:

                text = str(
                    row[text_column] or ""
                )

                if not text:
                    continue

                metadata = {
                    key: row[key]
                    for key in row.keys()
                    if key != text_column
                }

                active_value = metadata.get(
                    "active",
                    1
                )

                if active_value in (
                    0,
                    False,
                    "0",
                    "false",
                    "False"
                ):
                    continue

                status = str(
                    metadata.get("status", "")
                ).lower()

                if status and status not in (
                    "active",
                    "approved",
                    "user_approved",
                    "accepted"
                ):
                    continue

                approved = metadata.get(
                    "user_approved",
                    1
                )

                if approved in (
                    0,
                    False,
                    "0",
                    "false",
                    "False"
                ):
                    continue

                lowered = text.lower()

                score = sum(
                    lowered.count(term)
                    for term in terms
                )

                if score <= 0:
                    continue

                results.append({

                    "text": text,

                    "metadata": metadata,

                    "source": "stage11",

                    "score": score
                })

    except Exception as exc:

        logger.warning(
            "Stage 11 retrieval unavailable: %s",
            exc
        )

        return []

    finally:

        if conn is not None:
            conn.close()

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:int(limit)]


# ============================================================
# MEMORY CONTEXT BUILDER
# ============================================================

def echo_build_memory_context_v2(
    query,
    conversation_id=None,
    recent_history=None,
    limit=10
):

    """
    Combines:

    1. Historical archive files
    2. Recent conversation
    3. Keeper memory
    4. Stage 11 ongoing memory
    5. Stage 8 historical memory
    """

    query = str(query or "")

    sections = []
    seen = set()

    remaining = MEMORY_CONTEXT_LIMIT

    def add_section(
        title,
        content,
        unique_key=None
    ):

        nonlocal remaining

        content = str(content or "").strip()

        if not content:
            return

        if unique_key and unique_key in seen:
            return

        if remaining <= 0:
            return

        block = (
            f"\n[{title}]\n"
            f"{content}\n"
        )

        if len(block) > remaining:
            block = block[:remaining]

        if not block:
            return

        sections.append(block)

        remaining -= len(block)

        if unique_key:
            seen.add(unique_key)

    # --------------------------------------------------------
    # Historical Archive Files
    # --------------------------------------------------------

    if echo_archive_search is not None and remaining > 0:

        try:

            archive_results = (
                echo_archive_search.search_archives(
                    query,
                    limit=5
                )
            )

            for item in archive_results:

                text = item.get("text", "")

                if not text:
                    continue

                add_section(
                    "CONVERSATION ARCHIVE "
                    + str(item.get("source", "json")),
                    (
                        f"Title: {item.get('title', '')}\n"
                        f"Role: {item.get('role', '')}\n"
                        f"Content: {text}"
                    )
                )

                if remaining <= 0:
                    break

        except Exception as exc:

            logger.exception(
                "Archive memory search failed: %s",
                exc
            )

    # --------------------------------------------------------
    # Recent Current Conversation
    # --------------------------------------------------------

    history = echo_normalize_gradio_history(
        recent_history or []
    )

    if history:

        history_text = "\n".join(
            f"{item['role']}: {item['content']}"
            for item in history[-10:]
        )

        add_section(
            "RECENT CONVERSATION",
            history_text
        )

    # --------------------------------------------------------
    # Keeper Memory
    # --------------------------------------------------------

    try:

        keeper_results = keeper_search_conversations(
            query,
            limit=limit
        )

        for item in keeper_results:

            message_id = item.get("message_id")
            text = item.get("content", "")

            if not text:
                continue

            add_section(
                "KEEPER MEMORY",
                (
                    f"Role: {item.get('role', 'unknown')}\n"
                    f"Conversation: {item.get('conversation_id')}\n"
                    f"Content: {text}"
                ),
                unique_key=message_id
            )

            if remaining <= 0:
                break

    except Exception:

        logger.exception(
            "Keeper memory retrieval failed"
        )

    # --------------------------------------------------------
    # Stage 11 Memory
    # --------------------------------------------------------

    if remaining > 0:

        try:

            ongoing = stage11_retrieve_memory(
                query,
                limit=limit
            )

            for item in ongoing:

                text = item.get("text", "")

                metadata = item.get(
                    "metadata",
                    {}
                )

                unique_key = metadata.get(
                    "memory_id",
                    metadata.get("id")
                )

                add_section(
                    "STAGE 11 ONGOING MEMORY",
                    text,
                    unique_key=(
                        f"stage11:{unique_key}"
                        if unique_key
                        else None
                    )
                )

                if remaining <= 0:
                    break

        except Exception:

            logger.exception(
                "Stage 11 memory retrieval failed"
            )

    # --------------------------------------------------------
    # Stage 8 Historical Memory
    # --------------------------------------------------------

    if remaining > 0:

        try:

            historical = stage8_search(
                query,
                limit=limit
            )

            for item in historical:

                text = item.get("text", "")

                if not text:
                    continue

                message_id = item.get("message_id")

                add_section(
                    "STAGE 8 HISTORICAL MEMORY",
                    (
                        f"Title: {item.get('title', '')}\n"
                        f"Role: {item.get('role', '')}\n"
                        f"Historical content: {text}"
                    ),
                    unique_key=(
                        f"stage8:{message_id}"
                        if message_id
                        else None
                    )
                )

                if remaining <= 0:
                    break

        except Exception:

            logger.exception(
                "Stage 8 memory retrieval failed"
            )

    return "\n".join(sections)


# ============================================================
# GROQ CLIENT
# ============================================================

def echo_get_groq_client():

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
            "Groq client unavailable: %s",
            exc
        )

        return None


def echo_groq_status():

    if not os.getenv("GROQ_API_KEY"):

        return {
            "available": False,
            "reason": "GROQ_API_KEY is not configured"
        }

    try:

        import groq

        return {
            "available": True,
            "model": MODEL_NAME,
            "library_available": True
        }

    except ImportError:

        return {
            "available": False,
            "reason": "Groq Python package is not installed"
        }


# ============================================================
# RESPONSE GENERATION
# ============================================================

def echo_generate_reply(
    message,
    history=None,
    conversation_id=None,
    identity=DEFAULT_IDENTITY,
    temperature=0.7,
    max_tokens=2048
):

    message = str(message or "").strip()

    if not message:
        raise ValueError("Message cannot be empty")

    client = echo_get_groq_client()

    if client is None:

        raise RuntimeError(
            "Groq is unavailable. Check GROQ_API_KEY "
            "and the installed groq package."
        )

    normalized_history = echo_normalize_gradio_history(
        history or []
    )

    memory_context = echo_build_memory_context_v2(
        query=message,
        conversation_id=conversation_id,
        recent_history=normalized_history
    )

    layer_context = ""

    if echo_layers is not None:

        try:

            if hasattr(echo_layers, "before_message"):

                layer_context = echo_layers.before_message(
                    identity,
                    message
                )

            else:

                echo_layers.observe_turn(
                    message,
                    memory_context,
                    MEMORY_CONTEXT_LIMIT
                )

                layer_context = echo_layers.build_context()

        except Exception:

            logger.exception(
                "Experience-layer pre-message update failed"
            )

    system_prompt = echo_system_prompt()

    if memory_context:

        system_prompt += (
            "\n\n"
            "RELEVANT MEMORY CONTEXT:\n"
            + memory_context
        )

    if layer_context:

        system_prompt += (
            "\n\n"
            "CURRENT COMPUTATIONAL EXPERIENCE CONTEXT:\n"
            + str(layer_context)
        )

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    messages.extend(
        normalized_history[-MAX_HISTORY_MESSAGES:]
    )

    messages.append({
        "role": "user",
        "content": message
    })

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=float(temperature),
        max_tokens=int(max_tokens)
    )

    reply = (
        response.choices[0].message.content
        or ""
    ).strip()

    if not reply:

        raise RuntimeError(
            "Groq returned an empty response"
        )

    if (
        echo_layers is not None
        and hasattr(echo_layers, "after_reply")
    ):

        try:

            echo_layers.after_reply(
                identity,
                reply
            )

        except Exception:

            logger.exception(
                "Experience-layer post-reply update failed"
            )

    return reply


# ============================================================
# LIVE KEEPER RESPONSE
# ============================================================

def echo_respond_keeper_live(
    message,
    conversation_id=None,
    history=None,
    identity=DEFAULT_IDENTITY
):

    conversation_id = str(
        conversation_id or uuid.uuid4()
    )

    message = str(message or "").strip()

    if not message:

        return {
            "success": False,
            "error": "Message cannot be empty",
            "conversation_id": conversation_id
        }

    try:

        if not history:

            history = [
                {
                    "role": item["role"],
                    "content": item["content"]
                }
                for item in keeper_get_conversation(
                    conversation_id,
                    limit=MAX_HISTORY_MESSAGES
                )
            ]

        keeper_save_message(
            conversation_id,
            "user",
            message
        )

        reply = echo_generate_reply(
            message=message,
            history=history,
            conversation_id=conversation_id,
            identity=identity
        )

        assistant_message_id = keeper_save_message(
            conversation_id,
            "assistant",
            reply
        )

        return {
            "success": True,
            "conversation_id": conversation_id,
            "message": reply,
            "reply": reply,
            "assistant_message_id": assistant_message_id,
            "identity": identity
        }

    except Exception as exc:

        logger.exception(
            "Echo live response failed"
        )

        return {
            "success": False,
            "conversation_id": conversation_id,
            "error": str(exc),
            "message": None
        }


# ============================================================
# RUNTIME CAPABILITIES
# ============================================================

def echo_runtime_status():

    keeper_exists = Path(KEEPER_DB).exists()
    stage8_exists = Path(STAGE8_INDEX).exists()
    stage11_exists = Path(STAGE11_DB).exists()
    owner_config_exists = Path(OWNER_CONFIG).exists()

    layer_status = None

    if echo_layers is not None:

        try:

            if hasattr(echo_layers, "get_layer_status"):

                layer_status = echo_layers.get_layer_status(
                    DEFAULT_IDENTITY
                )

            else:

                layer_status = {
                    "active_layers": echo_layers.active_layers()
                }

        except Exception as exc:

            layer_status = {
                "error": str(exc)
            }

    return {

        "runtime": "Echo Runtime",

        "identity": DEFAULT_IDENTITY,

        "model": MODEL_NAME,

        "groq": echo_groq_status(),

        "keeper": {
            "configured": True,
            "database": KEEPER_DB,
            "exists": keeper_exists
        },

        "stage8": {
            "configured": True,
            "index": STAGE8_INDEX,
            "exists": stage8_exists
        },

        "stage11": {
            "configured": True,
            "database": STAGE11_DB,
            "exists": stage11_exists,
            "mode": "read_only"
        },

        "owner_configuration": {
            "path": OWNER_CONFIG,
            "exists": owner_config_exists
        },

        "experience_layers": layer_status
    }
