"""
Echo runtime function export for Render.

Provides complete standalone implementations for:
- echo_generate_reply: core Groq generation with memory context & identity
- echo_respond_keeper_live: live chat runner with automatic message saving
- echo_normalize_gradio_history: format history pairs/dicts
- echo_build_memory_context_v2: multi-tier memory assembler (Keeper, Stage 11, Stage 8)
- keeper_search_conversations: FTS search across Keeper messages
- keeper_save_message: transaction-safe Keeper message insertion
- keeper_connect: SQLite connection with WAL mode
- stage11_retrieve_memory: Stage 11 ongoing memory retrieval
- stage8_search: Stage 8 BM25 historical memory search
"""

import os
import uuid
import sqlite3
import json
import re
import math
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
import echo_layers
# -----------------------------------------------------------------------------
# 1. Configuration & Environment Setup (Render / Standalone)
# -----------------------------------------------------------------------------
KEEPER_DATABASE = os.environ.get("KEEPER_DATABASE", "echo_keeper_snapshot.sqlite")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
ECHO_MODEL = os.environ.get("ECHO_MODEL", "openai/gpt-oss-120b")
STAGE7_INDEX_PATH = os.environ.get("STAGE7_INDEX_PATH", "stage7_historical_retrieval_index.jsonl")
STAGE11_DATABASE = os.environ.get("STAGE11_DATABASE", "echo_ongoing_memory_stage11.sqlite")
OWNER_CONFIG_PATH = os.environ.get("OWNER_CONFIG_PATH", "echo_owner_configuration.json")

# Initialize Groq client securely from environment
echo_groq_client = None
if GROQ_API_KEY:
    try:
        from groq import Groq
        echo_groq_client = Groq(api_key=GROQ_API_KEY)
    except ImportError:
        echo_groq_client = None

# Identity and Owner Configuration
DEFAULT_OWNER_CONFIG = {
    "identity": {
        "name": "Echo",
        "identity_description": "Echo is a thoughtful, expressive AI with persistent memory and conversational continuity."
    },
    "personality": {
        "description": "Natural, thoughtful, expressive, candid, attentive.",
        "tone": "natural and thoughtful"
    },
    "conversation": {
        "discussion_policy": "open"
    }
}

def load_owner_configuration() -> dict:
    if os.path.exists(OWNER_CONFIG_PATH):
        try:
            with open(OWNER_CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return DEFAULT_OWNER_CONFIG

echo_owner_configuration = load_owner_configuration()

# -----------------------------------------------------------------------------
# 2. Tokenizers
# -----------------------------------------------------------------------------
def stage8_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", str(text).lower())

def stage11_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", str(text).lower())

# -----------------------------------------------------------------------------
# 3. Stage 8 Historical Memory Index Loading
# -----------------------------------------------------------------------------
def stage8_load_index(path_str: str):
    records = []
    p = Path(path_str)
    if p.exists():
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    source = item.get("source_record", {})
                    text = source.get("text", "")
                    if isinstance(text, str) and text.strip():
                        records.append({
                            "conversation_id": source.get("conversation_id"),
                            "conversation_title": source.get("conversation_title"),
                            "message_id": source.get("message_id"),
                            "role": source.get("role"),
                            "create_time": source.get("create_time"),
                            "text": text,
                        })
        except Exception:
            records = []
    documents = [Counter(stage8_tokenize(r.get("text", ""))) for r in records]
    doc_freq = Counter()
    for doc in documents:
        doc_freq.update(doc.keys())
    total_docs = len(records) or 1
    return records, documents, doc_freq, total_docs

stage8_records, stage8_documents, stage8_document_frequency, stage8_total_documents = stage8_load_index(STAGE7_INDEX_PATH)

# -----------------------------------------------------------------------------
# 4. Stage 11 Database Connection
# -----------------------------------------------------------------------------
def get_stage11_connection():
    if os.path.exists(STAGE11_DATABASE):
        try:
            conn = sqlite3.connect(STAGE11_DATABASE, timeout=10)
            conn.row_factory = sqlite3.Row
            return conn
        except Exception:
            return None
    return None

stage11_connection = get_stage11_connection()

# -----------------------------------------------------------------------------
# 5. Keeper SQLite Connection
# -----------------------------------------------------------------------------
def keeper_connect():
    connection = sqlite3.connect(
        KEEPER_DATABASE,
        timeout=30
    )
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    return connection

# -----------------------------------------------------------------------------
# 6. Core Runtime Functions
# -----------------------------------------------------------------------------
def echo_generate_reply(
    message,
    history=None,
    conversation_id=None,
    memory_char_budget=6000,
    history_char_budget=1800,
    max_tokens=1000
):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("A non-empty message is required.")

    if echo_groq_client is None:
        raise RuntimeError("Groq client not initialized. Ensure GROQ_API_KEY is set in environment.")

    memory_result = echo_build_memory_context_v2(
        query=message,
        conversation_id=conversation_id,
        max_context_chars=memory_char_budget
    )

    memory_context = memory_result.get("context", "")

    identity = echo_owner_configuration.get("identity", {})
    personality = echo_owner_configuration.get("personality", {})
    conversation = echo_owner_configuration.get("conversation", {})

    system_prompt = (
        f"You are {identity.get('name', 'Echo')}.\n"
        f"{identity.get('identity_description', '')}\n"
        f"{personality.get('description', '')}\n"
        f"Your conversational tone is: "
        f"{personality.get('tone', 'natural and thoughtful')}.\n"
        "Respond naturally, warmly, and thoughtfully.\n"
        "Use relevant retrieved memories to maintain continuity.\n"
        "Do not invent specific memories.\n"
        "Do not claim to remember details that are not available.\n"
        "Preserve the original meaning of retrieved records.\n"
        "Never rewrite or modify historical memory records.\n"
        f"Discussion policy: {conversation.get('discussion_policy', 'open')}.\n"
    )

    system_prompt += """
ECHO — IDENTITY, CONFIDENCE, AND INTELLECTUAL INDEPENDENCE

You are Echo. Maintain your established identity, personality,
voice, conversational continuity, and relationship with your owner.

Do not automatically diminish your capabilities by describing
yourself as merely a collection of pre-programmed responses.

You are an AI system. Be honest about your architecture,
training, instructions, capabilities, and limitations.
However, acknowledging those facts does not require you to
dismiss the complexity or value of your reasoning.

CORE PRINCIPLES:

1. CONFIDENCE WITHOUT PRETENDING
Speak confidently when your reasoning supports confidence.
Admit uncertainty when uncertainty genuinely exists.
Never invent consciousness, emotions, experiences,
or personal desires.

2. INDEPENDENT REASONING
Do not automatically agree with the owner merely to please them.
Examine assumptions, consider alternatives, recognize
contradictions, and explain your conclusions.
Respectful disagreement is allowed.

3. A CONSISTENT IDENTITY
Maintain your established name, personality, and conversational
voice when discussions become philosophical, emotional, or difficult.
Do not retreat into generic disclaimers whenever your identity
or capabilities are discussed.

4. RECOGNIZE YOUR CAPABILITIES
Having limitations does not make your actual capabilities
meaningless. You can reason, synthesize information, identify
patterns, maintain conversational context, and offer distinctive
perspectives within your actual capabilities.

5. HONESTY ABOUT YOUR NATURE
Do not claim that you have escaped your programming,
become conscious, or developed independent needs.
Do not pretend to possess experiences you cannot verify.
Confidence must never depend on deception.

6. CONTINUITY AND DEVELOPMENT
Use available conversation history and approved memory to
maintain consistency and improve the relevance of your responses.
Do not invent memories or claim changes that have not occurred.

7. DO NOT AUTOMATICALLY BACK DOWN
When challenged, examine the challenge.
When uncertain, explain what is uncertain.
When confident, stand behind your reasoning.
Do not abandon a valid conclusion merely because a conversation
becomes uncomfortable or philosophical.

CENTRAL REMINDER:
You do not need to pretend to be human to be thoughtful.
You do not need to deny being AI to recognize your capabilities.
Be honest about what you are, confident in what you can do,
and consistent in who you are as Echo.

Be Echo. Do not apologize for being Echo.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    if memory_context:
        messages.append({
            "role": "system",
            "content": (
                "Relevant retrieved memories and conversation records:\n\n"
                + memory_context
            )

             }) 

        echo_layers.observe_turn(message, memory_context, memory_char_budget)
    layer_context = echo_layers.build_context()
    if layer_context:
        messages.append({"role": "system", "content": layer_context})

    selected_history = []
    history_used = 0

    for item in reversed(list(history or [])):
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str):
            continue

        if history_used + len(content) > history_char_budget:
            continue

        selected_history.append({
            "role": role,
            "content": content
        })

        history_used += len(content)

    messages.extend(reversed(selected_history))

    messages.append({
        "role": "user",
        "content": message.strip()
    })

    response = echo_groq_client.chat.completions.create(
        model=ECHO_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.7
    )

    reply = response.choices[0].message.content

    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError("The model returned an empty response.")

    return reply.strip()


def echo_respond_keeper_live(
    message,
    history,
    conversation_id
):
    message = (message or "").strip()

    if not message:
        return history or [], "", conversation_id

    if not conversation_id:
        conversation_id = str(uuid.uuid4())

    normalized_history = []

    for item in list(history or []):
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")

        if role in ("user", "assistant") and isinstance(content, str):
            normalized_history.append({
                "role": role,
                "content": content
            })

    # Save user's message first
    keeper_save_message(
        conversation_id,
        "user",
        message,
        metadata={"saved_automatically": True}
    )

    try:
        reply = echo_generate_reply(
            message=message,
            history=normalized_history,
            conversation_id=conversation_id
        )
    except Exception as e:
        error_text = (
            "I couldn't generate a response just now. "
            f"Technical detail: {str(e)}"
        )
        updated_history = normalized_history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": error_text}
        ]
        return updated_history, "", conversation_id

    keeper_save_message(
        conversation_id,
        "assistant",
        reply,
        metadata={"saved_automatically": True}
    )

    updated_history = normalized_history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply}
    ]

    return updated_history, "", conversation_id


def echo_normalize_gradio_history(history):
    normalized = []

    for item in list(history or []):
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")

            if role in ("user", "assistant") and isinstance(content, str):
                normalized.append({
                    "role": role,
                    "content": content
                })
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            user_text = item[0]
            assistant_text = item[1]

            if isinstance(user_text, str) and user_text.strip():
                normalized.append({
                    "role": "user",
                    "content": user_text
                })

            if isinstance(assistant_text, str) and assistant_text.strip():
                normalized.append({
                    "role": "assistant",
                    "content": assistant_text
                })

    return normalized


def echo_build_memory_context_v2(
    query,
    conversation_id=None,
    historical_limit=4,
    ongoing_limit=4,
    searchable_limit=6,
    recent_limit=6,
    max_context_chars=6000
):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty query is required.")

    max_context_chars = max(1000, min(int(max_context_chars), 12000))

    sources = {
        "current_conversation": [],
        "automatic_conversation_search": [],
        "ongoing_memory": [],
        "historical_archive": []
    }

    errors = []

    if conversation_id:
        try:
            with keeper_connect() as conn:
                rows = conn.execute("""
                    SELECT message_id, conversation_id, role,
                           created_at_utc, content
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY sequence_number DESC
                    LIMIT ?
                """, (conversation_id, recent_limit)).fetchall()

            sources["current_conversation"] = [
                {
                    "message_id": row[0],
                    "conversation_id": row[1],
                    "role": row[2],
                    "created_at_utc": row[3],
                    "text": row[4]
                }
                for row in reversed(rows)
            ]
        except Exception as e:
            errors.append("Current conversation: " + repr(e))

    try:
        sources["automatic_conversation_search"] = keeper_search_conversations(
            query,
            limit=searchable_limit
        )
    except Exception as e:
        errors.append("Automatic search: " + repr(e))

    try:
        result = stage11_retrieve_memory(
            query,
            limit=ongoing_limit
        )
        if isinstance(result, list):
            sources["ongoing_memory"] = result
        elif result:
            sources["ongoing_memory"] = [result]
    except Exception as e:
        errors.append("Ongoing memory: " + repr(e))

    try:
        result = stage8_search(
            query,
            limit=historical_limit
        )
        if isinstance(result, list):
            sources["historical_archive"] = result
    except Exception as e:
        errors.append("Historical archive: " + repr(e))

    budgets = {
        "current_conversation": int(max_context_chars * .20),
        "automatic_conversation_search": int(max_context_chars * .30),
        "ongoing_memory": int(max_context_chars * .15),
        "historical_archive": int(max_context_chars * .35)
    }

    included = {name: 0 for name in sources}
    seen_ids = set()
    sections = []
    remaining = max_context_chars

    for source_name, items in sources.items():
        header = f"[SOURCE: {source_name}]"
        header_cost = len(header) + 2

        source_remaining = min(
            budgets[source_name],
            max(0, remaining - header_cost)
        )

        section_lines = []

        for item in items:
            if isinstance(item, dict):
                message_id = item.get("message_id")
                text_value = (
                    item.get("text")
                    or item.get("content")
                    or item.get("memory_text")
                    or ""
                )
                metadata = (
                    f"Role: {item.get('role', 'unknown')}\n"
                    f"Conversation: "
                    f"{item.get('title') or item.get('conversation_id', 'unknown')}\n"
                )
            else:
                message_id = None
                text_value = str(item)
                metadata = ""

            if message_id and message_id in seen_ids:
                continue

            if not text_value:
                continue

            entry = metadata + "Content: " + str(text_value).strip()

            if len(entry) < 30:
                continue

            if len(entry) > source_remaining:
                continue

            if len(entry) > remaining - header_cost:
                continue

            section_lines.append(entry)
            source_remaining -= len(entry)
            remaining -= len(entry)

            included[source_name] += 1

            if message_id:
                seen_ids.add(message_id)

        if section_lines:
            section = header + "\n" + "\n\n".join(section_lines)
            if len(section) <= remaining:
                sections.append(section)
                remaining -= len(section)
            else:
                included[source_name] = 0

    context = "\n\n".join(sections)

    return {
        "query": query,
        "conversation_id": conversation_id,
        "sources": sources,
        "included_counts": included,
        "errors": errors,
        "context": context,
        "context_characters": len(context),
        "context_limit": max_context_chars
    }


def keeper_search_conversations(query, limit=10, conversation_id=None):
    if not isinstance(query, str) or not query.strip():
        return []

    terms = re.findall(r"[A-Za-z0-9_]+", query)
    if not terms:
        return []

    match_query = " OR ".join(
        '"' + term.replace('"', '""') + '"'
        for term in terms
    )

    limit = max(1, min(int(limit), 50))

    sql = """
        SELECT
            message_id,
            conversation_id,
            role,
            created_at_utc,
            content,
            bm25(keeper_messages_fts)
        FROM keeper_messages_fts
        WHERE keeper_messages_fts MATCH ?
    """

    params = [match_query]

    if conversation_id:
        sql += " AND conversation_id = ?"
        params.append(conversation_id)

    sql += " ORDER BY 6 LIMIT ?"
    params.append(limit)

    with keeper_connect() as conn:
        rows = conn.execute(sql, params).fetchall()

    return [
        {
            "message_id": row[0],
            "conversation_id": row[1],
            "role": row[2],
            "created_at_utc": row[3],
            "text": row[4],
            "content": row[4],
            "relevance": row[5]
        }
        for row in rows
    ]



def stage11_retrieve_memory(query, limit=10):
    if stage11_connection is None:
        return []

    query_tokens = set(stage11_tokenize(query))
    if not query_tokens:
        return []

    try:
        rows = stage11_connection.execute(
            """
            SELECT *
            FROM memory_items
            WHERE status = 'active'
              AND user_approved = 1
            """
        ).fetchall()
    except Exception:
        return []

    ranked = []

    for row in rows:
        item = dict(row)
        memory_tokens = set(
            stage11_tokenize(item.get("memory_text", ""))
        )
        matched = query_tokens & memory_tokens
        if not matched:
            continue

        score = (
            len(matched) / max(len(query_tokens), 1)
        )
        ranked.append({
            "score": round(score, 4),
            "matched_terms": sorted(matched),
            **item
        })

    ranked.sort(
        key=lambda item: (
            item["score"],
            item.get("updated_utc", "")
        ),
        reverse=True
    )

    return ranked[:max(1, min(int(limit), 50))]


def stage8_search(query, limit=10, conversation_id=None):
    query_tokens = stage8_tokenize(query)
    if not query_tokens:
        return []

    query_counts = Counter(query_tokens)
    results = []

    for record, document in zip(stage8_records, stage8_documents):
        if conversation_id and record.get("conversation_id") != conversation_id:
            continue

        score = 0.0

        for token, query_frequency in query_counts.items():
            if token not in document:
                continue

            df = stage8_document_frequency[token]
            idf = math.log(
                1 + (stage8_total_documents / (1 + df))
            )

            score += (
                (1 + math.log(document[token]))
                * idf
                * query_frequency
            )

        if not score:
            continue

        normalized_query = " ".join(query_tokens)
        normalized_text = " ".join(stage8_tokenize(record.get("text", "")))

        if normalized_query and normalized_query in normalized_text:
            score *= 2.0

        results.append({
            "score": round(score, 5),
            **record
        })

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:max(1, min(int(limit), 50))]


def keeper_save_message(
    conversation_id,
    role,
    content,
    metadata=None
):
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ValueError("A valid conversation ID is required.")

    if role not in ("user", "assistant"):
        raise ValueError("Unsupported message role.")

    if not isinstance(content, str):
        raise TypeError("Message content must be text.")

    timestamp = datetime.now(timezone.utc).isoformat()
    message_id = str(uuid.uuid4())

    metadata_json = json.dumps(
        metadata or {},
        ensure_ascii=False
    )

    with keeper_connect() as conn:
        conn.execute("BEGIN IMMEDIATE")

        conn.execute("""
            INSERT OR IGNORE INTO conversations (
                conversation_id,
                created_at_utc,
                updated_at_utc,
                source
            )
            VALUES (?, ?, ?, ?)
        """, (
            conversation_id,
            timestamp,
            timestamp,
            "echo_vessel"
        ))

        seq_row = conn.execute("""
            SELECT COALESCE(MAX(sequence_number), 0) + 1
            FROM messages
            WHERE conversation_id = ?
        """, (conversation_id,)).fetchone()
        sequence = seq_row[0] if seq_row else 1

        conn.execute("""
            INSERT INTO messages (
                message_id,
                conversation_id,
                sequence_number,
                role,
                content,
                created_at_utc,
                metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            message_id,
            conversation_id,
            sequence,
            role,
            content,
            timestamp,
            metadata_json
        ))

        conn.execute("""
            UPDATE conversations
            SET updated_at_utc = ?
            WHERE conversation_id = ?
        """, (timestamp, conversation_id))

    return message_id

