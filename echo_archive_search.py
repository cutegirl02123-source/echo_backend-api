"""
ECHO ARCHIVE SEARCH
===================
Indexes and searches:
- conversations_pt1_of_3.json
- conversations_pt2_of_3.json
- conversations_pt3_of_3.json

Supports both OpenAI chat export structures and list-of-messages formats.
"""

import os
import re
import json
import math
import logging
from pathlib import Path
from typing import List, Dict, Any

logger = logging.getLogger("echo.archives")

ARCHIVE_FILES = [
    "conversations_pt1_of_3.json",
    "conversations_pt2_of_3.json",
    "conversations_pt3_of_3.json",
]

_PARSED_MESSAGES: List[Dict[str, Any]] = []
_INDEX_BUILT = False


def _extract_text_from_node(node: Any) -> str:
    """Helper to extract text from nested OpenAI export message nodes."""
    if not isinstance(node, dict):
        return ""
    content = node.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        parts = content.get("parts")
        if isinstance(parts, list):
            return " ".join(str(p) for p in parts if p)
        text = content.get("text")
        if isinstance(text, str):
            return text
    return ""


def load_archives():
    global _PARSED_MESSAGES, _INDEX_BUILT
    if _INDEX_BUILT:
        return

    all_messages = []

    for fname in ARCHIVE_FILES:
        # Check both local folder and data folder if present
        paths_to_try = [Path(fname), Path("data") / fname, Path("/var/data") / fname]
        file_path = next((p for p in paths_to_try if p.exists()), None)

        if not file_path:
            logger.warning(f"Archive file not found: {fname}")
            continue

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            count = 0
            # Format A: Standard OpenAI conversations.json (list of conversations with mapping)
            if isinstance(data, list):
                for item in data:
                    title = item.get("title", "Conversation") if isinstance(item, dict) else ""
                    # If item has 'mapping' (OpenAI export)
                    if isinstance(item, dict) and "mapping" in item:
                        mapping = item.get("mapping", {})
                        for node_id, node_data in mapping.items():
                            msg = node_data.get("message")
                            if msg:
                                role = msg.get("author", {}).get("role", "unknown")
                                text = _extract_text_from_node(msg)
                                if text and text.strip():
                                    all_messages.append({
                                        "title": title,
                                        "role": role,
                                        "text": text.strip(),
                                        "source": fname,
                                        "searchable": (title + " " + text).lower()
                                    })
                                    count += 1
                    # Format B: Flat list of messages with role/content
                    elif isinstance(item, dict):
                        role = item.get("role", "unknown")
                        text = item.get("content") or item.get("text") or ""
                        if text:
                            all_messages.append({
                                "title": title,
                                "role": str(role),
                                "text": str(text).strip(),
                                "source": fname,
                                "searchable": (str(title) + " " + str(text)).lower()
                            })
                            count += 1

            logger.info(f"Loaded {count} messages from {fname}")

        except Exception as e:
            logger.error(f"Error reading {fname}: {e}")

    _PARSED_MESSAGES = all_messages
    _INDEX_BUILT = True
    logger.info(f"Total archive messages indexed: {len(_PARSED_MESSAGES)}")


def search_archives(query: str, limit: int = 6) -> List[Dict[str, Any]]:
    """Searches across all 3 conversation files using keyword ranking."""
    if not _INDEX_BUILT:
        load_archives()

    if not _PARSED_MESSAGES:
        return []

    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", str(query or "")) if len(t) > 2]
    if not terms:
        return []

    results = []
    for msg in _PARSED_MESSAGES:
        searchable = msg["searchable"]
        score = 0
        for term in terms:
            count = searchable.count(term)
            if count:
                score += 1 + math.log(1 + count)

        if score > 0:
            results.append({
                "title": msg["title"],
                "role": msg["role"],
                "text": msg["text"],
                "source": msg["source"],
                "score": score
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:limit]
