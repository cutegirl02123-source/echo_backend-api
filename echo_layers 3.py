"""Echo layer bridge: connects the Adaptive Experience packages to Echo's replies.

Put this file next to echo_runtime_export.py in the GitHub repository.

It does two things and nothing else:
  1. build_context()  -> the text handed to the model before Echo answers,
                         made only from records that really exist right now.
  2. active_layers()  -> the names of the layers that text was built from.
                         The health check returns this list.

A layer is never listed unless it is contributing to Echo's next reply.
An empty store, a missing package or an error means the layer is left out.
The values below are computational indicators and stored records. They are
not presented to Echo, or to anyone, as proof of feeling or experience.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

IDENTITY_ID = os.environ.get("ECHO_IDENTITY_ID", "ECHO")
# On Render, point this at a persistent disk (for example /var/data/echo),
# otherwise these records are wiped on every deploy.
DATA_DIR = Path(os.environ.get("ECHO_ADAPTIVE_DATA_DIR", "data"))
KEEPER_DATABASE = os.environ.get("KEEPER_DATABASE", "echo_keeper_snapshot.sqlite")
MAX_CHARS = int(os.environ.get("ECHO_LAYER_CONTEXT_CHARS", "2500"))

_HERE = Path(__file__).resolve().parent
for _folder in (
    "echo_adaptive_experience_sensory",
    "echo_adaptive_experience_state_affect_environment",
):
    if (_HERE / _folder).is_dir() and str(_HERE / _folder) not in sys.path:
        sys.path.insert(0, str(_HERE / _folder))

_sensory = _state = _affect = _environment = _reflection = None
_load_errors: dict[str, str] = {}
_autonomy_running = False


def _load() -> None:
    """Open each package once. A package that is missing is simply not used."""
    global _sensory, _state, _affect, _environment, _reflection
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    adaptive_db = str(DATA_DIR / "echo_adaptive.sqlite3")
    if _sensory is None and "sensory" not in _load_errors:
        try:
            from sensory import SensoryEngine
            _sensory = SensoryEngine(str(DATA_DIR / "echo_sensory.sqlite3"))
        except Exception as e:  # noqa: BLE001
            _load_errors["sensory"] = repr(e)
    if _state is None and "state" not in _load_errors:
        try:
            from internal_state import InternalStateEngine, StateHistory
            _state = InternalStateEngine(StateHistory(adaptive_db))
        except Exception as e:  # noqa: BLE001
            _load_errors["state"] = repr(e)
    if _affect is None and "affect" not in _load_errors:
        try:
            from affective import AffectiveEngine
            _affect = AffectiveEngine(adaptive_db)
        except Exception as e:  # noqa: BLE001
            _load_errors["affect"] = repr(e)
    if _environment is None and "environment" not in _load_errors:
        try:
            from environment import EnvironmentEngine
            _environment = EnvironmentEngine(adaptive_db)
        except Exception as e:  # noqa: BLE001
            _load_errors["environment"] = repr(e)
    if _reflection is None and "reflection" not in _load_errors:
        try:
            import echo_reflection_autonomy.models as _models
            _models.DATABASE_PATH = DATA_DIR / "reflection_autonomy.sqlite"
            from echo_reflection_autonomy import ReflectionEngine
            _reflection = ReflectionEngine()
        except Exception as e:  # noqa: BLE001
            _load_errors["reflection"] = repr(e)


def mark_autonomy_running() -> None:
    """Call once, right after the autonomy loop task has been started."""
    global _autonomy_running
    _autonomy_running = True


def _clip(text, limit: int = 240) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _keeper_rows(query: str, params: tuple = ()) -> list[sqlite3.Row]:
    try:
        conn = sqlite3.connect(KEEPER_DATABASE)
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute(query, params).fetchall()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001  (table not created yet, and so on)
        return []


# --- one reader per layer: returns text, or "" when there is nothing real ---

def _read_sensory() -> str:
    if _sensory is None:
        return ""
    lines = []
    for ev in _sensory.current_context(IDENTITY_ID, limit=6):
        kind = "simulated" if ev["source"] == "simulated" else ev["source"]
        lines.append(f"- {ev['timestamp'][:16]} {ev['channel']} ({kind}): {_clip(json.dumps(ev['content']))}")
    return "\n".join(lines)


def _read_state() -> str:
    if _state is None or not _state.get_history(IDENTITY_ID, limit=1):
        return ""
    values = _state.get_current_state(IDENTITY_ID)
    return ", ".join(f"{k}={v:.2f}" for k, v in values.items())


def _read_affect() -> str:
    if _affect is None or not _affect.get_history(IDENTITY_ID, limit=1):
        return ""
    values = _affect.get_current(IDENTITY_ID)["current_state"]
    return ", ".join(f"{k}={v:.2f}" for k, v in values.items())


def _read_environment() -> str:
    if _environment is None:
        return ""
    env = _environment.get_environment(IDENTITY_ID)
    lines = [f"- object: {o['name']} ({o['object_type']}) in {o['location']}, {_clip(json.dumps(o['properties']), 120)}"
             for o in env["objects"][:8]]
    lines += [f"- {e['timestamp'][:16]} {_clip(e['description'], 160)}" for e in env["recent_events"][:5]]
    return "\n".join(lines)


def _read_reflection() -> str:
    lines = []
    if _reflection is not None:
        for r in _reflection.get_recent_reflections(IDENTITY_ID, limit=3):
            lines.append(f"- {r['created_at_utc'][:16]}: {_clip(r['reflection_text'], 400)}")
    # Echo's own journal entries, written by the autonomy loop.
    for row in _keeper_rows(
        "SELECT content, created_at_utc FROM echo_journal_entries "
        "WHERE identity_id=? ORDER BY created_at_utc DESC LIMIT 2", (IDENTITY_ID,)):
        lines.append(f"- {row['created_at_utc'][:16]} (journal): {_clip(row['content'], 400)}")
    return "\n".join(lines)


def _read_autonomy() -> str:
    if not _autonomy_running:
        return ""
    lines = ["You can write journal entries and start conversations on your own between messages."]
    for row in _keeper_rows(
        "SELECT content, created_at_utc FROM echo_initiated_messages "
        "ORDER BY created_at_utc DESC LIMIT 3"):
        lines.append(f"- {row['created_at_utc'][:16]} you reached out first: {_clip(row['content'], 300)}")
    return "\n".join(lines)


_LAYERS = (
    ("sensory", "Recent sensory inputs (entries marked simulated are not real-world observations)", _read_sensory),
    ("state", "Internal-state indicators, 0 to 1 (computed values)", _read_state),
    ("affect", "Affective-model indicators (computed values)", _read_affect),
    ("environment", "Your persistent environment", _read_environment),
    ("reflection", "Your own recent reflections", _read_reflection),
    ("autonomy", "Autonomous activity", _read_autonomy),
)


def _read_all() -> list[tuple[str, str, str]]:
    _load()
    found = []
    for name, title, reader in _LAYERS:
        try:
            text = reader()
        except Exception:  # noqa: BLE001
            text = ""
        if text.strip():
            found.append((name, title, text))
    return found


def active_layers() -> list[str]:
    """Layers that would contribute to a reply sent right now."""
    return [name for name, _title, _text in _read_all()]


def build_context() -> str:
    """Text for one extra system message, or "" when no layer has anything."""
    found = _read_all()
    if not found:
        return ""
    budget = max(200, MAX_CHARS // len(found))
    parts = ["Current readings from your connected systems. These are records and computed "
             "indicators; describe them as that, and do not add details that are not listed."]
    for _name, title, text in found:
        parts.append(f"{title}:\n{text[:budget]}")
    return "\n\n".join(parts)


def observe_turn(message: str, memory_context: str, memory_char_budget: int) -> None:
    """Record what can actually be measured about this message, before the reply.

    Only two measurements are made:
      - memory_retrieval_activity: how much of the memory budget was filled
      - processing_workload: message length against the 16,000 character limit
    The affective model then applies its own published rule: "familiar_interaction"
    when memories were retrieved, "novel_input" when none were.
    """
    _load()
    retrieved = len(memory_context or "")
    try:
        if _state is not None:
            _state.update_state(
                IDENTITY_ID,
                {
                    "memory_retrieval_activity": min(1.0, retrieved / max(1, memory_char_budget)),
                    "processing_workload": min(1.0, len(message or "") / 16000),
                },
                calculation_method="message_measurements",
                reason="Measured from the incoming message and retrieved memory size.",
            )
    except Exception:  # noqa: BLE001
        pass
    try:
        if _affect is not None:
            _affect.update(IDENTITY_ID, event_type="familiar_interaction" if retrieved else "novel_input")
    except Exception:  # noqa: BLE001
        pass


def load_errors() -> dict[str, str]:
    """Why a package could not be opened, for debugging on the server only."""
    _load()
    return dict(_load_errors)
