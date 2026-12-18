from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, Query

IDENTITY_ID = os.environ.get("ECHO_IDENTITY_ID", "ECHO")
DATA_DIR = Path(os.environ.get("ECHO_ADAPTIVE_DATA_DIR", "data"))
KEEPER_DATABASE = os.environ.get("KEEPER_DATABASE", "echo_keeper_snapshot.sqlite")
MAX_CHARS = int(os.environ.get("ECHO_LAYER_CONTEXT_CHARS", "2500"))

_HERE = Path(__file__).resolve().parent
for _folder in (
    "echo_adaptive_experience_sensory",
    "echo_adaptive_experience_state_affect_environment",
):
    _candidate = _HERE / _folder
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

_sensory: Any = None
_state: Any = None
_affect: Any = None
_environment: Any = None
_reflection: Any = None
_autonomy_gate: Any = None

_loaded = False
_load_errors: dict[str, str] = {}
_autonomy_running = False
_last_activity: dict[str, float] = {}


def _clip(text: Any, limit: int = 240) -> str:
    cleaned = " ".join(str(text).split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"


def _keeper_rows(query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    db_path = Path(KEEPER_DATABASE)
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        return conn.execute(query, params).fetchall()
    except Exception:
        return []
    finally:
        conn.close()


def _load() -> None:
    """Load each package once. Missing or broken packages stay None and are never reported active."""
    global _loaded, _sensory, _state, _affect, _environment, _reflection, _autonomy_gate
    if _loaded:
        return
    _loaded = True

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    adaptive_db = str(DATA_DIR / "echo_adaptive.sqlite3")
    sensory_db = str(DATA_DIR / "echo_sensory.sqlite3")
    reflection_db = str(DATA_DIR / "reflection_autonomy.sqlite")

    if _sensory is None and "sensory" not in _load_errors:
        try:
            from sensory import SensoryEngine  # type: ignore

            _sensory = SensoryEngine(sensory_db)
        except Exception as exc:
            _load_errors["sensory"] = repr(exc)

    if _state is None and "state" not in _load_errors:
        try:
            from internal_state import InternalStateEngine, StateHistory  # type: ignore

            _state = InternalStateEngine(StateHistory(adaptive_db))
        except Exception as exc:
            _load_errors["state"] = repr(exc)

    if _affect is None and "affect" not in _load_errors:
        try:
            from affective import AffectiveEngine  # type: ignore

            _affect = AffectiveEngine(adaptive_db)
        except Exception as exc:
            _load_errors["affect"] = repr(exc)

    if _environment is None and "environment" not in _load_errors:
        try:
            from environment import EnvironmentEngine  # type: ignore

            _environment = EnvironmentEngine(adaptive_db)
        except Exception as exc:
            _load_errors["environment"] = repr(exc)

    if (_reflection is None or _autonomy_gate is None) and "reflection_autonomy" not in _load_errors:
        try:
            import echo_reflection_autonomy.models as _models  # type: ignore
            from echo_reflection_autonomy import AutonomyEngine, ReflectionEngine  # type: ignore

            try:
                _reflection = ReflectionEngine(database_path=reflection_db)
            except TypeError:
                _models.DATABASE_PATH = reflection_db
                _reflection = ReflectionEngine()

            try:
                _autonomy_gate = AutonomyEngine(database_path=reflection_db)
            except TypeError:
                _models.DATABASE_PATH = reflection_db
                _autonomy_gate = AutonomyEngine()
        except Exception as exc:
            _load_errors["reflection_autonomy"] = repr(exc)


def mark_autonomy_running() -> None:
    """Call once after the autonomy background loop task starts."""
    global _autonomy_running
    _autonomy_running = True


def _read_sensory(identity_id: str) -> str:
    if _sensory is None:
        return ""
    lines = []
    for ev in _sensory.current_context(identity_id, limit=6):
        source = ev.get("source", "unknown")
        kind = "simulated" if source == "simulated" else source
        lines.append(
            f"- {str(ev.get('timestamp', ''))[:16]} {ev.get('channel', 'unknown')} "
            f"({kind}): {_clip(json.dumps(ev.get('content', {})))}"
        )
    return "\n".join(lines)


def _read_state(identity_id: str) -> str:
    if _state is None or not _state.get_history(identity_id, limit=1):
        return ""
    values = _state.get_current_state(identity_id) or {}
    return ", ".join(f"{k}={float(v):.2f}" for k, v in values.items())


def _read_affect(identity_id: str) -> str:
    if _affect is None or not _affect.get_history(identity_id, limit=1):
        return ""
    current = _affect.get_current(identity_id) or {}
    values = current.get("current_state") or {}
    return ", ".join(f"{k}={float(v):.2f}" for k, v in values.items())


def _read_environment(identity_id: str) -> str:
    if _environment is None:
        return ""
    env = _environment.get_environment(identity_id) or {}
    objects = env.get("objects") or []
    events = env.get("recent_events") or []
    lines = [
        f"- object: {o.get('name')} ({o.get('object_type')}) in {o.get('location')}, "
        f"{_clip(json.dumps(o.get('properties', {})), 120)}"
        for o in objects[:8]
    ]
    lines += [
        f"- {str(e.get('timestamp', ''))[:16]} {_clip(e.get('description', ''), 160)}"
        for e in events[:5]
    ]
    return "\n".join(lines)


def _read_reflection(identity_id: str) -> str:
    lines = []
    if _reflection is not None:
        for r in _reflection.get_recent_reflections(identity_id, limit=3):
            lines.append(
                f"- {str(r.get('created_at_utc', ''))[:16]}: "
                f"{_clip(r.get('reflection_text', ''), 400)}"
            )
    for row in _keeper_rows(
        "SELECT content, created_at_utc FROM echo_journal_entries "
        "WHERE identity_id=? ORDER BY created_at_utc DESC LIMIT 2",
        (identity_id,),
    ):
        lines.append(
            f"- {str(row['created_at_utc'])[:16]} (journal): {_clip(row['content'], 400)}"
        )
    return "\n".join(lines)


def _read_autonomy(identity_id: str) -> str:
    if not _autonomy_running:
        return ""
    lines = ["Autonomous loop is running; journal and initiation records are gated."]
    for row in _keeper_rows(
        "SELECT content, created_at_utc FROM echo_initiated_messages "
        "ORDER BY created_at_utc DESC LIMIT 3"
    ):
        lines.append(
            f"- {str(row['created_at_utc'])[:16]} initiation: {_clip(row['content'], 300)}"
        )
    return "\n".join(lines)


_LAYERS = (
    (
        "sensory",
        "Recent sensory inputs (entries marked simulated are not real-world observations)",
        _read_sensory,
    ),
    ("state", "Internal-state indicators, 0 to 1 (computed values)", _read_state),
    ("affect", "Affective-model indicators (computed values)", _read_affect),
    ("environment", "Your persistent environment", _read_environment),
    ("reflection", "Your own recent reflections", _read_reflection),
    ("autonomy", "Autonomous activity", _read_autonomy),
)


def _read_all(identity_id: str = IDENTITY_ID) -> list[tuple[str, str, str, Optional[str]]]:
    _load()
    results: list[tuple[str, str, str, Optional[str]]] = []
    for name, title, reader in _LAYERS:
        try:
            text = reader(identity_id)
            err = None
        except Exception as exc:
            text = ""
            err = repr(exc)
        if text.strip():
            _last_activity[name] = time.time()
        results.append((name, title, text, err))
    return results


def active_layers(identity_id: str = IDENTITY_ID) -> list[str]:
    """Only layers with real, non-empty data right now."""
    return [name for name, _title, text, _err in _read_all(identity_id) if text.strip()]


def build_context(identity_id: str = IDENTITY_ID) -> str:
    """Prompt context built strictly from populated layers, or '' if none have records."""
    populated = [
        (name, title, text)
        for name, title, text, _err in _read_all(identity_id)
        if text.strip()
    ]
    if not populated:
        return ""
    budget = max(200, MAX_CHARS // len(populated))
    parts = [
        "Current readings from your connected systems. These are records and computed "
        "indicators; describe them as that, and do not add details that are not listed."
    ]
    for _name, title, text in populated:
        parts.append(f"{title}:\n{text[:budget]}")
    return "\n\n".join(parts)


def observe_turn(
    message: str,
    memory_context: str,
    memory_char_budget: int,
    identity_id: str = IDENTITY_ID,
) -> None:
    """Record measurable turn telemetry into state and affect engines if present."""
    _load()
    retrieved = len(memory_context or "")
    if _state is not None:
        try:
            _state.update_state(
                identity_id,
                {
                    "memory_retrieval_activity": min(1.0, retrieved / max(1, memory_char_budget)),
                    "processing_workload": min(1.0, len(message or "") / 16000),
                },
                calculation_method="message_measurements",
                reason="Measured from the incoming message and retrieved memory size.",
            )
            _last_activity["state"] = time.time()
        except Exception:
            pass
    if _affect is not None:
        try:
            _affect.update(
                identity_id,
                event_type="familiar_interaction" if retrieved else "novel_input",
            )
            _last_activity["affect"] = time.time()
        except Exception:
            pass


def before_message(identity_id: str, text: str) -> str:
    """Hook for main API before generating a reply."""
    ident = (identity_id or IDENTITY_ID).strip() or IDENTITY_ID
    observe_turn(text or "", "", 1, identity_id=ident)
    return build_context(ident)


def after_reply(identity_id: str, reply: str) -> None:
    """Hook for main API after generating a reply."""
    ident = (identity_id or IDENTITY_ID).strip() or IDENTITY_ID
    _load()
    if _sensory is not None:
        try:
            _sensory.record_event(
                identity_id=ident,
                channel="interaction_feedback",
                source="api_reply",
                content={"reply_length": len(reply or "")},
            )
            _last_activity["sensory"] = time.time()
        except Exception:
            pass


def get_layer_status(identity_id: str = IDENTITY_ID) -> dict[str, Any]:
    """Truthful capability and activity report."""
    ident = (identity_id or IDENTITY_ID).strip() or IDENTITY_ID
    readings = {name: (text, err) for name, _title, text, err in _read_all(ident)}

    engines = {
        "sensory": _sensory,
        "state": _state,
        "affect": _affect,
        "environment": _environment,
        "reflection": _reflection,
        "autonomy": _autonomy_gate if _autonomy_gate is not None else _autonomy_running,
    }

    subsystems: dict[str, Any] = {}
    for name, _title, _reader in _LAYERS:
        text, err = readings.get(name, ("", None))
        engine = engines.get(name)
        subsystems[name] = {
            "initialized": engine is not None and err is None,
            "has_data": bool(text.strip()),
            "last_activity": _last_activity.get(name),
            "error": err,
        }

    gate_status: Optional[dict[str, Any]] = None
    if _autonomy_gate is not None and hasattr(_autonomy_gate, "get_status"):
        try:
            gate_status = _autonomy_gate.get_status(ident)
        except Exception as exc:
            gate_status = {"error": repr(exc)}

    return {
        "identity": ident,
        "data_dir": str(DATA_DIR),
        "active_layers": [k for k, v in subsystems.items() if v["has_data"]],
        "autonomy_loop_running": _autonomy_running,
        "autonomy_gate": gate_status,
        "load_errors": dict(_load_errors),
        "subsystems": subsystems,
        "data_notice": (
            "Only populated, non-erroring subsystems appear in active_layers. "
            "Simulated entries and computed indicators are not physical sensors or feelings."
        ),
    }


def load_errors() -> dict[str, str]:
    _load()
    return dict(_load_errors)


def make_router(auth_dependency: Callable[..., Any]) -> APIRouter:
    router = APIRouter(prefix="/api/echo/layers", tags=["Echo Experience Layers"])

    @router.get("")
    def list_layers(
        identity: str = Query(default=IDENTITY_ID),
        _: Any = Depends(auth_dependency),
    ) -> dict[str, Any]:
        return get_layer_status(identity)

    @router.get("/context")
    def current_context(
        identity: str = Query(default=IDENTITY_ID),
        _: Any = Depends(auth_dependency),
    ) -> dict[str, Any]:
        ident = (identity or IDENTITY_ID).strip() or IDENTITY_ID
        return {
            "identity": ident,
            "active_layers": active_layers(ident),
            "context": build_context(ident),
        }

    return router
