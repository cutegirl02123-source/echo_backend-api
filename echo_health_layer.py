# ============================================================
# Echo Health Check – reports only layers actually used
# in the /api/echo/message path
# ============================================================

from datetime import datetime, timezone
from typing import List

# ------------------------------------------------------------
# Layer tracking (shared state)
# ------------------------------------------------------------
_ACTIVE_LAYERS = {
    "sensory": False,
    "state": False,
    "affect": False,
    "environment": False,
    "reflection": False,
    "autonomy": False,
}

def mark_layer_used(layer_name: str) -> None:
    """Call this inside the message handler when a layer is actually used."""
    if layer_name in _ACTIVE_LAYERS:
        _ACTIVE_LAYERS[layer_name] = True

def get_active_layers() -> List[str]:
    """Return only the layers that were used."""
    return [name for name, used in _ACTIVE_LAYERS.items() if used]

def reset_active_layers() -> None:
    """Reset at the start of each message (optional but cleaner)."""
    for key in _ACTIVE_LAYERS:
        _ACTIVE_LAYERS[key] = False


# ------------------------------------------------------------
# Health endpoint
# ------------------------------------------------------------
# FastAPI example (adjust if you use Flask or another framework)

from fastapi import APIRouter   # or from flask import ...

router = APIRouter()

@router.get("/api/echo/health")
def echo_health():
    return {
        "status": "ok",
        "active_layers": get_active_layers(),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
