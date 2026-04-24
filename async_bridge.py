"""
NeuralPhysio — async bridge + auth utilities

Streamlit runs synchronously, but Motor is async.
run_async() bridges the gap cleanly — no nest_asyncio hacks required.

Usage in app.py
---------------
from async_bridge import run_async
from repositories import sessions_repo

# Save a session (replaces writing to st.session_state / Excel)
run_async(sessions_repo.save(session_log_obj))

# Load history
history = run_async(sessions_repo.get_history(patient_id, limit=20))
"""

from __future__ import annotations
import asyncio
import bcrypt
from typing import Coroutine, TypeVar

T = TypeVar("T")

# ─── async bridge ────────────────────────────────────────────────────────────

def run_async(coro: Coroutine[None, None, T]) -> T:
    """
    Run a Motor coroutine from synchronous Streamlit code.
    Creates a new event loop if none exists (works in all Streamlit versions).
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Streamlit ≥ 1.18 runs its own loop — use a new thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ─── auth helpers ────────────────────────────────────────────────────────────

def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()

def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())


# ─── startup initialiser ─────────────────────────────────────────────────────

def init_db() -> None:
    """
    Call once at the top of app.py (outside any tab):

        from async_bridge import init_db
        init_db()

    Creates all MongoDB indexes on first run. Safe to call on every reload
    because MongoDB no-ops on already-existing indexes.
    """
    from database import create_indexes
    run_async(create_indexes())
