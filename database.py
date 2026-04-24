"""
NeuralPhysio — MongoDB async database layer
Uses Motor (async driver) so it plays nicely with Streamlit's async callbacks.

Usage
-----
from db import db_client
patients_db = db_client.patients
sessions_db = db_client.sessions
"""

from __future__ import annotations
import os
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING, IndexModel
from dotenv import load_dotenv

load_dotenv()

MONGO_URI   = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME     = os.getenv("DB_NAME",   "neurophysio")

# ─── singleton client ────────────────────────────────────────────────────────
_client: AsyncIOMotorClient | None = None

def get_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        _client = AsyncIOMotorClient(
            MONGO_URI,
            serverSelectionTimeoutMS=5_000,
            maxPoolSize=10,
        )
    return _client

def get_db() -> AsyncIOMotorDatabase:
    return get_client()[DB_NAME]

# convenience alias — import this in app.py
db_client = get_db()


# ─── index creation (run once at startup) ────────────────────────────────────

async def create_indexes() -> None:
    """
    Call this once at app startup (e.g. inside an asyncio.run() block or
    Streamlit's on_startup hook).  Safe to re-run — MongoDB skips existing indexes.
    """
    db = get_db()

    # patients
    await db.patients.create_indexes([
        IndexModel([("user_id",    ASCENDING)], unique=True),
        IndexModel([("doctor_id",  ASCENDING)]),
        IndexModel([("condition",  ASCENDING)]),
        IndexModel([("created_at", DESCENDING)]),
    ])

    # sessions
    await db.sessions.create_indexes([
        IndexModel([("patient_id",    ASCENDING)]),
        IndexModel([("session_date",  DESCENDING)]),
        IndexModel([("exercise",      ASCENDING)]),
        IndexModel([("patient_id",    ASCENDING),
                    ("session_date",  DESCENDING)]),   # compound: history queries
    ])

    # prescriptions (both collections share the same index pattern)
    for col_name in ("exercise_prescriptions", "medication_prescriptions"):
        await db[col_name].create_indexes([
            IndexModel([("patient_id", ASCENDING)]),
            IndexModel([("doctor_id",  ASCENDING)]),
            IndexModel([("is_active",  ASCENDING)]),
            IndexModel([("created_at", DESCENDING)]),
        ])

    # clinical notes
    await db.clinical_notes.create_indexes([
        IndexModel([("patient_id", ASCENDING)]),
        IndexModel([("doctor_id",  ASCENDING)]),
        IndexModel([("created_at", DESCENDING)]),
    ])

    # users
    await db.users.create_indexes([
        IndexModel([("username", ASCENDING)], unique=True),
        IndexModel([("role",     ASCENDING)]),
    ])

    print("[DB] Indexes created / verified.")
