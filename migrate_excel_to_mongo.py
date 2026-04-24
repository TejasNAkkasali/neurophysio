"""
NeuralPhysio — one-time migration script
Reads physio_report.xlsx (existing data) and seeds MongoDB.

Run once from your terminal:
    python migrate_excel_to_mongo.py

Safe to re-run — skips rows that are already in the DB
(checks session_date + patient_id uniqueness).
"""

import asyncio
import pandas as pd
from datetime import datetime
from database import create_indexes, get_db
from models import Patient, SessionLog
from repositories import patients_repo, sessions_repo


async def migrate():
    print("Connecting to MongoDB …")
    await create_indexes()

    try:
        df = pd.read_excel("physio_report.xlsx")
    except FileNotFoundError:
        print("physio_report.xlsx not found — nothing to migrate.")
        return

    print(f"Found {len(df)} rows in Excel. Migrating …")

    migrated_sessions = 0
    migrated_patients = 0

    for _, row in df.iterrows():
        name      = str(row.get("Patient", "Unknown"))
        age       = int(row.get("Age", 0))
        condition = str(row.get("Injury", ""))

        # ── upsert patient ───────────────────────────────────────────────────
        existing = await patients_repo.col.find_one({"full_name": name})
        if existing:
            patient_id = str(existing["_id"])
        else:
            patient = Patient(
                full_name=name,
                age=age,
                condition=condition,
                user_id=name,
            )
            await patients_repo.create(patient)
            patient_id = patient.id
            migrated_patients += 1
            print(f"  Created patient: {name}")

        # ── parse date ───────────────────────────────────────────────────────
        raw_date = row.get("Date", "")
        try:
            session_date = datetime.strptime(str(raw_date), "%Y-%m-%d %H:%M:%S")
        except (ValueError, TypeError):
            session_date = datetime.utcnow()

        # ── skip duplicate sessions ──────────────────────────────────────────
        dupe = await sessions_repo.col.find_one({
            "patient_id":   patient_id,
            "session_date": session_date,
        })
        if dupe:
            continue

        # ── map prediction field ─────────────────────────────────────────────
        raw_pred = str(row.get("ML_Prediction", "unknown")).lower()
        prediction = raw_pred if raw_pred in ("correct", "incorrect") else "unknown"

        session = SessionLog(
            patient_id        = patient_id,
            exercise          = str(row.get("Exercise", "")),
            target_reps       = int(row.get("Target",    0)),
            completed_reps    = int(row.get("Completed", 0)),
            correct_reps      = int(row.get("Correct_Reps",   0)),
            incorrect_reps    = int(row.get("Incorrect_Reps", 0)),
            avg_posture_score = float(row.get("Avg_Posture_Score", 0)),
            ml_prediction     = prediction,
            confidence        = float(row.get("Confidence", 0)),
            session_date      = session_date,
        )
        await sessions_repo.save(session)
        migrated_sessions += 1

    print(f"\nDone — {migrated_patients} new patients, {migrated_sessions} sessions migrated.")


if __name__ == "__main__":
    asyncio.run(migrate())
