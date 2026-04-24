"""
NeuralPhysio — repository layer (CRUD + queries)
Each collection gets its own class so app.py never touches raw Motor calls.
"""

from __future__ import annotations
from datetime import datetime
from typing import Optional
from bson import ObjectId

from database import get_db
from models import (
    Patient, SessionLog, ExercisePrescription,
    MedicationPrescription, ClinicalNote, User,
)


# ─── helpers ────────────────────────────────────────────────────────────────

def _dump(model) -> dict:
    """Pydantic → dict, ready for MongoDB insert."""
    d = model.model_dump()
    d["_id"] = d.pop("id")          # use our UUID as _id so lookups are cheap
    return d

def _load(doc: dict | None, model_cls):
    """MongoDB doc → Pydantic model (None-safe)."""
    if doc is None:
        return None
    doc["id"] = str(doc.pop("_id"))
    return model_cls(**doc)


# ─── PATIENT REPOSITORY ──────────────────────────────────────────────────────

class PatientRepo:

    @property
    def col(self):
        return get_db().patients

    # ── write ────────────────────────────────────────────────────────────────

    async def create(self, patient: Patient) -> Patient:
        await self.col.insert_one(_dump(patient))
        return patient

    async def update_condition(self, patient_id: str, condition: str) -> None:
        await self.col.update_one(
            {"_id": patient_id},
            {"$set": {"condition": condition, "updated_at": datetime.utcnow()}},
        )

    async def assign_doctor(self, patient_id: str, doctor_id: str) -> None:
        await self.col.update_one(
            {"_id": patient_id},
            {"$set": {"doctor_id": doctor_id, "updated_at": datetime.utcnow()}},
        )

    # ── read ─────────────────────────────────────────────────────────────────

    async def get_by_id(self, patient_id: str) -> Optional[Patient]:
        doc = await self.col.find_one({"_id": patient_id})
        return _load(doc, Patient)

    async def get_by_user(self, user_id: str) -> Optional[Patient]:
        doc = await self.col.find_one({"user_id": user_id})
        return _load(doc, Patient)

    async def list_by_doctor(self, doctor_id: str) -> list[Patient]:
        cursor = self.col.find({"doctor_id": doctor_id}).sort("full_name", 1)
        return [_load(d, Patient) async for d in cursor]

    async def list_all(self) -> list[Patient]:
        cursor = self.col.find().sort("created_at", -1)
        return [_load(d, Patient) async for d in cursor]


# ─── SESSION REPOSITORY ──────────────────────────────────────────────────────

class SessionRepo:

    @property
    def col(self):
        return get_db().sessions

    # ── write ────────────────────────────────────────────────────────────────

    async def save(self, session: SessionLog) -> SessionLog:
        await self.col.insert_one(_dump(session))
        return session

    # ── read ─────────────────────────────────────────────────────────────────

    async def get_history(
        self,
        patient_id: str,
        limit: int = 50,
    ) -> list[SessionLog]:
        cursor = (
            self.col
            .find({"patient_id": patient_id})
            .sort("session_date", -1)
            .limit(limit)
        )
        return [_load(d, SessionLog) async for d in cursor]

    async def get_last_n(self, patient_id: str, n: int = 5) -> list[SessionLog]:
        """Used by the AI progression engine."""
        cursor = (
            self.col
            .find({"patient_id": patient_id})
            .sort("session_date", -1)
            .limit(n)
        )
        return [_load(d, SessionLog) async for d in cursor]

    # ── analytics ────────────────────────────────────────────────────────────

    async def adherence_summary(self, patient_id: str) -> dict:
        """
        Returns:
          total_sessions, avg_posture, completed_reps,
          target_reps, adherence_pct
        """
        pipeline = [
            {"$match": {"patient_id": patient_id}},
            {"$group": {
                "_id":             "$patient_id",
                "total_sessions":  {"$sum": 1},
                "avg_posture":     {"$avg": "$avg_posture_score"},
                "completed_reps":  {"$sum": "$completed_reps"},
                "target_reps":     {"$sum": "$target_reps"},
            }},
            {"$addFields": {
                "adherence_pct": {
                    "$cond": [
                        {"$gt": ["$target_reps", 0]},
                        {"$multiply": [
                            {"$divide": ["$completed_reps", "$target_reps"]},
                            100
                        ]},
                        0
                    ]
                }
            }},
        ]
        cursor = self.col.aggregate(pipeline)
        results = [r async for r in cursor]
        if results:
            r = results[0]
            r.pop("_id", None)
            return r
        return {
            "total_sessions": 0,
            "avg_posture": 0.0,
            "completed_reps": 0,
            "target_reps": 0,
            "adherence_pct": 0.0,
        }

    async def clinic_overview(self) -> list[dict]:
        """Aggregated summary for every patient — doctor dashboard."""
        pipeline = [
            {"$group": {
                "_id":            "$patient_id",
                "total_sessions": {"$sum": 1},
                "avg_posture":    {"$avg": "$avg_posture_score"},
                "last_session":   {"$max": "$session_date"},
            }},
            {"$sort": {"last_session": -1}},
        ]
        cursor = self.col.aggregate(pipeline)
        return [r async for r in cursor]


# ─── PRESCRIPTION REPOSITORIES ───────────────────────────────────────────────

class ExercisePrescriptionRepo:

    @property
    def col(self):
        return get_db().exercise_prescriptions

    async def create(self, rx: ExercisePrescription) -> ExercisePrescription:
        await self.col.insert_one(_dump(rx))
        return rx

    async def deactivate(self, rx_id: str) -> None:
        await self.col.update_one({"_id": rx_id}, {"$set": {"is_active": False}})

    async def list_active(self, patient_id: str) -> list[ExercisePrescription]:
        cursor = (
            self.col
            .find({"patient_id": patient_id, "is_active": True})
            .sort("created_at", -1)
        )
        return [_load(d, ExercisePrescription) async for d in cursor]

    async def list_by_doctor(self, doctor_id: str) -> list[ExercisePrescription]:
        cursor = self.col.find({"doctor_id": doctor_id}).sort("created_at", -1)
        return [_load(d, ExercisePrescription) async for d in cursor]


class MedicationPrescriptionRepo:

    @property
    def col(self):
        return get_db().medication_prescriptions

    async def create(self, rx: MedicationPrescription) -> MedicationPrescription:
        await self.col.insert_one(_dump(rx))
        return rx

    async def deactivate(self, rx_id: str) -> None:
        await self.col.update_one({"_id": rx_id}, {"$set": {"is_active": False}})

    async def list_active(self, patient_id: str) -> list[MedicationPrescription]:
        cursor = (
            self.col
            .find({"patient_id": patient_id, "is_active": True})
            .sort("priority", 1)
        )
        return [_load(d, MedicationPrescription) async for d in cursor]


# ─── CLINICAL NOTES REPOSITORY ───────────────────────────────────────────────

class ClinicalNoteRepo:

    @property
    def col(self):
        return get_db().clinical_notes

    async def save(self, note: ClinicalNote) -> ClinicalNote:
        await self.col.insert_one(_dump(note))
        return note

    async def list_for_patient(
        self,
        patient_id: str,
        limit: int = 20,
    ) -> list[ClinicalNote]:
        cursor = (
            self.col
            .find({"patient_id": patient_id})
            .sort("created_at", -1)
            .limit(limit)
        )
        return [_load(d, ClinicalNote) async for d in cursor]

    async def list_by_doctor(self, doctor_id: str) -> list[ClinicalNote]:
        cursor = self.col.find({"doctor_id": doctor_id}).sort("created_at", -1)
        return [_load(d, ClinicalNote) async for d in cursor]


# ─── USER REPOSITORY ─────────────────────────────────────────────────────────

class UserRepo:

    @property
    def col(self):
        return get_db().users

    async def create(self, user: User) -> User:
        await self.col.insert_one(_dump(user))
        return user

    async def get_by_username(self, username: str) -> Optional[User]:
        doc = await self.col.find_one({"username": username})
        return _load(doc, User)

    async def get_by_id(self, user_id: str) -> Optional[User]:
        doc = await self.col.find_one({"_id": user_id})
        return _load(doc, User)


# ─── singleton instances (import these in app.py) ────────────────────────────
patients_repo      = PatientRepo()
sessions_repo      = SessionRepo()
ex_rx_repo         = ExercisePrescriptionRepo()
med_rx_repo        = MedicationPrescriptionRepo()
notes_repo         = ClinicalNoteRepo()
users_repo         = UserRepo()
