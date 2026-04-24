"""
NeuralPhysio — Pydantic v2 data models
All documents stored in MongoDB use these schemas.
"""

from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
from typing import Optional, Literal
from uuid import uuid4


# ─── helpers ───────────────────────────────────────────────────────────────

def new_id() -> str:
    return str(uuid4())

def utcnow() -> datetime:
    return datetime.utcnow()


# ─── USER / AUTH ────────────────────────────────────────────────────────────

class User(BaseModel):
    id:           str      = Field(default_factory=new_id)
    username:     str
    hashed_pw:    str
    role:         Literal["patient", "doctor"]
    full_name:    str
    created_at:   datetime = Field(default_factory=utcnow)
    is_active:    bool     = True


# ─── PATIENT ────────────────────────────────────────────────────────────────

class Patient(BaseModel):
    id:             str      = Field(default_factory=new_id)
    user_id:        str                          # → User.id
    full_name:      str
    age:            int
    condition:      str                          # e.g. "knee pain", "frozen shoulder"
    doctor_id:      Optional[str] = None         # assigned doctor's User.id
    created_at:     datetime = Field(default_factory=utcnow)
    updated_at:     datetime = Field(default_factory=utcnow)

    @field_validator("age")
    @classmethod
    def age_range(cls, v: int) -> int:
        if not 1 <= v <= 120:
            raise ValueError("Age must be 1–120")
        return v


# ─── SESSION LOG ─────────────────────────────────────────────────────────────

class JointAngles(BaseModel):
    """Snapshot of angles at a single video frame."""
    rep:       int
    elbow:     float
    knee:      float
    shoulder:  float
    hip:       float


class SessionLog(BaseModel):
    id:               str      = Field(default_factory=new_id)
    patient_id:       str                             # → Patient.id
    exercise:         str
    target_reps:      int
    completed_reps:   int
    correct_reps:     int
    incorrect_reps:   int
    avg_posture_score: float                          # 0–100
    ml_prediction:    Literal["correct", "incorrect", "unknown"]
    confidence:       float                           # 0–100
    angle_history:    list[JointAngles] = []
    session_date:     datetime = Field(default_factory=utcnow)
    notes:            Optional[str] = None


# ─── PRESCRIPTION ────────────────────────────────────────────────────────────

class ExercisePrescription(BaseModel):
    id:                str      = Field(default_factory=new_id)
    patient_id:        str
    doctor_id:         str
    exercise:          str
    reps_per_session:  int
    sessions_per_week: int
    duration_weeks:    int
    clinical_notes:    Optional[str] = None
    created_at:        datetime = Field(default_factory=utcnow)
    is_active:         bool     = True


class MedicationPrescription(BaseModel):
    id:           str      = Field(default_factory=new_id)
    patient_id:   str
    doctor_id:    str
    medicine:     str
    dose:         str                                # e.g. "1 tablet"
    frequency:    str                                # e.g. "Twice daily"
    instructions: str                                # e.g. "After meals"
    duration:     str                                # e.g. "7 days"
    priority:     int      = 1
    notes:        Optional[str] = None
    created_at:   datetime = Field(default_factory=utcnow)
    is_active:    bool     = True


# ─── CLINICAL NOTE ───────────────────────────────────────────────────────────

class ClinicalNote(BaseModel):
    id:          str      = Field(default_factory=new_id)
    patient_id:  str
    doctor_id:   str
    note_type:   Literal["Progress note", "Assessment", "Treatment plan",
                          "Medication review", "Discharge note"]
    text:        str
    pain_level:  int                                 # 0–10
    mood:        Literal["Good", "Neutral", "Anxious", "In pain", "Motivated"]
    created_at:  datetime = Field(default_factory=utcnow)
