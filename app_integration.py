import streamlit as st
from datetime import datetime
"""
NeuralPhysio — app.py integration patch
========================================
This file shows every place in your existing app.py that needs to change
when wiring up MongoDB.  Copy-paste each section into the matching location.

SECTION MAP
-----------
  A. New imports (top of app.py)
  B. Startup (after st.set_page_config)
  C. Exercise session — save session to DB  (replaces Excel write)
  D. Doctor tab 1 — load real patients from DB
  E. Doctor tab 2 — prescribe exercise + medication to DB
  F. Doctor tab 4 — save / load clinical notes from DB
  G. Patient tab 5 — load prescriptions from DB
"""

# ══════════════════════════════════════════════════════════════════════════════
# A. NEW IMPORTS — add after your existing imports
# ══════════════════════════════════════════════════════════════════════════════

from async_bridge import run_async, init_db, hash_password, verify_password
from repositories import (
    patients_repo, sessions_repo,
    ex_rx_repo, med_rx_repo,
    notes_repo, users_repo,
)
from models import (
    Patient, SessionLog, JointAngles,
    ExercisePrescription, MedicationPrescription,
    ClinicalNote, User,
)


# ══════════════════════════════════════════════════════════════════════════════
# B. STARTUP — add right after st.set_page_config(...)
# ══════════════════════════════════════════════════════════════════════════════

# ── B1. Initialise DB indexes once per process ───────────────────────────────
if "db_initialised" not in st.session_state:
    init_db()
    st.session_state.db_initialised = True

# ── B2. Resolve patient_id once the user sets their name ────────────────────
# Add this helper function near your other utility functions:

def get_or_create_patient(name: str, age: int, condition: str) -> str:
    """
    Returns the patient's UUID string.
    Creates the Patient document if it doesn't exist yet.
    Caches the id in st.session_state so we don't hit Mongo every frame.
    """
    cache_key = f"patient_id_{name}"
    if cache_key in st.session_state:
        return st.session_state[cache_key]

    # Fetch by name (simple approach — use user_id after adding auth)
    existing = run_async(patients_repo.col.find_one({"full_name": name}))
    if existing:
        pid = str(existing["_id"])
    else:
        new_patient = Patient(
            full_name=name,
            age=age,
            condition=condition,
            user_id=name,          # replace with real user_id once auth is added
        )
        run_async(patients_repo.create(new_patient))
        pid = new_patient.id

    st.session_state[cache_key] = pid
    return pid


# ══════════════════════════════════════════════════════════════════════════════
# C. EXERCISE SESSION — replace the Excel block at the end of pt_tab1
# ══════════════════════════════════════════════════════════════════════════════

# REMOVE this block from your original code:
# ─────────────────────────────────────────────────────────────
#   session_record = { ... }
#   st.session_state.session_log.append(session_record)
#   df_new = pd.DataFrame([session_record])
#   excel_file = "physio_report.xlsx"
#   try:
#       old_df = pd.read_excel(excel_file)
#       ...
#   df_combined.to_excel(excel_file, index=False)
# ─────────────────────────────────────────────────────────────

# REPLACE WITH:
def save_session_to_db(
    name: str, age: int, injury: str, exercise: str,
    target: int, counter: int, correct_reps: int, incorrect_reps: int,
    avg_posture_score: float, prediction: str, confidence: float,
    angle_history: list[dict],
) -> None:
    patient_id = get_or_create_patient(name, age, injury)

    session = SessionLog(
        patient_id       = patient_id,
        exercise         = exercise,
        target_reps      = target,
        completed_reps   = counter,
        correct_reps     = correct_reps,
        incorrect_reps   = incorrect_reps,
        avg_posture_score= round(avg_posture_score, 2),
        ml_prediction    = prediction if prediction in ("correct","incorrect") else "unknown",
        confidence       = round(confidence, 2),
        angle_history    = [JointAngles(**a) for a in angle_history],
    )
    run_async(sessions_repo.save(session))

    # Keep the in-memory list so existing UI widgets still work
    st.session_state.session_log.append({
        "Patient": name, "Age": age, "Injury": injury,
        "Exercise": exercise, "Target": target,
        "Completed": counter, "Correct_Reps": correct_reps,
        "Incorrect_Reps": incorrect_reps,
        "Avg_Posture_Score": round(avg_posture_score, 2),
        "ML_Prediction": prediction, "Confidence": round(confidence, 2),
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

# Then call it right after cap.release():
#   save_session_to_db(name, age, injury, exercise, target, counter,
#                      correct_reps, incorrect_reps, avg_posture_score,
#                      prediction, confidence, angle_history)


# ══════════════════════════════════════════════════════════════════════════════
# D. DOCTOR TAB 1 — load real patients from DB (replaces SAMPLE_PATIENTS)
# ══════════════════════════════════════════════════════════════════════════════

# Replace your get_real_patients() function with:

def get_real_patients_from_db() -> list[dict]:
    """
    Returns a list of dicts shaped exactly like SAMPLE_PATIENTS
    so the rest of your UI code needs no changes.
    """
    overview = run_async(sessions_repo.clinic_overview())   # aggregated stats
    patient_ids = [r["_id"] for r in overview]

    results = []
    for item in overview:
        pid = item["_id"]
        patient = run_async(patients_repo.get_by_id(pid))
        if patient is None:
            continue
        results.append({
            "name":      patient.full_name,
            "age":       patient.age,
            "condition": patient.condition,
            "sessions":  item["total_sessions"],
            "posture":   round(item["avg_posture"], 1),
            "adherence": round(
                run_async(sessions_repo.adherence_summary(pid))["adherence_pct"], 1
            ),
            "patient_id": pid,
        })
    return results


# ══════════════════════════════════════════════════════════════════════════════
# E. DOCTOR TAB 2 — prescribe to DB
# ══════════════════════════════════════════════════════════════════════════════

# Replace the two "if st.button('✅ Prescribe ...')" blocks:

# ── Exercise prescription ────────────────────────────────────────────────────
# if st.button("✅ Prescribe Exercise", ...):
#     rx = ExercisePrescription(
#         patient_id        = get_patient_id_by_name(presc_patient),
#         doctor_id         = st.session_state.get("current_user_id", "unknown"),
#         exercise          = presc_ex,
#         reps_per_session  = presc_reps,
#         sessions_per_week = presc_freq,
#         duration_weeks    = presc_weeks,
#         clinical_notes    = presc_note,
#     )
#     run_async(ex_rx_repo.create(rx))
#     st.session_state.prescriptions.append({   # keep in-memory copy for UI
#         "type": "exercise", "patient": presc_patient,
#         "exercise": presc_ex, "reps": presc_reps,
#         "frequency": presc_freq, "weeks": presc_weeks,
#         "note": presc_note,
#         "date": datetime.now().strftime("%Y-%m-%d"), "doctor": name,
#     })
#     st.success(f"✅ Prescribed {presc_ex} for {presc_patient}")

# ── Medication prescription ──────────────────────────────────────────────────
# if st.button("✅ Prescribe Medication", ...):
#     rx = MedicationPrescription(
#         patient_id   = get_patient_id_by_name(med_presc_patient),
#         doctor_id    = st.session_state.get("current_user_id", "unknown"),
#         medicine     = med_presc_name,
#         dose         = "",
#         frequency    = med_presc_freq,
#         instructions = med_presc_instr,
#         duration     = med_presc_dur,
#         priority     = med_presc_priority,
#         notes        = med_presc_note,
#     )
#     run_async(med_rx_repo.create(rx))
#     st.success(f"✅ Prescribed {med_presc_name} for {med_presc_patient}")

# Helper to look up patient_id by display name:
def get_patient_id_by_name(display_name: str) -> str:
    doc = run_async(patients_repo.col.find_one({"full_name": display_name}))
    return str(doc["_id"]) if doc else display_name


# ══════════════════════════════════════════════════════════════════════════════
# F. DOCTOR TAB 4 — clinical notes to/from DB
# ══════════════════════════════════════════════════════════════════════════════

# Replace the "if st.button('💾 Save Note')" block:

# if st.button("💾 Save Note", ...):
#     if note_text:
#         note = ClinicalNote(
#             patient_id = get_patient_id_by_name(note_patient),
#             doctor_id  = st.session_state.get("current_user_id", "unknown"),
#             note_type  = note_type,
#             text       = note_text,
#             pain_level = note_pain,
#             mood       = note_mood,
#         )
#         run_async(notes_repo.save(note))
#         # keep in-memory list for immediate UI update
#         st.session_state.doctor_notes_list.append({
#             "patient": note_patient, "type": note_type,
#             "text": note_text, "pain": note_pain, "mood": note_mood,
#             "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "doctor": name,
#         })
#         st.success("✅ Note saved!")
#         st.rerun()

# Replace the "load recent notes" logic:
def load_recent_notes_from_db(doctor_id: str, limit: int = 10) -> list[dict]:
    notes = run_async(notes_repo.list_by_doctor(doctor_id))
    return [
        {
            "patient":  n.patient_id,    # swap for name after joining with patients
            "type":     n.note_type,
            "text":     n.text,
            "pain":     n.pain_level,
            "mood":     n.mood,
            "date":     n.created_at.strftime("%Y-%m-%d %H:%M"),
            "doctor":   doctor_id,
        }
        for n in notes[:limit]
    ]


# ══════════════════════════════════════════════════════════════════════════════
# G. PATIENT TAB 5 — load prescriptions from DB
# ══════════════════════════════════════════════════════════════════════════════

# Replace the "my_prescriptions = [p for p in ...]" list comprehension:
def load_my_prescriptions(patient_name: str) -> list[dict]:
    doc = run_async(patients_repo.col.find_one({"full_name": patient_name}))
    if not doc:
        return []
    pid = str(doc["_id"])

    ex_rxs  = run_async(ex_rx_repo.list_active(pid))
    med_rxs = run_async(med_rx_repo.list_active(pid))

    result = []
    for rx in ex_rxs:
        result.append({
            "type":      "exercise",
            "patient":   patient_name,
            "exercise":  rx.exercise,
            "reps":      rx.reps_per_session,
            "frequency": rx.sessions_per_week,
            "weeks":     rx.duration_weeks,
            "note":      rx.clinical_notes or "",
            "date":      rx.created_at.strftime("%Y-%m-%d"),
        })
    for rx in med_rxs:
        result.append({
            "type":      "medication",
            "patient":   patient_name,
            "medicine":  rx.medicine,
            "frequency": rx.frequency,
            "note":      rx.notes or "",
            "date":      rx.created_at.strftime("%Y-%m-%d"),
        })
    return result
