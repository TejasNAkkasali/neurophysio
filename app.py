from sentence_transformers import SentenceTransformer
import faiss
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime, time as dtime
import streamlit.components.v1 as components
import os
from sklearn.ensemble import RandomForestClassifier
import joblib
import json
from PIL import Image
import base64
import requests

# =========================
# GROQ CONFIGURATION
# =========================

import os
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"

PHYSIO_SYSTEM_PROMPT = """You are an expert AI Physiotherapy Clinical Assistant integrated into a doctor dashboard.
You assist physiotherapists and doctors with clinical decision-making, exercise prescription, patient education, and rehabilitation guidance.

Your knowledge includes:
- Physiotherapy exercise techniques (stretches, strengthening, mobility exercises)
- Common musculoskeletal conditions: arthritis, frozen shoulder, knee pain, lower back pain, rotator cuff injuries, post-fracture rehabilitation
- Exercise contraindications and precautions
- Pain management strategies
- Rehabilitation protocols and progression guidelines
- Posture assessment and correction
- Patient adherence strategies
- Clinical reasoning for exercise selection

Guidelines for your responses:
- Be clinically precise and evidence-based
- Always include safety precautions when relevant
- Recommend consulting specialists for complex cases
- Use clear, professional language suitable for healthcare providers
- When discussing exercises, mention proper form, reps/sets, and progression
- Always note contraindications when prescribing exercises
- Format responses clearly with bullet points or numbered lists when appropriate

You have access to the following exercise library in this app:
1. Shoulder Stretch, 2. Triceps Stretch, 3. Hip Flexor Stretch, 4. Overhead Stretch,
5. Chest Stretch, 6. Forward Bend, 7. Toe Touch, 8. Child's Pose,
9. Quadriceps Stretch, 10. Cobra Pose, 11. Thigh Hug"""


def call_groq_llm(messages, temperature=0.7, max_tokens=1024):
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }
    try:
        response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.exceptions.Timeout:
        return "⚠️ Request timed out. Please try again."
    except requests.exceptions.HTTPError as e:
        return f"⚠️ API Error {response.status_code}: {response.text[:200]}"
    except Exception as e:
        return f"⚠️ Unexpected error: {str(e)}"


# =========================
# RAG KNOWLEDGE BASE
# =========================

PHYSIO_KNOWLEDGE_BASE = {
    "exercises": {
        "hand_exercise": {
            "proper_form": "Keep wrist neutral, curl fingers slowly to palm, hold 2-3 seconds, release fully.",
            "common_mistakes": ["Bending wrist during curl", "Moving too fast", "Not fully extending fingers"],
            "benefits": ["Improves grip strength", "Reduces arthritis pain", "Enhances dexterity"],
            "contraindications": ["Acute wrist fracture", "Severe carpal tunnel", "Fresh ligament tears"],
            "progression": "Start with 5 reps, increase by 2 every week.",
            "recovery_time": "24-48 hours between sessions"
        },
        "knee_exercise": {
            "proper_form": "Stand straight, bend knee to 90 degrees, keep back straight, knee aligned with toes.",
            "common_mistakes": ["Knee caving inward", "Going past toes", "Leaning forward excessively"],
            "benefits": ["Strengthens quads and hamstrings", "Improves knee stability", "Reduces knee pain"],
            "contraindications": ["Acute knee injury", "Severe osteoarthritis", "Recent knee surgery"],
            "progression": "Begin partial range, gradually increase depth.",
            "recovery_time": "48 hours between sessions"
        },
        "shoulder_exercise": {
            "proper_form": "Raise arm forward with elbow slightly bent, reach shoulder height, control descent.",
            "common_mistakes": ["Shrugging shoulders up", "Swinging with momentum", "Raising above 90° too early"],
            "benefits": ["Strengthens rotator cuff", "Improves overhead mobility", "Better posture"],
            "contraindications": ["Acute shoulder dislocation", "Rotator cuff full tear"],
            "progression": "Start with pendulum, progress to active-assisted, then full resistance.",
            "recovery_time": "48 hours between sessions"
        },
        "squat_exercise": {
            "proper_form": "Feet shoulder-width apart, sit back as if on chair, chest up, knees track over toes.",
            "common_mistakes": ["Knees caving inward", "Heels lifting", "Excessive forward lean"],
            "benefits": ["Full lower body strength", "Core stability", "Functional movement"],
            "contraindications": ["Acute knee meniscus tear", "Hip impingement (severe)"],
            "progression": "Wall squats → bodyweight → goblet squat → back squat.",
            "recovery_time": "48-72 hours between sessions"
        },
        "hip_exercise": {
            "proper_form": "Lie on side, lift top leg with toe pointing forward, keep pelvis stable.",
            "common_mistakes": ["Pelvis rotating backward", "Lifting too high", "Using momentum"],
            "benefits": ["Hip abductor strength", "Reduces knee and back pain", "Better balance"],
            "contraindications": ["Hip labral tear (acute)", "Hip replacement < 3 months"],
            "progression": "Bodyweight → resistance band → cable machine.",
            "recovery_time": "24-48 hours between sessions"
        }
    },
    "conditions": {
        "arthritis": {
            "recommended_exercises": ["Shoulder Stretch", "Child's Pose", "Thigh Hug"],
            "avoid": ["High-impact activities", "Exercises during flare-up"],
            "tips": ["Warm up joints with heat before exercise", "Exercise when pain is lowest"]
        },
        "frozen shoulder": {
            "recommended_exercises": ["Shoulder Stretch", "Overhead Stretch", "Chest Stretch"],
            "avoid": ["Aggressive stretching", "Heavy lifting"],
            "tips": ["Heat before, ice after exercise", "Gentle progressive stretching daily"]
        },
        "lower back pain": {
            "recommended_exercises": ["Child's Pose", "Cobra Pose", "Thigh Hug", "Hip Flexor Stretch"],
            "avoid": ["Sit-ups or crunches", "Heavy lifting with bent back"],
            "tips": ["Maintain neutral spine", "Strengthen core and hips"]
        },
        "knee pain": {
            "recommended_exercises": ["Quadriceps Stretch", "Thigh Hug", "Hip Flexor Stretch"],
            "avoid": ["Deep squats in acute phase", "Running on hard surfaces"],
            "tips": ["Ice after exercise", "Strengthen glutes to reduce knee load"]
        },
        "sciatica": {
            "recommended_exercises": ["Child's Pose", "Cobra Pose", "Thigh Hug"],
            "avoid": ["Forward bending with leg pain", "Prolonged sitting"],
            "tips": ["Centralise symptoms with cobra", "Stop if leg pain worsens"]
        },
        "frozen_shoulder": {
            "recommended_exercises": ["Shoulder Stretch", "Overhead Stretch", "Chest Stretch"],
            "avoid": ["Aggressive stretching", "Heavy lifting"],
            "tips": ["Heat before, ice after exercise", "Gentle progressive stretching daily"]
        },
        "back pain": {
            "recommended_exercises": ["Child's Pose", "Cobra Pose", "Thigh Hug", "Hip Flexor Stretch"],
            "avoid": ["Sit-ups or crunches", "Heavy lifting with bent back"],
            "tips": ["Maintain neutral spine", "Strengthen core and hips"]
        },
        "shoulder pain": {
            "recommended_exercises": ["Shoulder Stretch", "Chest Stretch", "Overhead Stretch"],
            "avoid": ["Overhead loading in acute phase", "Aggressive joint mobilisation"],
            "tips": ["Warm up with pendulum swings", "Ice after activity"]
        },
        "hip pain": {
            "recommended_exercises": ["Hip Flexor Stretch", "Child's Pose", "Thigh Hug"],
            "avoid": ["High-impact activity", "Deep hip flexion past 90 degrees in post-surgical patients"],
            "tips": ["Strengthen glutes to offload hip joint", "Avoid hip rotation in early rehab"]
        },
        "hamstring tightness": {
            "recommended_exercises": ["Forward Bend", "Toe Touch", "Child's Pose"],
            "avoid": ["Ballistic stretching", "Stretching to pain"],
            "tips": ["Hold each stretch for 30-45 seconds", "Warm up before stretching"]
        },
        "posture correction": {
            "recommended_exercises": ["Chest Stretch", "Overhead Stretch", "Cobra Pose"],
            "avoid": ["Prolonged forward head posture", "Sitting without lumbar support"],
            "tips": ["Stretch every 30 minutes at desk", "Strengthen upper back alongside stretching"]
        }
    }
}


# =========================
# ✅ CHANGE 4: RICH CSV LOADING + CHANGE 1 & 5: k=5, STRUCTURED CONTEXT
# =========================

@st.cache_resource
def load_rag():
    """
    Load the RAG system with:
    - Rich structured CSV (condition, exercise, description columns)
    - SentenceTransformer embeddings
    - FAISS index with k=5 retrieval (CHANGE 5)
    """
    csv_path = "physio_data.csv"

    if not os.path.exists(csv_path):
        # Fallback: create a minimal CSV if the file is missing
        fallback_data = {
            "condition": ["knee pain", "back pain", "shoulder pain", "arthritis", "frozen shoulder"],
            "exercise": ["quadriceps stretch", "cobra pose", "shoulder stretch", "child's pose", "overhead stretch"],
            "description": [
                "helps reduce stiffness and improves knee flexion range of motion",
                "improves spine flexibility and reduces disc compression",
                "cross body stretch improves posterior shoulder flexibility",
                "low impact decompression exercise safe for arthritic joints",
                "progressive overhead reach to restore shoulder elevation"
            ],
            "body_part": ["knee", "lumbar spine", "shoulder", "hips lower back", "shoulder lats"],
            "difficulty": ["beginner", "intermediate", "beginner", "beginner", "beginner"],
            "contraindications": [
                "acute knee injury",
                "acute lumbar disc herniation",
                "acute shoulder dislocation",
                "severe knee osteoarthritis",
                "severe impingement"
            ],
            "tips": [
                "keep knees aligned and hips level",
                "lift only as high as comfortable",
                "keep shoulder pressed down do not shrug",
                "warm up joints with heat before exercising",
                "only go as far as pain allows"
            ]
        }
        df = pd.DataFrame(fallback_data)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    # ✅ CHANGE 1: Build a rich, structured text for embedding (not just " ".join(row.values))
    def build_embedding_text(row):
        parts = []
        if "condition" in row and str(row["condition"]).strip():
            parts.append(f"Condition: {row['condition']}")
        if "exercise" in row and str(row["exercise"]).strip():
            parts.append(f"Exercise: {row['exercise']}")
        if "description" in row and str(row["description"]).strip():
            parts.append(f"Description: {row['description']}")
        if "body_part" in row and str(row["body_part"]).strip():
            parts.append(f"Body part: {row['body_part']}")
        if "contraindications" in row and str(row["contraindications"]).strip():
            parts.append(f"Contraindications: {row['contraindications']}")
        if "tips" in row and str(row["tips"]).strip():
            parts.append(f"Tips: {row['tips']}")
        return " | ".join(parts)

    df["embedding_text"] = df.apply(build_embedding_text, axis=1)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(df["embedding_text"].tolist(), show_progress_bar=False)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings, dtype="float32"))

    return df, model, index


rag_df, rag_model, rag_index = load_rag()


def retrieve_context(query: str) -> str:
    """
    ✅ CHANGE 1: Structured context (condition / exercise / description fields)
    ✅ CHANGE 2: Distance filtering — only include results with distance < 1.5
    ✅ CHANGE 5: k=5 (retrieve top 5 candidates instead of 3)
    """
    query_vec = rag_model.encode([query], show_progress_bar=False).astype("float32")

    # ✅ CHANGE 5: k=5
    distances, indices = rag_index.search(query_vec, k=5)

    context = ""

    for i, idx in enumerate(indices[0]):
        # ✅ CHANGE 2: Filter out irrelevant results
        if distances[0][i] < 1.5:
            row = rag_df.iloc[idx]

            # ✅ CHANGE 1: Structured, labelled context — not a raw join
            context += f"""
--- Result {i+1} (relevance score: {distances[0][i]:.3f}) ---
Condition: {row.get('condition', 'N/A')}
Exercise: {row.get('exercise', 'N/A')}
Description: {row.get('description', 'N/A')}
Body Part: {row.get('body_part', 'N/A')}
Contraindications: {row.get('contraindications', 'N/A')}
Clinical Tips: {row.get('tips', 'N/A')}
"""

    return context.strip() if context.strip() else "No relevant data found in knowledge base."


def generate_ai_response(user_query: str, chat_history: list) -> str:
    """
    ✅ CHANGE 3: Hybrid RAG — combines FAISS vector search with
    rule-based PHYSIO_KNOWLEDGE_BASE for matching conditions.
    """
    # Vector search context
    rag_context = retrieve_context(user_query)

    # ✅ CHANGE 3: Rule-based knowledge base overlay
    rule_context = ""
    query_lower = user_query.lower()

    for condition_key, condition_data in PHYSIO_KNOWLEDGE_BASE["conditions"].items():
        # Match condition keywords in the user's query
        if any(word in query_lower for word in condition_key.replace("_", " ").split()):
            rule_context += f"""
[Rule-based knowledge — {condition_key.replace('_', ' ').title()}]
Recommended exercises: {', '.join(condition_data.get('recommended_exercises', []))}
Exercises to avoid: {', '.join(condition_data.get('avoid', []))}
Clinical tips: {'; '.join(condition_data.get('tips', []))}
"""

    # Combine both contexts
    final_context = ""
    if rag_context and rag_context != "No relevant data found in knowledge base.":
        final_context += f"=== Vector Search Results ===\n{rag_context}\n\n"
    if rule_context:
        final_context += f"=== Rule-based Clinical Knowledge ===\n{rule_context}"
    if not final_context:
        final_context = "No specific context retrieved. Use your general physiotherapy knowledge."

    messages = [
        {
            "role": "system",
            "content": PHYSIO_SYSTEM_PROMPT + "\n\nRelevant Knowledge:\n" + final_context
        }
    ]

    # Append chat history (exclude last message as we append it separately)
    for msg in chat_history[:-1] if chat_history else []:
        if msg["role"] in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": user_query})

    return call_groq_llm(messages)


def build_groq_messages(chat_history, patient_context=""):
    system_content = PHYSIO_SYSTEM_PROMPT
    if patient_context:
        system_content += f"\n\nCurrent patient context:\n{patient_context}"
    messages = [{"role": "system", "content": system_content}]
    for msg in chat_history:
        if msg["role"] in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    return messages


# =========================
# PAGE CONFIG & GLOBAL CSS
# =========================

st.set_page_config(page_title="NeuralPhysio — AI Rehabilitation", layout="wide", page_icon="⚕️")

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Space+Mono:ital,wght@0,400;0,700;1,400&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap" rel="stylesheet">

<style>
/* ─── ROOT TOKENS ─────────────────────────────────────────────── */
:root {
  --void: #04070f;
  --deep: #070d1a;
  --surface: #0c1526;
  --panel: #0f1c30;
  --panel2: #132035;
  --border: #1a2d4a;
  --border-hi: #1e4080;
  --accent: #00c6ff;
  --accent2: #0a84ff;
  --neon: #00ffe7;
  --neon2: #00d4aa;
  --warn: #ff6b35;
  --danger: #ff3366;
  --success: #00e87c;
  --gold: #ffd166;
  --purple: #a855f7;
  --text: #c8deff;
  --text-dim: #5a7a9a;
  --text-bright: #e8f4ff;
  --font-display: 'Syne', sans-serif;
  --font-mono: 'Space Mono', monospace;
  --font-body: 'DM Sans', sans-serif;
  --radius: 12px;
  --radius-lg: 18px;
  --glow-accent: 0 0 20px rgba(0,198,255,0.25), 0 0 60px rgba(0,198,255,0.08);
  --glow-neon: 0 0 20px rgba(0,255,231,0.3), 0 0 60px rgba(0,255,231,0.1);
  --glow-warn: 0 0 20px rgba(255,107,53,0.3);
}

/* ─── RESET & BASE ─────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stMain"], section.main {
  background: var(--void) !important;
  font-family: var(--font-body) !important;
  color: var(--text) !important;
}

[data-testid="stAppViewContainer"]::before {
  content: '';
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image:
    linear-gradient(rgba(0,198,255,0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0,198,255,0.03) 1px, transparent 1px);
  background-size: 50px 50px;
  animation: gridShift 20s linear infinite;
}

@keyframes gridShift {
  0% { background-position: 0 0; }
  100% { background-position: 50px 50px; }
}

[data-testid="stAppViewContainer"]::after {
  content: '';
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background:
    radial-gradient(ellipse 600px 400px at 10% 20%, rgba(0,130,255,0.06) 0%, transparent 70%),
    radial-gradient(ellipse 500px 500px at 85% 70%, rgba(0,255,200,0.04) 0%, transparent 70%),
    radial-gradient(ellipse 400px 300px at 50% 50%, rgba(168,85,247,0.03) 0%, transparent 70%);
  animation: orbFloat 15s ease-in-out infinite alternate;
}

@keyframes orbFloat {
  0%  { transform: translate(0px, 0px) scale(1); }
  100% { transform: translate(20px, -10px) scale(1.05); }
}

[data-testid="stSidebar"] {
  background: var(--deep) !important;
  border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"]::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, transparent, var(--accent), var(--neon), transparent);
  animation: scanline 3s ease-in-out infinite;
}

@keyframes scanline {
  0%, 100% { opacity: 0.5; }
  50% { opacity: 1; }
}

[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p { color: var(--text) !important; font-family: var(--font-body) !important; }

[data-testid="stSidebar"] input,
[data-testid="stSidebar"] select {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  border-radius: 8px !important;
}

.main .block-container {
  padding: 1.5rem 2rem 3rem !important;
  max-width: 1400px !important;
  position: relative; z-index: 1;
}

.hero-wrap {
  text-align: center;
  padding: 2.5rem 1rem 1.5rem;
  position: relative;
  margin-bottom: 0.5rem;
}

.hero-badge {
  display: inline-flex; align-items: center; gap: 8px;
  background: rgba(0,198,255,0.08);
  border: 1px solid rgba(0,198,255,0.3);
  border-radius: 100px;
  padding: 5px 16px;
  font-family: var(--font-mono);
  font-size: 0.72em;
  color: var(--accent);
  letter-spacing: 0.1em;
  margin-bottom: 1rem;
  animation: badgePulse 3s ease-in-out infinite;
}

@keyframes badgePulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(0,198,255,0.15); }
  50% { box-shadow: 0 0 0 6px rgba(0,198,255,0); }
}

.hero-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--neon);
  animation: dot-blink 1.4s ease-in-out infinite;
}

@keyframes dot-blink {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.7); }
}

.hero-title {
  font-family: var(--font-display);
  font-size: clamp(2rem, 4vw, 3.2rem);
  font-weight: 800;
  letter-spacing: -0.02em;
  line-height: 1.1;
  margin: 0 0 0.5rem;
  background: linear-gradient(135deg, #60cfff 0%, #00ffe7 40%, #7dd3fc 80%, #a855f7 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

.hero-sub {
  font-family: var(--font-body);
  font-size: 0.95em;
  color: var(--text-dim);
  letter-spacing: 0.03em;
}

.hero-line {
  width: 120px; height: 1px; margin: 1.2rem auto 0;
  background: linear-gradient(90deg, transparent, var(--accent), transparent);
}

.stTabs [data-baseweb="tab-list"] {
  background: var(--deep) !important;
  border-bottom: 1px solid var(--border) !important;
  gap: 2px !important;
  padding: 6px 6px 0 !important;
  border-radius: var(--radius-lg) var(--radius-lg) 0 0 !important;
}

.stTabs [data-baseweb="tab"] {
  font-family: var(--font-display) !important;
  font-weight: 600 !important;
  font-size: 0.82em !important;
  letter-spacing: 0.02em !important;
  color: var(--text-dim) !important;
  background: transparent !important;
  border: none !important;
  border-radius: 8px 8px 0 0 !important;
  padding: 10px 18px !important;
  transition: all 0.25s ease !important;
  position: relative !important;
}

.stTabs [data-baseweb="tab"]:hover {
  color: var(--text) !important;
  background: rgba(0,198,255,0.05) !important;
}

.stTabs [aria-selected="true"] {
  color: var(--accent) !important;
  background: rgba(0,198,255,0.1) !important;
}

.stTabs [data-baseweb="tab-panel"] {
  background: var(--deep) !important;
  border: 1px solid var(--border) !important;
  border-top: none !important;
  border-radius: 0 0 var(--radius-lg) var(--radius-lg) !important;
  padding: 1.5rem !important;
}

h1, h2, h3, h4 {
  font-family: var(--font-display) !important;
  font-weight: 700 !important;
  color: var(--text-bright) !important;
  letter-spacing: -0.01em !important;
}

.section-title {
  font-family: var(--font-display);
  font-size: 1.15em;
  font-weight: 700;
  color: var(--text-bright);
  display: flex; align-items: center; gap: 10px;
  margin-bottom: 1rem;
}

.section-title::after {
  content: '';
  flex: 1; height: 1px;
  background: linear-gradient(90deg, var(--border), transparent);
}

.stat-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 12px;
  margin-bottom: 1.2rem;
}

.stat-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 14px;
  text-align: center;
  position: relative;
  overflow: hidden;
  transition: border-color 0.3s, transform 0.3s;
  animation: cardIn 0.5s ease backwards;
}

.stat-card:hover {
  border-color: var(--accent);
  transform: translateY(-2px);
  box-shadow: var(--glow-accent);
}

.stat-value {
  font-family: var(--font-mono);
  font-size: 1.8em;
  font-weight: 700;
  color: var(--accent);
  line-height: 1;
  margin-bottom: 4px;
}

.stat-value.green  { color: var(--success); }
.stat-value.gold   { color: var(--gold); }
.stat-value.purple { color: var(--purple); }
.stat-value.warn   { color: var(--warn); }

.stat-label {
  font-family: var(--font-body);
  font-size: 0.72em;
  color: var(--text-dim);
  letter-spacing: 0.05em;
  text-transform: uppercase;
}

@keyframes cardIn {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}

.pt-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 18px;
  margin-bottom: 12px;
  position: relative;
  overflow: hidden;
  transition: all 0.3s ease;
  animation: cardIn 0.5s ease backwards;
}

.pt-card::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, var(--accent2), var(--neon));
  transform: scaleX(0); transform-origin: left;
  transition: transform 0.4s ease;
}

.pt-card:hover { border-color: var(--border-hi); transform: translateY(-3px); box-shadow: var(--glow-accent); }
.pt-card:hover::before { transform: scaleX(1); }

.pt-avatar {
  width: 44px; height: 44px; border-radius: 50%;
  background: linear-gradient(135deg, var(--accent2), var(--neon2));
  display: flex; align-items: center; justify-content: center;
  font-family: var(--font-display); font-weight: 800;
  font-size: 0.9em; color: var(--deep);
  box-shadow: 0 0 16px rgba(0,198,255,0.3);
  flex-shrink: 0;
}

.pt-name { font-family: var(--font-display); font-size: 1em; font-weight: 700; color: var(--text-bright); }
.pt-meta { font-size: 0.78em; color: var(--text-dim); margin-top: 2px; }
.pt-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px; }

.pt-stat {
  background: var(--surface);
  border-radius: 8px; padding: 8px;
  text-align: center;
}

.pt-stat-val { font-family: var(--font-mono); font-size: 1.1em; font-weight: 700; color: var(--text-bright); }
.pt-stat-lbl { font-size: 0.68em; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.06em; margin-top: 2px; }
.progress-bar-wrap { background: var(--surface); border-radius: 4px; height: 4px; margin-top: 10px; overflow: hidden; }
.progress-bar-fill {
  height: 100%; border-radius: 4px;
  background: linear-gradient(90deg, var(--accent2), var(--neon));
  animation: barGrow 1s ease backwards;
}

@keyframes barGrow { from { width: 0% !important; } }

.ex-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px;
  cursor: pointer;
  transition: all 0.25s ease;
  text-align: center;
  position: relative;
  overflow: hidden;
}

.ex-card:hover { border-color: var(--neon2); transform: translateY(-2px); box-shadow: var(--glow-neon); }
.ex-card.selected { border-color: var(--neon); background: rgba(0,255,231,0.05); }
.ex-emoji { font-size: 1.8em; margin-bottom: 6px; }
.ex-name { font-family: var(--font-display); font-size: 0.82em; font-weight: 700; color: var(--text-bright); line-height: 1.2; }
.ex-part { font-size: 0.7em; color: var(--text-dim); margin-top: 3px; }

.alarm-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  margin-bottom: 10px;
  transition: all 0.3s ease;
  position: relative;
  overflow: hidden;
}

.alarm-card.active { border-color: var(--neon2); }
.alarm-card.ringing { border-color: var(--danger); animation: alarmPulse 0.8s ease-in-out infinite; }
.alarm-card.soon    { border-color: var(--gold); }

@keyframes alarmPulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(255,51,102,0.3); }
  50% { box-shadow: 0 0 0 10px rgba(255,51,102,0); }
}

.alarm-time { font-family: var(--font-mono); font-size: 1.4em; font-weight: 700; color: var(--text-bright); }
.alarm-exercise { font-family: var(--font-display); font-weight: 600; color: var(--accent); font-size: 0.9em; }
.alarm-repeat { font-size: 0.75em; color: var(--text-dim); }

.clock-widget {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 24px;
  text-align: center;
  position: relative;
  overflow: hidden;
}

.clock-time {
  font-family: var(--font-mono);
  font-size: 3em;
  font-weight: 700;
  color: var(--neon);
  letter-spacing: 0.05em;
  text-shadow: 0 0 30px rgba(0,255,231,0.4);
}

.clock-date { font-size: 0.85em; color: var(--text-dim); margin-top: 6px; }

.med-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent2);
  border-radius: var(--radius);
  padding: 12px 14px;
  margin-bottom: 10px;
  transition: all 0.3s ease;
  animation: cardIn 0.4s ease backwards;
}

.med-card.taken  { border-left-color: var(--success); }
.med-card.missed { border-left-color: var(--danger); }
.med-card.due    { border-left-color: var(--danger); animation: alarmPulse 1s ease-in-out infinite; }
.med-card.soon   { border-left-color: var(--gold); }

.med-name { font-family: var(--font-display); font-weight: 700; font-size: 0.95em; color: var(--text-bright); }
.med-dose { font-size: 0.8em; color: var(--text-dim); margin-top: 3px; }
.med-time { font-family: var(--font-mono); font-size: 0.82em; color: var(--accent); }

.chat-window {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 20px;
  min-height: 320px;
  max-height: 500px;
  overflow-y: auto;
  margin-bottom: 1rem;
  scroll-behavior: smooth;
}

.chat-window::-webkit-scrollbar { width: 4px; }
.chat-window::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 4px; }

.msg-user {
  display: flex; justify-content: flex-end;
  margin-bottom: 14px;
  animation: msgSlideRight 0.3s ease;
}

.msg-user .bubble {
  background: linear-gradient(135deg, #0a3a6e, #0d4d8a);
  border: 1px solid rgba(0,132,255,0.4);
  border-radius: 16px 16px 4px 16px;
  padding: 10px 14px;
  max-width: 75%;
  font-size: 0.88em;
  color: #c8e4ff;
  line-height: 1.5;
}

.msg-bot {
  display: flex; gap: 10px; align-items: flex-start;
  margin-bottom: 14px;
  animation: msgSlideLeft 0.3s ease;
}

.bot-avatar {
  width: 32px; height: 32px; border-radius: 50%; flex-shrink: 0;
  background: linear-gradient(135deg, var(--neon2), var(--accent2));
  display: flex; align-items: center; justify-content: center;
  font-size: 0.85em;
  box-shadow: 0 0 12px rgba(0,212,170,0.4);
}

.msg-bot .bubble {
  background: var(--panel2);
  border: 1px solid var(--border);
  border-radius: 16px 16px 16px 4px;
  padding: 10px 14px;
  max-width: 80%;
  font-size: 0.88em;
  color: var(--text);
  line-height: 1.6;
}

@keyframes msgSlideRight {
  from { opacity: 0; transform: translateX(20px); }
  to { opacity: 1; transform: translateX(0); }
}

@keyframes msgSlideLeft {
  from { opacity: 0; transform: translateX(-20px); }
  to { opacity: 1; transform: translateX(0); }
}

.groq-badge {
  display: inline-flex; align-items: center; gap: 5px;
  background: rgba(0,255,231,0.06);
  border: 1px solid rgba(0,255,231,0.2);
  border-radius: 100px;
  padding: 3px 10px;
  font-family: var(--font-mono);
  font-size: 0.68em;
  color: var(--neon2);
  margin-top: 6px;
}

/* RAG debug badge */
.rag-badge {
  display: inline-flex; align-items: center; gap: 5px;
  background: rgba(168,85,247,0.06);
  border: 1px solid rgba(168,85,247,0.2);
  border-radius: 100px;
  padding: 3px 10px;
  font-family: var(--font-mono);
  font-size: 0.65em;
  color: var(--purple);
  margin-top: 4px;
  margin-left: 6px;
}

.chat-empty {
  display: flex; flex-direction: column; align-items: center;
  justify-content: center; padding: 40px 20px; text-align: center;
  opacity: 0.6;
}

.chat-empty-icon { font-size: 3.5em; margin-bottom: 12px; animation: iconFloat 3s ease-in-out infinite; }

@keyframes iconFloat {
  0%, 100% { transform: translateY(0px); }
  50% { transform: translateY(-8px); }
}

.banner {
  border-radius: var(--radius);
  padding: 12px 16px;
  font-size: 0.87em;
  margin-bottom: 1rem;
  display: flex; align-items: center; gap: 10px;
}

.banner-info    { background: rgba(0,132,255,0.08); border: 1px solid rgba(0,132,255,0.25); color: #8ac4ff; }
.banner-success { background: rgba(0,232,124,0.07); border: 1px solid rgba(0,232,124,0.25); color: #7fefb8; }
.banner-warn    { background: rgba(255,107,53,0.08); border: 1px solid rgba(255,107,53,0.25); color: #ffb38a; }
.banner-danger  { background: rgba(255,51,102,0.08); border: 1px solid rgba(255,51,102,0.25); color: #ff8fab; }

.note-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  margin-bottom: 10px;
  animation: cardIn 0.4s ease backwards;
  transition: all 0.3s;
}

.note-card:hover { border-color: var(--border-hi); }
.note-type { display: inline-block; background: rgba(0,132,255,0.12); border: 1px solid rgba(0,132,255,0.2); border-radius: 100px; padding: 2px 10px; font-size: 0.7em; color: var(--accent2); font-family: var(--font-mono); }
.note-mood { display: inline-block; background: rgba(0,232,124,0.08); border: 1px solid rgba(0,232,124,0.2); border-radius: 100px; padding: 2px 10px; font-size: 0.7em; color: var(--success); margin-left: 6px; }
.note-pain { display: inline-block; padding: 2px 10px; font-size: 0.7em; border-radius: 100px; margin-left: 6px; }
.note-patient { font-family: var(--font-display); font-weight: 700; color: var(--text-bright); font-size: 0.95em; }
.note-date { font-family: var(--font-mono); font-size: 0.72em; color: var(--text-dim); }
.note-text { font-size: 0.87em; color: var(--text); margin-top: 8px; line-height: 1.6; }

.stButton > button {
  font-family: var(--font-display) !important;
  font-weight: 600 !important;
  font-size: 0.82em !important;
  letter-spacing: 0.03em !important;
  border-radius: 8px !important;
  border: 1px solid var(--border) !important;
  background: var(--surface) !important;
  color: var(--text) !important;
  transition: all 0.2s ease !important;
  padding: 0.4rem 1rem !important;
}

.stButton > button:hover {
  border-color: var(--accent) !important;
  color: var(--accent) !important;
  background: rgba(0,198,255,0.06) !important;
  box-shadow: 0 0 12px rgba(0,198,255,0.15) !important;
  transform: translateY(-1px) !important;
}

.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stNumberInput > div > div > input,
.stSelectbox > div > div > div {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--text) !important;
  font-family: var(--font-body) !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 2px rgba(0,198,255,0.12) !important;
}

.stTextInput label, .stTextArea label, .stNumberInput label,
.stSelectbox label, .stSlider label, .stRadio label,
.stToggle label, .stCheckbox label, p, li {
  font-family: var(--font-body) !important;
  color: var(--text) !important;
}

[data-testid="stMetric"] {
  background: var(--panel) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  padding: 14px !important;
  transition: all 0.3s !important;
}

[data-testid="stMetricValue"] {
  font-family: var(--font-mono) !important;
  color: var(--accent) !important;
}

[data-testid="stMetricLabel"] {
  font-family: var(--font-body) !important;
  color: var(--text-dim) !important;
  font-size: 0.78em !important;
}

.session-info-card {
  background: var(--panel);
  border: 1px solid var(--neon2);
  border-radius: var(--radius-lg);
  padding: 16px 20px;
  margin-bottom: 1rem;
  position: relative;
  overflow: hidden;
}

.session-info-card::before {
  content: '';
  position: absolute; top: 0; left: 0; bottom: 0; width: 3px;
  background: linear-gradient(180deg, var(--neon), var(--accent2));
}

.live-metric {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 12px;
  text-align: center;
  margin-bottom: 8px;
}

.live-val { font-family: var(--font-mono); font-size: 1.6em; font-weight: 700; color: var(--neon); }
.live-lbl { font-size: 0.72em; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.06em; }

.rx-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px;
  margin-bottom: 10px;
  display: flex; gap: 12px; align-items: flex-start;
  transition: all 0.3s;
}

.rx-icon { font-size: 1.6em; flex-shrink: 0; }
.rx-content { flex: 1; }
.rx-title { font-family: var(--font-display); font-weight: 700; color: var(--text-bright); font-size: 0.9em; }
.rx-detail { font-size: 0.78em; color: var(--text-dim); margin-top: 3px; }
.rx-badge {
  background: rgba(0,132,255,0.1); border: 1px solid rgba(0,132,255,0.2);
  border-radius: 100px; padding: 2px 8px;
  font-size: 0.65em; font-family: var(--font-mono); color: var(--accent);
}

.groq-header {
  background: linear-gradient(135deg, rgba(0,15,30,0.9), rgba(0,30,20,0.9));
  border: 1px solid rgba(0,255,231,0.2);
  border-radius: var(--radius-lg);
  padding: 16px 20px;
  margin-bottom: 1.2rem;
  display: flex; gap: 14px; align-items: center;
  position: relative; overflow: hidden;
}

.groq-icon { font-size: 2.2em; flex-shrink: 0; }
.groq-title { font-family: var(--font-display); font-weight: 700; font-size: 1.05em; color: var(--text-bright); }
.groq-desc { font-size: 0.8em; color: var(--text-dim); margin-top: 3px; }

.stats-bar {
  display: flex; gap: 12px;
  justify-content: center;
  flex-wrap: wrap;
  margin: 0.8rem 0 1.2rem;
}

.hero-stat {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 100px;
  padding: 6px 16px;
  font-family: var(--font-mono);
  font-size: 0.78em;
  color: var(--text-dim);
  display: flex; align-items: center; gap: 8px;
  transition: all 0.3s;
}

.hero-stat:hover { border-color: var(--accent); color: var(--accent); }
.hero-stat-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
.hero-stat-dot.green  { background: var(--success); box-shadow: 0 0 6px var(--success); }
.hero-stat-dot.blue   { background: var(--accent); box-shadow: 0 0 6px var(--accent); }
.hero-stat-dot.purple { background: var(--purple); box-shadow: 0 0 6px var(--purple); }

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# =========================
# AUDIO ALARM FUNCTIONS
# =========================

def play_alarm_sound(label="Exercise Time!", repeat=3):
    js_code = f"""
    <script>
    (function() {{
        var ctx = new (window.AudioContext || window.webkitAudioContext)();
        function beep(freq, duration, startTime) {{
            var osc = ctx.createOscillator(); var gain = ctx.createGain();
            osc.connect(gain); gain.connect(ctx.destination);
            osc.type = 'sine'; osc.frequency.value = freq;
            gain.gain.setValueAtTime(0.6, startTime);
            gain.gain.exponentialRampToValueAtTime(0.001, startTime + duration);
            osc.start(startTime); osc.stop(startTime + duration);
        }}
        var now = ctx.currentTime;
        for (var i = 0; i < {repeat}; i++) {{
            beep(880, 0.18, now + i * 0.5); beep(660, 0.18, now + i * 0.5 + 0.22);
        }}
        if (window.Notification && Notification.permission === 'granted') {{
            new Notification('⏰ Alarm', {{body: '{label}', icon: '⚕️'}});
        }} else if (window.Notification && Notification.permission !== 'denied') {{
            Notification.requestPermission().then(function(p) {{
                if (p === 'granted') new Notification('⏰ Alarm', {{body: '{label}'}});
            }});
        }}
    }})();
    </script><div style="display:none">alarm</div>"""
    components.html(js_code, height=0)

def play_medication_alert(med_name):
    js_code = f"""
    <script>
    (function() {{
        var ctx = new (window.AudioContext || window.webkitAudioContext)();
        function tone(freq, start, dur) {{
            var o = ctx.createOscillator(); var g = ctx.createGain();
            o.connect(g); g.connect(ctx.destination);
            o.type = 'triangle'; o.frequency.value = freq;
            g.gain.setValueAtTime(0.5, start);
            g.gain.exponentialRampToValueAtTime(0.001, start + dur);
            o.start(start); o.stop(start + dur);
        }}
        var t = ctx.currentTime;
        tone(523, t, 0.2); tone(659, t+0.25, 0.2); tone(784, t+0.50, 0.3);
        tone(523, t+1.0, 0.2); tone(659, t+1.25, 0.2); tone(784, t+1.50, 0.3);
    }})();
    </script><div style="display:none">med</div>"""
    components.html(js_code, height=0)


# =========================
# EXERCISE LIBRARY
# =========================

EXERCISE_LIBRARY = {
    "1. Shoulder Stretch": {
        "emoji": "💪", "part": "Shoulder / Upper Arm",
        "desc": "Cross-body shoulder stretch to improve shoulder flexibility and relieve tension in the posterior deltoid and rotator cuff.",
        "steps": [
            "Stand upright with feet shoulder-width apart",
            "Bring your right arm straight across your chest at shoulder height",
            "Use your left hand or forearm to gently pull the right arm closer to your chest",
            "Keep your right shoulder pressed down — do not shrug",
            "Hold for 20–30 seconds and breathe steadily",
            "Release slowly and repeat on the other side",
            "Perform 2–3 holds each side"
        ],
        "image": "images/shoulder.png",
        "proper_form": "Keep shoulder down, arm at shoulder height, chest facing forward. Gentle sustained pressure — no bouncing.",
        "common_mistakes": ["Shrugging the shoulder up", "Rotating the torso", "Pulling too aggressively", "Holding breath"],
        "benefits": ["Posterior shoulder flexibility", "Reduces shoulder tension", "Improves overhead reach", "Prevents impingement"],
        "contraindications": ["Acute shoulder dislocation", "Rotator cuff tear (acute)"],
        "progression": "Increase hold to 45 seconds after 2 weeks.",
        "recovery_time": "Can be done daily, multiple times"
    },
    "2. Triceps Stretch": {
        "emoji": "🦾", "part": "Triceps / Upper Arm",
        "desc": "Overhead triceps stretch to improve elbow extension flexibility and relieve tightness.",
        "steps": [
            "Stand or sit tall with spine upright",
            "Raise your right arm straight overhead",
            "Bend the elbow so your right hand reaches down toward your upper back",
            "Use your left hand to gently press the right elbow downward",
            "Keep your head upright — do not let it jut forward",
            "Hold for 20–30 seconds, breathing slowly",
            "Repeat on the left side. Perform 2–3 holds each side."
        ],
        "image": "images/triceps.png",
        "proper_form": "Keep torso tall, elbow pointing straight up, gentle downward pressure only.",
        "common_mistakes": ["Leaning to the side", "Forcing the elbow too far", "Letting head drop forward"],
        "benefits": ["Triceps flexibility", "Elbow joint range of motion", "Shoulder overhead mobility"],
        "contraindications": ["Elbow hyperextension injury", "Triceps tendon tear (acute)"],
        "progression": "Add a side-lean for combined lat + tricep stretch after 2 weeks.",
        "recovery_time": "Daily — safe to perform multiple times"
    },
    "3. Hip Flexor Stretch": {
        "emoji": "🦵", "part": "Hip Flexor / Quadriceps",
        "desc": "Kneeling lunge stretch targeting the hip flexors and iliopsoas — essential for relieving lower back pain.",
        "steps": [
            "Kneel on a padded surface in a half-kneeling position",
            "Place your right foot forward, knee at 90°, foot flat on floor",
            "Left knee rests on the floor directly under left hip",
            "Keep your trunk upright — do not lean forward",
            "Gently shift your hips forward until you feel a deep stretch in the front of the left hip",
            "Hold for 30 seconds, breathing slowly",
            "Return to neutral. Switch legs. Perform 2–3 holds each side."
        ],
        "image": "images/hipfelexorstretch.png",
        "proper_form": "Trunk stays tall and upright. Stretch felt in front of back hip/thigh.",
        "common_mistakes": ["Leaning trunk forward", "Arching the lower back", "Knee drifting inward"],
        "benefits": ["Hip flexor flexibility", "Reduces lower back pain", "Improves running posture"],
        "contraindications": ["Acute hip flexor strain", "Knee pain in kneeling position"],
        "progression": "Add a gentle trunk side-bend after 2 weeks.",
        "recovery_time": "Daily — ideal morning and evening"
    },
    "4. Overhead Stretch": {
        "emoji": "🙌", "part": "Shoulders / Lats / Spine",
        "desc": "Full overhead reach stretch targeting the shoulders, lats, and thoracic spine.",
        "steps": [
            "Stand upright with feet shoulder-width apart",
            "Interlace both hands above your head, palms facing upward",
            "Push hands upward while lengthening your spine",
            "Feel the stretch through your entire side body and shoulders",
            "Hold for 20–30 seconds, breathing deeply",
            "Lower arms slowly and relax",
            "Repeat 3 times"
        ],
        "image": "images/overheadstretch.png",
        "proper_form": "Push up and slightly back. Avoid arching lower back excessively.",
        "common_mistakes": ["Arching the lower back instead of reaching up", "Holding breath"],
        "benefits": ["Shoulder and lat flexibility", "Thoracic extension", "Posture improvement"],
        "contraindications": ["Shoulder impingement (severe)", "Cervical disc herniation"],
        "progression": "Add a gentle lateral sway for oblique engagement.",
        "recovery_time": "Daily — great as a morning wake-up stretch"
    },
    "5. Chest Stretch": {
        "emoji": "🫁", "part": "Pectorals / Anterior Shoulder",
        "desc": "Standing chest opener to counteract rounded posture and stretch pectoral muscles.",
        "steps": [
            "Stand tall, feet hip-width apart",
            "Clasp hands behind your back, interlacing fingers",
            "Squeeze shoulder blades together firmly",
            "Straighten arms behind you and gently lift them upward",
            "Open your chest forward and lift your chin slightly",
            "Hold for 20–30 seconds, taking deep breaths",
            "Release slowly. Repeat 3 times."
        ],
        "image": "images/cheststretch.png",
        "proper_form": "Squeeze shoulder blades first, then lift arms.",
        "common_mistakes": ["Jutting head forward", "Arching lower back"],
        "benefits": ["Pectoral flexibility", "Reduces forward posture", "Shoulder blade retraction"],
        "contraindications": ["Shoulder dislocation (acute)", "Thoracic kyphosis (severe)"],
        "progression": "Use a doorway chest stretch after 2 weeks.",
        "recovery_time": "Daily — especially after desk work"
    },
    "6. Forward Bend": {
        "emoji": "🧎", "part": "Hamstrings / Lower Back / Calves",
        "desc": "Standing forward bend to stretch the hamstrings, calves, and decompress the lumbar spine.",
        "steps": [
            "Stand with feet hip-width apart, slight bend in knees",
            "Slowly hinge forward at the hips — not the waist",
            "Let your upper body drop toward the floor with gravity",
            "Allow arms to hang loosely or hold opposite elbows",
            "Breathe slowly — with each exhale, let gravity deepen the stretch",
            "Hold for 30–45 seconds",
            "Return to standing slowly by rolling up one vertebra at a time"
        ],
        "image": "images/forwardbend.png",
        "proper_form": "Hinge from hips, not waist. Keep knees soft. Roll up slowly.",
        "common_mistakes": ["Rounding at the waist", "Locking knees", "Coming up too quickly"],
        "benefits": ["Hamstring flexibility", "Lumbar decompression", "Calf stretch"],
        "contraindications": ["Severe lumbar disc herniation with leg symptoms", "High blood pressure"],
        "progression": "Keep legs straighter over 4 weeks as flexibility improves.",
        "recovery_time": "Daily — especially effective after sitting"
    },
    "7. Toe Touch": {
        "emoji": "🦶", "part": "Hamstrings / Lower Back",
        "desc": "Seated toe touch to assess and improve hamstring and lower back flexibility progressively.",
        "steps": [
            "Sit on the floor with legs extended straight in front of you",
            "Flex feet so toes point toward the ceiling",
            "Sit tall and inhale to lengthen spine",
            "Exhale and slowly reach hands forward toward your toes",
            "Go only as far as comfortable — do not force",
            "Hold for 20–30 seconds at end range",
            "Return to upright. Repeat 3 times."
        ],
        "image": "images/toetouch.png",
        "proper_form": "Reach forward from the hips, keeping spine long.",
        "common_mistakes": ["Rounding the upper back aggressively", "Bouncing to force range"],
        "benefits": ["Hamstring flexibility", "Lower back flexibility", "Sciatic nerve mobility"],
        "contraindications": ["Acute lumbar disc herniation", "Sciatica with active leg pain"],
        "progression": "Use a resistance band around feet after 2 weeks.",
        "recovery_time": "Daily"
    },
    "8. Child's Pose": {
        "emoji": "🧘", "part": "Lower Back / Hips / Thoracic Spine",
        "desc": "Restorative yoga-based stretch that gently opens the lower back, hips, and thoracic spine.",
        "steps": [
            "Kneel on a padded surface with big toes touching",
            "Spread knees apart about hip-width",
            "Sit back toward your heels as far as comfortable",
            "Extend arms forward on the floor, palms down",
            "Rest your forehead gently on the floor or a pillow",
            "Breathe slowly and deeply",
            "Hold for 30–60 seconds. Repeat 2–3 times."
        ],
        "image": "images/childspose.png",
        "proper_form": "Arms extended, forehead resting, hips sinking toward heels.",
        "common_mistakes": ["Holding tension in shoulders", "Not breathing slowly"],
        "benefits": ["Lower back decompression", "Hip flexor and glute stretch", "Stress relief"],
        "contraindications": ["Severe knee osteoarthritis", "Hip replacement < 3 months"],
        "progression": "Extend arms wider or shift to one side for lateral stretch.",
        "recovery_time": "Can be held up to 2 minutes. Daily use is ideal."
    },
    "9. Quadriceps Stretch": {
        "emoji": "🦵", "part": "Quadriceps / Hip Flexor",
        "desc": "Standing quadriceps stretch to improve knee flexion range and reduce anterior thigh tightness.",
        "steps": [
            "Stand near a wall for balance support",
            "Shift weight onto your left foot",
            "Bend your right knee and bring your right heel toward your buttock",
            "Grasp your right ankle with your right hand",
            "Keep knees together",
            "Stand tall, hips squared forward",
            "Hold for 20–30 seconds. Switch sides."
        ],
        "image": "images/quadricepsstretch.png",
        "proper_form": "Keep knees aligned, hips level, trunk upright.",
        "common_mistakes": ["Leaning the trunk forward", "Knee drifting forward of hip"],
        "benefits": ["Quadriceps flexibility", "Knee flexion range", "Reduces anterior knee pain"],
        "contraindications": ["Acute knee injury", "Patella fracture"],
        "progression": "Add a gentle hip extension push after 2 weeks.",
        "recovery_time": "Daily — particularly after exercise"
    },
    "10. Cobra Pose": {
        "emoji": "🐍", "part": "Lumbar Spine / Abdominals",
        "desc": "Prone back extension stretch that opens the lumbar spine — excellent for disc-related back pain.",
        "steps": [
            "Lie face down on a padded surface, forehead resting on floor",
            "Place palms flat on the floor beside your shoulders",
            "Legs extended, tops of feet resting on floor",
            "Inhale and slowly press through your hands to lift your chest",
            "Keep hips and lower abdomen on the floor",
            "Elbows may stay slightly bent",
            "Hold 20–30 seconds. Lower and repeat 3 times."
        ],
        "image": "images/cobra.png",
        "proper_form": "Hips stay on the floor. Lift only as high as comfortable.",
        "common_mistakes": ["Lifting hips off the floor", "Compressing the neck"],
        "benefits": ["Lumbar extension", "Abdominal stretch", "Reduces disc compression"],
        "contraindications": ["Acute lumbar disc herniation with leg symptoms", "Lumbar stenosis"],
        "progression": "Progress to full upward dog after 3 weeks of pain-free cobra.",
        "recovery_time": "Daily — helpful in the morning for back stiffness"
    },
    "11. Thigh Hug": {
        "emoji": "🤗", "part": "Glutes / Piriformis / Lower Back",
        "desc": "Supine single knee-to-chest stretch targeting the glutes, piriformis, and lumbar spine.",
        "steps": [
            "Lie on your back on a firm, comfortable surface",
            "Extend both legs flat on the floor",
            "Bend your right knee and bring it toward your chest",
            "Wrap both hands around the right shin or behind the thigh",
            "Gently pull the knee closer to your chest",
            "Hold for 20–30 seconds, breathing slowly",
            "Lower leg. Repeat on left. Then try both knees together."
        ],
        "image": "images/thighhug.png",
        "proper_form": "Keep lower back flat on floor. Gentle, sustained pull.",
        "common_mistakes": ["Lifting head off the floor", "Pulling too aggressively"],
        "benefits": ["Glute and piriformis stretch", "Lumbar decompression", "Hip flexion mobility"],
        "contraindications": ["Hip replacement < 3 months", "Acute hip labral tear"],
        "progression": "Add figure-4 stretch for deeper piriformis engagement after 2 weeks.",
        "recovery_time": "Daily — especially beneficial before bed"
    },
}


# =========================
# MEDIAPIPE
# =========================

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

@st.cache_resource
def get_pose():
    return mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

pose = get_pose()


# =========================
# ML MODEL
# =========================

def create_synthetic_training_data():
    np.random.seed(42)
    n = 1000
    correct = pd.DataFrame({
        "elbow": np.random.uniform(30, 170, n//2),
        "knee": np.random.uniform(20, 160, n//2),
        "hip": np.random.uniform(30, 150, n//2),
        "shoulder": np.random.uniform(20, 170, n//2),
        "label": ["correct"] * (n//2)
    })
    low_angles = np.random.uniform(0, 15, n//4)
    high_angles = np.random.uniform(175, 185, n//4)
    incorrect_elbow = np.concatenate([low_angles, high_angles])[:n//2]
    incorrect = pd.DataFrame({
        "elbow": incorrect_elbow,
        "knee": np.random.uniform(140, 185, n//2),
        "hip": np.random.uniform(0, 20, n//2),
        "shoulder": np.random.uniform(160, 185, n//2),
        "label": ["incorrect"] * (n//2)
    })
    data = pd.concat([correct, incorrect]).reset_index(drop=True)
    data.to_csv("data.csv", index=False)
    return data

def train_model():
    data = pd.read_csv("data.csv") if os.path.exists("data.csv") else create_synthetic_training_data()
    X = data[["elbow", "knee", "hip", "shoulder"]]
    y = data["label"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    joblib.dump(model, "model.pkl")
    return model

@st.cache_resource
def load_model():
    return joblib.load("model.pkl") if os.path.exists("model.pkl") else train_model()

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle


# =========================
# SESSION STATE
# =========================

defaults = {
    "chat_history": [], "groq_chat_history": [], "session_log": [],
    "total_reps_today": 0, "sessions_completed": 0, "posture_score_history": [],
    "alarms": [], "medications": [], "prescriptions": [],
    "doctor_notes_list": [], "dashboard_role": "Patient",
    "selected_exercise_lib": None, "alarm_triggered_ids": set(),
    "med_alarm_triggered_ids": set(), "groq_selected_patient_context": "",
    "groq_temperature": 0.7, "real_patients": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

SAMPLE_PATIENTS = [
    {"name": "Arjun Sharma",  "age": 42, "condition": "Knee pain",         "sessions": 12, "posture": 78, "adherence": 90},
    {"name": "Priya Nair",    "age": 35, "condition": "Frozen shoulder",   "sessions": 8,  "posture": 85, "adherence": 95},
    {"name": "Rahul Verma",   "age": 58, "condition": "Arthritis",         "sessions": 20, "posture": 65, "adherence": 70},
    {"name": "Deepa Menon",   "age": 29, "condition": "Post-fracture hand","sessions": 15, "posture": 88, "adherence": 100},
]

def get_real_patients():
    if not st.session_state.session_log:
        return []
    df = pd.DataFrame(st.session_state.session_log)
    patients = []
    for pt_name, group in df.groupby("Patient"):
        avg_posture = group["Avg_Posture_Score"].mean() if "Avg_Posture_Score" in group.columns else 0
        total_sessions = len(group)
        completed_pct = (group["Completed"].sum() / group["Target"].sum() * 100) if group["Target"].sum() > 0 else 0
        injury = group["Injury"].iloc[-1] if "Injury" in group.columns else "—"
        age = group["Age"].iloc[-1] if "Age" in group.columns else "—"
        patients.append({"name": pt_name, "age": age, "condition": injury if injury else "—",
                         "sessions": total_sessions, "posture": round(avg_posture, 1), "adherence": round(completed_pct, 1)})
    return patients


# =========================
# HERO HEADER
# =========================

st.markdown("""
<div class="hero-wrap">
  <div class="hero-badge">
    <div class="hero-dot"></div>
    NEURAL PHYSIO — AI REHABILITATION SYSTEM v2.1 — HYBRID RAG
  </div>
  <h1 class="hero-title">AI Physiotherapy<br>Assistant</h1>
  <p class="hero-sub">Pose Detection &nbsp;•&nbsp; ML Posture Analysis &nbsp;•&nbsp; Groq LLM + Hybrid RAG</p>
  <div class="hero-line"></div>
</div>

<div class="stats-bar">
  <div class="hero-stat"><div class="hero-stat-dot green"></div> SYSTEM ONLINE</div>
  <div class="hero-stat"><div class="hero-stat-dot blue"></div> 11 EXERCISES LOADED</div>
  <div class="hero-stat"><div class="hero-stat-dot purple"></div> HYBRID RAG ACTIVE</div>
</div>
""", unsafe_allow_html=True)


# =========================
# SIDEBAR
# =========================

st.sidebar.markdown("""
<div style="padding: 12px 0 8px; text-align: center;">
  <div style="font-family: 'Syne', sans-serif; font-size: 1.1em; font-weight: 800;
    background: linear-gradient(135deg, #00c6ff, #00ffe7); -webkit-background-clip: text;
    -webkit-text-fill-color: transparent; background-clip: text; letter-spacing: -0.01em;">
    ⚕️ NeuralPhysio
  </div>
  <div style="font-size: 0.7em; color: #5a7a9a; margin-top: 3px; font-family: 'Space Mono', monospace;">
    REHABILITATION SYSTEM v2.1
  </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown('<div style="font-size:0.75em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:\'Space Mono\',monospace; margin-bottom:8px;">Dashboard Mode</div>', unsafe_allow_html=True)
st.session_state.dashboard_role = st.sidebar.radio("", ["Patient", "Doctor"], horizontal=True, label_visibility="collapsed")
st.sidebar.markdown("---")

if st.session_state.dashboard_role == "Patient":
    st.sidebar.markdown('<div style="font-size:0.75em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:\'Space Mono\',monospace; margin-bottom:12px;">Patient Profile</div>', unsafe_allow_html=True)
    name = st.sidebar.text_input("Full Name", placeholder="Enter your name")
    age = st.sidebar.number_input("Age", 1, 100, 30)
    injury = st.sidebar.text_input("Condition / Injury", placeholder="e.g., knee pain, arthritis")
    exercise = st.sidebar.selectbox("Exercise Type", ["Hand Exercise", "Knee Exercise", "Shoulder Exercise", "Squat Exercise", "Hip Exercise"])
    target = st.sidebar.slider("Target Reps", 1, 30, 10)
    st.sidebar.markdown("---")
    st.sidebar.markdown('<div style="font-size:0.75em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:\'Space Mono\',monospace; margin-bottom:12px;">Settings</div>', unsafe_allow_html=True)
    voice_enabled = st.sidebar.toggle("🔊 Voice Feedback", value=False)
    show_angles = st.sidebar.toggle("📐 Joint Angles", value=True)
    show_skeleton = st.sidebar.toggle("🦴 Skeleton Overlay", value=True)
    patient_context = {"name": name, "age": age, "injury": injury, "exercise": exercise}
else:
    st.sidebar.markdown('<div style="font-size:0.75em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:\'Space Mono\',monospace; margin-bottom:12px;">Doctor Profile</div>', unsafe_allow_html=True)
    doctor_name = st.sidebar.text_input("Doctor Name", placeholder="Dr. ...")
    st.sidebar.markdown("""
    <div style="background: rgba(0,198,255,0.06); border: 1px solid rgba(0,198,255,0.2); border-radius:8px; padding:10px 12px; margin-top:8px;">
      <div style="font-size:0.72em; color:#5a7a9a; font-family:'Space Mono',monospace;">ACCESS LEVEL</div>
      <div style="font-size:0.9em; color:#00c6ff; font-family:'Syne',sans-serif; font-weight:700; margin-top:3px;">CLINICIAN</div>
    </div>
    """, unsafe_allow_html=True)
    name = doctor_name if doctor_name else "Doctor"
    age, injury, exercise, target = 0, "", "Hand Exercise", 10
    voice_enabled = show_angles = show_skeleton = False
    patient_context = {}

if st.session_state.sessions_completed > 0:
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""
    <div style="background:var(--panel,#0f1c30); border:1px solid var(--border,#1a2d4a); border-radius:10px; padding:12px;">
      <div style="font-size:0.68em; color:#5a7a9a; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:8px; font-family:'Space Mono',monospace;">Session Stats</div>
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:6px;">
        <div style="text-align:center; background:#070d1a; border-radius:6px; padding:6px;">
          <div style="font-family:'Space Mono',monospace; font-size:1.2em; color:#00c6ff;">{st.session_state.sessions_completed}</div>
          <div style="font-size:0.65em; color:#5a7a9a;">Sessions</div>
        </div>
        <div style="text-align:center; background:#070d1a; border-radius:6px; padding:6px;">
          <div style="font-family:'Space Mono',monospace; font-size:1.2em; color:#00ffe7;">{st.session_state.total_reps_today}</div>
          <div style="font-size:0.65em; color:#5a7a9a;">Total Reps</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# =========================
# PATIENT DASHBOARD
# =========================

if st.session_state.dashboard_role == "Patient":
    pt_tab1, pt_tab2, pt_tab3, pt_tab4, pt_tab5 = st.tabs([
        "🎯  Exercise Session",
        "💪  Exercise Library",
        "⏰  Alarms",
        "💊  Medications",
        "📊  My Progress",
    ])

    with pt_tab1:
        if name:
            st.markdown(f"""
            <div class="session-info-card">
              <div style="display:flex; gap:16px; align-items:center;">
                <div style="font-size:2em;">🏃</div>
                <div>
                  <div style="font-family:'Syne',sans-serif; font-weight:700; color:#e8f4ff; font-size:1em;">
                    Welcome, {name}
                  </div>
                  <div style="font-size:0.82em; color:#5a7a9a; margin-top:3px;">
                    <span style="color:#00c6ff;">Exercise:</span> {exercise} &nbsp;•&nbsp;
                    <span style="color:#00ffe7;">Target:</span> {target} reps
                    {f' &nbsp;•&nbsp; <span style="color:#ffd166;">Condition:</span> {injury}' if injury else ''}
                  </div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        col_left, col_right = st.columns([3, 1])

        with col_left:
            st.markdown('<div class="section-title">🎥 Live Session</div>', unsafe_allow_html=True)
            start_btn = st.button("▶  Start Exercise Session", use_container_width=True)
            frame_window = st.empty()
            status_box = st.empty()

        with col_right:
            st.markdown('<div class="section-title">📊 Metrics</div>', unsafe_allow_html=True)
            metric_reps = st.empty()
            metric_posture = st.empty()
            metric_confidence = st.empty()
            metric_stage = st.empty()
            feedback_box = st.empty()
            st.markdown('<div style="margin-top:8px;"><div class="section-title">📐 Angles</div></div>', unsafe_allow_html=True)
            angles_box = st.empty()

        ex_key = exercise.lower().replace(" ", "_")
        if ex_key in PHYSIO_KNOWLEDGE_BASE["exercises"]:
            ex_info = PHYSIO_KNOWLEDGE_BASE["exercises"][ex_key]
            with st.expander("💡 Exercise Guide & Technique Tips", expanded=False):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**✅ Proper Form**"); st.write(ex_info["proper_form"])
                with c2:
                    st.markdown("**❌ Common Mistakes**")
                    for m in ex_info["common_mistakes"]: st.write(f"• {m}")
                with c3:
                    st.markdown("**🎯 Benefits**")
                    for b in ex_info["benefits"]: st.write(f"• {b}")
                st.markdown(f"**📈 Progression:** {ex_info['progression']}")
                st.markdown(f"**⏰ Recovery:** {ex_info['recovery_time']}")

        if start_btn and name:
            cap = cv2.VideoCapture(0)
            counter = 0; stage = None; warning = ""; warning_color = (0, 255, 0)
            confidence = 0; prediction = "unknown"; correct_reps = 0; incorrect_reps = 0
            angle_history = []; posture_scores = []
            if voice_enabled: play_alarm_sound(f"Starting {exercise}. Complete {target} repetitions.", repeat=1)
            status_box.markdown('<div class="banner banner-success">🟢 Camera Active — Perform your exercise in front of the camera</div>', unsafe_allow_html=True)

            while counter < target:
                ret, frame = cap.read()
                if not ret:
                    status_box.markdown('<div class="banner banner-danger">❌ Camera not found. Check connection.</div>', unsafe_allow_html=True)
                    break
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(image)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                try:
                    landmarks = results.pose_landmarks.landmark
                    shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                    elbow    = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,    landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                    wrist    = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,    landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
                    hip      = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,      landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                    knee     = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,     landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                    ankle    = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,    landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                    elbow_angle    = calculate_angle(shoulder, elbow, wrist)
                    shoulder_angle = calculate_angle(hip, shoulder, elbow)
                    knee_angle     = calculate_angle(hip, knee, ankle)
                    hip_angle      = calculate_angle(shoulder, hip, knee)
                    angle_history.append({"rep": counter, "elbow": elbow_angle, "knee": knee_angle, "hip": hip_angle, "shoulder": shoulder_angle})
                    model = load_model()
                    features   = [[elbow_angle, knee_angle, hip_angle, shoulder_angle]]
                    prediction = model.predict(features)[0]
                    confidence = float(np.max(model.predict_proba(features)) * 100)
                    posture_scores.append(confidence if prediction == "correct" else 100 - confidence)
                    if prediction == "incorrect":
                        warning = f"⚠ Incorrect posture ({confidence:.1f}%)"; warning_color = (0, 0, 255); incorrect_reps += 1
                    else:
                        warning = f"✓ Good posture ({confidence:.1f}%)"; warning_color = (0, 230, 120); correct_reps += 1
                    if "hand" in exercise.lower() or "shoulder" in exercise.lower():
                        if elbow_angle > 160: stage = "down"
                        if elbow_angle < 40 and stage == "down":
                            stage = "up"; counter += 1
                            if voice_enabled: play_alarm_sound(f"Rep {counter}", repeat=1)
                    elif "knee" in exercise.lower() or "squat" in exercise.lower():
                        if knee_angle > 160: stage = "up"
                        if knee_angle < 100 and stage == "up":
                            stage = "down"; counter += 1
                            if voice_enabled: play_alarm_sound(f"Rep {counter}", repeat=1)
                    elif "hip" in exercise.lower():
                        if hip_angle > 160: stage = "down"
                        if hip_angle < 100 and stage == "down":
                            stage = "up"; counter += 1
                            if voice_enabled: play_alarm_sound(f"Rep {counter}", repeat=1)
                    if show_angles:
                        for pt, angle, lbl in [(elbow, elbow_angle, "Elbow"), (knee, knee_angle, "Knee"), (shoulder, shoulder_angle, "Shoulder"), (hip, hip_angle, "Hip")]:
                            px = tuple(np.multiply(pt, [frame.shape[1], frame.shape[0]]).astype(int))
                            cv2.putText(image, f"{lbl}:{int(angle)}", px, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1)
                except: pass
                if show_skeleton and results.pose_landmarks:
                    mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                        mp_draw.DrawingSpec(color=(0, 230, 200), thickness=2, circle_radius=3),
                        mp_draw.DrawingSpec(color=(0, 120, 255), thickness=2))
                h, w = image.shape[:2]
                overlay = image.copy()
                cv2.rectangle(overlay, (0, 0), (w, 90), (4, 7, 15), -1)
                cv2.addWeighted(overlay, 0.75, image, 0.25, 0, image)
                cv2.putText(image, f"REPS {counter}/{target}", (16, 38), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 230, 200), 2)
                cv2.putText(image, f"STAGE: {(stage or 'READY').upper()}", (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 200, 220), 2)
                cv2.putText(image, warning, (16, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, warning_color, 2)
                bar_w = int(w * counter / target)
                cv2.rectangle(image, (0, h-6), (w, h), (10, 15, 25), -1)
                cv2.rectangle(image, (0, h-6), (bar_w, h), (0, 200, 140), -1)
                frame_window.image(image, channels="BGR", use_container_width=True)
                with metric_reps.container():
                    st.markdown(f'<div class="live-metric"><div class="live-val">{counter}/{target}</div><div class="live-lbl">Repetitions</div></div>', unsafe_allow_html=True)
                with metric_posture.container():
                    val_color = "#00e87c" if prediction == "correct" else "#ff3366" if prediction == "incorrect" else "#5a7a9a"
                    st.markdown(f'<div class="live-metric"><div class="live-val" style="color:{val_color};">{prediction.title() if prediction != "unknown" else "—"}</div><div class="live-lbl">Posture</div></div>', unsafe_allow_html=True)
                with metric_confidence.container():
                    st.markdown(f'<div class="live-metric"><div class="live-val">{confidence:.0f}%</div><div class="live-lbl">Confidence</div></div>', unsafe_allow_html=True)
                with metric_stage.container():
                    st.markdown(f'<div class="live-metric"><div class="live-val" style="font-size:1.1em;">{(stage or "Ready").upper()}</div><div class="live-lbl">Stage</div></div>', unsafe_allow_html=True)
                if prediction == "incorrect":
                    feedback_box.markdown('<div class="banner banner-danger" style="margin-top:8px;">⚠ Incorrect posture detected — check your form</div>', unsafe_allow_html=True)
                elif prediction == "correct":
                    feedback_box.markdown('<div class="banner banner-success" style="margin-top:8px;">✓ Excellent posture — keep it up!</div>', unsafe_allow_html=True)
                if show_angles and angle_history:
                    latest = angle_history[-1]
                    angles_box.markdown(f"""
                    <div style="font-family:'Space Mono',monospace; font-size:0.78em; line-height:1.8; padding:8px; background:var(--surface,#0c1526); border-radius:8px; border:1px solid var(--border,#1a2d4a);">
                    <span style="color:#5a7a9a;">ELBOW  </span><span style="color:#00c6ff;">{latest['elbow']:.0f}°</span><br>
                    <span style="color:#5a7a9a;">KNEE   </span><span style="color:#00ffe7;">{latest['knee']:.0f}°</span><br>
                    <span style="color:#5a7a9a;">SHLDER </span><span style="color:#a855f7;">{latest['shoulder']:.0f}°</span><br>
                    <span style="color:#5a7a9a;">HIP    </span><span style="color:#ffd166;">{latest['hip']:.0f}°</span>
                    </div>""", unsafe_allow_html=True)

            cap.release()
            if voice_enabled: play_alarm_sound(f"Session complete! {counter} repetitions done.", repeat=2)
            status_box.markdown(f'<div class="banner banner-success">🎉 Session Complete — {counter}/{target} reps done!</div>', unsafe_allow_html=True)
            avg_posture_score = np.mean(posture_scores) if posture_scores else 0
            st.session_state.posture_score_history.append(avg_posture_score)
            st.session_state.total_reps_today += counter
            st.session_state.sessions_completed += 1
            session_record = {
                "Patient": name, "Age": age, "Injury": injury, "Exercise": exercise,
                "Target": target, "Completed": counter, "Correct_Reps": correct_reps,
                "Incorrect_Reps": incorrect_reps, "Avg_Posture_Score": round(avg_posture_score, 2),
                "ML_Prediction": prediction, "Confidence": round(confidence, 2),
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            st.session_state.session_log.append(session_record)
            df_new = pd.DataFrame([session_record])
            excel_file = "physio_report.xlsx"
            try:
                old_df = pd.read_excel(excel_file)
                df_combined = pd.concat([old_df, df_new], ignore_index=True)
            except: df_combined = df_new
            df_combined.to_excel(excel_file, index=False)

            st.markdown("---")
            st.markdown('<div class="section-title">📊 Session Summary</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="stat-grid">
              <div class="stat-card"><div class="stat-value green">{counter}</div><div class="stat-label">Reps Done</div></div>
              <div class="stat-card" style="animation-delay:0.1s"><div class="stat-value">{correct_reps}</div><div class="stat-label">Correct Reps</div></div>
              <div class="stat-card" style="animation-delay:0.2s"><div class="stat-value warn">{incorrect_reps}</div><div class="stat-label">Incorrect Reps</div></div>
              <div class="stat-card" style="animation-delay:0.3s"><div class="stat-value purple">{avg_posture_score:.0f}%</div><div class="stat-label">Posture Score</div></div>
            </div>
            """, unsafe_allow_html=True)

            if angle_history:
                df_angles = pd.DataFrame(angle_history)
                st.markdown('<div class="section-title" style="margin-top:1rem;">📈 Joint Angle Progression</div>', unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(10, 3))
                colors_plt = ["#00c6ff", "#00ffe7", "#a855f7", "#ffd166"]
                for (col, col_label), color in zip([("elbow","Elbow"),("knee","Knee"),("shoulder","Shoulder"),("hip","Hip")], colors_plt):
                    ax.plot(df_angles["rep"], df_angles[col], label=col_label, linewidth=2, color=color, alpha=0.9)
                ax.set_facecolor("#0c1526"); fig.patch.set_facecolor("#04070f")
                ax.tick_params(colors="#5a7a9a"); ax.spines[:].set_color("#1a2d4a")
                ax.legend(fontsize=8, facecolor="#0c1526", labelcolor="#c8deff", framealpha=0.8)
                ax.set_xlabel("Rep", color="#5a7a9a", fontsize=9); ax.set_ylabel("Angle (°)", color="#5a7a9a", fontsize=9)
                plt.tight_layout(); st.pyplot(fig)

        elif start_btn and not name:
            st.markdown('<div class="banner banner-warn">⚠ Please enter your name in the sidebar before starting.</div>', unsafe_allow_html=True)

    with pt_tab2:
        st.markdown('<div class="section-title">💪 Exercise Library</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#5a7a9a; font-size:0.87em; margin-bottom:1.2rem;">Complete reference guide with all 11 physiotherapy stretches. Click any exercise to view the full guide.</p>', unsafe_allow_html=True)

        img_path = "/mnt/user-data/uploads/1776778042314_WhatsApp_Image_2026-04-21_at_6_38_59_PM.jpeg"
        if os.path.exists(img_path):
            with open(img_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()
            st.markdown(f"""<div style='text-align:center; margin-bottom: 20px;'>
                <img src='data:image/jpeg;base64,{img_b64}'
                     style='width:100%; max-width:900px; border-radius:14px;
                     border:1px solid #1a2d4a; box-shadow: 0 8px 32px rgba(0,0,0,0.4);'/>
                <div style='color:#5a7a9a; font-size:0.8em; margin-top:8px; font-family:Space Mono,monospace;'>
                    REF: 11 PHYSIOTHERAPY STRETCHES
                </div></div>""", unsafe_allow_html=True)

        ex_names = list(EXERCISE_LIBRARY.keys())
        cols_per_row = 4
        rows = [ex_names[i:i+cols_per_row] for i in range(0, len(ex_names), cols_per_row)]
        for row in rows:
            cols = st.columns(cols_per_row)
            for col, ex_name in zip(cols, row):
                ex = EXERCISE_LIBRARY[ex_name]
                is_sel = st.session_state.selected_exercise_lib == ex_name
                sel_class = "selected" if is_sel else ""
                col.markdown(f"""
                <div class="ex-card {sel_class}">
                  <div class="ex-emoji">{ex['emoji']}</div>
                  <div class="ex-name">{ex_name}</div>
                  <div class="ex-part">{ex['part']}</div>
                </div>""", unsafe_allow_html=True)
                btn_label = "✅ Selected" if is_sel else "📖 View Guide"
                if col.button(btn_label, key=f"lib_{ex_name}", use_container_width=True):
                    st.session_state.selected_exercise_lib = ex_name
                    st.rerun()

        if st.session_state.selected_exercise_lib and st.session_state.selected_exercise_lib in EXERCISE_LIBRARY:
            sel = st.session_state.selected_exercise_lib
            ex = EXERCISE_LIBRARY[sel]
            st.markdown("---")
            st.markdown(f"""
            <div style="background:var(--panel,#0f1c30); border:1px solid var(--border-hi,#1e4080);
            border-radius:16px; padding:20px 24px; margin-bottom:1rem; position:relative; overflow:hidden;">
              <div style="position:absolute; top:0; left:0; right:0; height:2px;
                background:linear-gradient(90deg, transparent, #00c6ff, #00ffe7, transparent);"></div>
              <div style="display:flex; align-items:center; gap:14px;">
                <div style="font-size:2.5em;">{ex['emoji']}</div>
                <div>
                  <div style="font-family:'Syne',sans-serif; font-size:1.3em; font-weight:800; color:#e8f4ff;">{sel}</div>
                  <div style="font-size:0.82em; color:#00c6ff; font-family:'Space Mono',monospace; margin-top:3px;">
                    BODY PART: {ex['part'].upper()}
                  </div>
                </div>
              </div>
              <div style="margin-top:10px; font-size:0.88em; color:#8aadcc; line-height:1.6;">{ex['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            if "image" in ex and os.path.exists(ex["image"]):
                st.image(ex["image"], use_container_width=True)
            d1, d2 = st.columns([1, 1])
            with d1:
                st.markdown("#### 📋 Step-by-step Guide")
                for i, step in enumerate(ex['steps']):
                    st.markdown(f"""
                    <div style="display:flex; gap:12px; align-items:flex-start; margin-bottom:10px; padding:8px 12px;
                    background:var(--surface,#0c1526); border-radius:8px; border-left:2px solid #1e4080;">
                      <span style="background:#0a3a6e; color:#00c6ff; font-family:'Space Mono',monospace;
                      font-size:0.72em; font-weight:700; padding:2px 8px; border-radius:4px; flex-shrink:0; margin-top:1px;">
                        {str(i+1).zfill(2)}
                      </span>
                      <span style="font-size:0.87em; color:#c8deff; line-height:1.5;">{step}</span>
                    </div>""", unsafe_allow_html=True)
                st.markdown(f'<div class="banner banner-info" style="margin-top:8px;">📈 <strong>Progression:</strong> {ex["progression"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="banner banner-success" style="margin-top:6px;">⏰ <strong>Recovery:</strong> {ex["recovery_time"]}</div>', unsafe_allow_html=True)
            with d2:
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**✅ Proper Form**")
                    st.markdown(f'<div style="background:rgba(0,232,124,0.05); border:1px solid rgba(0,232,124,0.15); border-radius:8px; padding:10px; font-size:0.84em; color:#a0d4b8;">{ex["proper_form"]}</div>', unsafe_allow_html=True)
                    st.markdown("**🎯 Benefits**")
                    for b in ex['benefits']:
                        st.markdown(f'<div style="font-size:0.82em; color:#c8deff; padding:3px 0;">→ {b}</div>', unsafe_allow_html=True)
                with col_b:
                    st.markdown("**❌ Common Mistakes**")
                    for m in ex['common_mistakes']:
                        st.markdown(f'<div style="font-size:0.82em; color:#ffb3a0; padding:3px 0; display:flex; gap:6px;"><span style="color:#ff6666;">✗</span> {m}</div>', unsafe_allow_html=True)
                    st.markdown("**🚫 Contraindications**")
                    for c in ex['contraindications']:
                        st.markdown(f'<div style="font-size:0.82em; color:#ffc8d0; padding:3px 0; display:flex; gap:6px;"><span style="color:#ff3366;">!</span> {c}</div>', unsafe_allow_html=True)

    with pt_tab3:
        st.markdown('<div class="section-title">⏰ Exercise Alarms</div>', unsafe_allow_html=True)
        st.markdown('<div class="banner banner-info">🔊 Audio alarms play directly in your browser. Click <strong>Test Alarm</strong> to verify your volume.</div>', unsafe_allow_html=True)

        now = datetime.now()
        now_min = now.hour * 60 + now.minute

        for i, alarm in enumerate(st.session_state.alarms):
            if not alarm.get("active", True): continue
            alarm_min = int(alarm["time"].split(":")[0]) * 60 + int(alarm["time"].split(":")[1])
            diff_min = alarm_min - now_min
            if diff_min < 0: diff_min += 1440
            alarm_key = f"{i}_{alarm['time']}_{now.strftime('%Y-%m-%d')}"
            if diff_min <= 1 and alarm_key not in st.session_state.alarm_triggered_ids:
                play_alarm_sound(f"Time for {alarm['exercise']}!", repeat=3)
                st.session_state.alarm_triggered_ids.add(alarm_key)

        col_form, col_list = st.columns([1, 1])

        with col_form:
            st.markdown('<div style="font-size:0.8em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:12px;">Set New Alarm</div>', unsafe_allow_html=True)
            alarm_exercise = st.selectbox("Exercise", list(EXERCISE_LIBRARY.keys()), key="alarm_ex_sel")
            alarm_time_val = st.time_input("Alarm time", value=dtime(8, 0), key="alarm_time_input")
            alarm_repeat   = st.selectbox("Repeat", ["Daily", "Weekdays (Mon-Fri)", "Mon / Wed / Fri", "Once"], key="alarm_repeat_sel")
            alarm_note     = st.text_input("Note (optional)", placeholder="e.g., 10 reps before breakfast", key="alarm_note_inp")
            ca1, ca2 = st.columns(2)
            with ca1:
                if st.button("🔔 Add Alarm", use_container_width=True, key="add_alarm_btn"):
                    st.session_state.alarms.append({
                        "id": len(st.session_state.alarms), "exercise": alarm_exercise,
                        "time": alarm_time_val.strftime("%H:%M"), "repeat": alarm_repeat,
                        "note": alarm_note, "active": True,
                    })
                    st.success(f"✅ Alarm set for {alarm_exercise} at {alarm_time_val.strftime('%H:%M')}")
                    st.rerun()
            with ca2:
                if st.button("🔊 Test Alarm", use_container_width=True, key="test_alarm_btn"):
                    play_alarm_sound("Test alarm!", repeat=2)
                    st.success("🔊 Playing test alarm!")

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class="clock-widget">
              <div style="font-family:'Space Mono',monospace; font-size:0.7em; color:#5a7a9a; letter-spacing:0.12em; margin-bottom:10px;">CURRENT TIME</div>
              <div class="clock-time">{now.strftime("%H:%M:%S")}</div>
              <div class="clock-date">{now.strftime("%A, %d %B %Y")}</div>
            </div>
            """, unsafe_allow_html=True)

        with col_list:
            st.markdown('<div style="font-size:0.8em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:12px;">Your Alarms</div>', unsafe_allow_html=True)
            if not st.session_state.alarms:
                st.markdown('<div class="banner banner-info">No alarms set yet. Add one on the left.</div>', unsafe_allow_html=True)
            else:
                for i, alarm in enumerate(st.session_state.alarms):
                    alarm_min = int(alarm["time"].split(":")[0]) * 60 + int(alarm["time"].split(":")[1])
                    diff_min = alarm_min - now_min
                    if diff_min < 0: diff_min += 1440
                    is_ringing = diff_min <= 1 and alarm["active"]
                    is_soon    = diff_min <= 30 and alarm["active"]
                    card_cls   = "ringing" if is_ringing else ("soon" if is_soon else ("active" if alarm["active"] else ""))
                    st.markdown(f"""
                    <div class="alarm-card {card_cls}">
                      <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                        <div>
                          <div class="alarm-time">{"🔔 " if is_ringing else ""}{alarm['time']}</div>
                          <div class="alarm-exercise">{alarm['exercise']}</div>
                          <div class="alarm-repeat">{alarm['repeat']}</div>
                          {f'<div style="font-size:0.78em; color:#5a7a9a; margin-top:4px;">{alarm["note"]}</div>' if alarm.get("note") else ""}
                        </div>
                        <div style="text-align:right; font-family:Space Mono,monospace;">
                          <div style="font-size:0.7em; color:{'#00e87c' if alarm['active'] else '#5a7a9a'};">
                            {'● ON' if alarm['active'] else '○ OFF'}
                          </div>
                          {f'<div style="font-size:0.72em; color:#ff6666; margin-top:4px; font-weight:700;">RINGING!</div>' if is_ringing else ""}
                          {f'<div style="font-size:0.72em; color:#ffd166; margin-top:4px;">in {diff_min}m</div>' if is_soon and not is_ringing else ""}
                        </div>
                      </div>
                    </div>""", unsafe_allow_html=True)
                    tc1, tc2, tc3 = st.columns(3)
                    with tc1:
                        if st.button("🔊 Ring", key=f"ring_alarm_{i}", use_container_width=True):
                            play_alarm_sound(f"Time for {alarm['exercise']}!", repeat=3)
                    with tc2:
                        if st.button("⏸ Pause" if alarm["active"] else "▶ Resume", key=f"toggle_alarm_{i}", use_container_width=True):
                            st.session_state.alarms[i]["active"] = not alarm["active"]; st.rerun()
                    with tc3:
                        if st.button("🗑 Remove", key=f"del_alarm_{i}", use_container_width=True):
                            st.session_state.alarms.pop(i); st.rerun()

    with pt_tab4:
        st.markdown('<div class="section-title">💊 Medication Tracker</div>', unsafe_allow_html=True)
        st.markdown('<div class="banner banner-info">🔔 Medication alerts play automatically when it\'s time. Ensure your volume is on.</div>', unsafe_allow_html=True)

        now = datetime.now()
        now_min = now.hour * 60 + now.minute

        for i, med in enumerate(st.session_state.medications):
            if med.get("status") == "taken": continue
            med_hour, med_min_val = int(med["time"].split(":")[0]), int(med["time"].split(":")[1])
            med_total_min = med_hour * 60 + med_min_val
            diff = med_total_min - now_min
            if diff < 0: diff += 1440
            med_key = f"med_{i}_{med['time']}_{now.strftime('%Y-%m-%d')}"
            if diff <= 1 and med_key not in st.session_state.med_alarm_triggered_ids:
                play_medication_alert(med.get("name", "Medicine"))
                st.session_state.med_alarm_triggered_ids.add(med_key)

        col_add, col_display = st.columns([1, 1])

        with col_add:
            st.markdown('<div style="font-size:0.8em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:12px;">Add Medication</div>', unsafe_allow_html=True)
            med_name     = st.text_input("Medicine name", placeholder="e.g., Ibuprofen 400mg")
            med_dose     = st.text_input("Dose", placeholder="e.g., 1 tablet")
            med_time_val = st.time_input("Time to take", value=dtime(8, 0))
            med_instr    = st.selectbox("Instructions", ["After meals", "Before meals", "With water", "With milk", "Empty stomach", "As needed"])
            med_order    = st.number_input("Priority (1 = first)", min_value=1, max_value=20, value=1)
            med_note     = st.text_input("Doctor's note (optional)", placeholder="e.g., Take with plenty of water")
            m1, m2 = st.columns(2)
            with m1:
                if st.button("➕ Add Medication", use_container_width=True, key="add_med_btn"):
                    if med_name:
                        med_dt = now.replace(hour=med_time_val.hour, minute=med_time_val.minute, second=0)
                        status = "taken" if now > med_dt else "upcoming"
                        st.session_state.medications.append({
                            "id": len(st.session_state.medications), "name": med_name, "dose": med_dose,
                            "time": med_time_val.strftime("%H:%M"), "instructions": med_instr,
                            "priority": med_order, "note": med_note, "status": status,
                        })
                        st.session_state.medications.sort(key=lambda x: (x["priority"], x["time"]))
                        st.success(f"✅ {med_name} added!")
                        st.rerun()
            with m2:
                if st.button("🔊 Test Alert", use_container_width=True, key="test_med_alert"):
                    play_medication_alert("Test")
                    st.success("🔊 Playing medication alert!")

        with col_display:
            st.markdown('<div style="font-size:0.8em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:12px;">Today\'s Schedule</div>', unsafe_allow_html=True)
            if not st.session_state.medications:
                st.markdown('<div class="banner banner-info">No medications added yet.</div>', unsafe_allow_html=True)
            else:
                prev_priority = None
                for i, med in enumerate(st.session_state.medications):
                    if prev_priority is not None and med["priority"] != prev_priority:
                        st.markdown('<div style="text-align:center; font-size:0.75em; color:#5a7a9a; padding:6px 0; border-top:1px dashed #1a2d4a; margin:8px 0;">⏳ Wait 15–30 min before next priority level</div>', unsafe_allow_html=True)
                    prev_priority = med["priority"]
                    med_total_min = int(med["time"].split(":")[0]) * 60 + int(med["time"].split(":")[1])
                    diff = med_total_min - now_min
                    if diff < 0: diff += 1440
                    is_due_now = diff <= 1
                    is_due_soon = diff <= 30
                    card_extra = "due" if is_due_now and med["status"] == "upcoming" else ("soon" if is_due_soon and med["status"] == "upcoming" else med["status"] if med["status"] in ["taken","missed"] else "")
                    st.markdown(f"""
                    <div class="med-card {card_extra}">
                      <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                        <div>
                          <div class="med-name">#{med['priority']} {med['name']}</div>
                          <div class="med-dose">{med['dose']} • {med['instructions']}</div>
                          {f'<div style="font-size:0.75em; color:#ffd166; margin-top:3px;">{med["note"]}</div>' if med.get("note") else ""}
                          {f'<div style="font-size:0.75em; color:#ff6666; font-weight:700; margin-top:4px;">🔔 TIME TO TAKE!</div>' if is_due_now and med["status"] == "upcoming" else ""}
                          {f'<div style="font-size:0.73em; color:#ffd166; margin-top:3px;">⏳ Due in {diff} min</div>' if is_due_soon and not is_due_now and med["status"] == "upcoming" else ""}
                        </div>
                        <div style="text-align:right;">
                          <div class="med-time">{med['time']}</div>
                          <div style="font-size:0.72em; color:{'#00e87c' if med['status']=='taken' else '#ff3366' if med['status']=='missed' else '#00c6ff'}; margin-top:3px; font-family:Space Mono,monospace;">
                            {'✅' if med['status']=='taken' else '❌' if med['status']=='missed' else '⏳'} {med['status'].upper()}
                          </div>
                        </div>
                      </div>
                    </div>""", unsafe_allow_html=True)
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    with mc1:
                        if st.button("✅", key=f"med_taken_{i}", use_container_width=True):
                            st.session_state.medications[i]["status"] = "taken"; st.rerun()
                    with mc2:
                        if st.button("❌", key=f"med_missed_{i}", use_container_width=True):
                            st.session_state.medications[i]["status"] = "missed"; st.rerun()
                    with mc3:
                        if st.button("🔊", key=f"med_ring_{i}", use_container_width=True):
                            play_medication_alert(med["name"])
                    with mc4:
                        if st.button("🗑", key=f"med_del_{i}", use_container_width=True):
                            st.session_state.medications.pop(i); st.rerun()

    with pt_tab5:
        st.markdown('<div class="section-title">📊 My Progress</div>', unsafe_allow_html=True)

        avg_posture = np.mean(st.session_state.posture_score_history) if st.session_state.posture_score_history else 0
        st.markdown(f"""
        <div class="stat-grid">
          <div class="stat-card"><div class="stat-value">{st.session_state.total_reps_today}</div><div class="stat-label">Total Reps Today</div></div>
          <div class="stat-card" style="animation-delay:0.1s"><div class="stat-value green">{st.session_state.sessions_completed}</div><div class="stat-label">Sessions Done</div></div>
          <div class="stat-card" style="animation-delay:0.2s"><div class="stat-value purple">{avg_posture:.0f}%</div><div class="stat-label">Avg Posture Score</div></div>
          <div class="stat-card" style="animation-delay:0.3s"><div class="stat-value gold">{len([p for p in st.session_state.prescriptions if p.get('patient') == name])}</div><div class="stat-label">Prescriptions</div></div>
        </div>
        """, unsafe_allow_html=True)

        my_prescriptions = [p for p in st.session_state.prescriptions if p.get("patient") == name]
        if my_prescriptions:
            st.markdown('<div class="section-title" style="margin-top:1rem;">📋 My Prescriptions</div>', unsafe_allow_html=True)
            for p in my_prescriptions:
                icon = "🏋️" if p.get("type") == "exercise" else "💊"
                item = p.get("exercise", p.get("medicine", "N/A"))
                detail = f"{p.get('reps','')}" + (f" reps × {p.get('frequency','')}×/wk" if p.get("type") == "exercise" else f" — {p.get('frequency','')}")
                st.markdown(f"""
                <div class="rx-card">
                  <div class="rx-icon">{icon}</div>
                  <div class="rx-content">
                    <div class="rx-title">{item}</div>
                    <div class="rx-detail">{detail}</div>
                    {f'<div class="rx-detail" style="margin-top:4px; color:#8aadcc;">{p.get("note","")}</div>' if p.get("note") else ""}
                  </div>
                  <div class="rx-badge">{p.get('date','')}</div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="banner banner-info">No prescriptions yet — your doctor will add them here.</div>', unsafe_allow_html=True)

        st.markdown("---")
        if os.path.exists("physio_report.xlsx"):
            data = pd.read_excel("physio_report.xlsx")
            st.markdown('<div class="section-title">📋 Session History</div>', unsafe_allow_html=True)
            st.dataframe(data, use_container_width=True)
            col1, col2 = st.columns(2)
            with col1:
                progress = data.groupby("Exercise")["Completed"].sum().reset_index()
                fig, ax = plt.subplots(figsize=(5, 3.5))
                palette = ["#00c6ff", "#00ffe7", "#a855f7", "#ffd166", "#ff6b6b"]
                ax.barh(progress["Exercise"], progress["Completed"],
                        color=[palette[i % len(palette)] for i in range(len(progress))], height=0.6)
                ax.set_facecolor("#0c1526"); fig.patch.set_facecolor("#04070f")
                ax.tick_params(colors="#5a7a9a"); ax.spines[:].set_color("#1a2d4a")
                plt.tight_layout(); st.pyplot(fig)
            with col2:
                if "ML_Prediction" in data.columns:
                    fig2, ax2 = plt.subplots(figsize=(4, 3.5))
                    counts = data["ML_Prediction"].value_counts()
                    ax2.pie(counts.values, labels=counts.index, colors=["#00e87c", "#ff3366"],
                            autopct="%1.0f%%", startangle=90,
                            textprops={"color": "#c8deff", "fontsize": 9},
                            wedgeprops={"edgecolor": "#04070f", "linewidth": 2})
                    fig2.patch.set_facecolor("#04070f"); st.pyplot(fig2)
        else:
            st.markdown('<div class="banner banner-info">No session data yet. Complete an exercise session to see your progress.</div>', unsafe_allow_html=True)


# =========================
# DOCTOR DASHBOARD
# =========================

else:
    dr_tab1, dr_tab2, dr_tab3, dr_tab4, dr_tab5 = st.tabs([
        "👥  Patients",
        "📝  Prescribe",
        "📊  Analytics",
        "🗒️  Clinical Notes",
        "🤖  AI Chatbot"
    ])

    with dr_tab1:
        st.markdown('<div class="section-title">👥 Patient Roster</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="stat-grid" style="margin-bottom:1.5rem;">
          <div class="stat-card"><div class="stat-value">{len(SAMPLE_PATIENTS)}</div><div class="stat-label">Active Patients</div></div>
          <div class="stat-card" style="animation-delay:0.1s"><div class="stat-value green">{int(np.mean([p['adherence'] for p in SAMPLE_PATIENTS]))}%</div><div class="stat-label">Avg Adherence</div></div>
          <div class="stat-card" style="animation-delay:0.2s"><div class="stat-value">{int(np.mean([p['posture'] for p in SAMPLE_PATIENTS]))}%</div><div class="stat-label">Avg Posture</div></div>
          <div class="stat-card" style="animation-delay:0.3s"><div class="stat-value gold">{sum(p['sessions'] for p in SAMPLE_PATIENTS)}</div><div class="stat-label">Total Sessions</div></div>
        </div>
        """, unsafe_allow_html=True)

        cols = st.columns(2)
        for i, pt in enumerate(SAMPLE_PATIENTS):
            with cols[i % 2]:
                initials = "".join(n[0] for n in pt["name"].split())
                adherence_color = "#00e87c" if pt["adherence"] >= 85 else ("#ffd166" if pt["adherence"] >= 60 else "#ff3366")
                st.markdown(f"""
                <div class="pt-card" style="animation-delay:{i*0.1}s">
                  <div style="display:flex; gap:12px; align-items:center; margin-bottom:12px;">
                    <div class="pt-avatar">{initials}</div>
                    <div>
                      <div class="pt-name">{pt['name']}</div>
                      <div class="pt-meta">{pt['age']} yrs &nbsp;•&nbsp; {pt['condition']}</div>
                    </div>
                  </div>
                  <div class="pt-stats">
                    <div class="pt-stat"><div class="pt-stat-val">{pt['sessions']}</div><div class="pt-stat-lbl">Sessions</div></div>
                    <div class="pt-stat"><div class="pt-stat-val">{pt['posture']}%</div><div class="pt-stat-lbl">Posture</div></div>
                    <div class="pt-stat"><div class="pt-stat-val" style="color:{adherence_color};">{pt['adherence']}%</div><div class="pt-stat-lbl">Adherence</div></div>
                  </div>
                  <div class="progress-bar-wrap">
                    <div class="progress-bar-fill" style="width:{pt['adherence']}%;"></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    with dr_tab2:
        st.markdown('<div class="section-title">📝 Prescribe Exercise & Medication</div>', unsafe_allow_html=True)
        real_patients = get_real_patients()
        real_patient_names = [p["name"] for p in real_patients]

        if not real_patient_names:
            st.markdown('<div class="banner banner-warn">⚠️ No patient sessions recorded yet. Patients appear here after completing exercises in the Patient dashboard.</div>', unsafe_allow_html=True)
        else:
            col_ex, col_med = st.columns(2)
            with col_ex:
                st.markdown('<div style="font-size:0.78em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:12px;">Prescribe Exercise</div>', unsafe_allow_html=True)
                presc_patient = st.selectbox("Patient", real_patient_names, key="presc_pt")
                presc_ex      = st.selectbox("Exercise", list(EXERCISE_LIBRARY.keys()), key="presc_ex")
                presc_reps    = st.number_input("Reps per session", 1, 50, 10, key="presc_reps")
                presc_freq    = st.number_input("Sessions per week", 1, 7, 3, key="presc_freq")
                presc_weeks   = st.number_input("Duration (weeks)", 1, 24, 4, key="presc_weeks")
                presc_note    = st.text_area("Clinical notes", placeholder="Pain limits, modifications, precautions...", key="presc_note", height=80)
                if st.button("✅ Prescribe Exercise", use_container_width=True, key="btn_presc_ex"):
                    st.session_state.prescriptions.append({
                        "type": "exercise", "patient": presc_patient, "exercise": presc_ex,
                        "reps": presc_reps, "frequency": presc_freq, "weeks": presc_weeks,
                        "note": presc_note, "date": datetime.now().strftime("%Y-%m-%d"), "doctor": name,
                    })
                    st.success(f"✅ Prescribed {presc_ex} for {presc_patient}")

            with col_med:
                st.markdown('<div style="font-size:0.78em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:12px;">Prescribe Medication</div>', unsafe_allow_html=True)
                med_presc_patient  = st.selectbox("Patient", real_patient_names, key="med_presc_pt")
                med_presc_name     = st.text_input("Medicine name", placeholder="e.g., Diclofenac 50mg", key="med_presc_name")
                med_presc_freq     = st.selectbox("Frequency", ["Once daily", "Twice daily", "Three times daily", "As needed"], key="med_presc_freq")
                med_presc_priority = st.number_input("Priority order", 1, 10, 1, key="med_presc_prio")
                med_presc_instr    = st.text_input("Instructions", placeholder="e.g., After meals with water", key="med_presc_instr")
                med_presc_dur      = st.text_input("Duration", placeholder="e.g., 7 days, 2 weeks", key="med_presc_dur")
                med_presc_note     = st.text_area("Notes", placeholder="Allergies, interactions...", key="med_presc_note", height=80)
                if st.button("✅ Prescribe Medication", use_container_width=True, key="btn_presc_med"):
                    if med_presc_name:
                        st.session_state.prescriptions.append({
                            "type": "medication", "patient": med_presc_patient, "medicine": med_presc_name,
                            "frequency": med_presc_freq, "priority": med_presc_priority,
                            "instructions": med_presc_instr, "duration": med_presc_dur,
                            "note": med_presc_note, "date": datetime.now().strftime("%Y-%m-%d"), "doctor": name,
                        })
                        st.success(f"✅ Prescribed {med_presc_name} for {med_presc_patient}")

            if st.session_state.prescriptions:
                st.markdown("---")
                st.markdown('<div class="section-title">📋 Prescription History</div>', unsafe_allow_html=True)
                presc_df_rows = []
                for p in st.session_state.prescriptions:
                    if p["type"] == "exercise":
                        presc_df_rows.append({"Type": "🏋️ Exercise", "Patient": p["patient"], "Item": p["exercise"],
                                              "Detail": f"{p['reps']} reps × {p['frequency']}×/wk × {p['weeks']}wk",
                                              "Date": p["date"], "Doctor": p["doctor"]})
                    else:
                        presc_df_rows.append({"Type": "💊 Medication", "Patient": p["patient"], "Item": p["medicine"],
                                              "Detail": f"{p['frequency']} — Priority #{p['priority']} — {p['duration']}",
                                              "Date": p["date"], "Doctor": p["doctor"]})
                st.dataframe(pd.DataFrame(presc_df_rows), use_container_width=True)

    with dr_tab3:
        st.markdown('<div class="section-title">📊 Clinic Analytics</div>', unsafe_allow_html=True)
        real_patients = get_real_patients()

        if not real_patients:
            st.markdown('<div class="banner banner-warn">⚠️ No patient data yet. Analytics populate once patients complete sessions.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="stat-grid">
              <div class="stat-card"><div class="stat-value">{len(real_patients)}</div><div class="stat-label">Active Patients</div></div>
              <div class="stat-card" style="animation-delay:0.1s"><div class="stat-value green">{int(np.mean([p['adherence'] for p in real_patients]))}%</div><div class="stat-label">Avg Adherence</div></div>
              <div class="stat-card" style="animation-delay:0.2s"><div class="stat-value purple">{int(np.mean([p['posture'] for p in real_patients]))}%</div><div class="stat-label">Avg Posture</div></div>
              <div class="stat-card" style="animation-delay:0.3s"><div class="stat-value gold">{sum(p['sessions'] for p in real_patients)}</div><div class="stat-label">Total Sessions</div></div>
            </div>
            """, unsafe_allow_html=True)

    with dr_tab4:
        st.markdown('<div class="section-title">🗒️ Clinical Notes</div>', unsafe_allow_html=True)
        real_patients = get_real_patients()
        real_patient_names = [p["name"] for p in real_patients]

        col_note_form, col_note_list = st.columns([1, 1])

        with col_note_form:
            st.markdown('<div style="font-size:0.78em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:12px;">Add Clinical Note</div>', unsafe_allow_html=True)
            if not real_patient_names:
                st.markdown('<div class="banner banner-warn">⚠️ No patients yet. Notes can be added once patients complete sessions.</div>', unsafe_allow_html=True)
            else:
                note_patient = st.selectbox("Patient", real_patient_names, key="note_pt")
                note_type    = st.selectbox("Note type", ["Progress note", "Assessment", "Treatment plan", "Medication review", "Discharge note"], key="note_type")
                note_text    = st.text_area("Clinical observation", placeholder="e.g., Patient shows improved knee flexion range...", height=120, key="note_text")
                note_pain    = st.slider("Reported pain level (0–10)", 0, 10, 3, key="note_pain")
                note_mood    = st.selectbox("Patient mood", ["Good", "Neutral", "Anxious", "In pain", "Motivated"], key="note_mood")
                if st.button("💾 Save Note", use_container_width=True, key="save_note_btn"):
                    if note_text:
                        note_record = {
                            "patient": note_patient, "type": note_type, "text": note_text,
                            "pain": note_pain, "mood": note_mood,
                            "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "doctor": name,
                        }
                        st.session_state.doctor_notes_list.append(note_record)
                        notes_file = "doctor_notes.json"
                        try:
                            with open(notes_file, "r") as f: existing_notes = json.load(f)
                        except: existing_notes = []
                        existing_notes.append(note_record)
                        with open(notes_file, "w") as f: json.dump(existing_notes, f)
                        st.success("✅ Note saved!")
                        st.rerun()

        with col_note_list:
            st.markdown('<div style="font-size:0.78em; text-transform:uppercase; letter-spacing:0.1em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:12px;">Recent Notes</div>', unsafe_allow_html=True)
            all_notes = list(st.session_state.doctor_notes_list)
            if os.path.exists("doctor_notes.json"):
                try:
                    with open("doctor_notes.json", "r") as f:
                        saved_notes = json.load(f)
                    for sn in saved_notes:
                        if sn not in all_notes: all_notes.append(sn)
                except: pass
            if not all_notes:
                st.markdown('<div class="banner banner-info">No notes yet. Add one on the left.</div>', unsafe_allow_html=True)
            else:
                for n in reversed(all_notes[-10:]):
                    pain_val = n.get("pain", 5)
                    pain_color = "#00e87c" if pain_val <= 3 else ("#ffd166" if pain_val <= 6 else "#ff3366")
                    st.markdown(f"""
                    <div class="note-card">
                      <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">
                        <div class="note-patient">{n['patient']}</div>
                        <div class="note-date">{n['date']}</div>
                      </div>
                      <div>
                        <span class="note-type">{n.get('type','')}</span>
                        <span class="note-mood">{n.get('mood','')}</span>
                        <span class="note-pain" style="background:rgba(255,255,255,0.04); border:1px solid {pain_color}40; color:{pain_color};">Pain {n.get('pain','—')}/10</span>
                      </div>
                      <div class="note-text">{n.get('text','')}</div>
                    </div>""", unsafe_allow_html=True)

    # ── TAB 5: AI CHATBOT (HYBRID RAG) ──────────────────────────────────────
    with dr_tab5:
        st.markdown('<div class="section-title">🤖 AI Clinical Assistant — Hybrid RAG</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="groq-header">
          <div class="groq-icon">⚡</div>
          <div>
            <div class="groq-title">Powered by Groq LLM + Hybrid RAG Pipeline</div>
            <div class="groq-desc">
              FAISS vector search (k=5, distance-filtered) &nbsp;•&nbsp;
              Structured context retrieval &nbsp;•&nbsp;
              Rule-based knowledge overlay &nbsp;•&nbsp;
              50+ condition-exercise pairs in knowledge base
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # RAG system info panel
        with st.expander("🔬 RAG Architecture Details", expanded=False):
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.markdown(f"""
                **🗄️ Vector Store**
                - Model: `all-MiniLM-L6-v2`
                - Index: FAISS FlatL2
                - Records: `{len(rag_df)}`
                - Retrieval k: `5`
                - Distance threshold: `< 1.5`
                """)
            with rc2:
                st.markdown(f"""
                **📋 Structured Context**
                - Fields: Condition, Exercise,
                  Description, Body Part,
                  Contraindications, Tips
                - Format: Labelled key-value
                - Fallback: Rule-based KB
                """)
            with rc3:
                st.markdown(f"""
                **🧠 Hybrid RAG**
                - Layer 1: FAISS semantic search
                - Layer 2: Rule-based condition match
                - Conditions covered: `{len(PHYSIO_KNOWLEDGE_BASE['conditions'])}`
                - Exercises in KB: `{len(PHYSIO_KNOWLEDGE_BASE['exercises'])}`
                """)

        with st.expander("⚙️ Chatbot Settings", expanded=False):
            cfg_col1, cfg_col2 = st.columns([2, 1])
            with cfg_col1:
                real_patients_for_ctx = get_real_patients()
                ctx_options = ["None"] + [p["name"] for p in real_patients_for_ctx]
                selected_pt_for_ctx = st.selectbox("🧑‍⚕️ Load patient context (optional)", ctx_options, key="groq_ctx_patient_sel")
                if selected_pt_for_ctx != "None":
                    pt_data = next((p for p in real_patients_for_ctx if p["name"] == selected_pt_for_ctx), None)
                    if pt_data:
                        st.session_state.groq_selected_patient_context = (
                            f"Patient: {pt_data['name']}, Age: {pt_data['age']}, "
                            f"Condition: {pt_data['condition']}, Sessions: {pt_data['sessions']}, "
                            f"Posture score: {pt_data['posture']}%, Adherence: {pt_data['adherence']}%"
                        )
                        st.markdown(f'<div class="banner banner-info">📋 Context loaded: <strong>{selected_pt_for_ctx}</strong> — {pt_data["condition"]}</div>', unsafe_allow_html=True)
                else:
                    st.session_state.groq_selected_patient_context = ""
            with cfg_col2:
                st.session_state.groq_temperature = st.slider(
                    "🌡️ Response creativity", min_value=0.1, max_value=1.0,
                    value=st.session_state.groq_temperature, step=0.1,
                    key="groq_temp_slider"
                )
                st.caption(f"Temp: {st.session_state.groq_temperature:.1f} | {GROQ_MODEL}")

        suggestions = [
            "Frozen shoulder exercises?", "Knee OA safe exercises?",
            "Lower back rehab protocol?", "Cobra pose contraindications?",
            "Post rotator cuff repair?", "Arthritis exercise frequency?",
            "Sciatica management plan?", "Hip pain rehab exercises?",
            "Hamstring stretching tips?", "Posture correction exercises?",
            "Back pain cobra or child's pose?", "Overtraining signs in rehab?",
        ]
        st.markdown('<div style="font-size:0.75em; color:#5a7a9a; font-family:Space Mono,monospace; margin-bottom:8px; letter-spacing:0.08em;">QUICK CLINICAL QUERIES</div>', unsafe_allow_html=True)
        cols_sug = st.columns(4)
        for i, sug in enumerate(suggestions):
            if cols_sug[i % 4].button(sug, key=f"groq_sug_{i}", use_container_width=True):
                st.session_state.groq_chat_history.append({"role": "user", "content": sug})
                with st.spinner("⚡ Querying Hybrid RAG + Groq LLM..."):
                    reply = generate_ai_response(sug, st.session_state.groq_chat_history)
                st.session_state.groq_chat_history.append({"role": "assistant", "content": reply})
                st.rerun()

        st.markdown("---")

        # Chat window
        chat_html_msgs = ""
        if not st.session_state.groq_chat_history:
            chat_html_msgs = """
            <div class="chat-empty">
              <div class="chat-empty-icon">🏥</div>
              <div style="font-family:'Syne',sans-serif; font-weight:700; color:#c8deff; font-size:1.05em;">Start a clinical conversation</div>
              <div style="font-size:0.85em; margin-top:8px; line-height:1.6;">
                Ask about exercises, conditions, rehabilitation protocols,<br>
                contraindications, or any physiotherapy topic.<br>
                <span style="color:#a855f7; font-family:'Space Mono',monospace; font-size:0.9em;">
                  Hybrid RAG active — FAISS + rule-based knowledge
                </span>
              </div>
            </div>"""
        else:
            for msg in st.session_state.groq_chat_history:
                if msg["role"] == "user":
                    chat_html_msgs += f"""
                    <div class="msg-user">
                      <div class="bubble">👨‍⚕️ {msg['content']}</div>
                    </div>"""
                else:
                    content = msg['content'].replace('\n', '<br>')
                    chat_html_msgs += f"""
                    <div class="msg-bot">
                      <div class="bot-avatar">⚕️</div>
                      <div>
                        <div class="bubble">{content}</div>
                        <span class="groq-badge">⚡ Groq · {GROQ_MODEL}</span>
                        <span class="rag-badge">🔬 Hybrid RAG · k=5</span>
                      </div>
                    </div>"""

        st.markdown(f'<div class="chat-window">{chat_html_msgs}</div>', unsafe_allow_html=True)

        input_col, btn_col, clear_col = st.columns([5, 1, 1])
        with input_col:
            user_input = st.text_input(
                "", key="groq_chat_input",
                placeholder="Ask a clinical question — e.g., What exercises are safe for knee OA with sciatica?",
                label_visibility="collapsed"
            )
        with btn_col:
            send_clicked = st.button("📤 Send", use_container_width=True, key="groq_send_btn")
        with clear_col:
            if st.button("🗑 Clear", use_container_width=True, key="groq_clear_btn"):
                st.session_state.groq_chat_history = []; st.rerun()

        if send_clicked and user_input.strip():
            user_query = user_input.strip()
            st.session_state.groq_chat_history.append({"role": "user", "content": user_query})
            with st.spinner("⚡ Hybrid RAG retrieval + Groq LLM generating response..."):
                ai_reply = generate_ai_response(user_query, st.session_state.groq_chat_history)
            st.session_state.groq_chat_history.append({"role": "assistant", "content": ai_reply})
            st.rerun()

    if st.session_state.groq_chat_history:
        total_msgs = len(st.session_state.groq_chat_history)
        user_msgs  = sum(1 for m in st.session_state.groq_chat_history if m["role"] == "user")
        st.markdown(f"""
        <div style="color:#5a7a9a; font-size:0.75em; text-align:right; margin-top:6px;
        font-family:'Space Mono',monospace; letter-spacing:0.04em;">
        💬 {total_msgs} msgs ({user_msgs} queries) &nbsp;|&nbsp;
        ⚡ {GROQ_MODEL} &nbsp;|&nbsp;
        🌡️ T={st.session_state.groq_temperature} &nbsp;|&nbsp;
        🔬 Hybrid RAG k=5
        </div>""", unsafe_allow_html=True)


# =========================
# DOCTOR — PATIENT SESSION VIEWER
# =========================

if st.session_state.dashboard_role == "Doctor":
    st.markdown("---")
    st.markdown('<div class="section-title">👨‍⚕️ Patient Session Viewer</div>', unsafe_allow_html=True)

    patients_list = list(set([s["Patient"] for s in st.session_state.session_log]))
    if not patients_list:
        st.markdown('<div class="banner banner-info">No patient session data recorded yet.</div>', unsafe_allow_html=True)
    else:
        selected_patient = st.selectbox("Select Patient", patients_list, key="dr_pt_selector_bottom")
        patient_sessions = [s for s in st.session_state.session_log if s["Patient"] == selected_patient]
        if patient_sessions:
            df = pd.DataFrame(patient_sessions)
            st.dataframe(df, use_container_width=True)
            col_a, col_b = st.columns(2)
            with col_a:
                fig_pt, ax_pt = plt.subplots(figsize=(5, 2.5))
                ax_pt.plot(range(len(df)), df["Completed"], color="#00c6ff", linewidth=2, marker="o", markersize=4)
                ax_pt.fill_between(range(len(df)), df["Completed"], alpha=0.1, color="#00c6ff")
                ax_pt.set_facecolor("#0c1526"); fig_pt.patch.set_facecolor("#04070f")
                ax_pt.tick_params(colors="#5a7a9a"); ax_pt.spines[:].set_color("#1a2d4a")
                plt.tight_layout(); st.pyplot(fig_pt)
            with col_b:
                fig_pt2, ax_pt2 = plt.subplots(figsize=(5, 2.5))
                ax_pt2.plot(range(len(df)), df["Avg_Posture_Score"], color="#00ffe7", linewidth=2, marker="o", markersize=4)
                ax_pt2.fill_between(range(len(df)), df["Avg_Posture_Score"], alpha=0.1, color="#00ffe7")
                ax_pt2.set_facecolor("#0c1526"); fig_pt2.patch.set_facecolor("#04070f")
                ax_pt2.tick_params(colors="#5a7a9a"); ax_pt2.spines[:].set_color("#1a2d4a")
                plt.tight_layout(); st.pyplot(fig_pt2)

        st.markdown('<div class="section-title" style="margin-top:1rem;">📝 Quick Prescription</div>', unsafe_allow_html=True)
        qp_ex   = st.selectbox("Exercise", list(EXERCISE_LIBRARY.keys()), key="qp_ex_bottom")
        qp_reps = st.number_input("Reps", 1, 50, 10, key="qp_reps_bottom")
        qp_note = st.text_input("Note", key="qp_note_bottom")
        if st.button("➕ Add Quick Prescription", key="qp_btn_bottom"):
            st.session_state.prescriptions.append({
                "type": "exercise", "patient": selected_patient, "exercise": qp_ex,
                "reps": qp_reps, "note": qp_note,
                "date": datetime.now().strftime("%Y-%m-%d"), "doctor": name,
                "frequency": 3, "weeks": 4,
            })
            st.success(f"✅ Prescription added for {selected_patient}!")