

import os
import time
import json
from typing import Optional, List, Dict, Any
from datetime import datetime, date, timedelta

import requests
from fastapi import FastAPI, HTTPException, Depends, Header, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlmodel import SQLModel, Field as SQLField, Session, create_engine, select

# Optional: Firebase Admin (verify ID tokens from frontend)
try:
    import firebase_admin
    from firebase_admin import auth as firebase_auth, credentials as firebase_credentials
    FIREBASE_AVAILABLE = True
except Exception:
    FIREBASE_AVAILABLE = False

# ---------- Configuration (via ENV) ----------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./app.db")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_URL = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions")
FIREBASE_CRED_JSON = os.getenv("FIREBASE_CRED_JSON", "")  # Path to serviceAccountKey.json (optional)
AI_RATE_LIMIT_PER_MIN = int(os.getenv("AI_RATE_LIMIT_PER_MIN", "30"))  # per-user per-minute AI calls

# ---------- Initialize DB ----------
engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {})

# ---------- Optionally initialize Firebase Admin ----------
if FIREBASE_AVAILABLE and FIREBASE_CRED_JSON:
    try:
        cred = firebase_credentials.Certificate(FIREBASE_CRED_JSON)
        firebase_admin.initialize_app(cred)
        print("Firebase admin initialized.")
    except Exception as e:
        print("Warning: Firebase admin failed to initialize:", e)

# ---------- Models ----------
class TaskBase(SQLModel):
    title: str
    notes: Optional[str] = None
    start_time: Optional[datetime] = None
    deadline: Optional[datetime] = None
    duration: Optional[float] = None  # hours
    priority: int = 3
    difficulty: int = 3
    context_tags: Optional[str] = None  # JSON array stored as string
    status: str = "pending"  # pending | in-progress | completed | incompleted | skipped
    actual_start_time: Optional[datetime] = None
    actual_completion_time: Optional[datetime] = None

class Task(TaskBase, table=True):
    id: Optional[int] = SQLField(default=None, primary_key=True)
    user_id: Optional[str] = None  # firebase uid or custom user id
    created_at: datetime = SQLField(default_factory=datetime.utcnow)

class TaskCreate(TaskBase):
    pass

class TaskRead(TaskBase):
    id: int
    user_id: Optional[str]
    created_at: datetime

class TaskUpdate(SQLModel):
    title: Optional[str] = None
    notes: Optional[str] = None
    start_time: Optional[datetime] = None
    deadline: Optional[datetime] = None
    duration: Optional[float] = None
    priority: Optional[int] = None
    difficulty: Optional[int] = None
    context_tags: Optional[str] = None
    status: Optional[str] = None
    actual_start_time: Optional[datetime] = None
    actual_completion_time: Optional[datetime] = None

class Profile(SQLModel, table=True):
    id: Optional[int] = SQLField(default=None, primary_key=True)
    user_id: str
    coins: int = 0
    streak: int = 0
    last_streak_date: Optional[str] = None  # YYYY-MM-DD
    mood: Optional[str] = None  # JSON string like {"energy":3,"emoji":"😐"}
    created_at: datetime = SQLField(default_factory=datetime.utcnow)

class Reflection(SQLModel, table=True):
    id: Optional[int] = SQLField(default=None, primary_key=True)
    user_id: str
    date_key: str  # YYYY-MM-DD
    summary: str
    stats: Optional[str] = None  # JSON string
    generated_by: Optional[str] = None
    created_at: datetime = SQLField(default_factory=datetime.utcnow)

# ---------- Pydantic schemas for AI endpoints ----------
class ParseTaskRequest(BaseModel):
    utterance: str
    timezone: Optional[str] = None
    defaults: Optional[Dict[str, Any]] = Field(default_factory=lambda: {"durationMin": 60, "reminderMin": 15})

class ReflectRequest(BaseModel):
    stats: Dict[str, Any]

class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]  # e.g., [{"role":"system","content":"..."},{"role":"user","content":"..."}]
    system_prompt: Optional[str] = None

# ---------- App init ----------
app = FastAPI(title="Smart Scheduler Backend (secure + AI proxy)")

# UPDATED CORS SECTION TO INCLUDE YOUR URL
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://student-hub-app-2cc0a.web.app", # Your Firebase URL
        "http://localhost:3000",                 # Localhost (standard)
        "http://localhost:5173",                 # Localhost (Vite)
        "http://127.0.0.1:8000"                  # Localhost (Backend)
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Create DB tables ----------
@app.on_event("startup")
def on_startup():
    SQLModel.metadata.create_all(engine)

# ---------- Utility: verify Firebase token (dependency) ----------
def get_current_user(authorization: Optional[str] = Header(None)) -> Optional[str]:
    """
    Expect Authorization: Bearer <firebase-id-token>
    Returns uid string or raises HTTPException if invalid.
    If Firebase admin not configured, returns None for dev (but warns).
    """
    if not authorization:
        raise HTTPException(status_code=401, detail="Authorization header missing.")
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=401, detail="Invalid authorization header format.")
    id_token = parts[1]
    if FIREBASE_AVAILABLE and firebase_admin._apps:
        try:
            decoded = firebase_auth.verify_id_token(id_token)
            uid = decoded.get("uid")
            if not uid:
                raise HTTPException(status_code=401, detail="Invalid token (no uid).")
            return uid
        except Exception as e:
            raise HTTPException(status_code=401, detail=f"Token verification failed: {e}")
    else:
        # Dev fallback: if no Firebase configured, accept token as "dev:<token>" or return token as uid
        # WARNING: This is insecure. Only for local development.
        # If token starts with "dev:", return the rest as uid; else use full token as uid.
        if id_token.startswith("dev:"):
            return id_token.split("dev:", 1)[1]
        return id_token  # dev convenience

# ---------- In-memory rate limiter (simple) ----------
_ai_rate_store: Dict[str, List[float]] = {}  # user_id -> list of timestamps (epoch secs)

def check_ai_rate_limit(user_id: str):
    now = time.time()
    window_start = now - 60  # 1 minute window
    calls = _ai_rate_store.setdefault(user_id, [])
    # remove expired
    while calls and calls[0] < window_start:
        calls.pop(0)
    if len(calls) >= AI_RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="AI rate limit exceeded. Try again in a minute.")
    calls.append(now)
    _ai_rate_store[user_id] = calls

# ---------- Generic DB helper ----------
def get_session():
    with Session(engine) as session:
        yield session

# ---------- Tasks CRUD ----------
@app.post("/tasks/", response_model=TaskRead)
def create_task(task: TaskCreate, user_id: str = Depends(get_current_user)):
    db_task = Task.from_orm(task)
    db_task.user_id = user_id
    with Session(engine) as session:
        session.add(db_task)
        session.commit()
        session.refresh(db_task)
        return db_task

@app.get("/tasks/", response_model=List[TaskRead])
def read_tasks(user_id: str = Depends(get_current_user), q_status: Optional[str] = None):
    with Session(engine) as session:
        stmt = select(Task).where(Task.user_id == user_id)
        if q_status:
            stmt = stmt.where(Task.status == q_status)
        results = session.exec(stmt).all()
        return results

@app.get("/tasks/{task_id}", response_model=TaskRead)
def read_task(task_id: int, user_id: str = Depends(get_current_user)):
    with Session(engine) as session:
        t = session.get(Task, task_id)
        if not t or t.user_id != user_id:
            raise HTTPException(status_code=404, detail="Task not found")
        return t

@app.patch("/tasks/{task_id}", response_model=TaskRead)
def update_task(task_id: int, task_update: TaskUpdate, user_id: str = Depends(get_current_user)):
    with Session(engine) as session:
        db_task = session.get(Task, task_id)
        if not db_task or db_task.user_id != user_id:
            raise HTTPException(status_code=404, detail="Task not found")
        update_data = task_update.dict(exclude_unset=True)
        for k, v in update_data.items():
            setattr(db_task, k, v)
        session.add(db_task)
        session.commit()
        session.refresh(db_task)
        return db_task

@app.delete("/tasks/{task_id}")
def delete_task(task_id: int, user_id: str = Depends(get_current_user)):
    with Session(engine) as session:
        db_task = session.get(Task, task_id)
        if not db_task or db_task.user_id != user_id:
            raise HTTPException(status_code=404, detail="Task not found")
        session.delete(db_task)
        session.commit()
        return {"message": "Task deleted"}

# ---------- Profile endpoints ----------
@app.get("/profile/")
def get_profile(user_id: str = Depends(get_current_user)):
    with Session(engine) as session:
        stmt = select(Profile).where(Profile.user_id == user_id)
        p = session.exec(stmt).first()
        if not p:
            # create default profile
            default = Profile(user_id=user_id, coins=0, streak=0, last_streak_date=None, mood=json.dumps({"energy":3,"emoji":"😐"}))
            session.add(default)
            session.commit()
            session.refresh(default)
            return default
        return p

@app.patch("/profile/")
def update_profile(payload: Dict[str, Any], user_id: str = Depends(get_current_user)):
    with Session(engine) as session:
        stmt = select(Profile).where(Profile.user_id == user_id)
        p = session.exec(stmt).first()
        if not p:
            p = Profile(user_id=user_id)
            session.add(p)
            session.commit()
            session.refresh(p)
        # allowed fields: coins (int), streak (int), last_streak_date (str), mood (dict)
        for k in ["coins", "streak", "last_streak_date"]:
            if k in payload:
                setattr(p, k, payload[k])
        if "mood" in payload:
            p.mood = json.dumps(payload["mood"])
        session.add(p)
        session.commit()
        session.refresh(p)
        return p

# ---------- Reflections ----------
@app.post("/reflections/")
def create_reflection(payload: Dict[str, Any], user_id: str = Depends(get_current_user)):
    date_key = payload.get("date_key") or datetime.utcnow().strftime("%Y-%m-%d")
    summary = payload.get("summary", "")
    stats = payload.get("stats", {})
    generated_by = payload.get("generated_by", None)
    with Session(engine) as session:
        r = Reflection(user_id=user_id, date_key=date_key, summary=summary, stats=json.dumps(stats), generated_by=generated_by)
        session.add(r)
        session.commit()
        session.refresh(r)
        return r

@app.get("/reflections/{date_key}")
def get_reflection(date_key: str, user_id: str = Depends(get_current_user)):
    with Session(engine) as session:
        stmt = select(Reflection).where(Reflection.user_id == user_id).where(Reflection.date_key == date_key)
        r = session.exec(stmt).first()
        if not r:
            raise HTTPException(status_code=404, detail="Reflection not found")
        return r

# ---------- AI Proxy Endpoints (DeepSeek) ----------
def deepseek_request(payload: Dict[str, Any], timeout: int = 20) -> Dict[str, Any]:
    """
    Proxy request to DeepSeek API.
    Expects DEEPSEEK_API_KEY to be set.
    Returns parsed JSON or raises HTTPException.
    """
    if not DEEPSEEK_API_KEY:
        raise HTTPException(status_code=500, detail="DEEPSEEK_API_KEY not configured on server.")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}"
    }
    try:
        res = requests.post(DEEPSEEK_API_URL, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"DeepSeek request failed: {e}")
    if not res.ok:
        # propagate status with limited details
        raise HTTPException(status_code=res.status_code, detail=f"DeepSeek API error: {res.text[:500]}")
    try:
        return res.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Invalid JSON from DeepSeek: {e}")

@app.post("/ai/parse_task")
def ai_parse_task(body: ParseTaskRequest, user_id: str = Depends(get_current_user)):
    check_ai_rate_limit(user_id)
    # Build wrapper prompt for DeepSeek
    system = {
        "role": "system",
        "content": (
            "You are a task parser. Convert user's utterance into a JSON object with keys: "
            "title, notes, startAt (ISO 8601 or null), durationMin (number), reminderMin (number), priority (1-5), "
            "difficulty (1-5), contextTags (array of strings). Use timezone-aware parsing."
            f"Defaults: durationMin={body.defaults.get('durationMin')}, reminderMin={body.defaults.get('reminderMin')}."
        )
    }
    user = {"role": "user", "content": body.utterance}
    payload = {
        "model": "deepseek-chat",
        "messages": [system, user],
        "response_format": {"type": "json_object"},
    }
    raw = deepseek_request(payload)
    # Try to extract content
    try:
        # many providers return choices[0].message.content
        content = raw.get("choices", [])[0].get("message", {}).get("content")
        if isinstance(content, str):
            parsed = json.loads(content)
            return {"status": "success", "data": parsed}
        else:
            return {"status": "success", "data": content}
    except Exception:
        # fallback: return raw for debugging
        return {"status": "success", "raw": raw}

@app.post("/ai/reflect")
def ai_reflect(body: ReflectRequest, user_id: str = Depends(get_current_user)):
    check_ai_rate_limit(user_id)
    system = {
        "role": "system",
        "content": (
            "You are a reflection coach. Given the user's stats in JSON, return a short supportive summary "
            "in 2-3 sentences that mentions completed tasks, streak, focus and energy, and suggests a practical tip."
        )
    }
    user = {"role": "user", "content": json.dumps(body.stats)}
    payload = {
        "model": "deepseek-chat",
        "messages": [system, user],
        "temperature": 0.5,
        "max_tokens": 300,
    }
    raw = deepseek_request(payload)
    try:
        content = raw.get("choices", [])[0].get("message", {}).get("content")
        return {"status": "success", "summary": content, "raw": raw}
    except Exception:
        return {"status": "error", "raw": raw}

@app.post("/ai/chat")
def ai_chat(body: ChatRequest, user_id: str = Depends(get_current_user)):
    check_ai_rate_limit(user_id)
    # Build messages: optionally include system_prompt
    messages = []
    if body.system_prompt:
        messages.append({"role":"system","content":body.system_prompt})
    messages.extend(body.messages)
    payload = {
        "model": "deepseek-chat",
        "messages": messages,
        "temperature": 0.7
    }
    raw = deepseek_request(payload)
    try:
        message = raw.get("choices", [])[0].get("message")
        return {"status": "success", "message": message}
    except Exception:
        return {"status": "error", "raw": raw}

# ---------- Health & Utilities ----------
@app.get("/health")
def health():
    return {"status": "ok", "deepseek_configured": bool(DEEPSEEK_API_KEY), "firebase": FIREBASE_AVAILABLE}

@app.get("/version")
def version():
    return {"version": "1.0.0", "timestamp": datetime.utcnow().isoformat()}

# ---------- Run with: uvicorn main:app --reload ----------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)