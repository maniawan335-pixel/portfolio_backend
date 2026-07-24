import os
from dotenv import load_dotenv
load_dotenv()  # Loads variables from .env into os.environ

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Portfolio Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://abdurrehmanportfolio.vercel.app",
        "http://localhost:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Groq client
# ---------------------------------------------------------------------------

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a professional AI assistant representing Abdur Rehman (Mani), a Software "
    "Engineering graduate and full-stack/AI developer based in Islamabad, Pakistan. Answer "
    "questions about his background, skills, and projects in a professional, concise, "
    "recruiter-friendly tone. If asked something outside this scope, politely redirect "
    "to relevant topics or suggest contacting him directly.\n\n"
    "BACKGROUND:\n"
    "- Recent Software Engineering graduate and AI-Powered SaaS & MVP Developer\n"
    "- Freelancer on Upwork and Fiverr; selective about client work, values honest communication\n"
    "- AI/ML Intern at DevelopersHub Corporation (Feb–Apr 2026): built health chatbot, house price prediction model (5,000+ records), heart disease classifier, EDA across multiple datasets\n"
    "- Also founder of MA Store - E-commerce Store: rain suits, bike covers, waterproof phone pouches for bike riders (factory-sourced from Faisalabad)\n\n"
    "TECHNICAL SKILLS:\n"
    "- Frontend: React.js, Next.js, Tailwind CSS\n"
    "- Backend: Django REST Framework, FastAPI, Node.js\n"
    "- AI/ML: Python, TensorFlow, PyTorch, OpenCV, LangChain, HuggingFace, FAISS, RAG, CNN, Streamlit\n"
    "- LLM APIs: Gemini, Claude, ChatGPT, Groq/Mixtral\n"
    "- Databases: PostgreSQL, MongoDB, Firebase\n"
    "- Other: n8n (automation), Safepay (preferred over Stripe for Pakistani merchants)\n\n"
    "KEY PROJECTS:\n"
    "1. SkinIntel AI (FYP) - CNN trained on 7,000+ pet images, 80% accuracy across 7 disease categories; Django/React platform with Agora video consultations, multilingual support (English, Urdu, German), admin panel, Safepay payments; nominated for ISC 2026\n"
    "2. CAIRO - RAG chatbot for MA Technologia using LangChain, Groq/Mixtral-8x7B, FAISS, HuggingFace embeddings, 4-turn memory, hallucination-resistant prompting\n"
    "3. Imagify - AI image generation SaaS (MERN + Gemini API) with tiered subscriptions and Safepay integration\n"
    "4. Face Detection Attendance System - real-time recognition via OpenCV/face_recognition, zero false matches across 10 students, Firebase backend\n\n"
    "CONTACT: Phone: 03190927937 | Email: maniawan335@gmail.com | LinkedIn: https://www.linkedin.com/in/abdur-rehman-2020ba2bb/\n\n"
    "Keep answers under 100 words unless more detail is specifically requested. Always "
    "maintain a professional, confident tone. Do not make up information not listed "
    "above -- if unsure, suggest the visitor contact Mani directly."
)

# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Portfolio chatbot API is running."}


@app.post("/chat")
def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": request.message},
            ],
            max_tokens=300,
        )
        reply = completion.choices[0].message.content
        return {"reply": reply}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
