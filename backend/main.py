from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from backend.models import MeetingResponse,ChatResponse,Question
from backend.transcriber import transcribe_audio
from backend.analyzer import analyze_transcript,answer_question
from backend.rag import store_transcript, search_transcript

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/")
def home():
    return {"message": "Meeting AI backend is running"}

@app.post("/analyze", response_model=MeetingResponse)
async def analyze_meeting(file: UploadFile = File(...)):
    if not file.content_type.startswith("audio/"):
        raise HTTPException(
            status_code=400,
            detail="uploaded file is not audio type please upload an audio file"
        )

    audio_bytes = await file.read()
    transcript = transcribe_audio(audio_bytes,file.filename)
    store_transcript(transcript)
    analysis = analyze_transcript(transcript)

    return MeetingResponse(
        transcript=transcript,
        action_items=analysis["action_items"],
        key_decisions=analysis["key_decisions"],
        follow_ups=analysis["follow_ups"]
    )

@app.post("/chat", response_model=ChatResponse)
async def chat(question: Question):
    context=search_transcript(question.question)
    answer=answer_question(question.question,context)

    return ChatResponse(answer=answer)