 # 🎙️ Meeting AI Intelligence System

An AI-powered meeting analysis tool that transcribes audio, extracts insights, and answers questions about your meetings.

## Features
- 🎤 Audio transcription using OpenAI Whisper
- 📋 Automatic extraction of action items, key decisions, and follow-ups
- 💬 RAG-powered Q&A chat about your meeting
- ⚡ Fast similarity search using FAISS

## Tech Stack
Python, FastAPI, Whisper, LangChain, Groq, HuggingFace, FAISS

## How to Run
1. Clone the repo
2. Install dependencies
3. Add .env file with GROQ_API_KEY and HF_TOKEN
4. Run: uvicorn backend.main:app --reload
5. Open frontend/index.html
