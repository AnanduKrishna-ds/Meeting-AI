import os
import faiss
import numpy as np
import requests
from dotenv import load_dotenv
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
API_URL = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
def get_embedding(text: str):
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    response = requests.post(API_URL, headers=headers, json={"inputs": text})
    return response.json()

# global storage
current_index = None
current_chunks = []

def store_transcript(transcript: str):
    global current_index, current_chunks

    # split into chunks
    sentences = transcript.split(". ")
    current_chunks = [s.strip() for s in sentences if s.strip()]

    # convert to vectors using HuggingFace API
    embeddings = [get_embedding(chunk) for chunk in current_chunks]
    embeddings = np.array(embeddings).astype('float32')

    # store in FAISS
    dimension = embeddings.shape[1]
    current_index = faiss.IndexFlatL2(dimension)
    current_index.add(embeddings)

    #print(f"Stored {len(current_chunks)} chunks in FAISS")

def search_transcript(question: str, top_k: int = 3) -> str:
    global current_index, current_chunks

    if current_index is None:
        return "No transcript stored yet!"

    question_embedding = get_embedding(question)
    question_embedding = np.array([question_embedding]).astype('float32')

    distances, indices = current_index.search(question_embedding, top_k)
    relevant_chunks = [current_chunks[i] for i in indices[0]]

    return " ".join(relevant_chunks)