import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

def analyze_transcript(transcript: str) -> dict:
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY")
    )

    prompt = ChatPromptTemplate.from_template("""
    You are an AI meeting assistant.
    Analyze the following meeting transcript and extract key information.
    
    You MUST respond in EXACTLY this format and nothing else:
    SUMMARY: <one sentence summary>
    ACTION ITEMS: <item1> | <item2> | <item3>
    KEY DECISIONS: <decision1> | <decision2> | <decision3>
    FOLLOW UPS: <followup1> | <followup2> | <followup3>
    
    STRICT RULES:
    - Each section MUST be on ONE single line only
    - Use ONLY | to separate items, NOT commas or bullet points
    - Do NOT use - or * or numbered lists
    - Do NOT add any extra lines or explanations
    - ACTION ITEMS format: "Name: task by deadline"
    
    Transcript:
    {transcript}
    """)

    chain = prompt | llm
    response = chain.invoke({"transcript": transcript})

    print(response.content)

    lines = response.content.strip().split("\n")

    summary = ""
    action_items = []
    key_decisions = []
    follow_ups = []

    for line in lines:
        line = line.strip()

        if line.startswith("SUMMARY:"):
            summary = line.replace("SUMMARY:", "").strip()
        elif line.startswith("ACTION ITEMS:"):
            raw = line.replace("ACTION ITEMS:", "").strip()
            action_items = [i.strip() for i in raw.split("|") if i.strip()]
        elif line.startswith("KEY DECISIONS:"):
            raw = line.replace("KEY DECISIONS:", "").strip()
            key_decisions = [i.strip() for i in raw.split("|") if i.strip()]
        elif line.startswith("FOLLOW UPS:"):
            raw = line.replace("FOLLOW UPS:", "").strip()
            follow_ups = [i.strip() for i in raw.split("|") if i.strip()]

    return {
        "action_items": action_items,
        "key_decisions": key_decisions,
        "follow_ups": follow_ups
    }


def answer_question(question:str,context:str) -> str:
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY")
    )

    prompt = ChatPromptTemplate.from_template("""
            You are an AI meeting assistant. Answer the user's question based on the meeting transcript context provided.

            Be concise, clear, and helpful. If the context doesn't contain the answer, say so politely.

            Context from meeting transcript:  {context}

            User's question: {question}

            Answer:
            """)
    
    chain= prompt | llm
    response=chain.invoke({"context":context,"question":question})

    print(response.content)

    return response.content