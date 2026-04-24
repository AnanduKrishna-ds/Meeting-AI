from pydantic import BaseModel

class MeetingResponse(BaseModel):
    transcript:str
    action_items:list[str]
    key_decisions:list[str]
    follow_ups:list[str]


class Question(BaseModel):
    question:str

class ChatResponse(BaseModel):
    answer:str