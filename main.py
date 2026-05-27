from fastapi import FastAPI

from services.gemini_service import ask_ai, rag_answer

from pydantic import BaseModel


app = FastAPI()


@app.get("/")
def root():

    return {"message": "hello world"}


class ChatRequest(BaseModel):
    prompt: str


class BotRequest(BaseModel):
    query: str


@app.post("/chat")
def chat(payload: ChatRequest):

    answer = ask_ai(payload.prompt)

    return {"answer": answer}


@app.post("/bot")
def bot(payload: BotRequest):

    context, answer = rag_answer(payload.query)

    return {"context": context, "answer": answer}
