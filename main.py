import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from rag_pipeline import initialize, answer_question
from dotenv import load_dotenv


# ========= Lifespan: runs once at startup =========

load_dotenv()
OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[startup] initializing RAG pipeline...")
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
    initialize()
    print("[startup] ready to serve requests")
    yield
    print("[shutdown] goodbye")


app = FastAPI(title="LangGraph RAG API", lifespan=lifespan)


# ========= Request / Response models =========
class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    title: str | None
    url: str | None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]


# ========= Endpoints =========
@app.get("/")
def root():
    return {"status": "ok", "usage": "POST /ask with {\"question\": \"...\"}"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    return answer_question(req.question)


# ========= Run =========
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)