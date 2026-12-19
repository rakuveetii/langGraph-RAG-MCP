import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from rag_pipeline import initialize, answer_question

from dotenv import load_dotenv


load_dotenv()
GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")


# ========= Lifespan: runs once at startup =========
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[startup] initializing RAG pipeline...")
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY environment variable is not set.")
    initialize()
    print("[startup] ready to serve requests")
    yield
    print("[shutdown] goodbye")


app = FastAPI(title="LangGraph RAG API (Dynamic MCP)", lifespan=lifespan)


# ========= Request / Response models =========
class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    title: str | None
    url: str | None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]        # no 'attempts'


# ========= Endpoints =========
@app.get("/")
def root():
    return {
        "status": "ok",
        "usage": "POST /ask with {\"question\": \"...\"}",
        "note":  "Each request fetches fresh docs from Microsoft Learn MCP based on your query.",
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    return answer_question(req.question)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)