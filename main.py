import os
from typing import AsyncGenerator, Dict, List, Optional

import uvicorn
from Agent import AgentCRS
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from Rag import Rag

load_dotenv()

app: FastAPI = FastAPI(title="Movie CRS API", version="1.0.0")

openrouter_api_key: Optional[str] = os.getenv("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

rag: Rag = Rag()
agent: AgentCRS = AgentCRS()


class UserInput(BaseModel):
    userid: Optional[int] = None
    user_input: str
    history: Optional[List[Dict[str, str]]] = []


class AgentInput(BaseModel):
    userid: Optional[int] = None
    user_input: str
    history: Optional[List[Dict[str, str]]] = []


async def stream_to_sse(
    generator: AsyncGenerator[str, None],
) -> AsyncGenerator[str, None]:
    """Wrap an async generator into SSE-formatted chunks."""
    async for chunk in generator:
        yield f"data: {chunk.replace(chr(10), ' ')}\n\n"


@app.post("/rag")
async def rag_endpoint(data: UserInput) -> StreamingResponse:
    """RAG-based movie recommendations, streamed as SSE."""
    if not data.user_input.strip():
        raise HTTPException(status_code=400, detail="user_input cannot be empty.")
    return StreamingResponse(
        stream_to_sse(rag.get_answer_stream(data.user_input, data.history)),
        media_type="text/event-stream",
    )


@app.post("/agent")
async def agent_endpoint(data: AgentInput) -> StreamingResponse:
    """Agentic movie recommender with multi-turn history, streamed as SSE."""
    if not data.user_input.strip():
        raise HTTPException(status_code=400, detail="user_input cannot be empty.")
    return StreamingResponse(
        stream_to_sse(agent.get_answer_stream(data.user_input, data.history)),
        media_type="text/event-stream",
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8005)