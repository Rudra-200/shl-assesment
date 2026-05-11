"""
FastAPI application for the SHL Assessment Recommender.

Endpoints:
    GET  /health  → {"status": "ok"}
    POST /chat    → {"reply": ..., "recommendations": [...], "end_of_conversation": ...}
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.models import ChatRequest, ChatResponse, HealthResponse, Recommendation
from app.catalog import catalog_store
from app.agent import process_chat

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Application lifespan (startup/shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load catalog and build FAISS index on startup."""
    logger.info("=== Starting SHL Assessment Recommender ===")
    catalog_store.load()
    logger.info("Catalog loaded: %d items indexed", len(catalog_store.items))
    yield
    logger.info("=== Shutting down ===")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for recommending SHL Individual Test Solutions",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for evaluation
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def serve_ui():
    """Serve the chat UI at the root URL."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Readiness check. Returns 200 with {"status": "ok"}."""
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Stateless chat endpoint. Takes full conversation history,
    returns the agent's next reply with optional recommendations.
    """
    try:
        # Convert Pydantic models to plain dicts for the agent
        messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]

        # Process through agent pipeline
        result = await process_chat(messages)

        # Build response with validated Pydantic models
        recommendations = []
        for rec in result.get("recommendations", []):
            try:
                recommendations.append(Recommendation(
                    name=rec["name"],
                    url=rec["url"],
                    test_type=rec.get("test_type", ""),
                ))
            except Exception as e:
                logger.warning("Skipping invalid recommendation: %s", str(e))

        return ChatResponse(
            reply=result["reply"],
            recommendations=recommendations,
            end_of_conversation=result["end_of_conversation"],
        )

    except Exception as e:
        logger.error("Chat endpoint error: %s", str(e), exc_info=True)
        # Return a safe response instead of 500
        return ChatResponse(
            reply="I apologize for the technical difficulty. Could you please repeat your question about SHL assessments?",
            recommendations=[],
            end_of_conversation=False,
        )


# ---------------------------------------------------------------------------
# Run with uvicorn
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=7860, reload=True)
