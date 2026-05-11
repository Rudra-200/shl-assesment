"""Pydantic models for API request/response schemas."""

from pydantic import BaseModel, Field
from typing import Optional


class ChatMessage(BaseModel):
    """A single message in the conversation history."""
    role: str = Field(..., description="Either 'user' or 'assistant'")
    content: str = Field(..., description="The message content")


class ChatRequest(BaseModel):
    """Request body for POST /chat."""
    messages: list[ChatMessage] = Field(
        ...,
        description="Full conversation history (stateless)",
        min_length=1,
    )


class Recommendation(BaseModel):
    """A single assessment recommendation."""
    name: str = Field(..., description="Assessment name from the SHL catalog")
    url: str = Field(..., description="Catalog URL for the assessment")
    test_type: str = Field(..., description="Test type code(s), e.g. 'K', 'P', 'A,K'")


class ChatResponse(BaseModel):
    """Response body for POST /chat."""
    reply: str = Field(..., description="The agent's natural language reply")
    recommendations: list[Recommendation] = Field(
        default_factory=list,
        description="1-10 assessment recommendations, or empty list",
    )
    end_of_conversation: bool = Field(
        default=False,
        description="True only when the agent considers the task complete",
    )


class HealthResponse(BaseModel):
    """Response body for GET /health."""
    status: str = "ok"
