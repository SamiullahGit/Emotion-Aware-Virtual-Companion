"""
main.py — FastAPI backend server for the Emotion-Aware Virtual Companion.

Endpoints:
  GET  /health          — Server health check; reports model and demo status.
  POST /detect-emotion  — Accepts a base64 JPEG, returns emotion predictions.
  POST /get-response    — Accepts emotion + user message, returns AI response.

Run with:
  uvicorn main:app --reload --host 0.0.0.0 --port 8000

Theory of Automata Project — Emotion-Aware Virtual Companion
"""

import logging
import sys
import os

# ---------------------------------------------------------------------------
# Ensure backend/ is on the Python path so we can import our sibling modules
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(usecwd=False, raise_error_if_not_found=False))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from emotion_detector import EmotionDetector
from llm_responder import LLMResponder

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI application instance
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Emotion-Aware Virtual Companion API",
    description=(
        "Backend for the Emotion-Aware Virtual Companion. "
        "Provides emotion detection from webcam frames and empathetic "
        "AI responses via Claude."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS middleware — allow all origins so the static HTML frontend can connect
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # In production, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global service instances (initialised at startup)
# ---------------------------------------------------------------------------
emotion_detector: EmotionDetector | None = None
llm_responder: LLMResponder | None = None


# ---------------------------------------------------------------------------
# Startup event — load heavy resources once when the server starts
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    """
    Initialise the EmotionDetector and LLMResponder when the server starts.

    We initialise here (not at import time) so FastAPI's startup lifecycle
    manages ordering and we get clean error messages in the logs.
    """
    global emotion_detector, llm_responder

    logger.info("=" * 60)
    logger.info("  Emotion-Aware Virtual Companion — Backend Starting")
    logger.info("=" * 60)

    # -- Emotion detector (may set demo_mode if model not found) -------------
    logger.info("Initialising EmotionDetector …")
    try:
        emotion_detector = EmotionDetector()
        mode = "DEMO" if emotion_detector.demo_mode else "FULL CNN"
        logger.info(f"EmotionDetector ready — mode: {mode}")
    except Exception as exc:
        logger.error(f"EmotionDetector failed to initialise: {exc}")
        # Create a fallback instance that will always be in demo mode
        emotion_detector = EmotionDetector.__new__(EmotionDetector)
        emotion_detector.model = None
        emotion_detector.demo_mode = True

    # -- LLM responder -------------------------------------------------------
    logger.info("Initialising LLMResponder …")
    try:
        llm_responder = LLMResponder()
        has_key = llm_responder.client is not None
        logger.info(f"LLMResponder ready — API connected: {has_key}")
    except Exception as exc:
        logger.error(f"LLMResponder failed to initialise: {exc}")
        llm_responder = LLMResponder.__new__(LLMResponder)
        llm_responder.client = None
        llm_responder.api_key = ""

    logger.info("Server startup complete. Ready to serve requests.")
    logger.info("Open browser at: http://localhost:8000")
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Request / Response models (Pydantic for automatic validation + docs)
# ---------------------------------------------------------------------------

class EmotionRequest(BaseModel):
    """Request body for POST /detect-emotion."""
    image: str = Field(
        ...,
        description=(
            "Base64-encoded JPEG image from the browser webcam canvas. "
            "May include the data-URL prefix: 'data:image/jpeg;base64,...'"
        ),
    )


class EmotionResponse(BaseModel):
    """Response body for POST /detect-emotion."""
    emotion: str = Field(..., description="Top predicted emotion label.")
    confidence: float = Field(..., description="Probability of the top emotion (0–1).")
    all_scores: dict = Field(..., description="Probability for each of the 5 emotion classes.")
    face_detected: bool = Field(..., description="Whether a face was found in the image.")
    face_bbox: dict | None = Field(None, description="Face bounding box as fractions {x,y,w,h}")


class ResponseRequest(BaseModel):
    """Request body for POST /get-response."""
    emotion: str = Field(
        ...,
        description="Detected emotion: angry | stressed | happy | neutral | sad",
    )
    user_message: str = Field(
        default="",
        description="Optional text typed by the user in the chat input.",
    )


class ResponseBody(BaseModel):
    """Response body for POST /get-response."""
    response: str = Field(..., description="The companion's empathetic reply.")
    emotion_acknowledged: str = Field(
        ..., description="The emotion that was addressed in the response."
    )


class HealthResponse(BaseModel):
    """Response body for GET /health."""
    status: str
    model_loaded: bool
    demo_mode: bool


# ---------------------------------------------------------------------------
# Route handlers
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns server status and whether the CNN model is loaded.",
)
async def health_check():
    """
    Simple health-check endpoint.

    The frontend polls this on startup to decide whether to show a
    'Connected' or 'Demo Mode' indicator.
    """
    model_loaded = (
        emotion_detector is not None and emotion_detector.model is not None
    )
    demo = (
        emotion_detector is None or emotion_detector.demo_mode
    )

    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        demo_mode=demo,
    )


@app.post(
    "/detect-emotion",
    response_model=EmotionResponse,
    summary="Detect emotion from webcam frame",
    description=(
        "Accepts a base64-encoded JPEG image, runs face detection + emotion "
        "classification, and returns the predicted emotion with confidence scores."
    ),
)
async def detect_emotion(request: EmotionRequest):
    """
    Main inference endpoint called every 500 ms by the frontend.

    Steps:
      1. Validate that we have an image string.
      2. Delegate to EmotionDetector.detect().
      3. Return the structured result.
    """
    if not request.image:
        raise HTTPException(status_code=400, detail="'image' field is required and must be non-empty.")

    if emotion_detector is None:
        raise HTTPException(status_code=503, detail="EmotionDetector not initialised.")

    try:
        result = emotion_detector.detect(request.image)
        return EmotionResponse(**result)
    except Exception as exc:
        logger.error(f"/detect-emotion error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Emotion detection failed: {str(exc)}",
        )


@app.post(
    "/get-response",
    response_model=ResponseBody,
    summary="Get empathetic companion response",
    description=(
        "Given a detected emotion and optional user message, returns a warm "
        "empathetic response generated by Claude (or a hardcoded fallback)."
    ),
)
async def get_response(request: ResponseRequest):
    """
    LLM response endpoint — called when the user's emotion has been stable
    for ~4 seconds or when they submit a message.

    Steps:
      1. Validate emotion label.
      2. Delegate to LLMResponder.get_response().
      3. Return the companion's reply.
    """
    valid_emotions = {"angry", "stressed", "happy", "neutral", "sad"}
    emotion = request.emotion.lower().strip()

    if emotion not in valid_emotions:
        # Coerce invalid labels to neutral rather than throwing an error
        logger.warning(f"Unknown emotion '{emotion}' — defaulting to 'neutral'.")
        emotion = "neutral"

    if llm_responder is None:
        raise HTTPException(status_code=503, detail="LLMResponder not initialised.")

    try:
        import asyncio
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, llm_responder.get_response, emotion, request.user_message
        )
        return ResponseBody(**result)
    except Exception as exc:
        logger.error(f"/get-response error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Response generation failed: {str(exc)}",
        )


# ---------------------------------------------------------------------------
# Serve the frontend static files
# Mount AFTER all API routes so /health, /detect-emotion etc. take priority
# ---------------------------------------------------------------------------
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
FRONTEND_DIR = os.path.abspath(FRONTEND_DIR)

if os.path.isdir(FRONTEND_DIR):
    @app.get("/", include_in_schema=False)
    async def serve_root():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


# ---------------------------------------------------------------------------
# Entry point (for running directly with `python main.py`)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
