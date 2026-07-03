import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.agent import handle_chat
from app.catalog import get_catalog
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger("shl-recommender")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the TF-IDF index once at startup so /chat calls are fast, and so
    # a bad catalog file fails loudly at boot instead of on a live request.
    catalog = get_catalog()
    logger.info(f"Loaded {len(catalog)} assessments into the retrieval index.")
    yield


app = FastAPI(title="SHL Assessment Recommender", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request):
    start = time.monotonic()
    try:
        # Only the last 8 turns matter per the spec's cap; trimming keeps
        # prompts small and avoids unbounded growth from a misbehaving client.
        messages = req.messages[-8:]
        response = handle_chat(messages)
    except Exception:
        logger.exception("chat handling failed")
        response = ChatResponse(
            reply=(
                "Something went wrong on my end processing that. Could you "
                "rephrase what role or skill you're hiring for?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )
    logger.info(f"/chat handled in {time.monotonic() - start:.2f}s")
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled exception")
    return JSONResponse(
        status_code=200,
        content=ChatResponse(
            reply="Sorry, I hit an internal error. Could you rephrase your request?",
            recommendations=[],
            end_of_conversation=False,
        ).model_dump(),
    )
