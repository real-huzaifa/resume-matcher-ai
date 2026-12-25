"""FastAPI service around the hybrid matcher.

    python -m uvicorn matcher.api.main:app --reload
    then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from matcher import __version__
from matcher.api.schemas import ErrorResponse, HealthResponse, MatchRequest, MatchResponse
from matcher.ranking import CandidateProfile, HybridMatcher, JobPosting

logger = logging.getLogger("uvicorn.error")


def load_matcher() -> HybridMatcher:
    """Load the taxonomy, the config and the saved text model. Nothing is fitted here."""
    return HybridMatcher.from_config().load_text_model()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.matcher = load_matcher()  # once per process, shared by every request
    logger.info("matcher ready model_version=%s", app.state.matcher.config.model_version)
    yield


app = FastAPI(
    title="Resume Matcher API",
    version=__version__,
    description="Explainable resume-to-job matching: a 0-100 score with matched, partial and missing skills.",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Give each request an ID and log one line for it. Resume text is never logged."""
    request.state.request_id = f"req_{uuid.uuid4().hex[:12]}"
    request.state.started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    logger.info("%s %s status=%d latency_ms=%.1f request_id=%s", request.method, request.url.path,
                response.status_code, elapsed_ms(request), request.state.request_id)
    return response


def elapsed_ms(request: Request) -> float:
    return (time.perf_counter() - request.state.started) * 1000


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return a clean 422. FastAPI's default repeats the input, which would send the resume back."""
    detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail, "request_id": request.state.request_id})


@app.get("/healthz", tags=["system"], summary="Is the service up, and which model is loaded?")
async def healthz(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", model_version=request.app.state.matcher.config.model_version)


@app.post("/api/v1/match", tags=["matching"], summary="Score one resume against one job",
          responses={422: {"model": ErrorResponse, "description": "Invalid input"}})
def match(payload: MatchRequest, request: Request) -> MatchResponse:
    # A plain "def": FastAPI runs it in a worker thread, so scoring never blocks other requests.
    result = request.app.state.matcher.score(
        JobPosting(job_id="request", title=payload.job_title,
                   required_skills=tuple(payload.required_skills),
                   preferred_skills=tuple(payload.preferred_skills)),
        CandidateProfile(candidate_id="request", years_exp=payload.candidate_years_exp,
                         resume_text=payload.candidate_resume),
    )
    if not (result.matched_required or result.partial_required or result.missing_required):
        # Without one known required skill the score would only reflect text and experience.
        raise RequestValidationError([{
            "loc": ("body", "required_skills"),
            "msg": "None of the required skills are in the skill taxonomy",
            "type": "unknown_skills",
        }])
    return MatchResponse(
        score=result.score,
        matched_required=sorted(result.matched_required),
        partial_required=list(result.partial_required),
        missing_required=sorted(result.missing_required),
        matched_preferred=sorted(result.matched_preferred),
        partial_preferred=list(result.partial_preferred),
        missing_preferred=sorted(result.missing_preferred),
        breakdown=result.breakdown,
        cap_applied=result.cap_applied,
        unrecognized_skills=list(result.unmapped_job_skills),
        model_version=result.model_version,
        latency_ms=round(elapsed_ms(request), 2),
        request_id=request.state.request_id,
    )
