# main.py
# fastapi backend - wraps the langgraph pipeline as a real http api instead
# of something only runnable from a terminal script.
#
# usage: uvicorn api.main:app --reload
# (run this from the project root so the src imports resolve correctly)

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "agents"))

from no_tracing import turn_off_tracing
turn_off_tracing()  # before the imports below, because they import langchain

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from graph import graph
from guardrails import (validate_document, start_analysis, DocumentValidationError,
                        CallBudgetError, UsageLimitError)
from llm import fallback_run
from logging_db import log_request

app = FastAPI(title="ClauseGuard API")


class AnalyzeRequest(BaseModel):
    document_text: str
    document_type: str = "lease"


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    try:
        validate_document(request.document_text)
    except DocumentValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # the api does not know who is calling, so it only holds the daily limit.
    # frontend/app.py holds the limit per visit.
    try:
        start_analysis()
    except UsageLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))

    start = time.monotonic()
    try:
        with fallback_run():
            result = graph.invoke(
                {"document_text": request.document_text, "document_type": request.document_type}
            )
    except (DocumentValidationError, CallBudgetError) as e:
        log_request(request.document_type, len(request.document_text), [], time.monotonic() - start, error=str(e))
        raise HTTPException(status_code=400, detail=str(e))

    latency = time.monotonic() - start
    log_request(request.document_type, len(request.document_text), result["decision_report"], latency)

    return {"decision_report": result["decision_report"]}


@app.get("/health")
def health():
    return {"status": "ok"}