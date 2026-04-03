import logging
from pathlib import Path

from dotenv import load_dotenv

# Load .env BEFORE any other local imports so that ANTHROPIC_API_KEY
# is in the environment when the Anthropic client is instantiated.
load_dotenv()

import anthropic
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import pdf_utils
import summarizer
from models import ContractSummary

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Contract Summarizer")

# Serve files from the static/ directory under the /static URL prefix.
# e.g. static/index.html is available at /static/index.html
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serve the single-page frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/summarize", response_model=ContractSummary)
async def summarize_contract(file: UploadFile) -> ContractSummary:
    """Accept a PDF upload and return a structured JSON summary of the contract.

    Expects a multipart/form-data POST with a field named 'file' containing a PDF.
    Returns a ContractSummary JSON object on success.
    """
    # Validate file type by both MIME type and extension.
    is_pdf_mime = file.content_type in ("application/pdf", "application/x-pdf")
    is_pdf_ext = file.filename and file.filename.lower().endswith(".pdf")
    if not (is_pdf_mime or is_pdf_ext):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted. Please upload a file with a .pdf extension.",
        )

    pdf_bytes = await file.read()

    # Extract text from the PDF.
    try:
        contract_text = pdf_utils.extract_text(pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Unexpected error reading PDF: %s", e)
        raise HTTPException(status_code=400, detail="Could not read the PDF file. It may be corrupted.") from e

    logger.info("Extracted %d characters from PDF, sending to Claude...", len(contract_text))

    # Call the Anthropic API and parse the response.
    try:
        result = summarizer.summarize(contract_text)
    except anthropic.APIStatusError as e:
        logger.error("Anthropic API error: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"The AI service returned an error (HTTP {e.status_code}). Please try again.",
        ) from e
    except anthropic.APIConnectionError as e:
        logger.error("Anthropic connection error: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Could not connect to the AI service. Please check your internet connection and try again.",
        ) from e
    except ValueError as e:
        # Parsing/validation failure — the model returned something unexpected.
        logger.error("Response parsing error: %s", e)
        raise HTTPException(
            status_code=500,
            detail="The AI returned an unexpected response format. Please try again.",
        ) from e

    return result
