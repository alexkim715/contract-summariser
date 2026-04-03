import io

from pypdf import PdfReader


def extract_text(pdf_bytes: bytes) -> str:
    """Extract plain text from a PDF file provided as raw bytes.

    Reads each page and joins the text with blank lines between pages.
    Raises ValueError if no text could be extracted (e.g. a scanned/image PDF).
    """
    reader = PdfReader(io.BytesIO(pdf_bytes))

    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)

    full_text = "\n\n".join(pages_text).strip()

    if not full_text:
        raise ValueError(
            "No text could be extracted from this PDF. "
            "The file may be a scanned image rather than a text-based PDF."
        )

    return full_text
