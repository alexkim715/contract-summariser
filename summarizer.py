import json
import re

import anthropic
from pydantic import ValidationError

from models import ContractSummary

# The Anthropic client reads ANTHROPIC_API_KEY from the environment automatically.
# python-dotenv in main.py loads .env before this module is used.
_client = anthropic.Anthropic()

SYSTEM_PROMPT = """You are an expert legal contract analyst. Your job is to read a contract and return a structured JSON summary.

You must respond with ONLY valid JSON — no prose, no markdown fences, no explanation. Return the JSON object directly.

The JSON must conform exactly to this structure:

{
  "contract_type": "<string: the category of contract, e.g. 'Software License Agreement', 'NDA', 'Employment Contract'>",
  "parties": ["<string>", "<string>"],
  "effective_date": "<string or null: the date the contract takes effect, as written in the document>",
  "summary": "<string: a 2-3 sentence plain-English overview of what this contract is and what it does>",
  "standard_clauses": {
    "termination": "<string or null: how and when either party can end the contract>",
    "governing_law": "<string or null: the jurisdiction whose laws govern the contract>",
    "confidentiality": "<string or null: the key terms of any confidentiality or NDA obligation>",
    "payment_terms": "<string or null: when and how payments are due>",
    "limitation_of_liability": "<string or null: any cap on damages either party can claim>"
  },
  "notable_clauses": [
    {
      "name": "<string: a short descriptive name for this clause>",
      "importance": "<'high' | 'medium' | 'low'>",
      "summary": "<string: a plain-English explanation of what this clause says and why it matters>"
    }
  ],
  "risk_flags": ["<string: a short plain-English description of a potentially problematic term>"]
}

Rules:
- For standard_clauses fields: use null (not the string "null") if the contract does not contain that clause.
- For notable_clauses: include any clause that is unusual, non-standard, one-sided, or otherwise worth a reader's attention. This array may be empty if nothing notable is found.
- For risk_flags: flag language that is unusually broad, one-sided, missing standard protections, or potentially harmful to one party. This array may be empty.
- importance levels: 'high' = significant legal or financial risk; 'medium' = worth reviewing; 'low' = minor point of interest.
- Keep summaries concise but informative — a non-lawyer should understand them.
"""


def summarize(contract_text: str) -> ContractSummary:
    """Send contract text to Claude and return a validated ContractSummary.

    Raises:
        anthropic.APIError: if the Anthropic API call fails.
        ValueError: if the response cannot be parsed or validated as ContractSummary.
    """
    message = _client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"<contract>\n{contract_text}\n</contract>",
            }
        ],
    )

    raw_text = message.content[0].text.strip()

    # Strip markdown code fences if the model wrapped the JSON in them.
    # Handles both ```json ... ``` and ``` ... ```
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)
    raw_text = raw_text.strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"The model returned invalid JSON: {e}\n\nRaw response:\n{raw_text}") from e

    try:
        return ContractSummary.model_validate(data)
    except ValidationError as e:
        raise ValueError(f"The model response did not match the expected schema: {e}") from e
