from typing import List, Literal, Optional
from pydantic import BaseModel


class NotableClause(BaseModel):
    name: str
    importance: Literal["high", "medium", "low"]
    summary: str


class StandardClauses(BaseModel):
    termination: Optional[str] = None
    governing_law: Optional[str] = None
    confidentiality: Optional[str] = None
    payment_terms: Optional[str] = None
    limitation_of_liability: Optional[str] = None


class ContractSummary(BaseModel):
    contract_type: str
    parties: List[str]
    effective_date: Optional[str] = None
    summary: str
    standard_clauses: StandardClauses
    notable_clauses: List[NotableClause]
    risk_flags: List[str]
