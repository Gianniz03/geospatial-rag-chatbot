from typing import Literal, Optional
from pydantic import BaseModel


class SafetyDecision(BaseModel):
    """
    Modello per l'output strutturato della classificazione di sicurezza
    eseguita dall'LLM.
    """
    decision: Literal["SAFE", "UNSAFE"]
    reason: Optional[str] = None