from typing import Literal
from pydantic import BaseModel


class IntentLLM(BaseModel):
    """
    Modello per l'output strutturato della classificazione dell'intento da parte dell'LLM.
    """
    intent: Literal["CONVERSAZIONALE", "SEARCH", "CLARIFICATION"]