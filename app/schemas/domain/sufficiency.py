from typing import Literal
from pydantic import BaseModel


class SufficiencyLLM(BaseModel):
    """
    Modello per l'output strutturato della valutazione di sufficienza del contesto
    eseguita dall'LLM.
    """
    decision: Literal["SUFFICIENT", "INSUFFICIENT"]
    reason: str