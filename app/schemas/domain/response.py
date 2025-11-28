from typing import Literal
from pydantic import BaseModel


class ClassificationLLM(BaseModel):
    """
    Modello per l'output strutturato della classificazione della risposta
    generata dall'LLM.
    """
    classification: Literal["HAS_RESULTS", "SPATIAL_FALLBACK", "NO_RESULTS"]