from typing import List, Optional
from pydantic import BaseModel, Field


class FiltersModel(BaseModel):
    """
    Modello per i filtri estratti dalla query, contenente parole chiave
    da includere o escludere.
    """
    include_keywords: List[str] = Field(default_factory=list)
    exclude_keywords: List[str] = Field(default_factory=list)


class QueryAnalysisLLM(BaseModel):
    """
    Modello per l'output strutturato dell'analisi della query da parte dell'LLM.
    """
    has_spatial_constraint: bool = False
    location_reference: Optional[str] = None
    radius_meters: Optional[int] = None
    filters: FiltersModel = Field(default_factory=FiltersModel)
    semantic_query: Optional[str] = None
    city: Optional[str] = None