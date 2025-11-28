from typing import List, Dict, Any
from pydantic import BaseModel

from app.core.config import settings

class GeoJsonFeatureCollection(BaseModel):
    """
    Rappresenta una FeatureCollection GeoJSON, conforme allo standard RFC 7946.
    """
    type: str = settings.GEO_FEATURE_COLLECTION_TYPE
    features: List[Dict[str, Any]]