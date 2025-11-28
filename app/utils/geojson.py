import logging
import traceback
from typing import Dict, Any
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def prepare_document_data(doc: Document, score: float) -> Dict[str, Any]:
    """
    Converte un oggetto Document in un dizionario conforme allo standard
    GeoJSON Feature, arricchendolo con il punteggio di rilevanza.

    Vengono mantenute tutte le proprietà originali, ad eccezione di quelle
    interne non necessarie al frontend (es. `sources.documents`).
    """
    if not hasattr(doc, "metadata") or not doc.metadata:
        return {
            "type": "Feature",
            "geometry": None,
            "properties": {"error": "Documento privo di metadati."}
        }
    
    metadata = doc.metadata.copy()
    
    try:
        geometry = metadata.get("geometry", None)
        properties = metadata.get("properties", {})
        
        if not properties:
            logger.warning("Documento privo del campo 'properties' nei metadati. Sarà escluso dall'output GeoJSON.")
            return None
        
        clean_properties = properties.copy()
        clean_properties["score"] = round(score, 2)
        
        if "sources" in clean_properties:
            sources = clean_properties["sources"]
            if isinstance(sources, dict) and "documents" in sources:
                clean_properties["sources"] = {
                    "web": sources.get("web", [])
                }
        
        return {
            "type": "Feature",
            "geometry": geometry if geometry and geometry.get("type") and geometry.get("coordinates") else None,
            "properties": clean_properties
        }
        
    except Exception as e:
        logger.error("Errore durante la preparazione dei dati del documento per GeoJSON: %s\n%s", str(e), traceback.format_exc())
        return {
            "type": "Feature",
            "geometry": None,
            "properties": {"error": "Errore durante l'elaborazione del documento."}
        }