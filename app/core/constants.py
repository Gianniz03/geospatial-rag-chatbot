from enum import Enum


class Intent(str, Enum):
    """
    Enumeratore per la classificazione dell'intento della query utente.
    """
    SEARCH = "SEARCH"
    CONVERSATIONAL = "CONVERSAZIONALE"
    CLARIFICATION = "CLARIFICATION"


class SafetyDecision(str, Enum):
    """
    Enumeratore per la classificazione di sicurezza del contenuto.
    """
    SAFE = "SAFE"
    UNSAFE = "UNSAFE"


class SufficiencyDecision(str, Enum):
    """
    Enumeratore per la valutazione di sufficienza del contesto.
    """
    SUFFICIENT = "SUFFICIENT"
    INSUFFICIENT = "INSUFFICIENT"


class ResponseClassification(str, Enum):
    """
    Enumeratore per la classificazione del tipo di risposta generata.
    """
    HAS_RESULTS = "HAS_RESULTS"
    SPATIAL_FALLBACK = "SPATIAL_FALLBACK"
    NO_RESULTS = "NO_RESULTS"


class DocumentSource(str, Enum):
    """
    Enumeratore per l'origine dei documenti indicizzati.
    """
    GEOJSON = "geojson"
    UPLOADED_DOCUMENT = "uploaded_document"