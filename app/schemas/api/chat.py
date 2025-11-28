from typing import Optional, Tuple
from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.domain.geo import GeoJsonFeatureCollection
from app.core.config import settings

class QueryRequest(BaseModel):
    """
    Modello di richiesta per una query al chatbot, con supporto opzionale
    per parametri di ricerca spaziale.
    """
    query: str = Field(..., min_length=1, max_length=settings.MAX_QUERY_LENGTH)
    coordinates: Optional[Tuple[float, float]] = None  # Formato: (latitudine, longitudine)
    radius_meters: Optional[int] = None
    session_id: Optional[str] = None

    @field_validator("query", mode='before')
    @classmethod
    def validate_query_type(cls, v):
        """
        Valida il tipo, la presenza e la lunghezza della stringa di query.
        """
        # Assicura che il valore non sia nullo.
        if v is None:
            raise ValueError("Il campo 'query' è obbligatorio.")
        
        # Verifica che il tipo sia una stringa.
        if not isinstance(v, str):
            raise ValueError(f"La query deve essere una stringa, ricevuto tipo: {type(v).__name__}")
        
        # Rimuove spazi bianchi e verifica che non sia vuota.
        v = v.strip()
        if not v:
            raise ValueError("La query non può essere vuota o contenere solo spazi.")
        
        # Controlla la lunghezza massima consentita.
        if len(v) > settings.MAX_QUERY_LENGTH:
            raise ValueError(f"La query non può superare {settings.MAX_QUERY_LENGTH} caratteri.")
        
        return v[:settings.MAX_QUERY_LENGTH]
    
    @field_validator("coordinates", mode='before')
    @classmethod
    def validate_coordinates_type(cls, v):
        """
        Valida il formato e il tipo delle coordinate geografiche.
        """
        if v is None:
            return v
        
        # Rifiuta stringhe
        if isinstance(v, str):
            raise ValueError("Le coordinate devono essere una lista di 2 numeri [lat, lon], non una stringa")
        
        # Rifiuta numeri singoli, booleani, dizionari
        if isinstance(v, (int, float, bool, dict)):
            raise ValueError(f"Le coordinate devono essere una lista [lat, lon], ricevuto tipo: {type(v).__name__}")
        
        # Verifica che sia una lista/tupla
        if not isinstance(v, (list, tuple)):
            raise ValueError("Le coordinate devono essere fornite come lista o tupla [lat, lon].")
        
        # Verifica la corretta dimensionalità.
        if len(v) != 2:
            raise ValueError(f"Le coordinate devono contenere esattamente 2 elementi [lat, lon].")
        
        # Controlla che gli elementi siano numerici.
        try:
            lat, lon = float(v[0]), float(v[1])
        except (ValueError, TypeError):
            raise ValueError("Le coordinate devono essere numeri validi [lat, lon].")
        
        return (lat, lon)
    
    @field_validator("radius_meters", mode='before')
    @classmethod
    def validate_radius_type(cls, v):
        """
        Valida il tipo e il valore del raggio di ricerca.
        """
        if v is None:
            return v
        
        # Rifiuta stringhe
        if isinstance(v, str):
            raise ValueError("Il raggio (radius_meters) deve essere un numero intero, non una stringa")
        
        # Rifiuta booleani (importante: bool è sottotipo di int in Python!)
        if isinstance(v, bool):
            raise ValueError("Il raggio (radius_meters) deve essere un numero intero, non un booleano")
        
        # Verifica che sia un numero
        if not isinstance(v, (int, float)):
            raise ValueError(f"Il raggio (radius_meters) deve essere un numero, ricevuto tipo: {type(v).__name__}")
        
        # Tenta la conversione a intero.
        try:
            return int(v)
        except (ValueError, TypeError):
            raise ValueError("Il raggio (radius_meters) deve essere convertibile in un numero intero.")
    
    @model_validator(mode='after')
    def validate_spatial_params(self):
        """
        Valida la coerenza tra i parametri spaziali.

        Assicura che 'coordinates' e 'radius_meters' siano entrambi presenti o
        entrambi assenti. Verifica inoltre che i loro valori rientrino negli
        intervalli consentiti.
        """
        has_coordinates = self.coordinates is not None
        has_radius = self.radius_meters is not None
        
        # La presenza di uno dei due parametri spaziali richiede anche l'altro.
        if has_coordinates != has_radius:
            if has_coordinates:
                raise ValueError(
                    "Se fornisci le coordinate (marker sulla mappa), "
                    "devi specificare anche il raggio di ricerca (radius_meters)"
                )
            else:
                raise ValueError(
                    "Se fornisci il raggio di ricerca (radius_meters), "
                    "devi specificare anche le coordinate (marker sulla mappa)"
                )
        
        # Validazione aggiuntiva: se presenti, verifica range validi
        if has_coordinates:
            lat, lon = self.coordinates
            if not (settings.MIN_LATITUDE <= lat <= settings.MAX_LATITUDE):
                raise ValueError(f"Latitudine non valida: {lat}. Intervallo consentito: [{settings.MIN_LATITUDE}, {settings.MAX_LATITUDE}].")
            if not (settings.MIN_LONGITUDE <= lon <= settings.MAX_LONGITUDE):
                raise ValueError(f"Longitudine non valida: {lon}. Intervallo consentito: [{settings.MIN_LONGITUDE}, {settings.MAX_LONGITUDE}].")
        
        # Se il raggio è presente, valida il suo valore.
        if has_radius:
            if self.radius_meters <= 0:
                raise ValueError(f"Il raggio deve essere un valore positivo, ricevuto: {self.radius_meters}.")
            if self.radius_meters > settings.MAX_SEARCH_RADIUS_METERS:
                raise ValueError(f"Il raggio massimo consentito è {settings.MAX_SEARCH_RADIUS_METERS}m.")
        
        return self

class ChatResponse(BaseModel):
    """
    Modello di risposta standard per l'endpoint di chat.
    """
    answer: str
    geojson: GeoJsonFeatureCollection
    session_id: str