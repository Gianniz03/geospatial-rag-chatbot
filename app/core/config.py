from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # --- File System e Formati ---
    DEFAULT_ENCODING: str = "utf-8"
    PDF_FILE_EXTENSION: str = ".pdf"
    
    # --- Directory e Percorsi ---
    DATA_DIR: Path
    UPLOADS_DIR: Path
    
    # --- Qdrant ---
    QDRANT_URL: str
    QDRANT_COLLECTION_NAME: str
    
    # --- Redis ---
    REDIS_URL: str
    
    # --- Photon Geocoding ---
    PHOTON_BASE_URL: str
    PHOTON_REVERSE_URL: str | None = None
    PHOTON_TIMEOUT_SECONDS: float = 10
    
    # --- Formati GeoJSON ---
    GEO_FEATURE_COLLECTION_TYPE: str = "FeatureCollection"
    GEO_POINT_TYPE: str = "Point"
    
    # --- Limiti e Dimensioni ---
    MAX_MESSAGE_LENGTH: int = 10000
    MAX_QUERY_LENGTH: int = 2000
    MAX_SEARCH_RADIUS_METERS: int = 50000
    MAX_DESCRIPTION_LENGTH: int = 1000
    
    
    # --- Formattazione ---
    LOG_FORMAT: str = "[%(levelname)s] - %(name)s - %(message)s"
    LOG_LEVEL: str = "INFO"
    LOG_SEPARATOR: str = "=" * 60
    KEYWORDS_SEPARATOR: str = ". "
    
    # --- Coordinate Geografiche ---
    MIN_LATITUDE: float = -90.0
    MAX_LATITUDE: float = 90.0
    MIN_LONGITUDE: float = -180.0
    MAX_LONGITUDE: float = 180.0
    
    
    # --- Campi Metadati Qdrant ---
    QDRANT_SOURCE_FIELD: str = "metadata.source"
    QDRANT_FILENAME_FIELD: str = "metadata.filename"
    
    # --- Provider LLM ---
    LLM_PROVIDER_GEMINI: str = "gemini"
    LLM_PROVIDER_OLLAMA: str = "ollama"
    
    # --- Provider Reranker ---
    RERANKER_PROVIDER_FLAG: str = "flag_embedding"
    RERANKER_PROVIDER_CROSS_ENCODER: str = "cross_encoder"
    
    # --- Filtri e Soglie ---
    DEFAULT_CONFIDENCE_THRESHOLD: float = 0.5
    DEFAULT_SIMILARITY_THRESHOLD: float = 0.6
    
    # --- Ruoli Conversazionali ---
    ROLE_USER: str = "user"
    ROLE_ASSISTANT: str = "assistant"
    
    # --- Limiti di Visualizzazione ---
    MAX_HISTORY_ITEMS: int = 4
    MAX_ITEM_PREVIEW_LENGTH: int = 300
    
    # --- Cache ---
    EMBEDDING_CACHE_SIZE: int = 1000
    
    # --- Geocoding ---
    PHOTON_RESULT_CONFIDENCE: float = 1.0
    GEOJSON_FILE_PATTERN: str = "*.geojson"


    # Percorso directory dei prompt
    PROMPTS_DIR: Path

    # Modelli e Provider
    EMBEDDING_MODEL: str
    EMBEDDING_USE_FP16: bool = False
    EMBEDDING_NORMALIZE: bool = True
    
    # Configurazione Reranker
    RERANKER_PROVIDER: str | None = None
    RERANKER_MODEL_PATH: str | None = None

    # Selettore LLM
    LLM_PROVIDER: str
    LLM_TEMPERATURE: float = 0.1

    # Parametri Gemini
    GEMINI_API_KEY: str | None = None
    GEMINI_LLM_MODEL: str | None = None

    # Parametri Ollama
    OLLAMA_LLM_MODEL: str | None = None
    OLLAMA_URL: str | None = None

    # Parametri RAG
    RRF_K: int = 60
    RETRIEVER_TOP_K: int = 20

    # Configurazione CORS
    CORS_ORIGINS: list[str] = ["*"]
    CORS_CREDENTIALS: bool = True
    CORS_METHODS: list[str] = ["*"]
    CORS_HEADERS: list[str] = ["*"]

    # Parametri Ricerca Spaziale
    SPATIAL_DEFAULT_RADIUS_METERS: int = 1000

    # Limiti Risultati
    MAX_RESULTS: int = 10
    MIN_CONTEXT_LENGTH: int = 10

    # Gestione Sessioni
    SESSION_MAX_MESSAGES: int = 10
    SESSION_MAX_RETRIEVED_DOCS: int = 5
    SESSION_TIMEOUT_MINUTES: int = 30
    
    # Opzioni client Redis
    REDIS_SOCKET_CONNECT_TIMEOUT: float = 5.0
    REDIS_HEALTH_CHECK_INTERVAL: int = 30
    REDIS_SOCKET_KEEPALIVE: bool = True
    REDIS_SESSION_PREFIX: str = "session:"
    REDIS_SESSION_DOCS_SUFFIX: str = ":conversation_documents"

    # Cronologia Conversazionale
    CONVERSATION_MAX_MESSAGE_LENGTH: int = 10000
    CONVERSATION_HISTORY_ENABLED: bool = True
    CONVERSATION_MAX_TURNS_IN_PROMPT: int = 5
    CONVERSATION_TRUNCATE_MESSAGE_LENGTH: int = 300
    CONVERSATION_DOCUMENT_SNIPPET_LENGTH: int = 1000

     # --- Elaborazione PDF ---
    PDF_CHUNK_SIZE: int = 1000 
    PDF_CHUNK_OVERLAP: int = 200
    PDF_MAX_TOTAL_CHUNKS: int = 20
    PDF_DEDUP_HASH_LENGTH: int = 150
    
    # --- Operazioni Qdrant ---
    QDRANT_SCROLL_LIMIT: int = 100
    QDRANT_CITY_FIELD: str = "metadata.properties.city"
    QDRANT_GEO_FIELD: str = "location"
    
    # --- Ricerca Vettoriale ---
    VECTOR_SEARCH_TOP_K_DIRECT: int = 15
    VECTOR_SEARCH_TOP_K_LINKED: int = 10
    
    # --- Geocoding ---
    CITY_CHECK_LIMIT: int = 1
    GEOCODING_FALLBACK_TOP_K: int = 50
    GEOCODING_FALLBACK_MIN_CONFIDENCE: float = 0.5
    PHOTON_DEFAULT_LIMIT: int = 10
    GEOCODING_ALLOWED_COUNTRY: str = "IT"


    # --- Soglie Filtri Semantici ---
    FILTER_THRESHOLD_DEFAULT: float = 0.6
    FILTER_THRESHOLD_AREA: float = 0.55

    # --- Campi Metadati ---
    METADATA_KEYWORDS_FIELD: str = "flattened_keywords"

    # --- Stringhe UI/Messaggi ---
    MESSAGE_MARKER_DEFAULT_CITY: str = "questa zona"
    MESSAGE_MARKER_AREA_SELECTED: str = "area selezionata sulla mappa"
    MESSAGE_CITY_UNSPECIFIED: str = "non specificata"

    model_config = SettingsConfigDict(
        env_file=(".env",),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

settings = Settings()