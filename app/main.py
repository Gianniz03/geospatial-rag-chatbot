import logging
import sys
from app.core.config import Settings
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.lifespan import lifespan
from app.api.routers import health, chat

# Istanza delle impostazioni a livello di modulo
settings = Settings()

# ==========================================================
# CONFIGURAZIONE CENTRALE DEL LOGGING
# ==========================================================
logging.basicConfig(
    # Imposta il livello minimo di log da registrare.
    level=settings.LOG_LEVEL,

    # Definisce il formato standard per ogni messaggio di log.
    format=settings.LOG_FORMAT,

    # Indirizza l'output dei log verso lo standard output.
    stream=sys.stdout,
)
# ==========================================================


def create_app() -> FastAPI:
    """
    Crea e configura l'istanza dell'applicazione FastAPI.

    Questa factory function assembla l'applicazione, includendo la gestione
    del ciclo di vita, la configurazione dei middleware (CORS) e il routing
    degli endpoint.

    Returns:
        L'istanza dell'applicazione FastAPI configurata.
    """
    # Crea l'applicazione con il gestore del ciclo di vita.
    app = FastAPI(lifespan=lifespan)
    
    # Rende le impostazioni disponibili globalmente tramite app.state.
    app.state.settings = settings
    
    # Aggiunge il middleware CORS utilizzando le impostazioni definite.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=settings.CORS_CREDENTIALS,
        allow_methods=settings.CORS_METHODS,
        allow_headers=settings.CORS_HEADERS,
    )
    
    # Include i router per i diversi endpoint dell'API.
    app.include_router(health.router, tags=["health"])
    app.include_router(chat.router, tags=["chat"])
    
    return app


# Crea l'istanza principale dell'applicazione.
app = create_app()