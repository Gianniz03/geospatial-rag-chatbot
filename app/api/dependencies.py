import logging
from fastapi import Request
from app.core.config import Settings
from typing import Optional
from app.services.conversation.formatter import ConversationFormatter
from app.services.retrieval.vector_search_handler import VectorSearchHandler
from app.services.conversation.manager import RedisConversationManager
from app.core.protocols import RerankerProtocol, RetrieverProtocol

logger = logging.getLogger(__name__)


def get_settings(request: Request) -> Settings:
    """
    Dependency per ottenere l'oggetto Settings dall'application state.
    """
    return request.app.state.settings

def get_llm(request: Request):
    """
    Dependency per ottenere l'istanza del Large Language Model.
    """
    if not hasattr(request.app.state, "llm"):
        raise RuntimeError("LLM non inizializzato correttamente.")
    return request.app.state.llm

def get_reranker(request: Request) -> Optional[RerankerProtocol]:
    """
    Dependency per ottenere l'istanza del modello di reranking, se disponibile.
    """
    return getattr(request.app.state, "reranker", None)

def get_vector_retriever(request: Request) -> Optional[RetrieverProtocol]:
    """
    Dependency per ottenere il retriever vettoriale, se disponibile.
    """
    return getattr(request.app.state, "vector_retriever", None)


def get_embeddings(request: Request):
    """
    Dependency per ottenere il modello di embedding.
    """
    if not hasattr(request.app.state, "embedding_model"):
        raise RuntimeError("Modello di embedding non inizializzato correttamente.")
    return request.app.state.embedding_model


def get_conversation_manager(request: Request) -> RedisConversationManager:
    """
    Dependency per ottenere il gestore delle conversazioni (Redis).
    """
    if not hasattr(request.app.state, "conversation_manager"):
        raise RuntimeError("ConversationManager non inizializzato correttamente.")
    return request.app.state.conversation_manager

def get_conversation_formatter(request: Request) -> ConversationFormatter:
    """
    Dependency per ottenere il formattatore della cronologia conversazionale,
    con inizializzazione lazy.
    """
    if not hasattr(request.app.state, "conversation_formatter"):
        settings = get_settings(request)
        request.app.state.conversation_formatter = ConversationFormatter(settings)
        logger.info("ConversationFormatter inizializzato.")
    return request.app.state.conversation_formatter

def get_vector_search_handler(request: Request):
    """
    Dependency per ottenere il gestore della ricerca vettoriale,
    con inizializzazione lazy.
    """
    if not hasattr(request.app.state, "vector_search_handler"):
        vector_retriever = get_vector_retriever(request)
        vectorstore = getattr(request.app.state, "vectorstore", None)
        settings = get_settings(request)
        
        request.app.state.vector_search_handler = VectorSearchHandler(
            vector_retriever=vector_retriever,
            settings=settings,
            vectorstore=vectorstore
        )
        logger.info("VectorSearchHandler inizializzato.")
    return request.app.state.vector_search_handler