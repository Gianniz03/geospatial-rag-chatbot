import logging
from fastapi import APIRouter, Depends, Request, HTTPException
from app.api.dependencies import (
    get_llm, get_reranker, get_vector_retriever, 
    get_settings, get_embeddings, get_conversation_manager, 
    get_conversation_formatter, get_vector_search_handler
)
from app.services.chat.orchestrator import ChatOrchestrator
from app.core.config import Settings
from app.schemas.api.chat import QueryRequest, ChatResponse
from app.services.conversation.manager import RedisConversationManager

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(
    query_request: QueryRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
    llm=Depends(get_llm),
    reranker=Depends(get_reranker),
    vector_retriever=Depends(get_vector_retriever),
    embeddings=Depends(get_embeddings),
    conversation_manager: RedisConversationManager = Depends(get_conversation_manager),
    conversation_formatter=Depends(get_conversation_formatter),
    vector_search_handler=Depends(get_vector_search_handler),
):
    """
    Endpoint principale per la gestione delle richieste di chat.
    Orchestra l'intero flusso di Retrieval-Augmented Generation (RAG).
    """
    
    orchestrator = ChatOrchestrator(
        request=request,
        settings=settings,
        llm=llm,
        reranker=reranker,
        vector_retriever=vector_retriever,
        embeddings=embeddings,
        conversation_manager=conversation_manager,
        conversation_formatter=conversation_formatter,
        vector_search_handler=vector_search_handler,
    )
    
    return await orchestrator.handle_chat_request(query_request)


@router.delete("/chat/session/{session_id}", 
             response_model=dict,
             responses={
                 200: {"description": "Sessione chiusa con successo"},
                 404: {"description": "Sessione non trovata"}
             })
async def close_or_reset_session(
    session_id: str, 
    conversation_manager: RedisConversationManager = Depends(get_conversation_manager)
):
    """
    Elimina la cronologia di una sessione di chat esistente.

    Questo endpoint viene utilizzato per resettare la conversazione,
    cancellando la cronologia dei messaggi associata a un `session_id`.
    """
    deleted = await conversation_manager.clear_conversation_history(session_id)
    if deleted:
        logger.info("Sessione %s resettata con successo.", session_id)
        return {"status": "success", "message": "Sessione resettata con successo", "session_id": session_id}
    else:
        logger.warning("Tentativo di resettare una sessione inesistente: %s.", session_id)
        raise HTTPException(status_code=404, detail={"status": "not_found", "message": "Sessione non trovata", "session_id": session_id})


@router.options("/chat")
async def handle_options_request():
    """
    Gestisce le richieste OPTIONS per le policy CORS.
    """
    return ""