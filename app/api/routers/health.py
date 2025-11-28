import logging
from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)
router = APIRouter()

@router.get("/health")
async def health_check(request: Request):
    """
    Endpoint di health check per il monitoraggio dello stato dell'applicazione.
    Verifica la disponibilità dei componenti critici del sistema.
    """
    try:
        state = request.app.state
        checks = {
            "vectorstore": getattr(state, "vectorstore", None) is not None,
            "vector_retriever": getattr(state, "vector_retriever", None) is not None,
            "llm": getattr(state, "llm", None) is not None,
        }
        status = "healthy" if all(checks.values()) else "degraded"
        return {**checks, "status": status}
    except Exception as e:
        logger.error("Health check fallito: %s", e)
        return {"status": "unhealthy", "error": str(e)}