import logging
from qdrant_client import QdrantClient, models 
from app.core.config import Settings
from fastapi.concurrency import run_in_threadpool 

logger = logging.getLogger(__name__)

class CityFilterHandler:
    """
    Gestisce la creazione di filtri Qdrant per le città e la verifica
    dell'esistenza di documenti associati a una specifica città.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.qdrant_client = QdrantClient(url=self.settings.QDRANT_URL)

    def create_city_filter(self, city_name: str) -> models.Filter:
        """
        Crea un filtro Qdrant per una specifica città utilizzando una condizione `must`.
        """
        logger.info("Creazione del filtro per la città: %s", city_name)
        return models.Filter(
            must=[
                models.FieldCondition(
                    key=self.settings.QDRANT_CITY_FIELD,
                    match=models.MatchValue(value=city_name)
                )
            ]
        )

    async def check_city_exists(self, city_name: str, city_filter: models.Filter) -> bool:
        """
        Verifica in modo efficiente se esistono documenti per la città specificata,
        limitando la ricerca a un singolo risultato.
        """
        try:
            scroll_result = await run_in_threadpool(
                self.qdrant_client.scroll,
                collection_name=self.settings.QDRANT_COLLECTION_NAME,
                scroll_filter=city_filter,
                limit=self.settings.CITY_CHECK_LIMIT,
                with_payload=False,
                with_vectors=False
            )
            
            points = scroll_result[0]

            if not points:
                logger.warning("Nessun documento trovato per la città '%s' nel database.", city_name)
                return False
            
            logger.info("Rilevata la presenza di documenti per la città '%s'.", city_name)
            return True
            
        except Exception as e:
            logger.error("Errore durante la verifica dell'esistenza della città '%s': %s", city_name, e)
            return False