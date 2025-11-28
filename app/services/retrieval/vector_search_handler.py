import logging
from typing import List
from langchain_core.documents import Document
from fastapi.concurrency import run_in_threadpool
from app.core.config import Settings


logger = logging.getLogger(__name__)


class VectorSearchHandler:
    """
    Esegue la ricerca vettoriale utilizzando una query semantica e, opzionalmente,
    un filtro Qdrant per restringere il campo di ricerca.
    """
    
    def __init__(self, vector_retriever, settings: Settings, vectorstore=None):
        """
        Inizializza il gestore della ricerca vettoriale.

        Args:
            vector_retriever: Il retriever vettoriale configurato.
            settings: L'oggetto di configurazione dell'applicazione.
            vectorstore: L'istanza di QdrantVectorStore sottostante, necessaria per i filtri.
        """
        self.vector_retriever = vector_retriever
        self.settings = settings
        self.vectorstore = vectorstore or getattr(vector_retriever, 'vectorstore', None)
        
        if not self.vectorstore:
            logger.warning("VectorStore non disponibile in VectorSearchHandler. L'applicazione di filtri Qdrant potrebbe non funzionare.")
    
    async def search(
        self,
        query: str,
        qdrant_filter=None
    ) -> List[Document]:
        """
        Esegue la ricerca vettoriale.

        Args:
            query: La query semantica da eseguire.
            qdrant_filter: Un filtro Qdrant opzionale da applicare.

        Returns:
            Una lista di oggetti Document rilevanti.
        """
        
        if qdrant_filter:
            if not self.vectorstore:
                logger.error("Filtro Qdrant specificato, ma il vectorstore non è disponibile. Esecuzione della ricerca senza filtri.")
                docs = await self.vector_retriever.ainvoke(query)
            else:
                logger.info("Esecuzione ricerca vettoriale con filtro Qdrant.")
                docs = await run_in_threadpool(
                    self.vectorstore.similarity_search,
                    query,
                    k=self.settings.RETRIEVER_TOP_K,
                    filter=qdrant_filter
                )
        else:
            logger.info("Esecuzione ricerca vettoriale senza filtri aggiuntivi.")
            docs = await self.vector_retriever.ainvoke(query)

        logger.info("Ricerca vettoriale completata: %d documenti recuperati.", len(docs))
        return docs