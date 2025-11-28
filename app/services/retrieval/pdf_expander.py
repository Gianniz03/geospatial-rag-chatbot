import logging
from typing import List, Tuple, Set
from langchain_core.documents import Document
from fastapi.concurrency import run_in_threadpool
from app.core.config import Settings
from app.core.constants import DocumentSource

logger = logging.getLogger(__name__)

class PdfContextExpander:
    """
    Espande il contesto di una ricerca recuperando informazioni aggiuntive da
    documenti PDF associati ai risultati iniziali.
    """

    def __init__(self, vectorstore, settings: Settings):
        self.vectorstore = vectorstore
        self.settings = settings

    async def _fetch_linked_pdf_chunks(self, query: str, filenames: Set[str]) -> List[Document]:
        """
        Recupera i chunk più pertinenti da un set specifico di file PDF.
        """
        if not self.vectorstore or not filenames:
            return []
        
        logger.info("Recupero chunk da %d PDF collegati: %s.", len(filenames), filenames)
        all_chunks = []
        for filename in filenames:
            try:
                pdf_docs = await run_in_threadpool(
                    self.vectorstore.similarity_search,
                    query=query,
                    k=self.settings.VECTOR_SEARCH_TOP_K_LINKED,
                    filter={
                        "must": [
                            {"key": self.settings.QDRANT_FILENAME_FIELD, "match": {"value": filename}},
                            {"key": self.settings.QDRANT_SOURCE_FIELD, "match": {"value": DocumentSource.UPLOADED_DOCUMENT.value}}
                        ]
                    }
                )
                all_chunks.extend(pdf_docs)
                logger.info("Recuperati %d chunk dal file PDF collegato: %s.", len(pdf_docs), filename)
            except Exception as e:
                logger.warning("Errore durante il recupero dei chunk dal PDF collegato %s: %s.", filename, e)
        return all_chunks

    def _deduplicate_chunks(self, chunks: List[Document]) -> List[Document]:
        """
        Deduplica una lista di chunk basandosi su un hash del contenuto testuale.
        """
        seen_hashes = set()
        unique_chunks = []
        for chunk in chunks:
            chunk_hash = hash(chunk.page_content[:self.settings.PDF_DEDUP_HASH_LENGTH])
            if chunk_hash not in seen_hashes:
                seen_hashes.add(chunk_hash)
                unique_chunks.append(chunk)
        return unique_chunks

    async def expand(self, query: str, top_results: List[Tuple[Document, float]]) -> str:
        """
        Esegue la pipeline di espansione del contesto PDF.

        1. Identifica i file PDF collegati ai risultati iniziali.
        2. Recupera i chunk pertinenti da questi file.
        3. Esegue una ricerca semantica aggiuntiva su tutti gli altri PDF.
        4. Combina, deduplica e formatta il contesto finale.
        """
        linked_filenames = {
            doc_filename
            for doc, _ in top_results
            for doc_filename in doc.metadata.get("properties", {}).get("sources", {}).get("documents", [])
        }

        linked_chunks = await self._fetch_linked_pdf_chunks(query, linked_filenames)

        direct_chunks = []
        if self.vectorstore:
            logger.info("Esecuzione di una ricerca semantica diretta su documenti PDF non ancora elaborati.")
            
            must_not_conditions = [
                {"key": self.settings.QDRANT_FILENAME_FIELD, "match": {"value": filename}}
                for filename in linked_filenames
            ] if linked_filenames else []

            search_filter = {
                "must": [{"key": self.settings.QDRANT_SOURCE_FIELD, "match": {"value": DocumentSource.UPLOADED_DOCUMENT.value}}],
            }
            if must_not_conditions:
                search_filter["must_not"] = must_not_conditions
            
            try:
                direct_chunks = await run_in_threadpool(
                    self.vectorstore.similarity_search,
                    query=query,
                    k=self.settings.VECTOR_SEARCH_TOP_K_DIRECT,
                    filter=search_filter
                )
                logger.info("La ricerca diretta ha recuperato %d nuovi chunk.", len(direct_chunks))
            except Exception as e:
                logger.warning("Errore durante la ricerca diretta su PDF con filtro di esclusione: %s.", e)

        all_chunks = linked_chunks + direct_chunks
        unique_chunks = self._deduplicate_chunks(all_chunks)
        final_chunks = unique_chunks[:self.settings.PDF_MAX_TOTAL_CHUNKS]

        if final_chunks:
            logger.info("Contesto PDF finale composto da %d chunk (dopo deduplicazione).", len(final_chunks))
            return "\n\n".join(doc.page_content for doc in final_chunks)
        
        return ""