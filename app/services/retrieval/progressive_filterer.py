import logging
import itertools
from typing import List, Tuple
from langchain_core.documents import Document
from app.services.retrieval.metadata_filter import MetadataFilterPipeline, create_metadata_filter_specs
from app.services.query.analyzer import ParsedQuery
from app.core.config import Settings

logger = logging.getLogger(__name__)

class ProgressiveFilterer:
    """
    Applica i filtri sui metadati con una logica di fallback progressiva.

    Se l'applicazione di tutti i filtri non produce risultati, il sistema tenta
    di rilassare i vincoli rimuovendo i filtri di inclusione uno alla volta,
    fino a trovare una combinazione che restituisca dei risultati.
    """

    def __init__(self, embeddings_model, settings: Settings):
        self.filter_pipeline = MetadataFilterPipeline(embeddings_model, settings)
        self.settings = settings

    async def filter_with_fallback(
        self, 
        search_results: List[Tuple[Document, float]], 
        analyzed_query: ParsedQuery
    ) -> List[Tuple[Document, float]]:
        """
        Applica i filtri con una strategia di fallback granulare.
        """
        if not analyzed_query.filters.has_filters():
            return search_results

        logger.info("Applicazione dei filtri strutturati con logica di fallback progressiva...")
        
        include_kws = analyzed_query.filters.include_keywords
        exclude_kws = analyzed_query.filters.exclude_keywords

        # Tentativo 1: Applicazione di tutti i filtri specificati dall'utente.
        logger.debug("Tentativo 1: Tutti i filtri (include: %s, exclude: %s).", include_kws, exclude_kws)
        initial_specs = create_metadata_filter_specs(include_kws, exclude_kws, self.settings)
        initial_results = await self.filter_pipeline.apply_filters(search_results, initial_specs)
        
        if initial_results:
            logger.info("Successo al primo tentativo di filtraggio: %d risultati ottenuti.", len(initial_results))
            return initial_results
        
        logger.warning("Nessun risultato con l'insieme completo di filtri. Avvio del fallback granulare.")

        # Tentativo 2: Fallback granulare rimuovendo progressivamente i filtri di inclusione.
        for i in range(len(include_kws) - 1, 0, -1):
            for combo in itertools.combinations(include_kws, i):
                current_include_kws = list(combo)
                logger.debug("  - Tentativo di fallback (combinazione di %d): Include=%s, Exclude=%s.", i, current_include_kws, exclude_kws)
                filter_specs = create_metadata_filter_specs(current_include_kws, exclude_kws, self.settings)
                fallback_results = await self.filter_pipeline.apply_filters(search_results, filter_specs)
                if fallback_results:
                    logger.warning("Successo nel fallback: trovati %d risultati con filtri ridotti: %s.", len(fallback_results), current_include_kws)
                    return fallback_results
        
        # Tentativo 3: Ultimo fallback, mantenendo i filtri di inclusione ma ignorando quelli di esclusione.
        if exclude_kws:
            logger.warning("Tutti i tentativi con filtri di esclusione falliti. Esecuzione dell'ultimo tentativo senza esclusioni.")
            final_specs = create_metadata_filter_specs(include_kws, [], self.settings)
            final_results = await self.filter_pipeline.apply_filters(search_results, final_specs)
            if final_results:
                logger.info("Successo nell'ultimo tentativo senza filtri di esclusione: %d risultati trovati.", len(final_results))
                return final_results

        # Fallback finale: Restituisce i risultati della ricerca semantica pura.
        logger.warning("Nessuna combinazione di filtri ha prodotto risultati. Verranno utilizzati i risultati della ricerca semantica pura.")
        return search_results