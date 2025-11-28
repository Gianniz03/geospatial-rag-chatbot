import logging
import numpy as np
from typing import List, Tuple, Any
from dataclasses import dataclass
from langchain_core.documents import Document
from fastapi.concurrency import run_in_threadpool
from app.core.config import Settings
from app.core.protocols import EmbeddingsProtocol

logger = logging.getLogger(__name__)


@dataclass
class FilterSpec:
    """
    Specifica di un singolo filtro da applicare, includendo operazione, valore,
    percorso del campo e soglia di similarità semantica.
    """
    operation: str
    value: Any
    field_path: str
    threshold: float


class MetadataFilterPipeline:
    """
    Pipeline per l'applicazione di filtri sui metadati dei documenti,
    sfruttando la similarità semantica per il matching delle parole chiave.
    """

    def __init__(self, embeddings_model: EmbeddingsProtocol, settings: Settings):
        self.embeddings_model = embeddings_model
        self.settings = settings
        self._embedding_cache: dict[str, np.ndarray] = {}
        self._cache_size = self.settings.EMBEDDING_CACHE_SIZE

    async def apply_filters(
        self,
        documents: List[Tuple[Document, float]],
        filter_specs: List[FilterSpec]
    ) -> List[Tuple[Document, float]]:
        """
        Applica una sequenza di filtri di inclusione ed esclusione ai documenti.
        """
        if not filter_specs:
            return documents

        logger.info("Applicazione di %d filtri sui metadati di %d documenti.", len(filter_specs), len(documents))
        
        include_specs = [spec for spec in filter_specs if spec.operation == "in"]
        exclude_specs = [spec for spec in filter_specs if spec.operation == "not_in"]

        filtered_docs = documents

        if include_specs:
            filtered_docs = await self._apply_include_filters_all(filtered_docs, include_specs)

        if exclude_specs:
            filtered_docs = await self._apply_exclude_filters_any(filtered_docs, exclude_specs)
        
        logger.info("Filtri metadati applicati: %d/%d documenti rimanenti.", len(filtered_docs), len(documents))
        return filtered_docs

    async def _check_match(self, target_value: str, keywords: List[str], threshold: float) -> bool:
        """
        Verifica se un valore target ha una corrispondenza semantica con una
        lista di parole chiave, superando una data soglia di similarità.
        """
        target_embedding = await self._get_cached_embedding(target_value.lower())
        for keyword in keywords:
            keyword_embedding = await self._get_cached_embedding(keyword.lower())
            
            norm1 = np.linalg.norm(target_embedding)
            norm2 = np.linalg.norm(keyword_embedding)
            if norm1 == 0 or norm2 == 0: 
                continue

            similarity = np.dot(target_embedding, keyword_embedding) / (norm1 * norm2)
            if similarity > threshold:
                return True
        return False

    async def _apply_include_filters_all(self, documents: List[Tuple[Document, float]], specs: List[FilterSpec]) -> List[Tuple[Document, float]]:
        """
        Filtra i documenti mantenendo solo quelli che soddisfano TUTTE le
        specifiche di inclusione.
        """
        filtered = []
        for doc, score in documents:
            keywords = doc.metadata.get(self.settings.METADATA_KEYWORDS_FIELD, [])
            if not keywords:
                continue

            all_matched = True
            for spec in specs:
                if not await self._check_match(spec.value, keywords, spec.threshold):
                    all_matched = False
                    break
            if all_matched:
                filtered.append((doc, score))
        return filtered

    async def _apply_exclude_filters_any(self, documents: List[Tuple[Document, float]], specs: List[FilterSpec]) -> List[Tuple[Document, float]]:
        """
        Filtra i documenti rimuovendo quelli che soddisfano ALMENO UNA delle
        specifiche di esclusione.
        """
        filtered = []
        for doc, score in documents:
            keywords = doc.metadata.get(self.settings.METADATA_KEYWORDS_FIELD, [])
            if not keywords:
                filtered.append((doc, score))
                continue

            should_exclude = False
            for spec in specs:
                if await self._check_match(spec.value, keywords, spec.threshold):
                    should_exclude = True
                    break
            
            if not should_exclude:
                filtered.append((doc, score))
        return filtered

    async def _get_cached_embedding(self, text: str) -> np.ndarray:
        """
        Recupera un embedding dalla cache o lo calcola e lo memorizza se non presente.
        Implementa una politica di eviction LRU (Least Recently Used) semplificata.
        """
        if text not in self._embedding_cache:
            if len(self._embedding_cache) >= self._cache_size:
                # Semplice politica di eviction: rimuove la prima metà delle chiavi.
                keys_to_remove = list(self._embedding_cache.keys())[:self._cache_size // 2]
                for key in keys_to_remove:
                    del self._embedding_cache[key]

            if hasattr(self.embeddings_model, "aembed_query"):
                embedding = await self.embeddings_model.aembed_query(text)
            else:
                embedding = await run_in_threadpool(self.embeddings_model.embed_query, text)
            self._embedding_cache[text] = np.array(embedding)

        return self._embedding_cache[text]


def create_metadata_filter_specs(
    include_keywords: List[str],
    exclude_keywords: List[str],
    settings: Settings
) -> List[FilterSpec]:
    """
    Factory function per creare una lista di oggetti FilterSpec a partire da
    liste di parole chiave di inclusione ed esclusione.
    """
    specs = []
    for value in include_keywords:
        if value:
            specs.append(FilterSpec(
                field_path=settings.METADATA_KEYWORDS_FIELD, 
                operation="in", 
                value=value, 
                threshold=settings.FILTER_THRESHOLD_AREA
            ))
    for value in exclude_keywords:
        if value:
            specs.append(FilterSpec(
                field_path=settings.METADATA_KEYWORDS_FIELD, 
                operation="not_in", 
                value=value, 
                threshold=settings.FILTER_THRESHOLD_DEFAULT
            ))
    logger.info("Costruite %d specifiche di filtro dai metadati.", len(specs))
    return specs