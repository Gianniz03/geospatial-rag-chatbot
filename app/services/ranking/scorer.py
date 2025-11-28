import logging
from typing import List, Tuple
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class ScoreNormalizer:
    """
    Normalizza e ordina i documenti basandosi esclusivamente sul loro punteggio
    di similarità semantica.
    """

    def score_documents(
        self,
        documents: List[Tuple[Document, float]]
    ) -> List[Tuple[Document, float]]:
        """
        Normalizza i punteggi semantici in un intervallo [0, 1] e ordina
        i documenti in ordine decrescente di punteggio.

        Args:
            documents: Una lista di tuple (documento, punteggio_semantico).

        Returns:
            La lista di documenti ordinata per punteggio normalizzato.
        """
        if not documents:
            return []

        logger.info("Avvio scoring su %d documenti.", len(documents))

        semantic_scores = [score for _, score in documents]
        min_score = min(semantic_scores)
        max_score = max(semantic_scores)
        score_range = max_score - min_score if max_score > min_score else 1.0

        scored = []
        for doc, semantic_score in documents:
            normalized_score = (
                (semantic_score - min_score) / score_range
                if score_range > 0
                else 1.0
            )
            scored.append((doc, normalized_score))

        scored.sort(key=lambda x: x[1], reverse=True)

        logger.info("Scoring completato. Punteggio massimo: %.3f.", scored[0][1])
        return scored