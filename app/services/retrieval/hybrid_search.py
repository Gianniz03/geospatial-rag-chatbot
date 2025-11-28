import logging
import numpy as np
from typing import List, Tuple
from langchain_core.documents import Document
from operator import itemgetter
from fastapi.concurrency import run_in_threadpool
from langchain_community.retrievers import BM25Retriever
 

logger = logging.getLogger(__name__)


def deduplicate_documents(documents: List[Tuple[Document, float]], relevant_fields: List[str]) -> List[Tuple[Document, float]]:
    """
    Rimuove i documenti duplicati da una lista, basandosi su una chiave
    composta dai valori dei campi specificati nei metadati.
    """
    seen_keys = set()
    unique_docs = []
    
    for doc, score in documents:
        props = doc.metadata.get('properties', {})
        unique_key = tuple(str(props.get(field, '')) for field in relevant_fields)
        
        if unique_key not in seen_keys:
            seen_keys.add(unique_key)
            unique_docs.append((doc, score))
    
    return unique_docs


def _normalize_scores(scores: List[float]) -> List[float]:
    """
    Normalizza una lista di punteggi nell'intervallo [0, 1].
    """
    if not scores:
        return []
    
    scores_array = np.array(scores)  
    min_score = scores_array.min()
    max_score = scores_array.max()
    
    if max_score == min_score:
        return [1.0] * len(scores)
        
    normalized = (scores_array - min_score) / (max_score - min_score)
    return normalized.tolist()


def reciprocal_rank_fusion(retrieval_results: List[List[Document]], k: int) -> List[Tuple[Document, float]]:
    """
    Combina i risultati di diverse ricerche utilizzando l'algoritmo
    Reciprocal Rank Fusion (RRF) e normalizza i punteggi finali.
    """
    doc_scores = {}
    
    for result_list in retrieval_results:
        for rank, doc in enumerate(result_list):
            doc_key = doc.page_content 
            rrf_score = 1.0 / (k + rank + 1)
            
            if doc_key in doc_scores:
                doc_scores[doc_key]['score'] += rrf_score
            else:
                doc_scores[doc_key] = {'doc': doc, 'score': rrf_score}
    
    sorted_docs = sorted(doc_scores.values(), key=itemgetter('score'), reverse=True)
    
    if not sorted_docs:
        return []
        
    max_score = sorted_docs[0]['score']
    min_score = sorted_docs[-1]['score']
    score_range = max_score - min_score if max_score != min_score else 1.0
    
    return [
        (item['doc'], (item['score'] - min_score) / score_range)
        for item in sorted_docs
    ]


async def execute_hybrid_rrf_search(
    query: str,
    reranker,
    unique_fields: List[str],
    top_k: int,
    rrf_k: int,
    vector_results: List[Document]
) -> List[Tuple[Document, float]]:
    """
    Esegue una pipeline di ricerca ibrida:
    1. Esegue una ricerca BM25 sul subset di risultati della ricerca vettoriale.
    2. Fonde i risultati di BM25 e vettoriali con RRF.
    3. Deduplica i risultati fusi.
    4. Applica un reranker opzionale per l'ordinamento finale.
    """
    logger.debug("Avvio ricerca ibrida (Vettoriale + BM25 su subset).")

    if not vector_results:
        logger.warning("La ricerca vettoriale non ha prodotto risultati. La ricerca ibrida è stata interrotta.")
        return []

    bm25_retriever = BM25Retriever.from_documents(vector_results)
    bm25_results = await bm25_retriever.ainvoke(query)
    
    logger.debug("Input per RRF: Vettoriale=%d doc, BM25=%d doc.", len(vector_results), len(bm25_results))

    fused_results = await run_in_threadpool(
        reciprocal_rank_fusion,
        [bm25_results[:top_k], vector_results[:top_k]],
        k=rrf_k
    )
    logger.debug("RRF ha prodotto %d risultati fusi.", len(fused_results))
    if not fused_results:
        return []

    unique_docs = await run_in_threadpool(
        deduplicate_documents,
        fused_results,
        relevant_fields=unique_fields
    )
    logger.debug("Deduplicazione completata: %d documenti unici rimanenti.", len(unique_docs))
    if not unique_docs:
        return []
    
    if reranker:
        logger.debug("Applicazione del reranker sui risultati.")
        pairs = [(query, doc.page_content) for doc, _ in unique_docs]
        try:
            scores = await run_in_threadpool(reranker.compute_score, pairs)
            normalized_scores = _normalize_scores(scores)
            reranked_results_with_tuples = zip(unique_docs, normalized_scores)
            sorted_results = sorted(reranked_results_with_tuples, key=lambda x: x[1], reverse=True)
            return [(doc_tuple[0], score) for doc_tuple, score in sorted_results]
        except Exception as e:
            logger.error("Errore durante l'applicazione del reranker: %s. Restituzione dei risultati pre-reranking.", e, exc_info=True)
            return unique_docs
    
    return unique_docs