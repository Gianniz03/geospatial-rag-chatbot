from typing import Protocol, List, Any


class EmbeddingsProtocol(Protocol):
    """
    Protocollo che definisce l'interfaccia per i modelli di embedding.
    """
    def embed_query(self, text: str) -> List[float]: ...
    def embed_documents(self, texts: List[str]) -> List[List[float]]: ...


class RerankerProtocol(Protocol):
    """
    Protocollo per i modelli di reranking.

    Supporta sia il metodo `compute_score` che `rerank` per garantire
    la compatibilità con diverse implementazioni di reranker.
    """
    def rerank(self, query: str, documents: List[Any], top_k: int = 5) -> List[Any]: ...
    def compute_score(self, pairs: list[list[str]]) -> list[float]: ...


class RetrieverProtocol(Protocol):
    """
    Protocollo per i componenti di retrieval.
    
    Supporta i metodi `(a)get_relevant_documents` e `ainvoke` per
    la compatibilità con diverse implementazioni di retriever.
    """
    def get_relevant_documents(self, query: str, **kwargs) -> List[Any]: ...
    async def aget_relevant_documents(self, query: str, **kwargs) -> List[Any]: ...
    async def ainvoke(self, query: str) -> list: ...