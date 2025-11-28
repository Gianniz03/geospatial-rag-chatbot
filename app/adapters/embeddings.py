import logging
from typing import List
from langchain_core.embeddings import Embeddings
from app.core.config import Settings
from app.core.protocols import EmbeddingsProtocol
from FlagEmbedding import BGEM3FlagModel

# Configurazione del logger per il modulo corrente.
logger = logging.getLogger(__name__)

class CustomEmbeddings(Embeddings):
    """
    Wrapper per il modello BGEM3FlagModel per l'integrazione con l'interfaccia
    `Embeddings` di LangChain.

    Questa classe adatta il modello BGEM3FlagModel per essere conforme
    al protocollo atteso da LangChain, implementando i metodi `embed_documents`
    e `embed_query` per la generazione di rappresentazioni vettoriali.
    """
    
    def __init__(self, model_name: str, use_fp16: bool, normalize_embeddings: bool):
        """
        Inizializza l'istanza del modello di embedding.

        Args:
            model_name (str): Il nome o il percorso del modello da caricare.
            use_fp16 (bool): Se True, abilita l'uso della precisione a 16 bit (half-precision)
                             per ottimizzare l'uso della memoria e l'inferenza.
            normalize_embeddings (bool): Se True, normalizza i vettori di embedding
                                       risultanti a lunghezza unitaria (norma L2).
        """
        self._model = BGEM3FlagModel(
            model_name,
            use_fp16=use_fp16,
            normalize_embeddings=normalize_embeddings,
        )
        logger.info(
            "Modello di embedding '%s' inizializzato con parametri: use_fp16=%s, normalize_embeddings=%s.",
            model_name, use_fp16, normalize_embeddings
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Genera gli embedding per una lista di documenti.

        Args:
            texts (List[str]): Una lista di documenti testuali da processare.

        Returns:
            Una lista di vettori di embedding, dove ogni vettore
            corrisponde a un documento in input.
        """
        # Estrae i vettori densi ('dense_vecs') prodotti dal modello.
        return self._model.encode(texts)['dense_vecs']

    def embed_query(self, text: str) -> List[float]:
        """
        Genera l'embedding per una singola query.

        Args:
            text (str): La stringa di testo (query) da processare.

        Returns:
            Il vettore di embedding corrispondente alla stringa di input.
        """
        # Il modello richiede una lista come input, quindi il testo viene incapsulato.
        # Viene restituito il primo (e unico) elemento del risultato.
        return self._model.encode([text])['dense_vecs'][0]

def build_embeddings(settings: Settings) -> EmbeddingsProtocol:
    """
    Factory function per la creazione di un'istanza del modello di embedding.

    Questa funzione astrae il processo di inizializzazione del modello,
    utilizzando i parametri specificati nell'oggetto di configurazione.

    Args:
        settings (Settings): L'oggetto contenente i parametri di configurazione
                             per il modello di embedding.

    Returns:
        Un'istanza del modello di embedding, conforme al protocollo EmbeddingsProtocol.
    """
    return CustomEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        use_fp16=settings.EMBEDDING_USE_FP16,
        normalize_embeddings=settings.EMBEDDING_NORMALIZE,
    )