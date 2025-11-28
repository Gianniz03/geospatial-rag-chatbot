import logging 
from app.core.config import Settings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import OllamaLLM

# Configurazione del logger per il modulo corrente.
logger = logging.getLogger(__name__)

def build_llm(settings: Settings):
    """
    Inizializza e restituisce un'istanza di un Large Language Model (LLM)
    basata sul provider specificato nelle impostazioni di configurazione.

    Args:
        settings: Oggetto contenente le impostazioni di configurazione,
                  incluso il provider LLM e i parametri del modello.

    Returns:
        Un'istanza del modello LLM configurato.

    Raises:
        ValueError: Se il provider LLM specificato non è supportato.
    """
    provider = settings.LLM_PROVIDER.lower()
    
    # Seleziona l'implementazione dell'LLM in base al provider.
    if provider == settings.LLM_PROVIDER_GEMINI.lower():
        # Istanzia un modello LLM basato su Google Gemini.
        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            google_api_key=settings.GEMINI_API_KEY,
        )
    
    if provider == settings.LLM_PROVIDER_OLLAMA.lower():
        # Istanzia un modello LLM servito tramite Ollama.
        return OllamaLLM(
            model=settings.OLLAMA_LLM_MODEL,
            base_url=settings.OLLAMA_URL,
            temperature=settings.LLM_TEMPERATURE
        )
        
    # Se il provider non corrisponde a nessuna delle opzioni valide, solleva un'eccezione.
    raise ValueError(f"Provider LLM non supportato specificato nella configurazione: {settings.LLM_PROVIDER}")


def build_reranker(settings: Settings):
    """
    Inizializza e restituisce un modello di reranking basato sul provider
    e sul percorso del modello specificati nelle impostazioni.

    Se il provider o il percorso non sono configurati, la funzionalità di
    reranking viene disabilitata e la funzione restituisce None.

    Args:
        settings: Oggetto contenente le impostazioni di configurazione,
                  inclusi provider e modello per il reranker.

    Returns:
        Un'istanza del modello di reranking, oppure None se non configurato.

    Raises:
        Exception: Rilancia eccezioni critiche che si verificano durante
                   l'inizializzazione del modello.
    """
    provider = settings.RERANKER_PROVIDER
    model_path = settings.RERANKER_MODEL_PATH

    # Verifica se le impostazioni necessarie per il reranker sono state fornite.
    if not provider or not model_path:
        logger.info("Provider di reranking non specificato. La funzionalità di reranking sarà disabilitata.")
        return None

    # Inizializza il modello FlagReranker se specificato come provider.
    if provider == settings.RERANKER_PROVIDER_FLAG:
        try:
            from FlagEmbedding import FlagReranker
            logger.info("Inizializzazione del modello di reranking FlagReranker dal percorso: %s", model_path)
            # L'opzione use_fp16=False disabilita l'uso della precisione a 16 bit.
            return FlagReranker(model_path, use_fp16=False)
        except ImportError as e:
            logger.warning("Il pacchetto 'FlagEmbedding' non è installato. Impossibile inizializzare FlagReranker. Dettagli: %s", e)
            return None
        except Exception as e:
            logger.error("Errore durante l'inizializzazione del modello FlagReranker. Dettagli: %s", e)
            raise
            
    # Inizializza il modello CrossEncoder se specificato come provider.
    elif provider == settings.RERANKER_PROVIDER_CROSS_ENCODER:
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Inizializzazione del modello di reranking CrossEncoder dal percorso: %s", model_path)
            return CrossEncoder(model_path)
        except ImportError as e:
            logger.warning("Il pacchetto 'sentence_transformers' non è installato. Impossibile inizializzare CrossEncoder. Dettagli: %s", e)
            return None
        except Exception as e:
            logger.error("Errore durante l'inizializzazione del modello CrossEncoder. Dettagli: %s", e)
            raise
            
    # Se il provider non è tra quelli supportati, registra un avviso.
    else:
        logger.warning("Provider di reranking '%s' non supportato. La funzionalità di reranking sarà disabilitata.", provider)
        return None