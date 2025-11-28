import logging
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)

class PromptRouter:
    """
    Seleziona il template di prompt appropriato per la generazione della risposta
    in base al contesto della ricerca (es. spaziale o normale).
    """

    def __init__(self, prompts: Dict[str, Any]):
        self.prompts = prompts

    def select_prompt_and_context(self, analyzed_query, geocoding_successful: bool, query_request) -> Tuple[Any, Dict[str, Any]]:
        """
        Seleziona il prompt per i casi di successo della ricerca.

        La logica di fallback (es. ricerca spaziale fallita) è gestita a monte
        nell'Orchestrator, che seleziona un prompt di fallback specifico.
        Questo metodo si concentra sulla selezione per i risultati positivi.

        Args:
            analyzed_query: L'oggetto ParsedQuery con l'analisi della query.
            geocoding_successful: True se il geocoding ha prodotto coordinate valide.
            query_request: L'oggetto QueryRequest originale.

        Returns:
            Una tupla contenente il template del prompt e un dizionario di contesto base.
        """
        context = {}
        
        # Scenario di successo per una ricerca spaziale esplicita.
        if analyzed_query.spatial.has_constraint and geocoding_successful:
            logger.info("Routing della risposta al prompt: RAG_SPATIAL_SUCCESS.")
            prompt = self.prompts["rag_spatial_success"]
        # Scenario di ricerca testuale standard (non spaziale).
        else:
            logger.info("Routing della risposta al prompt: RAG_NORMAL.")
            prompt = self.prompts["rag_normal"]
            
        return prompt, context