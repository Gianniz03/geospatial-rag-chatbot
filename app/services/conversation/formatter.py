import logging
from typing import List
from app.schemas.domain.conversation import ConversationMessage
from app.core.config import Settings

logger = logging.getLogger(__name__)


class ConversationFormatter:
    """
    Classe responsabile della formattazione della cronologia di una conversazione
    in una stringa strutturata, adatta per essere utilizzata come contesto nei prompt.
    """
    
    def __init__(self, settings: Settings):
        """
        Inizializza il formattatore.

        Args:
            settings: L'oggetto di configurazione dell'applicazione.
        """
        self.settings = settings
    
    def format_for_prompt(
        self, 
        conversation_history: List[ConversationMessage]
    ) -> str:
        """
        Formatta la cronologia dei messaggi per l'inclusione in un prompt.

        Applica una finestra mobile per selezionare solo gli scambi più recenti
        e tronca i messaggi eccessivamente lunghi per mantenere il contesto conciso.
        
        Args:
            conversation_history: La lista dei messaggi della sessione.
            
        Returns:
            Una stringa formattata rappresentante la cronologia recente.
        """
        if not self.settings.CONVERSATION_HISTORY_ENABLED:
            return ""
        
        if not conversation_history:
            return ""
        
        # Prendi solo gli ultimi N scambi (sliding window)
        max_turns = self.settings.CONVERSATION_MAX_TURNS_IN_PROMPT
        max_messages = max_turns * 2
        recent_messages = conversation_history[-max_messages:]
        
        if not recent_messages:
            return ""
        
        # Formatta ciascun messaggio, troncando il contenuto se necessario.
        formatted_messages = []
        for msg in recent_messages:
            content = msg.content
            max_len = self.settings.CONVERSATION_TRUNCATE_MESSAGE_LENGTH
            if len(content) > max_len:
                content = content[:max_len] + "..."
            
            role_label = "UTENTE" if msg.role == self.settings.ROLE_USER else "ASSISTENTE"
            formatted_messages.append(f"{role_label}: {content}")
        
        history_text = "\n".join(formatted_messages)
        
        formatted_string = f"""CRONOLOGIA CONVERSAZIONE RECENTE:
{history_text}
"""
        
        logger.debug(
            "Cronologia conversazionale formattata: %d messaggi recenti, %d caratteri totali.",
            len(recent_messages), len(formatted_string)
        )
        
        return formatted_string