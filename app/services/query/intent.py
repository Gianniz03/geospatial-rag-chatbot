import logging
from typing import List
from langchain.output_parsers import PydanticOutputParser
from app.core.config import Settings
from app.schemas.domain.conversation import ConversationMessage
from app.schemas.domain.intent import IntentLLM

logger = logging.getLogger(__name__)

class IntentClassifier:
    """
    Classifica l'intento di una query utente in categorie predefinite
    (CONVERSAZIONALE, SEARCH, CLARIFICATION) utilizzando un LLM.
    """

    def __init__(self, llm, intent_prompt, settings: Settings):
        self._parser = PydanticOutputParser(pydantic_object=IntentLLM)
        self.prompt = intent_prompt.partial(format_instructions=self._parser.get_format_instructions())
        self.chain = self.prompt | llm | self._parser
        self.settings = settings

    async def classify(self, query: str, conversation_history: List[ConversationMessage]) -> str:
        """
        Classifica la query fornita.

        Args:
            query: La query dell'utente.
            conversation_history: La cronologia della conversazione per fornire contesto.

        Returns:
            La stringa dell'intento classificato.
        """
        logger.info("Avvio classificazione dell'intento...")
        
        conversation_context_str = ""
        if conversation_history:
            recent_history = conversation_history[-self.settings.MAX_HISTORY_ITEMS:]
            history_lines = [
                f"{'Utente' if msg.role == self.settings.ROLE_USER else 'Assistente'}: {msg.content[:self.settings.MAX_ITEM_PREVIEW_LENGTH]}"
                for msg in recent_history
            ]
            conversation_context_str = "\n".join(history_lines)

        parsed: IntentLLM = await self.chain.ainvoke({
            "query": query,
            "conversation_context": conversation_context_str
        })
        classified_intent = parsed.intent
        logger.info("Intento classificato come: %s", classified_intent)
        return classified_intent