import logging
from typing import List
from app.schemas.domain.conversation import ConversationMessage
from app.utils.response_utils import extract_content
from app.core.config import Settings

logger = logging.getLogger(__name__)

class QueryRewriter:
    """
    Riscrive una query utente per renderla autonoma, risolvendo pronomi e
    riferimenti contestuali basandosi sulla cronologia della conversazione.
    """

    def __init__(self, llm, rewrite_prompt, settings: Settings):
        self.chain = rewrite_prompt | llm
        self.settings = settings

    async def rewrite(self, query: str, conversation_history: List[ConversationMessage]) -> str:
        """
        Esegue la riscrittura della query.

        Se non è presente una cronologia, la query originale viene restituita
        senza modifiche.

        Args:
            query: La query originale dell'utente.
            conversation_history: La cronologia della conversazione.

        Returns:
            La query riscritta o quella originale.
        """
        if not conversation_history:
            logger.info("Nessuna cronologia disponibile, la query originale verrà utilizzata.")
            return query

        logger.info("Avvio riscrittura della query: '%s'", query)

        recent_history = conversation_history[-self.settings.MAX_HISTORY_ITEMS:]
        history_lines = [
            f"{'Utente' if msg.role == self.settings.ROLE_USER else 'Assistente'}: {msg.content[:self.settings.MAX_ITEM_PREVIEW_LENGTH]}"
            for msg in recent_history
        ]
        conversation_context_str = "\n".join(history_lines)

        rewritten_query_result = await self.chain.ainvoke({
            "query": query,
            "conversation_context": conversation_context_str
        })
        rewritten_query = extract_content(rewritten_query_result).strip()
        logger.info("Query riscritta: '%s' -> '%s'", query, rewritten_query)
        return rewritten_query