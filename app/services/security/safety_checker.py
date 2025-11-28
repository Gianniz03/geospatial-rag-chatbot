import logging
from typing import Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from app.schemas.domain.safety import SafetyDecision as SafetyDecisionModel
from app.core.constants import SafetyDecision as SafetyDecisionEnum
from app.utils.response_utils import extract_content

logger = logging.getLogger(__name__)

class SafetyChecker:
    """
    Servizio per la moderazione del contenuto delle query utente.
    Classifica le query come sicure o non sicure e genera una risposta
    appropriata in caso di violazione delle policy.
    """
    
    def __init__(self, llm, safety_prompt: ChatPromptTemplate, unsafe_response_prompt: ChatPromptTemplate):
        """
        Inizializza il SafetyChecker.
        
        Args:
            llm: Il modello di linguaggio da utilizzare.
            safety_prompt: Il prompt per la classificazione della query.
            unsafe_response_prompt: Il prompt per generare una risposta standard in caso di query non sicura.
        """
        self.llm = llm
        self._parser = PydanticOutputParser(pydantic_object=SafetyDecisionModel)
        self.safety_prompt = safety_prompt.partial(format_instructions=self._parser.get_format_instructions())
        self.safety_chain = self.safety_prompt | llm | self._parser
        self.unsafe_response_chain = unsafe_response_prompt | llm
        
    async def is_query_safe(self, query: str) -> tuple[bool, Optional[str]]:
        """
        Verifica la sicurezza di una query.

        Args:
            query: La query dell'utente.
            
        Returns:
            Una tupla (is_safe, message). Se `is_safe` è False, `message`
            contiene la risposta da mostrare all'utente.
        """
        try:
            parsed: SafetyDecisionModel = await self.safety_chain.ainvoke({"query": query})
            if parsed.decision == SafetyDecisionEnum.UNSAFE.value:
                logger.warning("Rilevata query non sicura: '%s...'", query[:100])
                unsafe_message_result = await self.unsafe_response_chain.ainvoke({"query": query})
                return False, extract_content(unsafe_message_result)
                
            return True, None
            
        except Exception as e:
            logger.error("Errore durante il controllo di sicurezza: %s. La query sarà considerata sicura per default.", e, exc_info=True)
            return True, None