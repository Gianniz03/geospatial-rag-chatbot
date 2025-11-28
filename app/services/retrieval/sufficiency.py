import logging
from langchain_core.documents import Document
from typing import List, Any
from langchain.output_parsers import PydanticOutputParser
from app.schemas.domain.sufficiency import SufficiencyLLM
from app.core.constants import SufficiencyDecision

logger = logging.getLogger(__name__)

class SufficiencyChecker:
    """
    Verifica se i documenti precedentemente recuperati e salvati in cache
    sono sufficienti per rispondere a una nuova query, evitando una ricerca
    ridondante nel database.
    """

    def __init__(self, llm, sufficiency_prompt, settings):
        self._parser = PydanticOutputParser(pydantic_object=SufficiencyLLM)
        self.prompt = sufficiency_prompt.partial(format_instructions=self._parser.get_format_instructions())
        self.chain = self.prompt | llm | self._parser
        self.settings = settings

    def _get_document_title(self, doc: Document) -> str:
        """
        Estrae un titolo rappresentativo dal documento.
        """
        properties = doc.metadata.get('properties', {})
        if isinstance(properties, dict):
            name = properties.get('name', properties.get('nome'))
            if name and isinstance(name, str):
                return name.strip()
        return "Servizio non specificato"

    def _format_properties_for_llm(self, data: Any, indent: int = 2) -> List[str]:
        """
        Formatta ricorsivamente le proprietà di un documento in una stringa
        leggibile, escludendo campi non rilevanti per l'LLM.
        """
        lines = []
        ignored_keys = {"flattened_keywords", "entity_id", "source", "documents"}

        if isinstance(data, dict):
            for key, value in data.items():
                if key in ignored_keys or not value:
                    continue
                prefix = " " * indent + f"- {key}: "
                if isinstance(value, dict):
                    nested_lines = self._format_properties_for_llm(value, indent + 2)
                    if nested_lines:
                        lines.append(prefix.strip())
                        lines.extend(nested_lines)
                elif isinstance(value, list):
                    list_items = [str(item) for item in value if item]
                    if list_items:
                        lines.append(f"{prefix}{', '.join(list_items)}")
                else:
                    lines.append(f"{prefix}{str(value)}")
        return lines

    def _format_documents_for_prompt(self, documents: List[Document]) -> str:
        """
        Crea un sommario strutturato dei documenti per il prompt dell'LLM,
        basandosi principalmente sui metadati.
        """
        docs_summary = []
        for i, doc in enumerate(documents[:self.settings.SESSION_MAX_RETRIEVED_DOCS]):
            title = self._get_document_title(doc)
            summary_lines = [f"Documento {i+1}: Scheda informativa su '{title}'"]
            properties = doc.metadata.get("properties", {})
            property_lines = self._format_properties_for_llm(properties)
            
            if property_lines:
                summary_lines.append("  Dettagli disponibili:")
                summary_lines.extend(property_lines)
            else:
                content = doc.page_content.strip()
                if content:
                    summary_lines.append(f"  Descrizione: {content[:self.settings.MAX_DESCRIPTION_LENGTH]}")
            docs_summary.append("\n".join(summary_lines))
        
        return "\n\n".join(docs_summary)

    async def check(self, query: str, documents: List[Document]) -> bool:
        """
        Determina se i documenti forniti sono sufficienti per rispondere alla query.
        """
        if not documents:
            logger.debug("Nessun documento in cache, ricerca necessaria.")
            return False

        logger.info("Controllo di sufficienza del contesto su %d documenti in cache.", len(documents))
        docs_context = self._format_documents_for_prompt(documents)
        
        logger.debug("Contesto inviato per il controllo di sufficienza:\n---\n%s\n---", docs_context)

        try:
            parsed: SufficiencyLLM = await self.chain.ainvoke({
                "query": query,
                "available_documents": docs_context
            })
            is_sufficient = parsed.decision == SufficiencyDecision.SUFFICIENT.value

            logger.info("Decisione LLM sulla sufficienza: %s - Motivazione: %s", parsed.decision, parsed.reason)
            if is_sufficient:
                logger.info("Cache SUFFICIENTE - Salto il retrieval.")
                return True
            else:
                logger.info("Cache INSUFFICIENTE - Nuova ricerca necessaria.")
                return False
        except Exception as e:
            logger.warning("Errore durante il controllo di sufficienza: %s. Si procederà con una nuova ricerca per sicurezza.", e)
            return False