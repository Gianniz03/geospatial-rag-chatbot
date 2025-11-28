import logging
from typing import List, Tuple, Any
from langchain.output_parsers import PydanticOutputParser
from app.schemas.api.chat import ChatResponse
from app.schemas.domain.geo import GeoJsonFeatureCollection
from app.schemas.domain.response import ClassificationLLM
from app.utils.geojson import prepare_document_data
from app.utils.response_utils import extract_content
from app.core.constants import ResponseClassification

logger = logging.getLogger(__name__)

class ResponseBuilder:
    """
    Costruisce l'oggetto di risposta finale (ChatResponse), includendo la generazione
    del testo, la classificazione della risposta e la formattazione dei dati GeoJSON.
    """

    def __init__(self, llm, classifier_prompt):
        self.llm = llm
        self._parser = PydanticOutputParser(pydantic_object=ClassificationLLM)
        self.classifier_prompt = classifier_prompt.partial(format_instructions=self._parser.get_format_instructions())
        self.classifier_chain = self.classifier_prompt | llm | self._parser

    async def generate_final_answer(self, prompt_template, context: dict) -> str:
        """
        Genera il testo della risposta finale utilizzando il prompt e il contesto forniti.
        """
        chain = prompt_template | self.llm
        answer = await chain.ainvoke(context)
        return extract_content(answer)

    async def build(self, final_text: str, top_results: List[Tuple[Any, float]], session_id: str) -> ChatResponse:
        """
        Assembla l'oggetto ChatResponse completo.

        Questo metodo classifica la risposta generata per determinare se contiene
        risultati effettivi e formatta i documenti recuperati in un GeoJSON.
        Se la risposta viene classificata come "NO_RESULTS", i dati GeoJSON
        vengono omessi.

        Args:
            final_text: Il testo della risposta generato dall'LLM.
            top_results: I documenti finali da includere nel GeoJSON.
            session_id: L'ID della sessione corrente.

        Returns:
            Un oggetto ChatResponse pronto per essere inviato al client.
        """
        documents_data = [
            feature for doc, score in top_results 
            if (feature := prepare_document_data(doc, score)) is not None
        ]
        try:
            parsed: ClassificationLLM = await self.classifier_chain.ainvoke({"answer": final_text})
            classification = parsed.classification
            logger.info("Classificazione della risposta generata: %s", classification)
            if classification == ResponseClassification.NO_RESULTS.value:
                logger.warning("Risposta classificata come NO_RESULTS. L'output GeoJSON sarà vuoto.")
                documents_data = []
        except Exception as e:
            logger.error("Errore durante la classificazione della risposta: %s. L'output GeoJSON sarà vuoto.", e)
            documents_data = []


        return ChatResponse(
            answer=final_text,
            geojson=GeoJsonFeatureCollection(features=documents_data),
            session_id=session_id,
        )