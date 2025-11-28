import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field, asdict
from langchain_core.prompts import BasePromptTemplate
from langchain.output_parsers import PydanticOutputParser

from app.schemas.domain.query_analysis import QueryAnalysisLLM, FiltersModel
from app.core.config import Settings


logger = logging.getLogger(__name__)


@dataclass
class FilterParams:
    """
    Struttura dati per i parametri di filtro estratti dalla query.
    """
    include_keywords: List[str] = field(default_factory=list)
    exclude_keywords: List[str] = field(default_factory=list)

    def has_filters(self) -> bool:
        """
        Verifica se sono stati specificati filtri di inclusione o esclusione.
        """
        return bool(self.include_keywords or self.exclude_keywords)


@dataclass
class SpatialParams:
    """
    Struttura dati per i parametri spaziali estratti dalla query.
    """
    has_constraint: bool = False
    location_reference: Optional[str] = None
    radius_meters: Optional[int] = None
    coordinates_from_frontend: Optional[tuple[float, float]] = None


@dataclass
class ParsedQuery:
    """
    Rappresenta il risultato completo dell'analisi di una query utente,
    contenente tutti i parametri strutturati estratti.
    """
    original_query: str
    semantic_query: str
    spatial: SpatialParams
    filters: FilterParams
    city: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Converte l'oggetto in un dizionario per finalità di logging.
        """
        return {
            "original_query": self.original_query,
            "semantic_query": self.semantic_query,
            "city": self.city,
            "spatial": {
                "has_constraint": self.spatial.has_constraint,
                "location_reference": self.spatial.location_reference,
                "radius_meters": self.spatial.radius_meters,
                "has_coordinates_from_frontend": self.spatial.coordinates_from_frontend is not None
            },
            "filters": asdict(self.filters)
        }


class QueryAnalyzer:
    """
    Analizza la query dell'utente utilizzando un LLM per estrarre parametri
    strutturati come filtri, vincoli spaziali e una versione semanticamente
    arricchita della query stessa.
    """

    def __init__(self, llm, analysis_prompt: BasePromptTemplate, settings: Settings):
        self.llm = llm
        self._parser = PydanticOutputParser(pydantic_object=QueryAnalysisLLM)
        self.prompt = analysis_prompt.partial(format_instructions=self._parser.get_format_instructions())
        self.chain = self.prompt | llm | self._parser
        self.settings = settings
        logger.info("QueryAnalyzer inizializzato con successo.")


    async def analyze(
        self,
        query: str,
        frontend_coordinates: Optional[tuple[float, float]] = None,
        frontend_radius: Optional[int] = None
    ) -> ParsedQuery:
        """
        Esegue l'analisi della query.

        Args:
            query: La query dell'utente in linguaggio naturale.
            frontend_coordinates: Coordinate opzionali fornite dall'interfaccia (lat, lon).
            frontend_radius: Raggio di ricerca opzionale fornito dall'interfaccia.

        Returns:
            Un oggetto ParsedQuery con i parametri estratti.
        """

        try:
            logger.info("Avvio analisi della query: '%s'", query)
            parsed: QueryAnalysisLLM = await self.chain.ainvoke({"query": query})
            
            if parsed.city:
                parsed.city = parsed.city.title()
                logger.debug("Nome della città normalizzato in: %s", parsed.city)

            spatial = self._build_spatial_params(
                parsed,
                frontend_coordinates,
                frontend_radius
            )

            filters = self._build_filter_params(parsed_llm=parsed)

            result = ParsedQuery(
                original_query=query,
                semantic_query=parsed.semantic_query or query,
                spatial=spatial,
                filters=filters,
                city=parsed.city,
            )

            logger.info("Analisi della query completata: %s", result.to_dict())
            return result

        except Exception as e:
            logger.error("Errore durante l'analisi della query: %s. Attivazione del parsing di fallback.", e, exc_info=True)
            return self._fallback_parsing(query, frontend_coordinates, frontend_radius)

    def _build_spatial_params(
        self,
        parsed_json: QueryAnalysisLLM,
        frontend_coordinates: Optional[tuple[float, float]],
        frontend_radius: Optional[int]
    ) -> SpatialParams:
        """
        Costruisce l'oggetto SpatialParams consolidando gli input da LLM e frontend.
        La logica di priorità (es. marker vs testo) è demandata all'Orchestrator.
        """
        location_reference = parsed_json.location_reference
        radius_meters_llm = parsed_json.radius_meters
        final_radius = frontend_radius or radius_meters_llm or self.settings.SPATIAL_DEFAULT_RADIUS_METERS

        has_constraint = bool(
            location_reference
            or frontend_coordinates
            or parsed_json.has_spatial_constraint
        )

        logger.info(
            "Parametri spaziali identificati: location_reference='%s', frontend_coordinates=%s",
            location_reference, frontend_coordinates
        )

        return SpatialParams(
            has_constraint=has_constraint,
            location_reference=location_reference,
            radius_meters=final_radius,
            coordinates_from_frontend=frontend_coordinates,
        )

    def _build_filter_params(self, parsed_llm: QueryAnalysisLLM) -> FilterParams:
        """
        Costruisce l'oggetto FilterParams a partire dall'output dell'LLM.
        """
        filters_data = parsed_llm.filters or FiltersModel()
        return FilterParams(
            include_keywords=filters_data.include_keywords,
            exclude_keywords=filters_data.exclude_keywords,
        )

    def _fallback_parsing(
        self,
        query: str,
        frontend_coordinates: Optional[tuple[float, float]],
        frontend_radius: Optional[int]
    ) -> ParsedQuery:
        """
        Fornisce un oggetto ParsedQuery di base in caso di fallimento del parsing LLM.
        """
        logger.warning("Utilizzo del parsing di fallback basato sulla query originale.")
        spatial = SpatialParams(
            has_constraint=frontend_coordinates is not None,
            location_reference=None,
            radius_meters=frontend_radius or self.settings.SPATIAL_DEFAULT_RADIUS_METERS if frontend_coordinates else None,
            coordinates_from_frontend=frontend_coordinates
        )
        return ParsedQuery(
            original_query=query,
            semantic_query=query,
            spatial=spatial,
            filters=FilterParams(),
            city=None
        )