import logging
import uuid
from app.core.constants import Intent
from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from app.core.config import Settings
from app.schemas.api.chat import QueryRequest, ChatResponse
from app.schemas.domain.geo import GeoJsonFeatureCollection
from app.services.query.intent import IntentClassifier
from app.services.query.rewriter import QueryRewriter
from app.services.query.analyzer import QueryAnalyzer
from app.services.retrieval.sufficiency import SufficiencyChecker
from app.services.security.safety_checker import SafetyChecker
from app.services.geo.city import CityFilterHandler
from app.services.geo.vector_geocoding import GeocodingService
from app.services.geo.filters import build_spatial_filter
from app.services.retrieval.hybrid_search import execute_hybrid_rrf_search
from app.services.retrieval.progressive_filterer import ProgressiveFilterer
from app.services.retrieval.pdf_expander import PdfContextExpander
from app.services.ranking.scorer import ScoreNormalizer
from app.services.generation.prompt_router import PromptRouter
from app.services.generation.response_builder import ResponseBuilder
from app.services.conversation.manager import RedisConversationManager
from app.services.conversation.formatter import ConversationFormatter
from app.services.retrieval.vector_search_handler import VectorSearchHandler
from app.utils.geojson import prepare_document_data


logger = logging.getLogger(__name__)

class ChatOrchestrator:
    """
    Classe responsabile dell'orchestrazione del flusso di elaborazione di una
    richiesta di chat, coordinando i vari servizi (analisi query, retrieval,
    ranking, generazione risposta).
    """
    def __init__(
        self,
        request: Request,
        settings: Settings,
        llm,
        reranker,
        vector_retriever,
        embeddings,
        conversation_manager: RedisConversationManager,
        conversation_formatter: ConversationFormatter,
        vector_search_handler: VectorSearchHandler,
    ):
        self.request = request
        self.settings = settings
        self.llm = llm
        self.reranker = reranker
        self.vector_retriever = vector_retriever
        self.embeddings = embeddings
        self.conversation_manager = conversation_manager
        self.conversation_formatter = conversation_formatter
        self.vector_search_handler = vector_search_handler

        # Inizializzazione dei servizi componenti
        self.intent_classifier = IntentClassifier(llm, request.app.state.prompts["intent"], self.settings)
        self.query_rewriter = QueryRewriter(llm, request.app.state.prompts["rewrite"], self.settings)
        self.query_analyzer = QueryAnalyzer(llm, request.app.state.prompts["query_analysis"], self.settings)
        self.sufficiency_checker = SufficiencyChecker(llm, request.app.state.prompts["document_sufficiency"], self.settings)
        self.city_handler = CityFilterHandler(settings)
        self.geocoding_service = GeocodingService(embeddings, self.settings, photon_service=getattr(request.app.state, "photon", None))
        self.progressive_filterer = ProgressiveFilterer(embeddings, settings)
        self.pdf_expander = PdfContextExpander(getattr(request.app.state, "vectorstore", None), settings)
        self.scorer = ScoreNormalizer()
        self.prompt_router = PromptRouter(request.app.state.prompts)
        self.response_builder = ResponseBuilder(llm, request.app.state.prompts["response_classifier"])
        self.safety_checker = SafetyChecker(
            llm,
            safety_prompt=request.app.state.prompts["safety_check"],
            unsafe_response_prompt=request.app.state.prompts["unsafe_response"]
        )


    async def handle_chat_request(self, query_request: QueryRequest) -> ChatResponse:
        """
        Gestisce la richiesta di chat completa, orchestrando il flusso RAG.
        """
        query_text = query_request.query.strip()
        session_id = query_request.session_id or str(uuid.uuid4())
        photon_service = getattr(self.request.app.state, "photon", None)

        logger.info("Inizio elaborazione richiesta per session_id: %s", session_id)

        try:
            # Fase 1: Controllo di sicurezza sulla query in input.
            is_safe, safety_message = await self.safety_checker.is_query_safe(query_text)
            if not is_safe:
                logger.warning("Query non sicura bloccata per sessione %s: '%s...'", session_id, query_text[:100])
                await self.conversation_manager.add_messages(session_id, query_text, safety_message)
                return ChatResponse(
                    answer=safety_message,
                    session_id=session_id,
                    is_final=True,
                    geojson={"type": "FeatureCollection", "features": []},
                    metadata={"safety_check_failed": True}
                )

            # Fase 2: Recupero cronologia e classificazione dell'intento.
            conversation_history = await self.conversation_manager.get_conversation_history(session_id)
            intent = await self.intent_classifier.classify(query_text, conversation_history)

            # Gestione intent non di ricerca (conversazionale o chiarimento).
            if intent in [Intent.CONVERSATIONAL.value, Intent.CLARIFICATION.value]:
                return await self._handle_non_search_intent(intent, query_text, conversation_history, session_id)

            # Fase 3: Riscittura e analisi della query per estrarre parametri strutturati.
            rewritten_query = await self.query_rewriter.rewrite(query_text, conversation_history)
            analyzed_query = await self.query_analyzer.analyze(
                rewritten_query,
                query_request.coordinates,
                query_request.radius_meters,
            )

            # Fase 4: Gestione del conflitto tra città testuale e marker geografico.
            text_city = analyzed_query.city
            marker_coords = query_request.coordinates

            if text_city and marker_coords:
                logger.info("Verifica di potenziale conflitto tra città testuale ('%s') e marker geografico.", text_city)
                
                if photon_service:
                    coords = marker_coords
                    marker_city = await photon_service.reverse_geocode(
                        lat=coords[0],
                        lon=coords[1],
                        full_details=True
                    )

                    if marker_city and text_city.lower() not in marker_city.lower():
                        logger.warning("Conflitto geografico rilevato: Testo='%s', Mappa='%s'", text_city, marker_city)
                        prompt = self.request.app.state.prompts["city_conflict"]
                        conflict_answer = await self.llm.ainvoke(prompt.format(
                            text_city=text_city,
                            marker_city=marker_city
                        ))
                        conflict_answer = conflict_answer.content.strip()
                        await self.conversation_manager.add_messages(session_id, query_text, conflict_answer)
                        return ChatResponse(
                            answer=conflict_answer,
                            geojson=GeoJsonFeatureCollection(features=[]),
                            session_id=session_id,
                        )
            
            # Fase 5: Arricchimento della descrizione per ricerche basate su marker.
            enriched_location_description = None
            search_by_text = analyzed_query.spatial.location_reference is not None
            search_by_marker = analyzed_query.spatial.coordinates_from_frontend is not None
            
            if search_by_marker and not search_by_text and photon_service:
                logger.info("Ricerca basata su marker: arricchimento della descrizione tramite reverse geocoding.")
                coords = analyzed_query.spatial.coordinates_from_frontend
                location_name = await photon_service.reverse_geocode(
                    lat=coords[0], 
                    lon=coords[1],
                    full_details=True
                )
                if location_name:
                    enriched_location_description = location_name
                    logger.info("Reverse geocoding ha identificato la località: '%s'.", location_name)
            
            # Fase 6: Controllo di sufficienza del contesto in cache.
            previous_documents = await self.conversation_manager.get_retrieved_documents(session_id)
            is_sufficient = await self.sufficiency_checker.check(rewritten_query, previous_documents)

            top_results = []
            center_coords, location_description = None, enriched_location_description
            used_spatial = False

            if is_sufficient:
                logger.info("Contesto in cache sufficiente. Applicazione dei filtri della nuova query.")
                previous_docs_with_scores = [(doc, 1.0) for doc in previous_documents]
                
                filtered_cached_results = await self.progressive_filterer.filter_with_fallback(
                    previous_docs_with_scores, analyzed_query
                )
                
                if filtered_cached_results:
                    top_results = filtered_cached_results
                    logger.info("Filtraggio della cache ha prodotto %d risultati pertinenti.", len(top_results))
                else:
                    logger.warning("Filtraggio della cache non ha prodotto risultati. Si forza una nuova ricerca.")
                    is_sufficient = False
            
            if not is_sufficient:
                # Fase 7: Esecuzione del retrieval (spaziale o semantico).
                qdrant_filter = self.city_handler.create_city_filter(analyzed_query.city) if analyzed_query.city else None
                
                if (qdrant_filter 
                    and not analyzed_query.spatial.coordinates_from_frontend 
                    and not await self.city_handler.check_city_exists(analyzed_query.city, qdrant_filter)):
                    
                    return await self._handle_no_results(f"city={analyzed_query.city}", query_text, session_id)

                search_by_text = analyzed_query.spatial.location_reference is not None
                search_by_marker = analyzed_query.spatial.coordinates_from_frontend is not None

                if analyzed_query.spatial.has_constraint:
                    # Pipeline di ricerca spaziale
                    logger.info("Avvio pipeline di ricerca spaziale.")
                    
                    if search_by_text:
                        logger.info("Tentativo di geocoding per località testuale: '%s'", analyzed_query.spatial.location_reference)
                        center_coords, location_description = await self._geocode_location(analyzed_query, by_reference=True)
                        if center_coords:
                            used_spatial = True
                            top_results = await self._execute_full_search(
                                analyzed_query, qdrant_filter, center_coords, location_description, query_request
                            )

                    if not top_results and search_by_text and search_by_marker:
                        logger.warning("Fallback su marker dopo fallimento ricerca testuale.")
                        return await self._handle_text_to_marker_fallback(
                            query_request, rewritten_query, analyzed_query, session_id, conversation_history, qdrant_filter
                        )

                    if not top_results and search_by_marker:
                        logger.info("Tentativo di ricerca basato sulle coordinate del marker.")
                        center_coords, location_description = await self._geocode_location(analyzed_query, by_reference=False)
                        if center_coords:
                            used_spatial = True
                            top_results = await self._execute_full_search(
                                analyzed_query, qdrant_filter, center_coords, location_description, query_request
                            )

                    if not top_results:
                        logger.warning("Ricerca spaziale fallita. Avvio fallback semantico.")
                        fallback_vector_results = await self.vector_search_handler.search(
                            analyzed_query.semantic_query, qdrant_filter
                        )
                        fallback_results = await execute_hybrid_rrf_search(
                            query=analyzed_query.semantic_query, reranker=self.reranker, 
                            unique_fields=getattr(self.request.app.state, "unique_fields", []),
                            top_k=self.settings.RETRIEVER_TOP_K, rrf_k=self.settings.RRF_K, 
                            vector_results=fallback_vector_results
                        )
                        if fallback_results:
                            return await self._handle_spatial_fallback(
                                query_text, analyzed_query, fallback_results, session_id, conversation_history, query_request
                            )
                else:
                    # Pipeline di ricerca semantica standard
                    logger.info("Avvio pipeline di ricerca semantica standard.")
                    vector_results = await self.vector_search_handler.search(
                        analyzed_query.semantic_query, qdrant_filter
                    )
                    search_results = await execute_hybrid_rrf_search(
                        query=analyzed_query.semantic_query, 
                        reranker=self.reranker,
                        unique_fields=getattr(self.request.app.state, "unique_fields", []),
                        top_k=self.settings.RETRIEVER_TOP_K, 
                        rrf_k=self.settings.RRF_K,
                        vector_results=vector_results,
                    )
                    
                    if search_results:
                        filtered_results = await self.progressive_filterer.filter_with_fallback(
                            search_results, analyzed_query
                        )
                        
                        if filtered_results:
                            scored_results = await run_in_threadpool(
                                self.scorer.score_documents, filtered_results
                            )
                            top_results = scored_results[: self.settings.MAX_RESULTS]

                if not top_results:
                    return await self._handle_no_results(
                        str(analyzed_query.filters.__dict__), query_text, session_id
                    )

            # Fase 8: Costruzione del contesto e generazione della risposta finale.
            pdf_context = await self.pdf_expander.expand(rewritten_query, top_results)
            final_context_str = self._build_final_context(top_results, pdf_context)

            if not final_context_str or len(final_context_str.strip()) < self.settings.MIN_CONTEXT_LENGTH:
                return await self._handle_no_results(
                    str(analyzed_query.filters.__dict__),
                    query_text,
                    session_id,
                    docs_data=[prepare_document_data(doc, score) for doc, score in top_results],
                )

            prompt_key = "rag_spatial_success" if used_spatial else "rag_normal"
            prompt = self.request.app.state.prompts[prompt_key]

            final_prompt_context = self._build_final_prompt_context(
                query_text,
                analyzed_query,
                final_context_str,
                top_results,
                conversation_history,
                center_coords,
                location_description,
                query_request,
            )

            final_answer = await self.response_builder.generate_final_answer(prompt, final_prompt_context)
            response = await self.response_builder.build(final_answer, top_results, session_id)

            await self.conversation_manager.add_messages(session_id, query_text, response.answer)
            if not is_sufficient:
                await self.conversation_manager.add_retrieved_documents(session_id, [doc for doc, _ in top_results])

            return response

        except Exception as e:
            logger.error("Errore critico nell'orchestrazione della chat: %s", e, exc_info=True)
            return await self._handle_error(query_text, session_id)
            
    async def _handle_spatial_fallback(
        self, 
        query: str, 
        analyzed_query, 
        fallback_results, 
        session_id,
        conversation_history,
        query_request: QueryRequest
    ) -> ChatResponse:
        """
        Gestisce la risposta di fallback quando la ricerca spaziale non produce risultati,
        ma la ricerca semantica ha trovato alternative pertinenti.
        """
        marker_location_info = ""
        if query_request.coordinates:
            photon_service = getattr(self.request.app.state, "photon", None)
            if photon_service:
                city = await photon_service.reverse_geocode(
                    query_request.coordinates[0], 
                    query_request.coordinates[1]
                )
                if city:
                    marker_location_info = f" (nella zona di {city})"

        fallback_context_str = self._build_final_context(fallback_results, "")
        cities_text = self._format_cities_text(
            {doc.metadata.get("properties", {}).get("city") 
             for doc, _ in fallback_results 
             if doc.metadata.get("properties", {}).get("city")}
        )

        prompt = self.request.app.state.prompts["rag_spatial_fallback"]
        
        context = {
            "query": query,
            "location_reference": analyzed_query.spatial.location_reference or "non specificata",
            "radius_meters": analyzed_query.spatial.radius_meters or self.settings.SPATIAL_DEFAULT_RADIUS_METERS,
            "context": fallback_context_str,
            "num_results": len(fallback_results),
            "results_cities": cities_text,
            "coordinates_status": "fornite" if query_request.coordinates is not None else "non fornite",
            "marker_location_info": marker_location_info,
            "suggestion_map": (
                "Spostare il marker sulla mappa" 
                if query_request.coordinates is not None 
                else "Posizionare un marker sulla mappa per indicare meglio la zona"
            ),
            "suggestion_location": (
                "Verificare il nome della località" 
                if analyzed_query.spatial.location_reference 
                else "Specificare un indirizzo più preciso"
            ),
            "suggestion_city": "" if analyzed_query.city else "Specifica la città nella tua ricerca (es. 'servizi per anziani a Palermo')",
            "conversation_context": self.conversation_formatter.format_for_prompt(conversation_history),
        }
        
        answer = await self.response_builder.generate_final_answer(prompt, context)
        response = await self.response_builder.build(answer.strip(), fallback_results, session_id)

        await self.conversation_manager.add_messages(session_id, query, response.answer)
        await self.conversation_manager.add_retrieved_documents(session_id, [doc for doc, _ in fallback_results])

        return response
            
    def _build_final_prompt_context(self, query_text, analyzed_query, final_context_str, top_results, conversation_history, center_coords, location_description, query_request):
        """
        Costruisce il dizionario di contesto completo per il prompt di generazione finale.
        """
        _, prompt_context = self.prompt_router.select_prompt_and_context(analyzed_query, center_coords is not None, query_request)

        cities_text = self._format_cities_text({doc.metadata.get("properties", {}).get("city") for doc, _ in top_results if doc.metadata.get("properties", {}).get("city")})
        
        prompt_context.update({
            "query": query_text,
            "context": final_context_str,
            "results_cities": cities_text,
            "num_results": len(top_results),
            "conversation_context": self.conversation_formatter.format_for_prompt(conversation_history)
        })

        if analyzed_query.spatial.has_constraint and center_coords:
            prompt_context["location_description"] = (
                location_description
                or analyzed_query.spatial.location_reference
                or self.settings.MESSAGE_MARKER_AREA_SELECTED
            )
            prompt_context["radius_meters"] = query_request.radius_meters or analyzed_query.spatial.radius_meters or self.settings.SPATIAL_DEFAULT_RADIUS_METERS

        return prompt_context

    async def _handle_non_search_intent(self, intent, query, history, session_id):
        """
        Gestisce le richieste con intento non di ricerca.
        """
        prompt_key = "conversational" if intent == Intent.CONVERSATIONAL.value else "clarification"
        context = {
            "query": query,
            "conversation_context": self.conversation_formatter.format_for_prompt(history),
        }

        answer = await self.response_builder.generate_final_answer(
            self.request.app.state.prompts[prompt_key],
            context
        )
        await self.conversation_manager.add_messages(session_id, query, answer.strip())
        return ChatResponse(answer=answer.strip(), geojson=GeoJsonFeatureCollection(features=[]), session_id=session_id)

    async def _geocode_location(self, analyzed_query, by_reference: bool | None = None):
            """
            Esegue il geocoding in base alla sorgente richiesta (testo o coordinate).
            """
            if by_reference:
                if not analyzed_query.spatial.location_reference:
                    return None, None
                coords_result = await self.geocoding_service.geocode_from_all_data(
                    location_query=analyzed_query.spatial.location_reference,
                    vector_retriever=self.vector_retriever,
                    city=analyzed_query.city,
                )
                if coords_result:
                    return (coords_result[0], coords_result[1]), coords_result[3]
                return None, None
            else:
                if analyzed_query.spatial.coordinates_from_frontend:
                    return analyzed_query.spatial.coordinates_from_frontend, self.settings.MESSAGE_MARKER_AREA_SELECTED
                return None, None
                
    async def _execute_full_search(self, analyzed_query, qdrant_filter, center_coords, location_description, query_request):
        """
        Esegue la pipeline di ricerca completa (ibrida, filtrata, reranked)
        dati un punto centrale e un filtro opzionale.
        """
        radius = (
            (query_request.radius_meters if query_request else None)
            or analyzed_query.spatial.radius_meters
            or self.settings.SPATIAL_DEFAULT_RADIUS_METERS
        )
        spatial_filter = build_spatial_filter(center_coords, radius, self.settings, qdrant_filter)
        vector_results = await self.vector_search_handler.search(
            analyzed_query.semantic_query, spatial_filter
        )
        
        search_results = await execute_hybrid_rrf_search(
            query=analyzed_query.semantic_query,
            reranker=self.reranker,
            unique_fields=getattr(self.request.app.state, "unique_fields", []),
            top_k=self.settings.RETRIEVER_TOP_K,
            rrf_k=self.settings.RRF_K,
            vector_results=vector_results,
        )
        
        if not search_results:
            return []
            
        filtered_results = await self.progressive_filterer.filter_with_fallback(
            search_results, analyzed_query
        )
        
        if not filtered_results:
            return []
            
        scored_results = await run_in_threadpool(
            self.scorer.score_documents, filtered_results
        )
        return scored_results[: self.settings.MAX_RESULTS]

    async def _handle_text_to_marker_fallback(
        self,
        query_request: QueryRequest,
        query: str,
        analyzed_query,
        session_id: str,
        conversation_history,
        qdrant_filter,
    ) -> ChatResponse:
        """
        Gestisce il fallback dalla ricerca testuale fallita a quella basata su marker.
        """
        logger.info("Gestione del fallback da riferimento testuale a marker geografico.")

        center_coords = analyzed_query.spatial.coordinates_from_frontend
        location_description = self.settings.MESSAGE_MARKER_AREA_SELECTED

        top_results = []
        if center_coords:
            top_results = await self._execute_full_search(
                analyzed_query, None, center_coords, location_description, query_request
            )

        if not top_results:
            logger.warning("Anche la ricerca basata su marker è fallita. Si procede al fallback semantico.")
            fallback_vector_results = await self.vector_search_handler.search(
                analyzed_query.semantic_query, 
                None
            )
            fallback_results = await execute_hybrid_rrf_search(
                query=analyzed_query.semantic_query,
                reranker=self.reranker,
                unique_fields=getattr(self.request.app.state, "unique_fields", []),
                top_k=self.settings.RETRIEVER_TOP_K,
                rrf_k=self.settings.RRF_K,
                vector_results=fallback_vector_results,
            )
            if fallback_results:
                return await self._handle_spatial_fallback(
                    query, analyzed_query, fallback_results, session_id, conversation_history, query_request
                )
            return await self._handle_no_results(str(analyzed_query.filters.__dict__), query, session_id)

        marker_city = self.settings.MESSAGE_MARKER_DEFAULT_CITY
        if analyzed_query.spatial.coordinates_from_frontend:
            photon_service = getattr(self.request.app.state, "photon", None)
            if photon_service:
                coords = analyzed_query.spatial.coordinates_from_frontend
                location_name = await photon_service.reverse_geocode(
                    lat=coords[0],
                    lon=coords[1],
                    full_details=True
                )
                if location_name:
                    marker_city = location_name

        pdf_context = await self.pdf_expander.expand(query, top_results)
        final_context_str = self._build_final_context(top_results, pdf_context)

        prompt = self.request.app.state.prompts["rag_text_to_marker_fallback"]
        context = {
            "query": query,
            "failed_location": analyzed_query.spatial.location_reference,
            "marker_city": marker_city,
            "radius_meters": analyzed_query.spatial.radius_meters,
            "context": final_context_str,
            "conversation_context": self.conversation_formatter.format_for_prompt(conversation_history),
        }

        answer = await self.response_builder.generate_final_answer(prompt, context)
        response = await self.response_builder.build(answer, top_results, session_id)

        await self.conversation_manager.add_messages(session_id, query, response.answer)
        await self.conversation_manager.add_retrieved_documents(session_id, [doc for doc, _ in top_results])

        return response

    def _build_final_context(self, top_results, pdf_context):
        """
        Costruisce la stringa di contesto finale combinando risultati GeoJSON e PDF.
        """
        geojson_context = "\n\n".join(doc.page_content for doc, _ in top_results)
        if pdf_context:
            return (
                f"### INFORMAZIONI AGGIUNTIVE ###\n{pdf_context}\n\n"
                f"### SERVIZI TROVATI ###\n{geojson_context}"
            )
        return geojson_context
    
    def _format_cities_text(self, cities_set):
        """
        Formatta un set di nomi di città in una stringa leggibile.
        """
        if not cities_set: return self.settings.MESSAGE_CITY_UNSPECIFIED
        cities_list = sorted(list(cities_set))
        if len(cities_list) == 1: return cities_list[0]
        if len(cities_list) == 2: return f"{cities_list[0]} e {cities_list[1]}"
        return f"{', '.join(cities_list[:-1])} e {cities_list[-1]}"

    async def _handle_no_results(self, filters, query, session_id, docs_data=None):
        """
        Gestisce il caso in cui nessuna ricerca ha prodotto risultati.
        """
        history = await self.conversation_manager.get_conversation_history(session_id)
        context = {
            "query": query,
            "conversation_context": self.conversation_formatter.format_for_prompt(history),
            "filters": str(filters) 
        }
        answer = await self.response_builder.generate_final_answer(
            self.request.app.state.prompts["no_results"],
            context
        )
        return ChatResponse(answer=answer.strip(), geojson=GeoJsonFeatureCollection(features=docs_data or []), session_id=session_id)
            
    async def _handle_error(self, query, session_id):
        """
        Gestisce errori critici imprevisti durante l'elaborazione.
        """
        try:
            history = await self.conversation_manager.get_conversation_history(session_id)
            context = {
                "query": query,
                "conversation_context": self.conversation_formatter.format_for_prompt(history),
            }
            answer = await self.response_builder.generate_final_answer(
                self.request.app.state.prompts["error_response"],
                context
            )
            return ChatResponse(answer=answer.strip(), geojson=GeoJsonFeatureCollection(features=[]), session_id=session_id)
        except Exception as e:
            logger.error("Errore durante la generazione della risposta di errore: %s", e)
            return ChatResponse(answer="Si è verificato un errore inaspettato.", geojson=GeoJsonFeatureCollection(features=[]), session_id=session_id)