import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
import aiofiles
from app.core.constants import Intent, ResponseClassification, SufficiencyDecision, SafetyDecision



from app.adapters.embeddings import build_embeddings
from app.adapters.qdrant import (
    initialize_vector_store_with_documents,
    load_all_geojson_features,
    get_all_unique_fields,
)
from app.adapters.llm import build_llm, build_reranker
from app.services.geo.photon import PhotonGeocodingService
from app.services.conversation.manager import RedisConversationManager 

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestore del ciclo di vita dell'applicazione FastAPI per l'inizializzazione
    e il cleanup delle risorse del sistema RAG.
    """
    logger.info("Avvio del processo di inizializzazione delle risorse RAG...")

    try:
        # Ottiene le impostazioni dall'application state.
        settings = app.state.settings

        # Inizializzazione del modello di embedding
        try:
            embedding_model = build_embeddings(settings)
            app.state.embedding_model = embedding_model
        except Exception as e:
            logger.error("Inizializzazione del modello di embedding fallita: %s", e)
            raise

        # Inizializzazione del vector store e caricamento documenti
        try:
            vectorstore = await initialize_vector_store_with_documents(settings, embedding_model)
            app.state.vectorstore = vectorstore

            if vectorstore is not None:
                app.state.vector_retriever = vectorstore.as_retriever(
                    search_kwargs={"k": settings.RETRIEVER_TOP_K}
                )
            else:
                app.state.vector_retriever = None
                logger.warning("Vector store non disponibile. Alcune funzionalità potrebbero essere limitate.")
        except Exception as e:
            logger.error("Inizializzazione del vector store fallita: %s", e)
            app.state.vectorstore = None
            app.state.vector_retriever = None

        # Caricamento dei campi unici per la deduplicazione
        try:
            all_features = await load_all_geojson_features(settings.DATA_DIR, settings)
            if not all_features:
                logger.warning("Nessuna feature GeoJSON caricata dalla directory: %s", settings.DATA_DIR)
                app.state.unique_fields = []
            else:
                app.state.unique_fields = sorted(list(get_all_unique_fields(all_features)))
                logger.info("Caricati %d campi unici per la deduplicazione.", len(app.state.unique_fields))
        except Exception as e:
            logger.error("Caricamento dei dati GeoJSON fallito: %s", e)
            app.state.unique_fields = []

        # Precaricamento dei prompt in memoria
        app.state.prompts = {}

        # Caricamento del wrapper conversazionale di base
        try:
            wrapper_path = settings.PROMPTS_DIR / "conversation_wrapper.txt"
            async with aiofiles.open(wrapper_path, 'r', encoding='utf-8') as f:
                conversation_wrapper = (await f.read()).strip()
        except Exception as e:
            logger.error("Caricamento del wrapper conversazionale fallito: %s", e)
            raise

        # Definisce i file dei prompt da caricare.
        prompt_files = {
            "intent": "intent.txt",
            "clarification": "clarification.txt",
            "rewrite": "rewrite.txt",
            "conversational": "conversational.txt",
            "query_analysis": "query_analysis.txt",
            "rag_normal": "rag_normal.txt",
            "rag_spatial_success": "rag_spatial_success.txt",
            "rag_spatial_fallback": "rag_spatial_fallback.txt",
            "rag_text_to_marker_fallback": "rag_text_to_marker_fallback.txt",
            "no_results": "no_results.txt",
            "error_response": "error_response.txt",
            "response_classifier": "response_classifier.txt",
            "document_sufficiency": "document_sufficiency.txt",
            "safety_check": "safety_check.txt",
            "unsafe_response": "unsafe_response.txt",
            "city_conflict": "city_conflict.txt",
        }

        # Definisce i prompt che non richiedono il wrapper conversazionale.
        NO_WRAP_PROMPTS = {
            "intent",
            "rewrite",
            "query_analysis",
            "response_classifier",
            "document_sufficiency",
            "safety_check",
            "unsafe_response",
            "city_conflict",
        }

        async def load_and_wrap_prompt(prompt_key: str, filename: str, should_wrap: bool) -> ChatPromptTemplate:
            """
            Carica un prompt da file e applica opzionalmente il wrapper conversazionale.
            """
            path = settings.PROMPTS_DIR / filename
            async with aiofiles.open(path, 'r', encoding='utf-8') as f:
                template_content = (await f.read()).strip()

            # Gestisce l'escape delle doppie parentesi graffe per LangChain.
            if prompt_key in {"query_analysis", "intent", "response_classifier", "document_sufficiency", "safety_check", "unsafe_response", "city_conflict"}:
                protected = (
                    template_content
                    .replace("{{", "__LC_DBL_OPEN__")
                    .replace("}}", "__LC_DBL_CLOSE__")
                )
                escaped = (
                    protected
                    .replace("{", "{{")
                    .replace("}", "}}")
                )
                escaped = (
                    escaped
                    .replace("__LC_DBL_OPEN__", "{{")
                    .replace("__LC_DBL_CLOSE__", "}}")
                )
                template_content = escaped
                # Rimuove l'escape per le variabili di input del template.
                for var in [
                    "query",
                    "conversation_context",
                    "available_documents",
                    "answer",
                    "format_instructions",
                    "text_city",  
                    "marker_city", 
                ]:
                    template_content = template_content.replace(f"{{{{{var}}}}}", f"{{{var}}}")

            # Aggiunge dinamicamente le opzioni degli enumeratori come prefisso al prompt.
            prefix = ""
            if prompt_key == "intent":
                options = ", ".join([e.value for e in Intent])
                prefix = f"Le categorie valide sono: {options}.\n\n"
            elif prompt_key == "response_classifier":
                options = ", ".join([e.value for e in ResponseClassification])
                prefix = f"Le categorie valide sono: {options}.\n\n"
            elif prompt_key == "document_sufficiency":
                options = ", ".join([e.value for e in SufficiencyDecision])
                prefix = f"Le opzioni valide sono: {options}.\n\n"
            elif prompt_key == "safety_check":
                options = ", ".join([e.value for e in SafetyDecision])
                prefix = f"Le categorie valide sono: {options}.\n\n"
            
            template_content = prefix + template_content

            if should_wrap:
                full_template = conversation_wrapper.replace("{specific_prompt}", template_content)
            else:
                full_template = template_content

            return ChatPromptTemplate.from_template(full_template)

        # Caricamento di tutti i prompt definiti.
        for key, fname in prompt_files.items():
            try:
                should_wrap = key not in NO_WRAP_PROMPTS
                app.state.prompts[key] = await load_and_wrap_prompt(key, fname, should_wrap)
                logger.info("Prompt '%s' caricato con successo. Wrapped: %s.", key, should_wrap)
            except Exception as e:
                logger.error("Caricamento del prompt '%s' fallito: %s", fname, e)
                raise

        # Inizializzazione di LLM e Reranker
        try:
            app.state.llm = build_llm(settings)
        except Exception as e:
            logger.error("Inizializzazione del LLM fallita: %s", e)
            raise

        try:
            app.state.reranker = build_reranker(settings)
        except Exception as e:
            logger.error("Inizializzazione del Reranker fallita: %s", e)
            app.state.reranker = None

        # Inizializzazione del servizio di geocoding Photon
        try:
            photon_service = PhotonGeocodingService(settings)
            app.state.photon = photon_service
            logger.info("Servizio di geocoding Photon inizializzato con successo.")
        except Exception as e:
            logger.error("Inizializzazione del servizio di geocoding Photon fallita: %s", e)
            app.state.photon = None

        # Inizializzazione del gestore di sessioni Redis
        try:
            conversation_manager = RedisConversationManager(settings)
            app.state.conversation_manager = conversation_manager
            logger.info("Gestore delle conversazioni Redis inizializzato con successo.")
        except Exception as e:
            logger.error("Inizializzazione del gestore delle conversazioni Redis fallita: %s", e)
            app.state.conversation_manager = None


        logger.info("Inizializzazione delle risorse RAG completata.")
        yield

    finally:
        
        logger.info("Avvio del processo di shutdown e cleanup delle risorse RAG...")

        # Cleanup del gestore di sessioni Redis
        if hasattr(app.state, 'conversation_manager') and app.state.conversation_manager:
            try:
                await app.state.conversation_manager.close()
                logger.info("Connessione del gestore di sessioni Redis chiusa.")
            except Exception as e:
                logger.error("Errore durante la chiusura del gestore di sessioni Redis: %s", e)
        else:
            logger.debug("Gestore di sessioni Redis non inizializzato, cleanup saltato.")

        # Cleanup delle altre risorse
        if hasattr(app.state, 'vectorstore') and app.state.vectorstore:
            try:
                if hasattr(app.state.vectorstore, 'client'):
                    app.state.vectorstore.client.close()
                logger.info("Client Qdrant chiuso con successo.")
            except Exception as e:
                logger.error("Errore durante la chiusura del client Qdrant: %s", e)
        else:
            logger.debug("Vector store non inizializzato, cleanup saltato.")

        if hasattr(app.state, 'embedding_model'):
            del app.state.embedding_model
            logger.info("Modello di embedding rilasciato.")

        if hasattr(app.state, 'llm'):
            del app.state.llm
            logger.info("LLM rilasciato.")

        if hasattr(app.state, 'reranker') and app.state.reranker:
            del app.state.reranker
            logger.info("Reranker rilasciato.")
        elif hasattr(app.state, 'reranker') and app.state.reranker is None:
            logger.debug("Reranker non inizializzato, cleanup saltato.")

        logger.info("Processo di shutdown completato.")