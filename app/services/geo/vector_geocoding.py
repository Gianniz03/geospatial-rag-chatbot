import logging
import numpy as np
from typing import Optional, Tuple, List
from langchain_core.documents import Document
from fastapi.concurrency import run_in_threadpool
from app.core.config import Settings
from app.core.protocols import EmbeddingsProtocol


logger = logging.getLogger(__name__)


class GeocodingService:
    """
    Servizio di geocoding con una strategia di fallback gerarchica:
    1. Geocoding interno tramite similarità semantica sui dati indicizzati.
    2. Geocoding esterno tramite API Photon (OpenStreetMap) come fallback.
    """

    def __init__(self, embeddings_model: EmbeddingsProtocol, settings: Settings, photon_service=None):
        """
        Inizializza il servizio di geocoding.

        Args:
            embeddings_model: Il modello per la generazione degli embedding.
            settings: L'oggetto di configurazione dell'applicazione.
            photon_service: Il servizio Photon per il fallback esterno.
        """
        self.embeddings_model = embeddings_model
        self.settings = settings
        self.photon = photon_service  

    async def geocode_from_documents(
        self,
        location_query: str,
        documents: List[Tuple[Document, float]],
        min_confidence: float,
        city: Optional[str] = None
    ) -> Optional[Tuple[float, float, float, str]]:
        """
        Metodo principale per il geocoding che implementa la logica di fallback.
        
        Args:
            location_query: Il nome del luogo da cercare.
            documents: La lista di documenti su cui effettuare la ricerca.
            min_confidence: La soglia di confidenza per accettare un risultato.
            city: La città di riferimento (opzionale).

        Returns:
            Una tupla (lat, lon, confidence, nome_luogo) o None.
        """
        logger.info("Avvio processo di geocoding per '%s'.", location_query)
        
        internal_result = await self._internal_geocoding(
            location_query,
            documents,
            min_confidence
        )
        
        if internal_result:
            logger.info("Geocoding interno ha prodotto un risultato valido: %s.", internal_result[3])
            return internal_result
        
        if self.photon:
            logger.warning("Geocoding interno fallito. Tentativo di fallback con Photon API.")
            photon_result = await self.photon.geocode_address(
                address=location_query,
                city=city
            )
            
            if photon_result:
                lat, lon, description = photon_result
                logger.info("Fallback con Photon API ha prodotto un risultato: %s.", description)
                return (lat, lon, self.settings.PHOTON_RESULT_CONFIDENCE, description)
        
        logger.warning("Processo di geocoding fallito per '%s'.", location_query)
        return None

    async def _internal_geocoding(
        self,
        location_query: str,
        documents: List[Tuple[Document, float]],
        min_confidence: float = 0.5
    ) -> Optional[Tuple[float, float, float, str]]:
        """
        Esegue il geocoding interno calcolando la similarità coseno tra l'embedding
        della query e gli embedding dei testi dei documenti.
        """
        if not documents:
            logger.warning("Geocoding interno: la lista di documenti fornita è vuota.")
            return None

        logger.info("Esecuzione geocoding interno su %d documenti.", len(documents))

        texts_to_embed = []
        valid_docs_with_geom = []
        for doc, _ in documents:
            props = doc.metadata.get('properties', {})
            geom = doc.metadata.get('geometry', {})

            # Raccogli tutti i valori testuali dalle properties
            text_parts = []
            for key, value in props.items():
                if value and isinstance(value, (str, int, float)):
                    text_parts.append(str(value))
                elif isinstance(value, list):
                    text_parts.extend([str(v) for v in value if v])
            
            doc_text = ' '.join(text_parts).lower().strip()

            if doc_text and geom.get('type') == 'Point' and 'coordinates' in geom:
                texts_to_embed.append(doc_text)
                valid_docs_with_geom.append(doc)

        if not texts_to_embed:
            logger.warning("Nessun documento con testo e geometria validi per il geocoding interno.")
            return None

        location_embedding = np.array(
            await run_in_threadpool(self.embeddings_model.embed_query, location_query.lower())
        )
        doc_embeddings = np.array(
            await run_in_threadpool(self.embeddings_model.embed_documents, texts_to_embed)
        )

        norm_location = np.linalg.norm(location_embedding)
        norm_docs = np.linalg.norm(doc_embeddings, axis=1)

        if np.isclose(norm_location, 0) or np.any(np.isclose(norm_docs, 0)):
            logger.warning("Rilevato embedding nullo durante il calcolo della similarità.")
            return None

        similarities = np.dot(doc_embeddings, location_embedding) / (norm_docs * norm_location)
        
        best_index = np.argmax(similarities)
        best_similarity = float(similarities[best_index])

        if best_similarity >= min_confidence:
            best_doc = valid_docs_with_geom[best_index]
            props = best_doc.metadata.get('properties', {})
            geom = best_doc.metadata.get('geometry', {})
            coords = geom['coordinates']
            
            nome = props.get('nome', props.get('name', 'Luogo trovato'))
            
            logger.info("Geocoding interno ha identificato '%s' con confidenza: %.2f.", nome, best_similarity)
            return (
                coords[1],  # lat
                coords[0],  # lon
                best_similarity,
                nome
            )

        logger.warning("Geocoding interno per '%s' fallito. Similarità massima (%.2f) inferiore alla soglia.", location_query, best_similarity)
        return None

    async def geocode_from_all_data(
        self,
        location_query: str,
        vector_retriever,
        city: Optional[str] = None
    ) -> Optional[Tuple[float, float, float, str]]:
        """
        Esegue il geocoding su un set di documenti più ampio, recuperato tramite
        ricerca semantica sull'intero database.
        """
        logger.info("Esecuzione geocoding di fallback su tutto il database per '%s'.", location_query)
        try:
            docs = await vector_retriever.ainvoke(location_query)
            docs_with_scores = [(doc, 1.0) for doc in docs[:self.settings.GEOCODING_FALLBACK_TOP_K]]

            return await self.geocode_from_documents(
                location_query,
                docs_with_scores,
                self.settings.GEOCODING_FALLBACK_MIN_CONFIDENCE,
                city
            )
        except Exception as e:
            logger.error("Errore durante il geocoding di fallback: %s", e, exc_info=True)
            return None