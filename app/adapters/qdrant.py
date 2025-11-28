import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Set
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from app.core.constants import DocumentSource
from qdrant_client import QdrantClient
import aiofiles

from app.core.config import Settings
from app.core.protocols import EmbeddingsProtocol
from app.services.documents.processor import DocumentProcessor

logger = logging.getLogger(__name__)

def _flatten_recursively(data: Any, all_keywords: set):
    """
    Estrae ricorsivamente tutti i valori di tipo stringa da una struttura dati
    nidificata (dizionario o lista) e li aggiunge a un set.
    """
    if isinstance(data, dict):
        for value in data.values():
            _flatten_recursively(value, all_keywords)
    elif isinstance(data, list):
        for item in data:
            _flatten_recursively(item, all_keywords)
    elif isinstance(data, str):
        keyword = data.strip()
        if keyword:
            all_keywords.add(keyword)

async def load_geojson_data(file_path: Path, settings: Settings) -> List[Dict[str, Any]]:
    """
    Carica, valida e restituisce le 'features' contenute in un singolo file GeoJSON.
    """
    try:
        if not file_path.exists():
            raise FileNotFoundError(f"File GeoJSON non trovato al percorso: {file_path}")
        
        if not file_path.is_file():
            raise ValueError(f"Il percorso specificato non corrisponde a un file: {file_path}")
        
        async with aiofiles.open(file_path, 'r', encoding=settings.DEFAULT_ENCODING) as f:
            content = await f.read()
            data = json.loads(content)
        
        if not isinstance(data, dict):
            raise ValueError("Il file GeoJSON non è valido: la radice deve essere un oggetto JSON.")
        
        features = data.get("features", [])
        if not isinstance(features, list):
            raise ValueError("L'attributo 'features' del GeoJSON deve essere una lista.")
        
        logger.info("Caricate %d feature dal file %s.", len(features), file_path.name)
        return features
        
    except FileNotFoundError as e:
        logger.error("Il file specificato non è stato trovato: %s", e)
        raise
    except json.JSONDecodeError as e:
        logger.error("Errore durante il parsing del JSON nel file %s: %s", file_path, e)
        raise
    except ValueError as e:
        logger.error("Validazione del contenuto GeoJSON fallita per il file %s: %s", file_path, e)
        raise
    except Exception as e:
        logger.error("Si è verificato un errore imprevisto durante il caricamento del file %s: %s", file_path, e)
        raise

async def load_all_geojson_features(data_dir: Path, settings: Settings) -> List[Dict[str, Any]]:
    """
    Carica tutte le feature da ogni file GeoJSON presente in una directory.
    """
    geojson_files = list(data_dir.glob(settings.GEOJSON_FILE_PATTERN))
    all_features: List[Dict[str, Any]] = []

    if not geojson_files:
        logger.error("Nessun file .geojson trovato nella directory specificata: %s.", data_dir)
        return []

    for geojson_file in geojson_files:
        feats = await load_geojson_data(geojson_file, settings)
        all_features.extend(feats)
        logger.info("File %s processato. Caricate %d feature.", geojson_file.name, len(feats))

    logger.info("Caricamento completato. Totale feature caricate: %d da %d file.", len(all_features), len(geojson_files))
    return all_features


def get_all_unique_fields(features: List[Dict[str, Any]]) -> Set[str]:
    """
    Estrae tutti i nomi dei campi unici dalle proprietà delle feature GeoJSON.
    """
    return {
        key
        for feature in features
        for key in feature.get("properties", {}).keys()
        if key
    }

async def process_features_with_documents(
    features: List[Dict[str, Any]], 
    uploads_dir: Path,
    settings: Settings
) -> List[Document]:
    """
    Elabora le feature GeoJSON e i documenti PDF associati, generando una
    lista di oggetti Document per l'indicizzazione. Per ogni feature, estrae
    le keyword testuali dalle proprietà e le combina con il contenuto dei
    documenti collegati.
    """
    docs: List[Document] = []
    processor = DocumentProcessor(settings=settings)

    logger.info("\n%s", settings.LOG_SEPARATOR)
    logger.info("Avvio del processo di indicizzazione dei dati GeoJSON e dei documenti PDF associati.")
    logger.info("%s\n", settings.LOG_SEPARATOR)

    for feat in features:
        props = feat.get("properties", {}) or {}
        geom = feat.get("geometry", None)
        entity_id = feat.get("id")

        if not entity_id:
            logger.warning("Feature scartata per assenza di ID. Proprietà 'name': %s.", props.get('name', 'N/A'))
            continue

        final_keywords = set()
        _flatten_recursively(props, final_keywords)
        final_keywords.discard("")
        sorted_keywords = sorted(list(final_keywords))
        text_content = settings.KEYWORDS_SEPARATOR.join(sorted_keywords)

        location = None
        if geom and geom.get("type") == settings.GEO_POINT_TYPE and geom.get("coordinates"):
            coords = geom["coordinates"]
            location = {"lon": coords[0], "lat": coords[1]}

        docs.append(Document(
            page_content=text_content,
            metadata={
                "entity_id": entity_id,
                "source": DocumentSource.GEOJSON.value,
                "geometry": geom,
                "properties": props,
                settings.QDRANT_GEO_FIELD: location,
                settings.METADATA_KEYWORDS_FIELD: sorted_keywords
            }
        ))

        sources = props.get("sources", {})
        document_filenames = sources.get("documents", [])

        if not document_filenames:
            continue

        for doc_filename in document_filenames:
            doc_path = uploads_dir / doc_filename
            if not doc_path.exists():
                logger.warning("Documento PDF non trovato per l'entità %s: %s. Il file verrà saltato.", entity_id, doc_filename)
                continue

            chunks = await processor.process_file(doc_path, entity_id, props.get("name", ""))

            for chunk in chunks:
                chunk.metadata["geometry"] = geom
                chunk.metadata["properties"] = props
                chunk.metadata[settings.QDRANT_GEO_FIELD] = location
                chunk.metadata[settings.METADATA_KEYWORDS_FIELD] = sorted_keywords

            docs.extend(chunks)

    logger.info("\n%s", settings.LOG_SEPARATOR)
    logger.info("Processo di indicizzazione terminato. Generati %d documenti pronti per il caricamento.", len(docs))
    logger.info("%s\n", settings.LOG_SEPARATOR)

    return docs


async def initialize_vector_store_with_documents(
    settings: Settings, 
    embeddings: EmbeddingsProtocol
) -> QdrantVectorStore | None:
    """
    Inizializza il vector store Qdrant. Carica i dati da file GeoJSON e PDF,
    li processa e li indicizza in una nuova collection se non esiste già.
    """
    data_dir = Path(settings.DATA_DIR)
    all_features = await load_all_geojson_features(data_dir, settings)
    if not all_features:
        logger.error("Nessuna feature GeoJSON è stata caricata. Il processo di indicizzazione non può continuare.")
        return None
    
    uploads_dir = Path(settings.UPLOADS_DIR)
    all_documents = await process_features_with_documents(
        all_features, 
        uploads_dir,
        settings
    )
    
    client = QdrantClient(url=settings.QDRANT_URL)
    collection_name = settings.QDRANT_COLLECTION_NAME
    
    try:
        client.get_collection(collection_name=collection_name)
        logger.info("La collection '%s' esiste già. Il caricamento dei documenti verrà saltato.", collection_name)
    except Exception:
        if not all_documents:
            logger.error("Nessun documento è stato generato dal processo di elaborazione. La creazione della collection è stata annullata.")
            return None
        
        QdrantVectorStore.from_documents(
            all_documents,
            embedding=embeddings,
            url=settings.QDRANT_URL,
            collection_name=collection_name,
        )
        logger.info("Creata nuova collection '%s' e indicizzati %d documenti.", collection_name, len(all_documents))

        logger.info("Avvio dell'aggiornamento dei payload per l'aggiunta del campo geospaziale '%s'.", settings.QDRANT_GEO_FIELD)
        try:
            offset = None
            location_count = 0

            while True:
                result = client.scroll(
                    collection_name=collection_name,
                    limit=settings.QDRANT_SCROLL_LIMIT,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )
                points, offset = result[0], result[1]

                for point in points:
                    metadata = point.payload.get('metadata', {})
                    geom = metadata.get('geometry', {})

                    if geom.get('type') == settings.GEO_POINT_TYPE and geom.get('coordinates'):
                        coords = geom['coordinates']
                        client.set_payload(
                            collection_name=collection_name,
                            payload={settings.QDRANT_GEO_FIELD: {'lon': coords[0], 'lat': coords[1]}},
                            points=[point.id],
                            wait=False
                        )
                        location_count += 1
                if offset is None: break
            logger.info("Campo geospaziale '%s' aggiunto con successo a %d documenti.", settings.QDRANT_GEO_FIELD, location_count)
        except Exception as e:
            logger.error("Errore durante l'aggiunta del campo geospaziale al payload: %s", e)

        try:
            from qdrant_client.models import PayloadSchemaType
            client.create_payload_index(
                collection_name=collection_name,
                field_name=settings.QDRANT_CITY_FIELD,
                field_schema=PayloadSchemaType.KEYWORD,
                wait=True
            )
            logger.info("Indice payload per il campo '%s' creato con successo.", settings.QDRANT_CITY_FIELD)
            client.create_payload_index(
                collection_name=collection_name,
                field_name=settings.QDRANT_GEO_FIELD,
                field_schema=PayloadSchemaType.GEO,
                wait=True
            )
            logger.info("Indice payload di tipo GEO per il campo '%s' creato con successo.", settings.QDRANT_GEO_FIELD)
        except Exception as e:
            logger.warning("Si è verificato un errore durante la creazione degli indici payload: %s", e)
    
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    
    return vectorstore