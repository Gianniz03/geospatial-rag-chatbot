import logging
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from fastapi.concurrency import run_in_threadpool
from app.core.config import Settings
from app.core.constants import DocumentSource


logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Processa documenti PDF, eseguendo il caricamento, la suddivisione in chunk
    e l'arricchimento dei metadati per l'indicizzazione.
    """
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.PDF_CHUNK_SIZE,
            chunk_overlap=settings.PDF_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    async def load_pdf(self, file_path: Path) -> List[Document]:
        """
        Carica il contenuto di un file PDF e lo suddivide in documenti, uno per pagina.
        
        Args:
            file_path: Il percorso del file PDF.
            
        Returns:
            Una lista di oggetti Document, ciascuno rappresentante una pagina.
        """
        if not file_path.exists():
            logger.warning("File non trovato al percorso specificato: %s", file_path)
            return []
        
        if file_path.suffix.lower() != self.settings.PDF_FILE_EXTENSION:
            logger.error("Tentativo di caricare un file non PDF: %s", file_path.suffix)
            return []
        
        try:
            loader = PyPDFLoader(str(file_path))
            documents = await run_in_threadpool(loader.load)
            logger.info("File PDF %s caricato con successo (%d pagine).", file_path.name, len(documents))
            return documents
            
        except Exception as e:
            logger.error("Errore durante il caricamento del file PDF %s: %s", file_path.name, e)
            return []
    
    async def chunk_documents(
        self, 
        documents: List[Document], 
        entity_id: str,
        entity_name: str,
        filename: str
    ) -> List[Document]:
        """
        Suddivide una lista di documenti in chunk di dimensioni definite e
        arricchisce i metadati di ciascun chunk.
        
        Args:
            documents: La lista di documenti da suddividere.
            entity_id: L'ID dell'entità a cui il documento è associato.
            entity_name: Il nome dell'entità associata.
            filename: Il nome del file originale.
            
        Returns:
            Una lista di chunk, ciascuno con metadati arricchiti.
        """
        if not documents:
            return []
        
        chunks = await run_in_threadpool(self.text_splitter.split_documents, documents)
        
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "entity_id": entity_id,
                "entity_name": entity_name,
                "source": DocumentSource.UPLOADED_DOCUMENT.value,
                "filename": filename,
                "chunk_index": i,
                "total_chunks": len(chunks)
            })
        
        logger.info("Creati %d chunk dal file %s.", len(chunks), filename)
        return chunks
    
    async def process_file(
        self, 
        file_path: Path, 
        entity_id: str,
        entity_name: str
    ) -> List[Document]:
        """
        Esegue l'intero workflow di elaborazione per un singolo file PDF:
        caricamento, suddivisione in chunk e arricchimento dei metadati.
        
        Args:
            file_path: Il percorso del file PDF.
            entity_id: L'ID dell'entità proprietaria del documento.
            entity_name: Il nome dell'entità proprietaria.
            
        Returns:
            Una lista di chunk pronti per l'indicizzazione.
        """
        documents = await self.load_pdf(file_path)
        if not documents:
            return []
        
        chunks = await self.chunk_documents(
            documents, 
            entity_id,
            entity_name,
            file_path.name
        )
        
        return chunks