import redis.asyncio as aioredis
import json
import logging
from typing import List
from app.schemas.domain.conversation import ConversationMessage
from app.core.config import Settings
from langchain_core.documents import Document 



logger = logging.getLogger(__name__)

class RedisConversationManager:
    """
    Gestisce la persistenza e il recupero delle sessioni di conversazione
    utilizzando un'istanza Redis asincrona.
    """
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.redis_url = settings.REDIS_URL
        self.ttl = settings.SESSION_TIMEOUT_MINUTES * 60
        self._client = None
    

    async def _get_client(self):
        """
        Inizializza e restituisce il client Redis in modo lazy, gestendo
        la riconnessione automatica.
        """
        if self._client is None:
            self._client = await aioredis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_keepalive=self.settings.REDIS_SOCKET_KEEPALIVE,
                socket_connect_timeout=self.settings.REDIS_SOCKET_CONNECT_TIMEOUT,
                health_check_interval=self.settings.REDIS_HEALTH_CHECK_INTERVAL, 
            )
        return self._client

    
    def _get_key(self, session_id: str) -> str:
        """
        Genera la chiave Redis standard per una data sessione.
        """
        return f"{self.settings.REDIS_SESSION_PREFIX}{session_id}"
    
    async def get_conversation_history(self, session_id: str) -> List[ConversationMessage]:
        """
        Recupera la cronologia dei messaggi per un dato session_id da Redis.
        """
        try:
            client = await self._get_client()
            key = self._get_key(session_id)
            data = await client.get(key)
            
            if not data:
                return []
            
            messages_json = json.loads(data)
            return [ConversationMessage(**msg) for msg in messages_json]
            
        except Exception as e:
            logger.error("Errore durante il recupero della cronologia da Redis per la sessione %s: %s", session_id, e)
            return [] 
    
    async def add_messages(self, session_id: str, user_message: str, assistant_message: str):
        """
        Aggiunge i messaggi di utente e assistente alla cronologia della sessione
        e la salva in Redis con un TTL (Time To Live).
        """
        if not user_message or not assistant_message:
            logger.warning("Messaggio utente o assistente vuoto, operazione ignorata per la sessione %s.", session_id)
            return
        
        user_message = user_message[:self.settings.CONVERSATION_MAX_MESSAGE_LENGTH]
        assistant_message = assistant_message[:self.settings.CONVERSATION_MAX_MESSAGE_LENGTH]
        
        try:
            client = await self._get_client()
            key = self._get_key(session_id)
            
            messages = await self.get_conversation_history(session_id)
            
            messages.append(ConversationMessage(role=self.settings.ROLE_USER, content=user_message))
            messages.append(ConversationMessage(role=self.settings.ROLE_ASSISTANT, content=assistant_message))
            
            # Applica una finestra mobile per mantenere solo i messaggi più recenti.
            max_messages = self.settings.SESSION_MAX_MESSAGES
            if len(messages) > max_messages:
                messages = messages[-max_messages:]
            
            messages_json = [{"role": m.role, "content": m.content} for m in messages]
            await client.setex(key, self.ttl, json.dumps(messages_json))
            
            logger.info("Cronologia per la sessione %s aggiornata con %d messaggi totali.", session_id, len(messages))
            
        except Exception as e:
            logger.error("Errore durante il salvataggio dei messaggi in Redis per la sessione %s: %s", session_id, e)
    
    async def clear_conversation_history(self, session_id: str):
        """
        Elimina la cronologia di una conversazione da Redis.
        """
        try:
            client = await self._get_client()
            key = self._get_key(session_id)
            deleted = await client.delete(key)
            if deleted:
                logger.info("Cronologia della sessione %s eliminata da Redis.", session_id)
            return deleted > 0
        except Exception as e:
            logger.error("Errore durante l'eliminazione della sessione %s da Redis: %s", session_id, e)
            return False
    
    async def close(self):
        """
        Chiude la connessione al client Redis.
        """
        if self._client:
            await self._client.close()
    
    async def add_retrieved_documents(self, session_id: str, documents: list):
        """
        Salva in cache una versione compatta dei documenti recuperati per una sessione.
        """
        try:
            max_docs = self.settings.SESSION_MAX_RETRIEVED_DOCS
            docs_json = []
            for doc in documents[:max_docs]:
                full_metadata = doc.metadata.copy()
                docs_json.append({
                    "page_content": doc.page_content[: self.settings.CONVERSATION_DOCUMENT_SNIPPET_LENGTH],
                    "metadata": full_metadata 
                })

            client = await self._get_client()
            key = f"{self._get_key(session_id)}{self.settings.REDIS_SESSION_DOCS_SUFFIX}"
            await client.setex(key, self.ttl, json.dumps(docs_json))
            logger.info("Salvati %d documenti in cache per la sessione %s.", len(docs_json), session_id)

        except Exception as e:
            logger.error("Errore durante il salvataggio dei documenti in cache per la sessione %s: %s", session_id, e)
    
    async def get_retrieved_documents(self, session_id: str) -> List[Document]:
        """
        Recupera i documenti salvati in cache per una sessione.
        """
        try:
            client = await self._get_client()
            key = f"{self._get_key(session_id)}{self.settings.REDIS_SESSION_DOCS_SUFFIX}"
            data = await client.get(key)

            if not data:
                return []

            docs_json = json.loads(data)

            if not isinstance(docs_json, list):
                logger.warning("Formato dati non valido nella cache documenti per la sessione %s. Cache invalidata.", session_id)
                await client.delete(key)
                return []

            documents = []
            for doc_data in docs_json:
                if not isinstance(doc_data, dict):
                    continue
                if "page_content" not in doc_data or "metadata" not in doc_data:
                    continue

                doc = Document(
                    page_content=doc_data.get("page_content", ""),
                    metadata=doc_data.get("metadata", {})
                )
                documents.append(doc)

            logger.info("Recuperati %d documenti dalla cache per la sessione %s.", len(documents), session_id)
            return documents

        except json.JSONDecodeError:
            logger.error("Dati JSON corrotti nella cache documenti per la sessione %s.", session_id)
            return []
        except Exception as e:
            logger.error("Errore generico durante il recupero dei documenti dalla cache: %s", e)
            return []