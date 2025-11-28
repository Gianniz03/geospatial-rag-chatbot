from datetime import datetime
from pydantic import BaseModel, Field
from app.core.config import settings

class ConversationMessage(BaseModel):
    """
    Rappresenta un singolo messaggio all'interno della cronologia di una conversazione.
    """
    role: str = Field(..., pattern=f"^({settings.ROLE_USER}|{settings.ROLE_ASSISTANT})$")
    content: str = Field(..., min_length=1, max_length=settings.MAX_MESSAGE_LENGTH)
    timestamp: datetime = Field(default_factory=datetime.now)