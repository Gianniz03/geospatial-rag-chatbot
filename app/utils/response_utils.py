from typing import Any

def extract_content(llm_response: Any) -> str:
    """
    Estrae il contenuto testuale da una risposta di un LLM, gestendo
    diversi formati di output comuni (es. oggetti con attributo 'content',
    stringhe semplici).
    
    Args:
        llm_response: La risposta grezza prodotta da un LLM.
        
    Returns:
        La stringa di testo estratta e normalizzata.
    """
    if hasattr(llm_response, 'content') and llm_response.content is not None:
        return str(llm_response.content).strip()
    elif hasattr(llm_response, 'text'):
        return str(llm_response.text).strip()
    elif hasattr(llm_response, 'message') and hasattr(llm_response.message, 'content'):
        return str(llm_response.message.content).strip()
    return str(llm_response).strip()