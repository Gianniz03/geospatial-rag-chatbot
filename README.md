# Chatbot basato su tecnologia RAG: generazione di risposte e gestione dei dati

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-bc1439?style=for-the-badge)
![LangChain](https://img.shields.io/badge/LangChain-🦜🔗-green?style=for-the-badge)

> 🎓 **Università degli Studi di Messina** | **Corso di Laurea in Informatica**
> 
> **Tesi**: *Chatbot basato su tecnologia RAG: generazione di risposte e gestione dei dati*
>
> **Autore**: Giovanni Pio Zullo

## 📖 Panoramica

Questo progetto implementa un **Motore Conversazionale Geospaziale** basato su architettura **RAG (Retrieval-Augmented Generation)**.

Il sistema nasce per dotare di capacità intelligenti la **Piattaforma Web GIS** realizzata dal collega **Antonino S. Calabrese** ([link al suo repository](https://github.com/N1ntr1x/smartmap-webgis-platform)), che si è occupato dell'intera infrastruttura web (**sia frontend che backend**).

Il ruolo esclusivo di questo progetto è fornire l'intelligenza conversazionale: l'utente chatta con la mappa e questo servizio elabora la risposta unendo dati testuali (PDF) e spaziali (GeoJSON) per guidare la visualizzazione sul frontend principale.

### Architettura del Sistema

```mermaid
flowchart TB
  subgraph subGraph0["Flusso di Elaborazione della Richiesta"]
        A[("<b>Richiesta Utente</b>")]
        B("<b>1. Analisi e Classificazione</b><br><i>(Intent, Safety, Rewrite, Analysis)</i>")
        C{"Ricerca Necessaria?"}
        D["Risposta Conversazionale<br><i>(Senza accesso ai dati)</i>"]
        E{"Cache Sufficiente?"}
        F("<b>2. Retrieval &amp; Filtering</b><br><i>(Ricerca Ibrida su Vector DB,<br>Filtri e Arricchimento PDF)</i>")
        G("<b>3. Generazione Risposta</b><br><i>(Costruzione Contesto,<br>Sintesi LLM e Formattazione)</i>")
        H[("<b>Risposta Finale</b><br><i>Testo + GeoJSON</i>")]
  end
    A --> B
    B --> C
    C -- No --> D
    D --> H
    C -- Sì --> E
    E -- No --> F
    E -- Sì --> G
    F --> G
    G --> H
    classDef start_end fill:#d4edda,stroke:#c3e6cb,color:#155724
    classDef decision fill:#fff3cd,stroke:#ffeeba,color:#856404
    classDef process fill:#cce5ff,stroke:#b8daff,color:#004085
    classDef fallback fill:#e2e3e5,stroke:#d6d8db,color:#383d41
    
    class A,H start_end
    class C,E decision
    class B,F,G process
    class D fallback
```

---

## 🚀 Funzionalità e Caratteristiche Tecniche

### 🔍 Motore di Ricerca Ibrido
Il cuore del sistema utilizza un approccio avanzato per recuperare le informazioni più rilevanti:
- **Hybrid Search**: Combina la **ricerca vettoriale semantica** (per capire il significato) con la ricerca testuale **BM25** (per le parole chiave esatte).
- **Ranking RRF**: Utilizza l'algoritmo **Reciprocal Rank Fusion** per fondere i risultati dei due metodi e garantire la massima precisione.
- **Analisi Intelligente**: Riconoscimento automatico dell'intento dell'utente e riscrittura della query per ottimizzare il retrieval.

### 🌍 Intelligence Geospaziale
Il chatbot è consapevole dello spazio e della geografia:
- **Geocoding Integrato**: Conversione indirizzi-coordinate e viceversa (reverse geocoding) tramite integrazione con **Photon**.
- **Filtri Spaziali**: Capacità di filtrare i risultati in base a coordinate precise e raggio di ricerca (es. *"entro 500 metri"*).
- **Output GeoJSON**: Le risposte includono dati strutturati in formato GeoJSON standard per la visualizzazione su mappa.

### ⚡ Architettura e Gestione Conversazionale
Progettato per scalabilità e mantenimento del contesto:
- **Gestione Sessioni**: Utilizzo di **Redis** per gestire efficientemente lo stato delle conversazioni e la memoria a breve termine (sessioni multi-turno).
- **Performance**: Sistema di caching intelligente per ridurre le ricerche ridondanti e architettura asincrona per carichi elevati.
- **Modularità**: Design modulare con chiara separazione tra Logica di Business, API e Motori di Ricerca.

### Struttura del Codice Dettagliata

<details>
<summary><strong>Clicca per espandere l'albero delle directory</strong></summary>

```
app/
# Adattatori per servizi esterni e integrazioni
├── adapters/
│   ├── embeddings.py    # Gestione degli embedding vettoriali
│   ├── llm.py          # Interfaccia per i modelli linguistici
│   └── qdrant.py       # Client per il database vettoriale Qdrant
# API e endpoint HTTP
├── api/
│   ├── dependencies.py    # Dipendenze e middleware FastAPI
│   └── routers/          # Router per gli endpoint API
│       ├── chat.py      # Endpoint per la chat e il recupero risposte
│       └── health.py     # Endpoint per il monitoraggio dello stato
# Configurazione e componenti core
├── core/
│   ├── config.py      # Gestione configurazione e variabili d'ambiente
│   ├── constants.py   # Costanti e valori predefiniti
│   ├── lifespan.py    # Gestione ciclo di vita dell'applicazione
│   └── protocols.py   # Interfacce e tipi base
# Dati e risorse
├── data/
│   ├── geojson/           # File GeoJSON per dati geospaziali
│   │   ├── enti.geojson    # Dati sugli enti territoriali
│   │   └── servizi.geojson # Dati sui servizi territoriali
│   └── uploads/           # File caricati dagli utenti
│       ├── Enti-3_regolamento_test.pdf  # Documento di test per enti
│       └── TXT.pdf                      # Documento di test generico
# Punto di ingresso principale dell'applicazione
├── main.py

# Prompt templates per il modello linguistico
├── prompts/
│   ├── city_conflict.txt           # Risoluzione conflitti tra città omonime
│   ├── clarification.txt           # Richieste di chiarimento all'utente
│   ├── conversation_wrapper.txt    # Template per il contesto conversazionale
│   ├── conversational.txt          # Risposte per conversazioni generiche
│   ├── document_sufficiency.txt    # Verifica completezza documenti
│   ├── error_response.txt          # Messaggi di errore standard
│   ├── intent.txt                  # Riconoscimento intenti utente
│   ├── no_results.txt              # Risposte quando non ci sono risultati
│   ├── query_analysis.txt          # Analisi della query utente
│   ├── rag_normal.txt              # Template per risposte RAG standard
│   ├── rag_spatial_fallback.txt    # Fallback per ricerche geospaziali
│   ├── rag_spatial_success.txt     # Template per risultati geospaziali
│   ├── rag_text_to_marker_fallback.txt  # Fallback per conversione testo-marcatori
│   ├── response_classifier.txt     # Classificazione tipi di risposta
│   ├── rewrite.txt                 # Riscrittura query
│   ├── safety_check.txt            # Controlli di sicurezza
│   └── unsafe_response.txt         # Risposte per contenuti non sicuri
# Modelli Pydantic per la validazione dei dati
├── schemas/
│   ├── api/              # Schemi per le API
│   │   └── chat.py       # Modelli per richieste/risposte chat
│   └── domain/            # Modelli di dominio
│       ├── conversation.py  # Strutture dati per le conversazioni
│       ├── geo.py          # Modelli per dati geospaziali
│       ├── intent.py       # Modelli per il riconoscimento degli intenti
│       ├── query_analysis.py  # Analisi delle query utente
│       ├── response.py     # Strutture per le risposte
│       ├── safety.py       # Modelli per la sicurezza
│       └── sufficiency.py  # Modelli per verifica completezza documenti
# Logica di business e servizi
├── services/
│   ├── chat/                   # Logica principale della chat
│   │   └── orchestrator.py     # Orchestrazione del flusso di risposta
│   ├── conversation/        # Gestione conversazioni
│   │   ├── formatter.py    # Formattazione messaggi
│   │   └── manager.py      # Gestione stato conversazione
│   ├── documents/        # Elaborazione documenti
│   │   └── processor.py    # Estrazione e processamento testi
│   ├── generation/           # Generazione risposte
│   │   ├── prompt_router.py    # Routing ai prompt appropriati
│   │   └── response_builder.py # Costruzione risposte finali
│   ├── geo/                  # Servizi geospaziali
│   │   ├── city.py            # Gestione città e località
│   │   ├── filters.py         # Filtri geospaziali
│   │   ├── photon.py          # Integrazione con Photon per geocoding
│   │   └── vector_geocoding.py  # Geocoding vettoriale
│   ├── query/              # Elaborazione query
│   │   ├── analyzer.py      # Analisi sintattica/semantica
│   │   ├── intent.py        # Riconoscimento intenti
│   │   └── rewriter.py      # Riscrittura query per migliorare la ricerca
│   ├── ranking/            # Ordinamento risultati
│   │   └── scorer.py        # Punteggiamento e ranking
│   ├── retrieval/              # Motori di ricerca
│   │   ├── hybrid_search.py     # Ricerca ibrida vettoriale/testuale
│   │   ├── metadata_filter.py   # Filtri sui metadati
│   │   ├── pdf_expander.py      # Espansione PDF per ricerca
│   │   ├── progressive_filterer.py  # Filtraggio progressivo risultati
│   │   ├── sufficiency.py       # Verifica completezza risultati
│   │   └── vector_search_handler.py  # Gestore ricerche vettoriali
│   └── security/             # Sicurezza e controlli
│       └── safety_checker.py  # Validazione sicurezza contenuti
# Utility e helper
└── utils/
    ├── geojson.py         # Funzioni per elaborazione GeoJSON
    └── response_utils.py  # Utility per la formattazione risposte
```
</details>

## ⚙️ Installazione e Configurazione

### Prerequisiti di Sistema

#### Ambiente di Sviluppo Utilizzato
*Il sistema è stato sviluppato e testato con la seguente configurazione:*
- **Sistema Operativo**: Zorin OS 17.3 (Jammy)
- **Kernel**: 6.8.0-87-generic
- **Architettura**: x86_64
- **Docker Engine**: 29.0.0
- **Python**: 3.10.12
- **Componenti Principali**:
  - Ollama: 0.11.11
  - Qdrant: 1.15.5
  - Redis: 7.4.6

#### Dipendenze Python (requirements.txt)

> **⚠️ Nota Importante sulla Compatibilità**: Il sistema è strettamente dipendente da specifiche versioni delle librerie. L'utilizzo di versioni differenti potrebbe causare errori in fase di runtime.

<details>
<summary><strong>📄 Clicca per visualizzare le versioni vincolate (requirements.txt)</strong></summary>

```
fastapi==0.118.0
uvicorn==0.37.0
jinja2==3.1.6
pydantic==2.11.9
langchain==0.3.27
langchain-community==0.3.30
langchain-core==0.3.76
ollama==0.6.0
huggingface-hub==0.35.3
sentence-transformers==5.1.1
FlagEmbedding==1.3.5
onnxruntime==1.23.0
numpy==2.2.6
rank_bm25==0.2.2
langchain_ollama==0.3.8
langchain_qdrant==0.2.1
langchain-google-genai==2.1.12
geopy==2.4.1
pypdf==6.1.1
aiofiles==25.1.0
redis==7.0.0
```

</details>


#### Configurazione dei Container Docker

Durante lo sviluppo, sono stati utilizzati i seguenti script per gestire i container Docker. Puoi utilizzarli come riferimento o creare i container manualmente con i comandi forniti di seguito.

##### Script di Avvio Utilizzati in Sviluppo

**1. Script per Redis (`start_redis.sh`):**
```bash
#!/bin/bash

# Nome che daremo al nostro container
CONTAINER_NAME="myproject-redis"

# Funzione di pulizia che viene eseguita quando premi Ctrl+C
cleanup() {
    echo -e "\n🛑 Fermando il container $CONTAINER_NAME..."
    docker stop "$CONTAINER_NAME"
    echo "✅ Container fermato."
    exit 0
}

# "Intrappola" il segnale di interruzione (Ctrl+C) e lancia la funzione di pulizia
trap cleanup SIGINT SIGTERM

# Controlla se il container esiste già
if [ ! "$(docker ps -a -q -f name=^${CONTAINER_NAME}$)" ]; then
  # Se non esiste, lo crea e lo avvia
  echo "🆕  Il container '${CONTAINER_NAME}' non esiste. Lo creo e lo avvio..."
  docker run --rm --name "$CONTAINER_NAME" \
    -p 6379:6379 \
    -v "$(pwd)/redis_data:/data:z" \
    redis:7.4.6 \
    redis-server --appendonly yes --appendfsync everysec
else
  # Se esiste già, lo avvia e si "attacca" al suo output
  echo "➡️  Il container '${CONTAINER_NAME}' esiste già. Lo avvio..."
  docker start -a "$CONTAINER_NAME"
fi
```

**2. Script per Qdrant (`start_qdrant.sh`):**
```bash
#!/bin/bash

# Nome che daremo al nostro container
CONTAINER_NAME="qdrant_db"

# Funzione di pulizia che viene eseguita quando premi Ctrl+C
cleanup() {
    echo -e "\n🛑 Fermando il container $CONTAINER_NAME..."
    docker stop "$CONTAINER_NAME"
    echo "✅ Container fermato."
    exit 0
}

# "Intrappola" il segnale di interruzione (Ctrl+C) e lancia la funzione di pulizia
trap cleanup SIGINT SIGTERM

# Controlla se il container esiste già
if [ ! "$(docker ps -a -q -f name=^${CONTAINER_NAME}$)" ]; then
  # Se non esiste, lo crea e lo avvia
  echo "🆕  Il container '${CONTAINER_NAME}' non esiste. Lo creo e lo avvio..."
  docker run --rm --name "$CONTAINER_NAME" \
    -p 6333:6333 \
    -p 6334:6334 \
    -v "$(pwd)/qdrant_storage:/qdrant/storage:z" \
    qdrant/qdrant:v1.15.5
else
  # Se esiste già, lo avvia e si "attacca" al suo output
  echo "➡️  Il container '${CONTAINER_NAME}' esiste già. Lo avvio..."
  docker start -a "$CONTAINER_NAME"
fi
```

**Come utilizzare gli script:**
1. Crea i file `.sh` con il codice sopra
2. Rendi eseguibili: `chmod +x start_*.sh`
3. Esegui in terminali separati: `./start_redis.sh` e `./start_qdrant.sh`

##### Personalizzazione Avanzata

Se hai familiarità con Docker, sei libero di personalizzare la configurazione dei container secondo le tue esigenze. Ecco alcuni esempi di cosa puoi modificare:
- Le porte esposte
- I volumi di persistenza
- E molto altro ancora...

Il codice sorgente è strutturato in modo modulare, permettendoti di adattare facilmente le configurazioni in base alle tue necessità. Sentiti libero di esplorare e modificare il codice per sperimentare configurazioni diverse!

### Configurazione dell'Ambiente

Il sistema è altamente configurabile tramite variabili d'ambiente. Ecco un esempio di file `.env` con le impostazioni predefinite. Puoi personalizzare queste impostazioni in base alle tue esigenze, sia modificando direttamente il file di configurazione che sovrascrivendo le singole variabili d'ambiente.

Crea un file `.env` nella directory principale con le tue preferenze. Ecco un esempio di configurazione:

```env
# Percorsi e cartelle dell'applicazione
DATA_DIR="app/data/geojson"
UPLOADS_DIR="app/data/uploads"
PROMPTS_DIR="app/prompts"

# Modello di embedding utilizzato
EMBEDDING_MODEL="BAAI/bge-m3"

# Configurazione del reranker
# Provider disponibili: "flag_embedding" o "cross_encoder"
RERANKER_PROVIDER="flag_embedding"
RERANKER_MODEL_PATH="BAAI/bge-reranker-large"


# Configurazione Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=chatbot_rag_collection


# Configurazione Redis
REDIS_URL="redis://localhost:6379"

# Configurazione Photon per geocoding
PHOTON_BASE_URL="https://photon.komoot.io/api"
PHOTON_REVERSE_URL="https://photon.komoot.io/reverse"

# Configurazione LLM - Scegliere tra GEMINI o OLLAMA
LLM_PROVIDER="GEMINI" 

# Configurazione specifica per GEMINI
GEMINI_API_KEY="la_tua_chiave_api_qui"
GEMINI_LLM_MODEL="gemini-2.5-flash-lite" 

# Configurazione specifica per OLLAMA
OLLAMA_LLM_MODEL="llama3:8b-instruct-q4_K_M" 
OLLAMA_URL=http://localhost:11434 

```

### 📂 Caricamento della Base di Conoscenza

Il sistema è progettato per **indicizzare automaticamente** i dati all'avvio dell'applicazione.
Per popolare la base di conoscenza, posiziona i tuoi file nelle seguenti directory prima di avviare il container/server:

*   **Dati Geospaziali**: Inserisci i file `.geojson` in `app/data/geojson/`.
    *   *Il sistema creerà automaticamente gli indici spaziali su Qdrant.*
*   **Documenti di Supporto**: Inserisci i file `.pdf` in `app/data/uploads/`.
    *   *Il sistema eseguirà il chunking e creerà gli embedding per la ricerca semantica.*

> **Nota**: Al primo avvio, l'indicizzazione potrebbe richiedere alcuni secondi/minuti a seconda della quantità di documenti.

### 🚀 Avvio dell'Applicazione

1. Clona il repository e accedi alla directory:
   ```bash
   git clone https://github.com/Gianniz03/geospatial-rag-chatbot.git
   cd geospatial-rag-chatbot
   ```

2. Crea il file `.env` con la configurazione come mostrato sopra

3. Avvia i servizi richiesti (Redis e Qdrant) seguendo le istruzioni fornite sopra

4. Crea e attiva un ambiente virtuale Python (se non l'hai già fatto):
   ```bash
   # Crea l'ambiente virtuale
   python3 -m venv venv
   
   # Su Windows
   venv\Scripts\activate
   
   # Su Linux/macOS
   source venv/bin/activate
   ```

5. Installa le dipendenze:
   ```bash
   pip install -r requirements.txt
   ```

6. Avvia il server di sviluppo:
   ```bash
   # Per sviluppo locale
   uvicorn app.main:app --reload
   ```

7. L'applicazione sarà disponibile all'indirizzo: http://localhost:8000

## 🚀 Utilizzo del Sistema

### Documentazione API Interattiva

Una volta avviato il server, puoi consultare la documentazione automatica completa:

- **Swagger UI**: [`http://localhost:8000/docs`](http://localhost:8000/docs)
  - Testa direttamente gli endpoint dall'interfaccia web.
- **ReDoc**: [`http://localhost:8000/redoc`](http://localhost:8000/redoc)
  - Documentazione tecnica dettagliata e organizzata.

### 🔌 Endpoint API

Di seguito sono riportati i dettagli degli endpoint principali per interagire con il Chatbot.

#### 1. Inviare un Messaggio (`POST /chat`)

È l'endpoint principale per interagire con l'assistente RAG. Supporta domande in linguaggio naturale e filtri geografici opzionali.

**Struttura della Richiesta (JSON):**

```json
{
  "query": "string",
  "coordinates": [38.18, 15.55],
  "radius_meters": 1000,
  "session_id": "string"
}
```

**Dettaglio Campi:**
- `query` (obbligatorio): La domanda dell'utente.
- `coordinates` (opzionale): Array `[latitudine, longitudine]` per focalizzare la ricerca. Se `null`, la ricerca è globale.
- `radius_meters` (opzionale): Raggio di ricerca in metri attorno alle coordinate. Accetta interi.
- `session_id` (opzionale): ID univoco (UUID) per mantenere la memoria della conversazione. Se omesso, ne viene generato uno nuovo.

**Esempio di Richiesta:**

```http
POST /chat
Content-Type: application/json

{
  "query": "Dove posso trovare servizi sociali a Messina?",
  "coordinates": [38.18, 15.55],
  "radius_meters": 2000,
  "session_id": "842d2cfa-74b7-4dc7-997c-ba03559a9ad8"
}
```

**Esempio di Risposta:**

```json
{
  "answer": "Ecco i servizi sociali disponibili a Messina...",
  "geojson": {
    "type": "FeatureCollection",
    "features": [
      {
        "type": "Feature",
        "geometry": {
          "type": "Point",
          "coordinates": [15.5463186, 38.1786676]
        },
        "properties": {
          "name": "Centro Accoglienza Stella del Mare",
          "category": "Servizio - Accoglienza Temporanea",
          "city": "Messina",
          "score": 0.95
        }
      }
    ]
  },
  "session_id": "842d2cfa-74b7-4dc7-997c-ba03559a9ad8"
}
```

#### 2. Resettare una Sessione (`DELETE /chat/session/{session_id}`)

Elimina la cronologia della chat per l'ID sessione specificato, permettendo di iniziare una nuova conversazione "pulita" senza contesto pregresso.

**Esempio di utilizzo:**
```http
DELETE /chat/session/842d2cfa-74b7-4dc7-997c-ba03559a9ad8
```

#### 3. Health Check (`GET /health`)

Verifica lo stato di salute del servizio e la connessione ai componenti (Redis, Qdrant, LLM).

```http
GET /health
```

## 📚 Risorse Aggiuntive

### Documentazione Tecnica

1. **Qdrant**: [Documentazione Ufficiale](https://qdrant.tech/documentation/)
2. **FastAPI**: [Guida](https://fastapi.tiangolo.com/)
3. **LangChain**: [Documentazione](https://python.langchain.com/)
4. **Ollama**: [GitHub](https://github.com/ollama/ollama)

## 📄 Licenza

Questo progetto è distribuito con licenza MIT. Per i dettagli completi, fare riferimento al file `LICENSE` incluso nel repository.
