import logging
import httpx
from typing import Optional, Tuple
from app.core.config import Settings

logger = logging.getLogger(__name__)


class PhotonGeocodingService:
    """
    Servizio client per l'API di geocoding Photon, basata su OpenStreetMap.
    Utilizzato come sistema di geocoding esterno di fallback.
    """
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.search_url = self.settings.PHOTON_BASE_URL
        self.reverse_url = self.settings.PHOTON_REVERSE_URL
        self.timeout = self.settings.PHOTON_TIMEOUT_SECONDS
        
    async def geocode_address(
        self, 
        address: str, 
        city: Optional[str] = None,
        limit: int | None = None
    ) -> Optional[Tuple[float, float, str]]:
        """
        Esegue il geocoding di un indirizzo testuale utilizzando l'API Photon.
        
        Args:
            address: L'indirizzo o il luogo da geocodificare.
            city: La città di riferimento per ridurre le ambiguità (opzionale).
            limit: Il numero massimo di risultati da restituire.
            
        Returns:
            Una tupla (lat, lon, description) in caso di successo, altrimenti None.
        """
        if city:
            query = f"{address}, {city}"
        else:
            query = address
        
        params = {"q": query, "limit": str(limit or self.settings.PHOTON_DEFAULT_LIMIT)}
        
        try:
            logger.info("Esecuzione geocoding con Photon API per la query: '%s'", query)
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(self.search_url, params=params)
                response.raise_for_status()
                
            data = response.json()
            features = data.get("features", [])

            if not features:
                logger.warning("Photon API: nessun risultato per la query '%s'.", query)
                return None
            
            # Filtra i risultati per paese e, se specificato, per città.
            filtered_features = []
            for feature in features:
                if not isinstance(feature, dict):
                    continue
                props = feature.get("properties", {})
                if not isinstance(props, dict):
                    continue

                countrycode = props.get("countrycode", "")
                if countrycode.upper() != self.settings.GEOCODING_ALLOWED_COUNTRY.upper():
                    continue

                if city:
                    feature_city = props.get("city", "").lower()
                    search_city = city.strip().lower()
                    if (search_city not in feature_city and feature_city not in search_city):
                        continue
                filtered_features.append(feature)

            if not filtered_features:
                logger.warning("Photon API: nessun risultato valido per la query '%s' dopo l'applicazione dei filtri.", query)
                return None

            first = filtered_features[0]
            geometry = first.get("geometry")
            if not isinstance(geometry, dict):
                logger.warning("Photon API: campo 'geometry' mancante o non valido per la query '%s'.", query)
                return None
            
            coords = geometry.get("coordinates")
            if not isinstance(coords, list) or len(coords) < 2:
                logger.warning("Photon API: coordinate mancanti o in formato non valido per la query '%s'.", query)
                return None
            
            try:
                lon, lat = float(coords[0]), float(coords[1])
            except (ValueError, TypeError):
                logger.warning("Photon API: coordinate non numeriche per la query '%s': %s", query, coords)
                return None

            props = first.get("properties", {})
            if not isinstance(props, dict):
                props = {}

            name = props.get("name", address)
            street = props.get("street", "")
            city_prop = props.get("city", "")
            
            description_parts = [name]
            if street and street not in name:
                description_parts.append(street)
            if city_prop and city_prop != city:
                description_parts.append(city_prop)
            description = ", ".join(part for part in description_parts if part)
            
            logger.info("Photon API: risultato trovato '%s' -> (%f, %f)", description, lat, lon)
            return (lat, lon, description)
            
        except httpx.TimeoutException:
            logger.error("Photon API: timeout di %d secondi superato per la query '%s'.", self.timeout, query)
            return None
        except httpx.HTTPStatusError as e:
            logger.error("Photon API: errore HTTP %d per la query '%s'.", e.response.status_code, query)
            return None
        except Exception as e:
            logger.error("Photon API: errore generico per la query '%s': %s", query, e, exc_info=True)
            return None
            
    async def reverse_geocode(
        self,
        lat: float,
        lon: float,
        full_details: bool = False
    ) -> Optional[str]:
        """
        Esegue il reverse geocoding di coordinate geografiche tramite l'API Photon.
        """
        params = {"lat": str(lat), "lon": str(lon)}
        
        try:
            logger.info("Esecuzione reverse geocoding con Photon API per coordinate (%f, %f).", lat, lon)
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(self.reverse_url, params=params)
                response.raise_for_status()
                
            data = response.json()
            features = data.get("features", [])

            if not features or not isinstance(features[0], dict):
                logger.warning("Photon API: nessun risultato di reverse geocoding valido per (%f, %f).", lat, lon)
                return None
            
            properties = features[0].get("properties")
            if not isinstance(properties, dict):
                logger.warning("Risposta API per (%f, %f) non contiene 'properties' valide.", lat, lon)
                return None
            
            if full_details:
                name = properties.get("name")
                street = properties.get("street")
                city = properties.get("city")
                
                parts = []
                for part in [name, street, city]:
                    if part and part not in parts:
                        parts.append(part)
                
                location_name = ", ".join(parts) if parts else None
                if location_name:
                    logger.info("Photon API: identificato luogo '%s' per le coordinate (%f, %f).", location_name, lat, lon)
                    return location_name
            else:
                city = properties.get("city")
                if city:
                    logger.info("Photon API: identificata città '%s' per le coordinate (%f, %f).", city, lat, lon)
                    return city
            
            logger.warning("Photon API: nessun luogo o città identificabile per (%f, %f).", lat, lon)
            return None
            
        except Exception as e:
            logger.error("Photon API: errore nel reverse geocoding per (%f, %f): %s", lat, lon, e, exc_info=True)
            return None