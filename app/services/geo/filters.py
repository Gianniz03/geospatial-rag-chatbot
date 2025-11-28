import logging
from typing import Optional, Tuple
from qdrant_client import models
from app.core.config import Settings


logger = logging.getLogger(__name__)

def build_spatial_filter(
    center_coords: Tuple[float, float], 
    radius_meters: int,
    settings: Settings,
    existing_filter: Optional[models.Filter] = None
) -> models.Filter:
    """
    Costruisce un filtro Qdrant per una ricerca geospaziale.

    Aggiunge una condizione `geo_radius` a un filtro Qdrant esistente
    o ne crea uno nuovo se non fornito.

    Args:
        center_coords: Tupla (lat, lon) del centro della ricerca.
        radius_meters: Raggio della ricerca in metri.
        settings: L'oggetto di configurazione dell'applicazione.
        existing_filter: Un filtro Qdrant preesistente (es. filtro città).

    Returns:
        Il filtro Qdrant aggiornato o nuovo con la condizione geospaziale.
    """
    lat, lon = center_coords
    logger.info("Costruzione del filtro geo-radius: centro=(%f, %f), raggio=%d metri.", lat, lon, radius_meters)

    geo_condition = models.FieldCondition(
        key=settings.QDRANT_GEO_FIELD,
        geo_radius=models.GeoRadius(
            center=models.GeoPoint(lon=lon, lat=lat),
            radius=radius_meters
        )
    )

    if existing_filter and existing_filter.must:
        existing_filter.must.append(geo_condition)
        logger.info("Condizione geo-radius aggiunta a un filtro preesistente.")
        return existing_filter
    else:
        logger.info("Creato nuovo filtro contenente unicamente la condizione geo-radius.")
        return models.Filter(must=[geo_condition])