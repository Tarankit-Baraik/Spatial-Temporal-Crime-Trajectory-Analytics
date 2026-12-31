"""Which community areas touch each other, from the official boundary polygons."""
import numpy as np
import pandas as pd
from shapely.geometry import shape

from src.config import CFG
from src.data.geo_loader import get_area_number_field


def area_polygons(geojson: dict) -> dict[int, object]:
    field = get_area_number_field(geojson)
    return {int(float(f["properties"][field])): shape(f["geometry"]) for f in geojson["features"]}


def build_adjacency(geojson: dict) -> pd.DataFrame:
    """Symmetric 0/1 matrix, zero diagonal. The small buffer closes digitizing gaps."""
    polys = area_polygons(geojson)
    areas = sorted(polys)
    grown = [polys[a].buffer(CFG["spatial"]["adjacency_buffer_deg"]) for a in areas]
    m = np.array([[int(i != j and p.intersects(q)) for j, q in enumerate(grown)] for i, p in enumerate(grown)])
    lonely = [a for a, row in zip(areas, m) if row.sum() == 0]
    if lonely:
        raise ValueError(f"Community areas without neighbors: {lonely}")
    return pd.DataFrame(m, index=areas, columns=areas)
