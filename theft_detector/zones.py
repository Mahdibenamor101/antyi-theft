"""Polygon zones (shelf / checkout / exit) in frame pixel coordinates."""
from __future__ import annotations

from dataclasses import dataclass, field

Point = tuple[float, float]


def point_in_polygon(pt: Point, poly: list[Point]) -> bool:
    """Ray-casting test (no OpenCV needed, easy to unit test)."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


@dataclass
class ZoneMap:
    zones: dict[str, list[list[Point]]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict | None) -> "ZoneMap":
        zones = {}
        for name, polys in (cfg or {}).items():
            zones[name] = [[(float(x), float(y)) for x, y in poly] for poly in polys]
        return cls(zones)

    def zones_at(self, pt: Point) -> set[str]:
        return {
            name
            for name, polys in self.zones.items()
            if any(point_in_polygon(pt, poly) for poly in polys)
        }
