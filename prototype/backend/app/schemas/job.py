from __future__ import annotations

from pydantic import BaseModel


class Point(BaseModel):
    x: float
    y: float


class Line(BaseModel):
    a: Point | None = None
    b: Point | None = None


class Simulation(BaseModel):
    pattern: str
    level: str | None = None
    seed: int = 0


class JobRequest(BaseModel):
    uploadId: str
    line: Line
    ignoreAreas: list[list[Point]] = []
    simulation: Simulation


class DemoRequest(BaseModel):
    seq: str
    pattern: str            # none | uniform | random | ge
    level: str | None = None
    seed: int = 0
    left: str = "default"
    right: str = "kf"
