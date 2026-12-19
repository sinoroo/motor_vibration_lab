"""Truth labels (docs/specification.md): Synthetic / Computed / Measured.

Every displayed result carries a :class:`Provenance`. Labels never change
implicitly: a computed result derived from synthetic or proxy inputs stays
``COMPUTED`` and its description must say what the inputs were.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional


class TruthLabel(enum.Enum):
    SYNTHETIC = "SYNTHETIC"  # generated waveforms and default/proxy geometry
    COMPUTED = "COMPUTED"  # ROSS / scikit-fem / Gmsh outputs from declared inputs
    MEASURED = "MEASURED"  # user-imported sensor data with provenance metadata only


@dataclass(frozen=True)
class Provenance:
    label: TruthLabel
    description_en: str  # ASCII only: also rendered by VTK, whose default font lacks Hangul
    description_ko: str
    source: Optional[str] = None  # required for MEASURED, forbidden otherwise

    def __post_init__(self) -> None:
        if not isinstance(self.label, TruthLabel):
            raise TypeError(f"label must be a TruthLabel, got {self.label!r}")
        for name in ("description_en", "description_ko"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        if not self.description_en.isascii():
            raise ValueError(f"description_en must be ASCII, got {self.description_en!r}")
        has_source = isinstance(self.source, str) and bool(self.source.strip())
        if self.label is TruthLabel.MEASURED and not has_source:
            raise ValueError("MEASURED provenance requires a non-empty source (file, sensor, date)")
        if self.label is not TruthLabel.MEASURED and self.source is not None:
            raise ValueError(f"only MEASURED provenance may carry a source; got source for {self.label.value}")

    def banner(self, *, korean: bool) -> str:
        """One-line label for panels, figures and logs. ``korean=False`` returns ASCII."""
        description = self.description_ko if korean else self.description_en
        if self.label is TruthLabel.MEASURED:
            tail = f"(출처: {self.source})" if korean else f"(source: {self.source})"
        else:
            tail = "(실측 아님)" if korean else "(not measured)"
        return f"{self.label.value} | {description} {tail}"
