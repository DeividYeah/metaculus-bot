"""Lee la última línea de la respuesta del modelo: FINAL: {json}.

Se lee con código y no con otro modelo: no gasta cupo y, si algo no cuadra, se descarta la
respuesta en vez de adivinar.
"""
from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from itertools import pairwise

from forecasting_tools import Percentile, PredictedOptionList
from forecasting_tools.data_models.multiple_choice_report import PredictedOption

MINIMO, MAXIMO = 0.02, 0.98  # fuera de aquí se arriesga mucho por ganar casi nada
MINIMO_OPCION = 0.01
DIA = 86400
PERCENTILES = (5, 10, 20, 40, 60, 80, 90, 95)


class RespuestaIlegible(ValueError):
    pass


def _final(texto: str) -> dict:
    marcas = list(re.finditer(r"FINAL\s*:", texto))
    if not marcas:
        raise RespuestaIlegible("No hay línea FINAL")
    resto = texto[marcas[-1].end():]
    inicio = resto.find("{")
    if inicio < 0:
        raise RespuestaIlegible("FINAL sin datos")
    try:
        datos, _ = json.JSONDecoder().raw_decode(resto[inicio:])
    except ValueError as e:
        raise RespuestaIlegible(f"FINAL mal escrito: {e}") from e
    return datos


def _numero(x) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise RespuestaIlegible(f"No es un número: {x!r}")
    return float(x)


def binaria(texto: str) -> float:
    p = _numero(_final(texto).get("probability"))
    if not 0 <= p <= 100:
        raise RespuestaIlegible(f"Probabilidad fuera de rango: {p}")
    return min(MAXIMO, max(MINIMO, p / 100))


def opciones(texto: str, nombres: list[str]) -> PredictedOptionList:
    datos = _final(texto)
    if set(datos) != set(nombres):
        raise RespuestaIlegible(f"Opciones distintas de las de la pregunta: {sorted(datos)}")
    valores = [_numero(datos[n]) for n in nombres]
    if min(valores) < 0 or not 95 <= sum(valores) <= 105:
        raise RespuestaIlegible(f"Las probabilidades suman {sum(valores)}")
    return repartir(nombres, valores)


def repartir(nombres: list[str], pesos: list[float]) -> PredictedOptionList:
    """Normaliza a 1 dejando un mínimo en cada opción."""
    minimo = min(MINIMO_OPCION, 0.5 / len(nombres))
    total = sum(pesos)
    libres = 1 - minimo * len(nombres)
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=n, probability=minimo + libres * p / total)
            for n, p in zip(nombres, pesos)
        ]
    )


def percentiles(texto: str, fechas: bool = False) -> list[Percentile]:
    datos = _final(texto)
    if set(datos) != {str(p) for p in PERCENTILES}:
        raise RespuestaIlegible(f"Percentiles distintos de los pedidos: {sorted(datos)}")
    valores = [_fecha(datos[str(p)]) if fechas else _numero(datos[str(p)]) for p in PERCENTILES]
    if any(a > b for a, b in pairwise(valores)):
        raise RespuestaIlegible("Los percentiles no van de menor a mayor")
    return [Percentile(percentile=p / 100, value=v) for p, v in zip(PERCENTILES, valores)]


def _fecha(x) -> float:
    """Fecha en segundos. Los modelos copian a veces el límite de la pregunta como ">May 28, 2027"."""
    texto = str(x).strip()
    margen = {"<": -DIA, ">": DIA}.get(texto[:1], 0)
    texto = texto.lstrip("<>= ")
    for leer in (datetime.fromisoformat, lambda t: datetime.strptime(t, "%B %d, %Y").replace(tzinfo=UTC)):
        try:
            d = leer(texto)
        except ValueError:
            continue
        return (d if d.tzinfo else d.replace(tzinfo=UTC)).timestamp() + margen
    raise RespuestaIlegible(f"Fecha ilegible: {x!r}")
