"""Lee la última línea de la respuesta del modelo: FINAL: {json}.

Se lee con código y no con otro modelo: no gasta cupo y, si algo no cuadra, se descarta la
respuesta en vez de adivinar. Los errores no dicen qué valor había: el registro de GitHub es público.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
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
    marcas = list(re.finditer(r"\bFINAL[*_\s]*:[*_`\s]*(?:json)?\s*", texto, re.IGNORECASE))
    # Manda la última, lleve datos o no: si el modelo se corrigió sin repetir el formato, no vale lo anterior.
    resto = texto[marcas[-1].end():] if marcas else ""
    if not resto.startswith("{"):
        raise RespuestaIlegible("No hay línea FINAL con datos")
    try:
        datos, _ = json.JSONDecoder().raw_decode(resto)
    except ValueError as e:
        raise RespuestaIlegible("FINAL mal escrito") from e
    return datos


def _numero(x) -> float:
    if isinstance(x, str) and re.fullmatch(r"\s*-?\d+(\.\d+)?\s*%?\s*", x):
        x = float(x.strip(" %"))
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise RespuestaIlegible("No es un número")
    return float(x)


PARECIDOS = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "´": "'", "`": "'", "–": "-", "—": "-", "−": "-"})


def _nombre(x: str) -> str:
    """Nombre de una opción sin lo que los modelos cambian al copiarlo: espacios, comillas, guiones, mayúsculas."""
    return " ".join(unicodedata.normalize("NFC", x).translate(PARECIDOS).split()).casefold()


def binaria(texto: str) -> float:
    p = _numero(_final(texto).get("probability"))
    if not 0 <= p <= 100:
        raise RespuestaIlegible("Probabilidad fuera de rango")
    if 0 < p <= 1:
        raise RespuestaIlegible("Probabilidad dudosa: puede ser una fracción de 1")
    return min(MAXIMO, max(MINIMO, p / 100))


def opciones(texto: str, nombres: list[str]) -> PredictedOptionList:
    datos = _final(texto)
    if set(datos) != set(nombres):
        datos = {_nombre(n): v for n, v in datos.items()}
        claves = [_nombre(n) for n in nombres]
        if len(set(claves)) != len(nombres) or set(datos) != set(claves):
            raise RespuestaIlegible("Opciones distintas de las de la pregunta")
        datos = {n: datos[c] for n, c in zip(nombres, claves, strict=True)}
    valores = [_numero(datos[n]) for n in nombres]
    if min(valores) < 0 or not 95 <= sum(valores) <= 105:
        raise RespuestaIlegible("Las probabilidades no suman 100")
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
        raise RespuestaIlegible("Percentiles distintos de los pedidos")
    valores = [_fecha(datos[str(p)]) if fechas else _numero(datos[str(p)]) for p in PERCENTILES]
    if any(a > b for a, b in pairwise(valores)):
        raise RespuestaIlegible("Los percentiles no van de menor a mayor")
    return [Percentile(percentile=p / 100, value=v) for p, v in zip(PERCENTILES, valores)]


def _fecha(x) -> float:
    """Fecha en segundos. Los modelos copian a veces el límite de la pregunta como ">May 28, 2027"."""
    texto = str(x).strip()
    margen = {"<": -DIA, ">": DIA}.get(texto[:1], 0)
    texto = texto.lstrip("<>= ")
    for formato in (None, "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y"):
        try:
            d = datetime.strptime(texto, formato) if formato else datetime.fromisoformat(texto)
        except ValueError:
            continue
        return (d if d.tzinfo else d.replace(tzinfo=UTC)).timestamp() + margen
    raise RespuestaIlegible("Fecha ilegible")
