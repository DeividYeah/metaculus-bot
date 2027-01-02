"""Convierte los percentiles del modelo en la curva que pide Metaculus.

La librería empuja los valores cercanos a un límite cerrado hasta "límite + 1" (o + 1 % del rango), y en
preguntas de escala logarítmica o con valores pequeños eso manda una curva distinta de la pronosticada.
Aquí se respeta lo que dijo el modelo.

La curva son los puntos P(resultado < x) en los bordes de los tramos de la pregunta. Reglas de Metaculus:
cada tramo lleva un mínimo, ninguno pasa de un tope, y fuera de un límite abierto queda algo de probabilidad.
"""
from __future__ import annotations

import math

import numpy as np
from forecasting_tools import DateQuestion, NumericDistribution, NumericQuestion, Percentile
from forecasting_tools.data_models.numeric_report import NumericDefaults

from .lectura import RespuestaIlegible

SUELO = 0.011  # repartido entre todos los tramos; Metaculus exige 0,01
FUERA = 0.001  # mínimo más allá de cada límite abierto
LEJOS = 0.25  # una mediana tan fuera de un límite cerrado delata unidades equivocadas


class Curva(NumericDistribution):
    """Curva ya terminada: se envía tal cual, sin que la librería la vuelva a retocar."""

    strict_validation: bool = False
    standardize_cdf: bool = False

    def get_cdf(self) -> list[Percentile]:
        return list(self.declared_percentiles)


def _limites(q: NumericQuestion | DateQuestion) -> tuple[float, float]:
    if isinstance(q, DateQuestion):
        return q.lower_bound.timestamp(), q.upper_bound.timestamp()
    return q.lower_bound, q.upper_bound


def _sitio(valor: float, bajo: float, alto: float, cero: float | None) -> float:
    """Posición en el eje de la pregunta: 0 es el límite inferior y 1 el superior."""
    if cero is None:
        return (valor - bajo) / (alto - bajo)
    if (valor - cero) / (bajo - cero) <= 0:  # más allá del cero de una escala logarítmica
        return -1.0
    return math.log((valor - cero) / (bajo - cero)) / math.log((alto - cero) / (bajo - cero))


def _valor(sitio: float, bajo: float, alto: float, cero: float | None) -> float:
    if cero is None:
        return bajo + (alto - bajo) * sitio
    return cero + (bajo - cero) * ((alto - cero) / (bajo - cero)) ** sitio


def _altura(x: float, sitios: list[float], alturas: list[float], incluido: bool = False) -> float:
    """Probabilidad de quedar por debajo de x (o en x, si incluido). Valores repetidos = un salto."""
    i = int(np.searchsorted(sitios, x, side="right" if incluido else "left"))
    if i == 0:
        return alturas[0]
    if i == len(sitios):
        return alturas[-1]
    a, b = sitios[i - 1], sitios[i]
    return alturas[i - 1] + (alturas[i] - alturas[i - 1]) * (x - a) / (b - a)


def _topar(masa: np.ndarray, tope: float) -> np.ndarray:
    """Lo que pasa del tope se queda en los tramos más cercanos, no repartido por todo el rango."""
    masa = masa.copy()
    for i in np.argsort(-masa):
        exceso = masa[i] - tope
        if exceso <= 0:
            break
        masa[i] = tope
        for d in range(1, len(masa)):
            vecinos = [j for j in (i - d, i + d) if 0 <= j < len(masa) and masa[j] < tope]
            vecinos.sort(key=lambda j: -masa[j])  # si solo cabe en parte, primero donde se completa antes
            for k, j in enumerate(vecinos):
                poner = min(exceso / (len(vecinos) - k), tope - masa[j])
                masa[j] += poner
                exceso -= poner
            if exceso <= 1e-12:
                break
    return masa


def construir(percentiles: list[Percentile], q: NumericQuestion | DateQuestion) -> Curva:
    bajo, alto = _limites(q)
    tramos = (q.cdf_size or NumericDefaults.DEFAULT_CDF_SIZE) - 1
    sitios = [_sitio(p.value, bajo, alto, q.zero_point) for p in percentiles]
    alturas = [p.percentile for p in percentiles]

    mediana = _valor(float(np.interp(0.5, alturas, sitios)), bajo, alto, q.zero_point)
    margen = LEJOS * (alto - bajo)
    if (not q.open_lower_bound and mediana < bajo - margen) or (not q.open_upper_bound and mediana > alto + margen):
        raise RespuestaIlegible("El pronóstico queda fuera de los límites de la pregunta")

    # Colas: con límite cerrado, toda la probabilidad queda dentro; con límite abierto, la mitad de la cola sale.
    if not q.open_lower_bound:
        sitios = [max(0.0, s) for s in sitios]
        sitios, alturas = [0.0, *sitios], [0.0, *alturas]
    elif sitios[0] > 0:
        sitios, alturas = [0.0, *sitios], [alturas[0] / 2, *alturas]
    if not q.open_upper_bound:
        sitios = [min(1.0, s) for s in sitios]
        sitios, alturas = [*sitios, 1.0], [*alturas, 1.0]
    elif sitios[-1] < 1:
        sitios, alturas = [*sitios, 1.0], [*alturas, (1 + alturas[-1]) / 2]

    cruda = [_altura(i / tramos, sitios, alturas, incluido=i == tramos) for i in range(tramos + 1)]
    if not q.open_lower_bound:
        cruda[0] = 0.0

    fuera_abajo = FUERA if q.open_lower_bound else 0.0
    fuera_arriba = FUERA if q.open_upper_bound else 0.0
    libre = 1 - SUELO - fuera_abajo - fuera_arriba
    y = fuera_abajo + libre * np.array(cruda) + SUELO * np.linspace(0, 1, tramos + 1)
    tope = NumericDefaults.get_max_pmf_value(tramos + 1)
    y = np.concatenate([y[:1], y[0] + np.cumsum(_topar(np.diff(y), tope))])
    return _terminada(y, q)


def mediana(curvas: list[Curva], q: NumericQuestion | DateQuestion) -> Curva:
    """Mediana punto a punto. Conserva el mínimo y el tope de cada tramo, así que no hay que retocarla."""
    return _terminada(np.median([[p.percentile for p in c.get_cdf()] for c in curvas], axis=0), q)


def _terminada(y: np.ndarray, q: NumericQuestion | DateQuestion) -> Curva:
    bajo, alto = _limites(q)
    n = len(y) - 1
    y = np.round(np.clip(y, 0, 1), 10)
    return Curva(
        declared_percentiles=[
            Percentile(value=_valor(i / n, bajo, alto, q.zero_point), percentile=float(p)) for i, p in enumerate(y)
        ],
        open_lower_bound=q.open_lower_bound, open_upper_bound=q.open_upper_bound,
        lower_bound=bajo, upper_bound=alto, zero_point=q.zero_point, cdf_size=len(y),
        is_date=isinstance(q, DateQuestion),
    )
