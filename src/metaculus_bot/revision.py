"""Revisión de una ronda: qué nota ha sacado cada respuesta y dónde falla el bot.

La nota es la comparación con los demás bots en el momento del cierre ("spot peer"): 0 es la media.
"""
from __future__ import annotations

import logging
import re
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import requests
from forecasting_tools import MetaculusClient

from metaculus_bot.modelos import MODELOS_LIGEROS

logger = logging.getLogger(__name__)

NOTA = "spot_peer_score"
MODELO = re.compile(r"^\W*Model: ([\w.-]+)", re.MULTILINE)


@dataclass
class Respuesta:
    """Una pregunta que el bot contestó y que ya se ha cerrado."""

    pagina: str
    tipo: str
    resolucion: str | None
    nota: float | None
    modelos: list[str] = field(default_factory=list)

    @property
    def origen(self) -> str:
        if not self.modelos:
            return "sin dato"
        ligeros = sum(m in MODELOS_LIGEROS for m in self.modelos)
        return "buenos" if ligeros == 0 else "pequeños" if ligeros == len(self.modelos) else "mezcla"


def _pedir(cliente: MetaculusClient, ruta: str, **parametros) -> dict | list:
    cliente._sleep_between_requests()
    r = requests.get(f"{cliente.base_url}/{ruta}", params=parametros, timeout=cliente.timeout,
                     **cliente._get_auth_headers())
    r.raise_for_status()
    return r.json()


def leer(cliente: MetaculusClient, preguntas: Iterable) -> list[Respuesta]:
    """Pide a Metaculus el detalle de cada pregunta contestada; el listado general no trae las notas."""
    yo = cliente.get_current_user_id()
    ahora = datetime.now(UTC)
    respuestas, fallidas = [], 0
    for q in preguntas:
        # El registro de GitHub es público: de lo que sigue abierto no se enseña nada.
        if not q.already_forecasted or q.close_time is None or q.close_time > ahora:
            continue
        try:
            post = _pedir(cliente, f"posts/{q.id_of_post}/")
            comentarios = _pedir(cliente, "comments/", post=q.id_of_post, author=yo, is_private="true", limit=20)
        except requests.RequestException as e:
            fallidas += 1
            logger.warning("No se pudo leer %s: %s", q.page_url, type(e).__name__)
            continue
        candidatas = [post.get("question") or {}, *(post.get("group_of_questions") or {}).get("questions", [])]
        pregunta = next((p for p in candidatas if p.get("id") == q.id_of_question), {})
        textos = [c.get("text", "") for c in comentarios.get("results", [])]
        notas = (pregunta.get("my_forecasts") or {}).get("score_data") or {}
        respuestas.append(Respuesta(q.page_url, pregunta.get("type", "?"), pregunta.get("resolution"),
                                    notas.get(NOTA), MODELO.findall("\n".join(textos))))
    if fallidas:
        print(f"AVISO: {fallidas} preguntas no se pudieron leer y faltan en el informe")
    return respuestas


def resumen(notas: list[float]) -> str:
    """Media con su margen del 95 %: con pocas preguntas, una media buena puede ser suerte."""
    if len(notas) < 2:
        return f"{len(notas)} con nota" + (f", {notas[0]:+.1f}" if notas else "")
    media = statistics.mean(notas)
    margen = 1.96 * statistics.stdev(notas) / len(notas) ** 0.5
    return f"{len(notas)} con nota, media {media:+.1f} (entre {media - margen:+.1f} y {media + margen:+.1f})"


def informe(respuestas: list[Respuesta], peores: int = 10) -> str:
    puntuadas = [r for r in respuestas if r.nota is not None]
    lineas = [f"Contestadas y cerradas: {len(respuestas)}. Todas: {resumen([r.nota for r in puntuadas])}"]
    cortes: dict[str, Callable[[Respuesta], str]] = {"tipo": lambda r: r.tipo, "modelos": lambda r: r.origen}
    for nombre, corte in cortes.items():
        for valor in sorted({corte(r) for r in respuestas}):
            grupo = [r for r in respuestas if corte(r) == valor]
            lineas.append(f"  {nombre} {valor}: {len(grupo)} contestadas, "
                          + resumen([r.nota for r in grupo if r.nota is not None]))
    if puntuadas:
        lineas.append("Las peores:")
        for r in sorted(puntuadas, key=lambda r: r.nota)[:peores]:
            lineas.append(f"  {r.nota:+.1f} {r.tipo}, salió {r.resolucion}, {r.origen}: {r.pagina}")
    return "\n".join(lineas)


def puesto(cliente: MetaculusClient, preguntas: list) -> str:
    """Puesto del bot en la clasificación de la ronda, si Metaculus ya la enseña."""
    torneos = {}
    for q in preguntas:
        proyectos = q.api_json.get("projects") or {}
        for t in [proyectos.get("default_project"), *proyectos.get("tournament", []),
                  *proyectos.get("question_series", [])]:
            if t and "id" in t:
                torneos[t["id"]] = t.get("name", "")
    yo, lineas = cliente.get_current_user_id(), []
    for i, nombre in torneos.items():
        try:
            tabla = _pedir(cliente, f"leaderboards/project/{i}/")
        except requests.RequestException as e:
            lineas.append(f"Clasificación de {nombre} ({i}): no se pudo leer, {e}")
            continue
        tabla = tabla[0] if isinstance(tabla, list) and tabla else tabla
        filas = (tabla or {}).get("entries", [])
        mia = next((f for f in filas if (f.get("user") or {}).get("id") == yo), None)
        donde = f"puesto {mia.get('rank')}, {mia.get('score')} puntos" if mia else "el bot no aparece"
        lineas.append(f"Clasificación de {nombre} ({i}): {donde}, {len(filas)} participantes")
    return "\n".join(lineas)


def revisar(cliente: MetaculusClient, preguntas: list) -> str:
    return puesto(cliente, preguntas) + "\n" + informe(leer(cliente, preguntas))

