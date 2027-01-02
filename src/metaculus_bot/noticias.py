"""Búsqueda de noticias gratis. Keenable funciona sin clave; AskNews se suma si hay clave."""
from __future__ import annotations

import logging
import os
import time

import requests

logger = logging.getLogger(__name__)

BASE = "https://api.keenable.ai/v1"
TITULO = "metaculus-bot"
PAGINAS_ENTERAS = 3
LARGO_PAGINA = 5000
INTENTOS = 3
ASKNEWS_VACIO = "No articles were found"  # lo que devuelve la librería cuando no hay nada


class Buscador:
    def __init__(self, clave: str | None = None, dormir=time.sleep) -> None:
        self._clave = (clave or "").strip()
        self._dormir = dormir

    def _pedir(self, metodo: str, ruta: str, **kw) -> dict:
        cabeceras = {"X-Keenable-Title": TITULO}
        if self._clave:
            cabeceras["X-API-Key"] = self._clave
        else:
            ruta += "/public"
        for intento in range(INTENTOS):
            try:
                r = requests.request(metodo, f"{BASE}/{ruta}", headers=cabeceras, timeout=45, **kw)
            except (requests.ConnectionError, requests.Timeout):
                if intento == INTENTOS - 1:
                    raise
                self._dormir(5 * (intento + 1))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                pedido = r.headers.get("Retry-After", "")
                self._dormir(min(float(pedido) if pedido.isdigit() else 5 * (intento + 1), 60))
                continue
            break
        r.raise_for_status()
        return r.json()

    def buscar(self, consulta: str, cuantos: int = 8) -> list[dict]:
        datos = self._pedir("POST", "search", json={"query": consulta, "max_results": cuantos})
        return [x for x in datos.get("results", []) if x.get("url")]

    def leer(self, url: str) -> str:
        datos = self._pedir("GET", "fetch", params={"url": url, "max_chars": LARGO_PAGINA})
        return (datos.get("content") or "")[:LARGO_PAGINA]

    def informe(self, consultas: list[str]) -> str:
        """Resultados de todas las consultas y el texto de las primeras páginas. "" si no hay nada."""
        por_consulta: list[list[dict]] = []
        for consulta in consultas:
            try:
                por_consulta.append(self.buscar(consulta))
            except (requests.RequestException, ValueError) as e:
                logger.warning("Búsqueda fallida (%s): %s", consulta, e)
        # Intercala las consultas y quita repetidos, para no quedarse solo con la primera.
        vistos: dict[str, dict] = {}
        for puesto in range(max((len(x) for x in por_consulta), default=0)):
            for lista in por_consulta:
                if puesto < len(lista):
                    vistos.setdefault(lista[puesto]["url"], lista[puesto])

        trozos = []
        leidas = 0
        for url, x in vistos.items():
            texto = x.get("snippet") or x.get("description") or ""
            if leidas < PAGINAS_ENTERAS:
                try:
                    texto = self.leer(url) or texto
                    leidas += 1
                except (requests.RequestException, ValueError) as e:
                    logger.info("No se pudo leer %s: %s", url, e)
            fecha = x.get("published_at") or "fecha desconocida"
            trozos.append(f"[{x.get('title') or url}]({url}) ({fecha})\n{texto}")
        return "\n\n".join(trozos)


async def asknews(pregunta: str) -> str:
    """Noticias de AskNews, solo si hay clave. Un fallo aquí no para el pronóstico."""
    if not (os.getenv("ASKNEWS_API_KEY") or os.getenv("ASKNEWS_SECRET")):
        return ""
    from forecasting_tools import AskNewsSearcher

    try:
        texto = await AskNewsSearcher().get_formatted_news_async(pregunta)
        return "" if ASKNEWS_VACIO in texto else texto
    except Exception as e:  # noqa: BLE001 - la librería lanza tipos muy distintos
        logger.warning("AskNews falla: %s", type(e).__name__)
        return ""
