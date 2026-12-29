"""Cliente de Gemini que solo usa modelos con nivel gratis.

Si a un modelo se le acaba el cupo, pasa al siguiente de la lista. Si se acaban todos,
lanza SinCupo y el bot se para: nunca hay un camino que lleve a pagar, siempre que el
proyecto de Google de la clave no tenga facturación.
"""
from __future__ import annotations

import logging
import re
import threading
import time

import requests

logger = logging.getLogger(__name__)

URL = "https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"

# De mejor a peor. Todos con nivel gratis en aistudio.google.com/docs/pricing (2026-12-23).
MODELOS_GRATIS = (
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)
MODELOS_LIGEROS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")

ESPERA_MAXIMA = 90  # segundos; si Google pide esperar más, se cambia de modelo
DESCANSO = 300  # segundos sin volver a probar un modelo saturado o demasiado lento
INTENTOS = 3
# El cupo va por peticiones, así que pensar más no cuesta. Sin pedirlo, los modelos pequeños apenas razonan
# ("minimal") y los demás se quedan en "medium": ai.google.dev/gemini-api/docs/generate-content/thinking
RAZONAMIENTO = {"generationConfig": {"thinkingConfig": {"thinkingLevel": "high"}}}
INTENTOS_SATURADO = 2  # Google responde 503 a menudo en el nivel gratis: mejor cambiar de modelo


class SinCupo(RuntimeError):
    """Ningún modelo gratis puede contestar ahora mismo."""


class ErrorDeClave(RuntimeError):
    """La clave no vale: cambiar de modelo no lo arregla."""


class Gemini:
    def __init__(self, clave: str, dormir=time.sleep, plazo: int = 600) -> None:
        # El plazo es largo a propósito: una petición abandonada gasta cupo igual que una contestada.
        if not clave:
            raise ErrorDeClave("Falta GEMINI_API_KEY")
        self._clave = clave
        self._dormir = dormir
        self._plazo = plazo
        self._agotados: set[str] = set()
        self._descansan: dict[str, float] = {}  # modelo -> cuándo se puede volver a probar
        self._sin_nivel: set[str] = set()  # modelos que no admiten que se les pida razonar más
        self._cerrojo = threading.Lock()

    def olvidar_agotados(self) -> None:
        """Al empezar una vuelta: el cupo diario puede haberse renovado."""
        with self._cerrojo:
            self._agotados.clear()

    def preguntar(
        self, texto: str, preferidos: tuple[str, ...], ligeros: bool = True
    ) -> tuple[str, str]:
        """Devuelve (respuesta, modelo que ha contestado). Sin ligeros, solo valen los modelos buenos."""
        desconocidos = set(preferidos) - set(MODELOS_GRATIS)
        if desconocidos:
            raise ValueError(f"Modelos fuera de la lista gratis: {sorted(desconocidos)}")
        orden = list(dict.fromkeys((*preferidos, *MODELOS_GRATIS)))
        if not ligeros:
            orden = [m for m in orden if m not in MODELOS_LIGEROS]
        fallos = []
        for modelo in orden:
            if modelo in self._agotados:
                fallos.append(f"{modelo}: sin cupo")
                continue
            if time.monotonic() < self._descansan.get(modelo, 0):
                fallos.append(f"{modelo}: saturado")
                continue
            respuesta, motivo = self._probar(modelo, texto)
            if respuesta is not None:
                return respuesta, modelo
            logger.warning("%s no contesta: %s", modelo, motivo)
            fallos.append(f"{modelo}: {motivo}")
        raise SinCupo("; ".join(fallos))

    def _probar(self, modelo: str, texto: str) -> tuple[str | None, str]:
        motivo, saturado = "", 0
        for intento in range(INTENTOS):
            inicio = time.monotonic()
            try:
                r = requests.post(
                    URL.format(modelo=modelo),
                    headers={"x-goog-api-key": self._clave},  # en cabecera: la URL sale en los errores
                    json={"contents": [{"role": "user", "parts": [{"text": texto}]}],
                          **({} if modelo in self._sin_nivel else RAZONAMIENTO)},
                    timeout=self._plazo,
                )
            except requests.RequestException as e:
                motivo = type(e).__name__
                if isinstance(e, requests.Timeout):
                    self._descansan[modelo] = time.monotonic() + DESCANSO
                    return None, motivo
                self._dormir(5 * (intento + 1))
                continue

            if r.status_code == 200:
                respuesta = _texto(r.json())
                if respuesta:
                    logger.info("%s contesta en %.0f s", modelo, time.monotonic() - inicio)
                    return respuesta, ""
                motivo = "respuesta vacía"
                continue
            if r.status_code == 429:
                diario, espera = _leer_429(r)
                logger.info("%s: límite %s, esperar %.0f s", modelo, _cuotas(r), espera)
                if diario or espera > ESPERA_MAXIMA:
                    with self._cerrojo:
                        self._agotados.add(modelo)
                    return None, "cupo agotado"
                motivo = "demasiadas peticiones seguidas"
                self._dormir(espera + 1)
                continue
            if r.status_code in (401, 403) or "API_KEY_INVALID" in r.text:
                raise ErrorDeClave(f"Google rechaza la clave (HTTP {r.status_code})")
            motivo = f"HTTP {r.status_code}"
            if r.status_code == 400 and modelo not in self._sin_nivel:
                logger.info("%s no admite razonamiento alto, se le pregunta sin él", modelo)
                self._sin_nivel.add(modelo)
                continue
            if r.status_code < 500:  # modelo retirado o petición no admitida: probar otro
                with self._cerrojo:
                    self._agotados.add(modelo)
                return None, motivo
            saturado += 1
            if saturado == INTENTOS_SATURADO:
                self._descansan[modelo] = time.monotonic() + DESCANSO
                break
            self._dormir(5)
        return None, motivo


def _texto(datos: dict) -> str:
    """Junta el texto de la respuesta, sin las partes de razonamiento interno."""
    candidatos = datos.get("candidates") or [{}]
    partes = (candidatos[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in partes if not p.get("thought")).strip()


def _cuotas(r: requests.Response) -> str:
    """Qué límite se ha pasado y cuánto vale: Google no publica los del nivel gratis."""
    return " ".join(re.findall(r'"quota(?:Id|Value)":\s*"([^"]+)"', r.text)) or "sin detalle"


def _leer_429(r: requests.Response) -> tuple[bool, float]:
    """(es el cupo del día, segundos que pide esperar)."""
    diario, espera = False, 30.0
    try:
        detalles = r.json()["error"].get("details", [])
    except (ValueError, KeyError, TypeError, AttributeError):
        return diario, espera
    for d in detalles:
        for v in d.get("violations", []):
            # Límite 0 = el modelo no tiene nivel gratis para este proyecto.
            if "PerDay" in v.get("quotaId", "") or str(v.get("quotaValue", "")) == "0":
                diario = True
        if m := re.fullmatch(r"([\d.]+)s", str(d.get("retryDelay", ""))):
            espera = float(m.group(1))
    return diario, espera
