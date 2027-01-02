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
DESCANSO = 300  # segundos sin volver a probar un modelo saturado
DESCANSO_LENTO = 2700  # si no contesta a tiempo; más que el plazo, o caducaría mientras se espera a otro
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
        self._prohibidos: set[str] = set()  # modelos que responden 403
        self.no_sirven: set[str] = set()  # modelos que rechazan la petición por algo que no es el cupo
        self.clave_rechazada = ""  # motivo, para que main avise
        self._cerrojo = threading.Lock()

    def olvidar_agotados(self) -> None:
        """Al empezar una vuelta: el cupo diario puede haberse renovado."""
        with self._cerrojo:
            self._agotados.clear()

    def preguntar(
        self, texto: str, preferidos: tuple[str, ...], admitidos: tuple[str, ...] = MODELOS_GRATIS
    ) -> tuple[str, str]:
        """Devuelve (respuesta, modelo que ha contestado). Solo pregunta a los admitidos."""
        desconocidos = {*preferidos, *admitidos} - set(MODELOS_GRATIS)
        if desconocidos:
            raise ValueError(f"Modelos fuera de la lista gratis: {sorted(desconocidos)}")
        orden = [m for m in dict.fromkeys((*preferidos, *MODELOS_GRATIS)) if m in admitidos]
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
                    self._descansan[modelo] = time.monotonic() + DESCANSO_LENTO
                    return None, motivo
                self._dormir(5 * (intento + 1))
                continue

            if r.status_code == 200:
                respuesta, motivo = _texto(r)
                if respuesta:
                    logger.info("%s contesta en %.0f s", modelo, time.monotonic() - inicio)
                    self._prohibidos.discard(modelo)
                    self.no_sirven.discard(modelo)
                    return respuesta, ""
                return None, motivo  # insistir en el mismo modelo gastaría más cupo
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
            if r.status_code == 403:  # puede ser solo este modelo; si son todos, es la clave
                self._prohibidos.add(modelo)
            if r.status_code == 401 or "API_KEY_INVALID" in r.text or self._prohibidos == set(MODELOS_GRATIS):
                self.clave_rechazada = f"Google rechaza la clave (HTTP {r.status_code})"
                raise ErrorDeClave(self.clave_rechazada)
            motivo = f"HTTP {r.status_code}"
            if r.status_code == 400 and "think" in r.text.lower() and modelo not in self._sin_nivel:
                logger.info("%s no admite razonamiento alto, se le pregunta sin él", modelo)
                self._sin_nivel.add(modelo)
                continue
            if r.status_code < 500:  # modelo retirado o petición no admitida: probar otro
                self.no_sirven.add(modelo)
                with self._cerrojo:
                    self._agotados.add(modelo)
                return None, motivo
            saturado += 1
            if saturado == INTENTOS_SATURADO:
                self._descansan[modelo] = time.monotonic() + DESCANSO
                break
            self._dormir(5)
        return None, motivo


def _texto(r: requests.Response) -> tuple[str, str]:
    """(texto de la respuesta sin el razonamiento interno, motivo si no sirve)."""
    try:
        candidato = (r.json().get("candidates") or [{}])[0]
        partes = (candidato.get("content") or {}).get("parts") or []
        texto = "".join(p.get("text") or "" for p in partes if not p.get("thought")).strip()
    except (ValueError, AttributeError, TypeError):
        return "", "respuesta que no se entiende"
    fin = candidato.get("finishReason") or "STOP"
    if fin != "STOP":  # cortada a medias: podría leerse un número que no es el final
        return "", f"respuesta incompleta ({fin})"
    return texto, "" if texto else "respuesta vacía"


def _cuotas(r: requests.Response) -> str:
    """Qué límite se ha pasado y cuánto vale: Google no publica los del nivel gratis."""
    return " ".join(re.findall(r'"quota(?:Id|Value)":\s*"([^"]+)"', r.text)) or "sin detalle"


def _leer_429(r: requests.Response) -> tuple[bool, float]:
    """(es el cupo del día, segundos que pide esperar)."""
    diario, espera = False, 30.0
    try:
        detalles = r.json()["error"].get("details") or []
    except (ValueError, KeyError, TypeError, AttributeError):
        return diario, espera
    for d in detalles:
        for v in d.get("violations") or []:
            # Límite 0 = el modelo no tiene nivel gratis para este proyecto.
            if "PerDay" in v.get("quotaId", "") or str(v.get("quotaValue", "")) == "0":
                diario = True
        if m := re.fullmatch(r"([\d.]+)s", str(d.get("retryDelay", ""))):
            espera = float(m.group(1))
    return diario, espera
