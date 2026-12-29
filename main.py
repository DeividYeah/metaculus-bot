"""Contesta las preguntas abiertas de un torneo de bots de Metaculus.

    uv run python main.py --torneo prueba --ensayo   # no envía nada
    uv run python main.py                            # MiniBench, una vuelta
    uv run python main.py --minutos 40 --cada 15     # mira cada 15 minutos durante 40
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import dotenv
from forecasting_tools import ApiFilter, MetaculusClient, MetaculusQuestion

from metaculus_bot.bot import BotGratis, Memoria
from metaculus_bot.modelos import Gemini
from metaculus_bot.noticias import Buscador
from metaculus_bot.revision import revisar

TORNEOS = {
    "minibench": MetaculusClient.CURRENT_MINIBENCH_ID,
    "temporada": MetaculusClient.FE_SPRING_2027_ID,
    "prueba": "bot-testing-area",
}


def vuelta(
    bot: BotGratis, cliente: MetaculusClient, torneo: int | str, pendientes: dict[str, datetime | None],
    maximo: int | None = None,
) -> int:
    """Una pasada por las preguntas abiertas. Devuelve cuántas contesta y anota en pendientes las que fallan."""
    preguntas = [q for q in cliente.get_all_open_questions_from_tournament(torneo) if not q.already_forecasted]
    preguntas.sort(key=lambda q: (q.close_time is None, q.close_time))  # primero las que cierran antes
    preguntas = preguntas[:maximo]
    informes = asyncio.run(bot.forecast_questions(preguntas, return_exceptions=True))
    contestadas = 0
    for q, x in zip(preguntas, informes, strict=True):
        clave = f"{q.page_url} ({q.id_of_question})"  # en un grupo, varias preguntas comparten página
        if isinstance(x, BaseException):
            pendientes[clave] = q.close_time
            print(f"  sin contestar aún: {clave}: {str(x)[-300:]}")
        else:
            contestadas += 1
            pendientes.pop(clave, None)
            print(f"  contestada: {clave}")
    return contestadas


def todas(cliente: MetaculusClient, torneo: int | str) -> list[MetaculusQuestion]:
    return asyncio.run(cliente.get_questions_matching_filter(ApiFilter(allowed_tournaments=[torneo])))


def estado(cliente: MetaculusClient, torneo: int | str) -> None:
    """Cuántas preguntas tiene el torneo, cuáles son las últimas y cuántas ha contestado el bot."""
    preguntas = todas(cliente, torneo)
    con_fecha = sorted((q for q in preguntas if q.open_time), key=lambda q: q.open_time, reverse=True)
    contestadas = sum(bool(q.already_forecasted) for q in preguntas)
    print(f"{torneo}: {len(preguntas)} preguntas leídas, {contestadas} contestadas por el bot")
    por_dia = Counter(f"{q.open_time:%d/%m}" for q in reversed(con_fecha))
    print("  abiertas por día: " + ", ".join(f"{dia}: {n}" for dia, n in por_dia.items()))
    for q in con_fecha[:15]:
        print(f"  abre {q.open_time:%d/%m %H:%M} cierra {q.close_time:%d/%m %H:%M} {q.state} "
              f"{'contestada' if q.already_forecasted else '-'} {q.tournament_slugs} {q.page_url}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torneo", choices=TORNEOS, default="minibench")
    ap.add_argument("--ensayo", action="store_true", help="pronostica sin enviar nada a Metaculus")
    ap.add_argument("--minutos", type=float, default=0, help="tiempo que sigue mirando (0 = una vuelta)")
    ap.add_argument("--cada", type=float, default=15, help="minutos entre vueltas")
    ap.add_argument("--maximo", type=int, help="preguntas por vuelta, para pruebas cortas")
    ap.add_argument("--estado", action="store_true", help="solo enseña las preguntas del torneo")
    ap.add_argument("--revisar", action="store_true", help="solo enseña las notas de lo contestado y los fallos")
    a = ap.parse_args()

    dotenv.load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    faltan = [x for x in ("METACULUS_TOKEN", "GEMINI_API_KEY") if not os.getenv(x)]
    if faltan:
        print("Faltan claves: " + ", ".join(faltan))
        return 1

    cliente = MetaculusClient()
    if a.estado:
        estado(cliente, TORNEOS[a.torneo])
        return 0
    if a.revisar:
        print(revisar(cliente, todas(cliente, TORNEOS[a.torneo])))
        return 0
    gemini = Gemini(os.environ["GEMINI_API_KEY"])
    buscador = Buscador(os.getenv("KEENABLE_API_KEY"))

    fin = time.monotonic() + a.minutos * 60
    total, sin_noticias = 0, 0
    pendientes: dict[str, datetime | None] = {}
    memoria = Memoria()
    averia = ""
    while True:
        gemini.olvidar_agotados()
        # Un bot nuevo por vuelta: sus cerrojos pertenecen al bucle de asyncio de esa vuelta.
        bot = BotGratis(
            gemini, buscador, a.torneo != "prueba", memoria, publish_reports_to_metaculus=not a.ensayo, metaculus_client=cliente
        )
        try:
            total += vuelta(bot, cliente, TORNEOS[a.torneo], pendientes, a.maximo)
            averia = ""
        except Exception as e:  # noqa: BLE001 - Metaculus caído un momento: se reintenta en la siguiente
            averia = f"{type(e).__name__}: {e}"[:300]
            print(f"  FALLO en la vuelta: {averia}")
        sin_noticias += bot.sin_noticias
        if a.ensayo or time.monotonic() + a.cada * 60 > fin:
            break
        time.sleep(a.cada * 60)

    # Una pregunta que sigue abierta no es un fallo: la recoge la ejecución siguiente.
    ahora = datetime.now(UTC)
    perdidas = [k for k, cierre in pendientes.items() if a.torneo == "prueba" or (cierre and cierre <= ahora)]
    print(f"Contestadas: {total}. Perdidas: {len(perdidas)}. En espera: {len(pendientes) - len(perdidas)}. "
          f"Sin noticias: {sin_noticias}.")
    # Salir con error hace que GitHub avise por correo: un fallo callado es lo peor que puede pasar.
    return 1 if perdidas or averia or sin_noticias else 0


if __name__ == "__main__":
    sys.exit(main())
