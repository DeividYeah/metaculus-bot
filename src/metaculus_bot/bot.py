"""El bot: busca noticias, pide tres pronósticos y envía la mediana (en opciones, la media)."""
from __future__ import annotations

import asyncio
import itertools
import logging
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from forecasting_tools import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    ForecastBot,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    PredictedOptionList,
    ReasonedPrediction,
)

from . import curva, lectura, textos
from .modelos import MODELOS_GRATIS, MODELOS_LIGEROS, Gemini, SinCupo
from .noticias import Buscador, asknews

logger = logging.getLogger(__name__)

# Los modelos buenos se turnan: cada pregunta usa tres distintos y la siguiente empieza por otro.
# MiniBench abre sus 60 preguntas en unos tres días y cada modelo da unas 20 respuestas al día:
# con cinco pronósticos por pregunta, el cupo se acabaría a mitad del día.
PRONOSTICOS = 3
BUENOS = tuple(m for m in MODELOS_GRATIS if m not in MODELOS_LIGEROS)

A_LA_VEZ = 3  # preguntas en marcha al mismo tiempo

MARGEN = timedelta(minutes=75)  # a menos de esto del cierre, valen también los modelos ligeros
ULTIMA = timedelta(minutes=45)  # a menos de esto, mejor enviar un solo pronóstico que arriesgarse a no enviar
MINIMO = 2  # pronósticos necesarios cuando aún queda tiempo

# Respuestas que no se entienden, por pregunta. Una pregunta rara no puede comerse el cupo de las demás.
RECHAZOS_BUENOS = 4  # a partir de aquí, solo se pregunta a los modelos ligeros, que tienen cupo de sobra
RECHAZOS = 10  # y a partir de aquí, a ninguno


class SinNoticias(RuntimeError):
    """Las fuentes no responden y aún hay tiempo: mejor esperar a la vuelta siguiente."""


class PocosPronosticos(RuntimeError):
    """Hay menos de los necesarios y aún hay tiempo."""


class Memoria:
    """Lo ya conseguido de cada pregunta, para que un reintento no vuelva a gastar cupo."""

    def __init__(self) -> None:
        self.consultas: dict[int | None, list[str]] = {}
        self.noticias: dict[int | None, str] = {}
        self.pronosticos: dict[int | None, list[ReasonedPrediction]] = {}
        self.rechazos: Counter[int | None] = Counter()

    def olvidar(self, pregunta: int | None) -> None:
        self.consultas.pop(pregunta, None)
        self.noticias.pop(pregunta, None)
        self.pronosticos.pop(pregunta, None)
        self.rechazos.pop(pregunta, None)


class BotGratis(ForecastBot):
    def __init__(self, gemini: Gemini, buscador: Buscador, esperar_buenos: bool = True, memoria: Memoria | None = None, **kw) -> None:
        # Sin resumen: gastaría cupo y nadie lo lee. Sin metadatos: el comentario acaba siendo público.
        super().__init__(
            predictions_per_research_report=PRONOSTICOS,
            enable_summarize_research=False,
            extra_metadata_in_explanation=False,
            skip_previously_forecasted_questions=True,
            required_successful_predictions=1 / PRONOSTICOS,  # cuántos hacen falta lo decide _research_and_make_predictions
            parameters_to_exclude_from_config_dict=["gemini", "buscador", "esperar_buenos", "memoria"],
            llms={},
            **kw,
        )
        self._gemini = gemini
        self._buscador = buscador
        self._esperar_buenos = esperar_buenos
        self._memoria = memoria or Memoria()
        self._usables: dict[int | None, list[ReasonedPrediction]] = {}
        self._hueco = asyncio.Semaphore(A_LA_VEZ)
        self._turnos = itertools.cycle(BUENOS)
        self._ciegas: set[int | None] = set()
        self.sin_noticias = 0  # preguntas contestadas a ciegas: se avisa al final

    @classmethod
    def _llm_config_defaults(cls) -> dict:
        return {}  # los modelos los lleva Gemini, no la librería (que usaría claves de pago)

    async def _run_individual_question(self, question: MetaculusQuestion):
        # Pocas a la vez: el nivel gratis admite pocas peticiones por minuto.
        async with self._hueco:
            logger.info("Empieza %s", question.page_url)
            clave = question.id_of_question
            informe = await super()._run_individual_question(question)
            self.sin_noticias += clave in self._ciegas
            self._memoria.olvidar(clave)
            if isinstance(question, ConditionalQuestion):  # sus dos mitades se pronostican por separado
                self._memoria.olvidar(question.question_yes.id_of_question)
                self._memoria.olvidar(question.question_no.id_of_question)
            return informe

    async def _research_and_make_predictions(self, question: MetaculusQuestion):
        conjunto = await super()._research_and_make_predictions(question)
        if len(conjunto.predictions) < MINIMO and not _cierra_en(question, ULTIMA):
            raise PocosPronosticos(f"Solo {len(conjunto.predictions)} pronóstico; faltan por {conjunto.errors}")
        return conjunto

    async def _aggregate_predictions(self, predictions: list, question: MetaculusQuestion):
        if isinstance(question, (NumericQuestion, DateQuestion)):
            return curva.mediana(predictions, question)
        return await super()._aggregate_predictions(predictions, question)

    async def run_research(self, question: MetaculusQuestion) -> str:
        guardado = self._memoria.noticias.get(question.id_of_question)
        if guardado:
            return guardado
        consultas = self._memoria.consultas.get(question.id_of_question, [])
        if not consultas:
            try:
                texto, _ = await asyncio.to_thread(
                    self._gemini.preguntar, textos.consultas(question), MODELOS_LIGEROS
                )
                consultas = [x.strip(" -*\"") for x in texto.splitlines() if x.strip()][:3]
                self._memoria.consultas[question.id_of_question] = consultas
            except SinCupo:
                pass
        web = await asyncio.to_thread(self._buscador.informe, consultas or [question.question_text])
        informe = "\n\n".join(x for x in (await asknews(question.question_text), web) if x)
        if informe:
            self._memoria.noticias[question.id_of_question] = informe
            return informe
        if self._esperar_buenos and not _cierra_en(question, MARGEN):
            raise SinNoticias("Las fuentes de noticias no responden")
        logger.error("Sin noticias para %s", question.page_url)
        self._ciegas.add(question.id_of_question)
        return ""

    async def _pronosticar(self, question: MetaculusQuestion, texto: str, leer: Callable[[str], Any]):
        """Un pronóstico. Si la respuesta no se entiende, la pide una vez más."""
        clave = question.id_of_question
        usables = self._usables.setdefault(clave, list(self._memoria.pronosticos.get(clave, [])))
        if usables:
            return usables.pop()
        turno = next(self._turnos)
        for intento in range(2):
            rechazos = self._memoria.rechazos[clave]
            if rechazos >= RECHAZOS:
                raise lectura.RespuestaIlegible("Demasiadas respuestas que no se entienden")
            if rechazos >= RECHAZOS_BUENOS:
                preferidos, admitidos = MODELOS_LIGEROS, MODELOS_LIGEROS
            elif self._esperar_buenos and not _cierra_en(question, MARGEN):
                preferidos, admitidos = (turno,), BUENOS
            else:
                preferidos, admitidos = (turno,), MODELOS_GRATIS
            respuesta, modelo = await asyncio.to_thread(self._gemini.preguntar, texto, preferidos, admitidos)
            try:
                valor = leer(respuesta)
            except ValueError as e:  # incluye RespuestaIlegible y los controles de la librería
                # Solo el motivo, nunca el valor: el registro es público y la pregunta sigue abierta.
                motivo = str(e) if isinstance(e, lectura.RespuestaIlegible) else type(e).__name__
                logger.warning("%s: respuesta descartada: %s", modelo, motivo)
                self._memoria.rechazos[clave] += 1
                if intento:
                    raise lectura.RespuestaIlegible(motivo) from None
                continue
            pronostico = ReasonedPrediction(prediction_value=valor, reasoning=f"Model: {modelo}\n\n{respuesta}")
            self._memoria.pronosticos.setdefault(clave, []).append(pronostico)
            return pronostico

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        return await self._pronosticar(question, textos.binaria(question, research), lectura.binaria)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        return await self._pronosticar(
            question,
            textos.opciones(question, research),
            lambda t: lectura.opciones(t, question.options),
        )

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        return await self._pronosticar(
            question,
            textos.numerica(question, research),
            lambda t: curva.construir(lectura.percentiles(t), question),
        )

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        return await self._pronosticar(
            question,
            textos.fecha(question, research),
            lambda t: curva.construir(lectura.percentiles(t, fechas=True), question),
        )


def _cierra_en(question: MetaculusQuestion, plazo: timedelta) -> bool:
    """Si queda más tiempo, mejor esperar a la vuelta siguiente que conformarse."""
    return question.close_time is None or question.close_time - datetime.now(UTC) < plazo
