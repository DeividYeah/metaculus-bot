"""El bot: busca noticias, pide tres pronósticos y envía la mediana."""
from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    ForecastBot,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    PredictedOptionList,
    ReasonedPrediction,
)

from . import lectura, textos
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


class Memoria:
    """Lo ya conseguido de cada pregunta, para que un reintento no vuelva a gastar cupo."""

    def __init__(self) -> None:
        self.noticias: dict[int | None, str] = {}
        self.pronosticos: dict[int | None, list[ReasonedPrediction]] = {}

    def olvidar(self, pregunta: int | None) -> None:
        self.noticias.pop(pregunta, None)
        self.pronosticos.pop(pregunta, None)


class BotGratis(ForecastBot):
    def __init__(self, gemini: Gemini, buscador: Buscador, esperar_buenos: bool = True, memoria: Memoria | None = None, **kw) -> None:
        # Sin resumen: gastaría cupo y nadie lo lee. Sin metadatos: el comentario acaba siendo público.
        super().__init__(
            predictions_per_research_report=PRONOSTICOS,
            enable_summarize_research=False,
            extra_metadata_in_explanation=False,
            skip_previously_forecasted_questions=True,
            required_successful_predictions=0.6,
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
        self.sin_noticias = 0  # preguntas contestadas a ciegas: se avisa al final

    @classmethod
    def _llm_config_defaults(cls) -> dict:
        return {}  # los modelos los lleva Gemini, no la librería (que usaría claves de pago)

    async def _run_individual_question(self, question: MetaculusQuestion):
        # Pocas a la vez: el nivel gratis admite pocas peticiones por minuto.
        async with self._hueco:
            logger.info("Empieza %s", question.page_url)
            clave = question.id_of_question
            self._usables[clave] = list(self._memoria.pronosticos.get(clave, []))
            informe = await super()._run_individual_question(question)
            self._memoria.olvidar(clave)
            return informe

    async def run_research(self, question: MetaculusQuestion) -> str:
        guardado = self._memoria.noticias.get(question.id_of_question)
        if guardado:
            return guardado
        try:
            texto, _ = await asyncio.to_thread(
                self._gemini.preguntar, textos.consultas(question), MODELOS_LIGEROS
            )
            consultas = [x.strip(" -*\"") for x in texto.splitlines() if x.strip()][:3]
        except SinCupo:
            consultas = []
        web = await asyncio.to_thread(self._buscador.informe, consultas or [question.question_text])
        informe = "\n\n".join(x for x in (await asknews(question.question_text), web) if x)
        if not informe:
            self.sin_noticias += 1
            logger.error("Sin noticias para %s", question.page_url)
        self._memoria.noticias[question.id_of_question] = informe
        return informe

    async def _pronosticar(self, question: MetaculusQuestion, texto: str, leer: Callable[[str], Any]):
        """Un pronóstico. Si la respuesta no se entiende, la pide una vez más."""
        clave = question.id_of_question
        if self._usables[clave]:
            return self._usables[clave].pop()
        turno = next(self._turnos)
        ligeros = not self._esperar_buenos or _cierra_pronto(question)
        for intento in range(2):
            respuesta, modelo = await asyncio.to_thread(self._gemini.preguntar, texto, (turno,), ligeros)
            try:
                valor = leer(respuesta)
            except ValueError as e:  # incluye RespuestaIlegible y los controles de la librería
                logger.warning("%s: respuesta descartada: %s", modelo, e)
                if intento:
                    raise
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
            lambda t: _distribucion(lectura.percentiles(t), question),
        )

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        return await self._pronosticar(
            question,
            textos.fecha(question, research),
            lambda t: _distribucion(lectura.percentiles(t, fechas=True), question),
        )


def _cierra_pronto(question: MetaculusQuestion) -> bool:
    """Si queda tiempo, mejor esperar a la vuelta siguiente que contestar solo con modelos ligeros."""
    return question.close_time is None or question.close_time - datetime.now(UTC) < MARGEN


def _distribucion(percentiles: list, question: NumericQuestion | DateQuestion) -> NumericDistribution:
    d = NumericDistribution.from_question(percentiles, question)
    d.get_cdf()  # si la curva no es válida, que falle aquí y no al enviar
    return d
