"""La curva que se envía tiene que decir lo mismo que el modelo."""
import numpy as np
import pytest
from forecasting_tools import NumericQuestion, Percentile

from metaculus_bot import curva
from metaculus_bot.lectura import PERCENTILES, RespuestaIlegible


def pregunta(bajo, alto, abierta=(False, True), cero=None, tramos=200):
    return NumericQuestion(question_text="x", lower_bound=bajo, upper_bound=alto, open_lower_bound=abierta[0],
                           open_upper_bound=abierta[1], zero_point=cero, cdf_size=tramos + 1)


def construir(valores, q):
    return curva.construir([Percentile(percentile=p / 100, value=v) for p, v in zip(PERCENTILES, valores)], q)


def puntos(c):
    return np.array([p.value for p in c.get_cdf()]), np.array([p.percentile for p in c.get_cdf()])


CASOS = [
    (pregunta(0, 100), [.1, .2, .4, .8, 1.2, 2, 3, 4]),
    (pregunta(.1, 1000, cero=0), [.15, .2, .3, .5, .9, 2, 5, 10]),
    (pregunta(0, 10), [.01, .05, .1, .3, .5, .9, 1.5, 2]),
    (pregunta(0, 100, (True, False)), [90, 92, 95, 98.8, 99.2, 99.6, 99.8, 99.9]),
    (pregunta(0, 100, (True, True)), [30, 35, 40, 47, 53, 60, 65, 70]),
    (pregunta(0, 100, (True, True)), [-50, -40, -30, -20, -10, -5, 10, 20]),
]


@pytest.mark.parametrize("q, valores", CASOS)
def test_respeta_los_percentiles(q, valores):
    x, y = puntos(curva.mediana([construir(valores, q)] * 3, q))
    for p, v in zip(PERCENTILES, valores):
        if q.lower_bound < v < q.upper_bound:
            i = np.searchsorted(x, v)  # el valor está dentro de un tramo: vale con que el tramo lo contenga
            assert y[i - 1] - .05 <= p / 100 <= y[i] + .05


@pytest.mark.parametrize("q, valores", [*CASOS, (pregunta(0, 1000), [5, 5, 5, 7, 7, 9, 9, 9]),
                                        (pregunta(0, 100, (True, True)), [0] * 8),
                                        (pregunta(-.5, 10.5, tramos=11), [3] * 8)])
def test_cumple_las_reglas_de_metaculus(q, valores):
    _, y = puntos(construir(valores, q))
    tramos = len(y) - 1
    assert np.diff(y).min() >= .01 / tramos and np.diff(y).max() <= .2 * 200 / tramos
    assert y[0] >= .001 if q.open_lower_bound else y[0] == 0
    assert y[-1] <= .999 if q.open_upper_bound else y[-1] == pytest.approx(1)


def test_discreta_pone_la_masa_en_su_valor():
    _, y = puntos(construir([0, 0, 0, 0, 0, 1, 2, 3], pregunta(-.5, 100.5, tramos=101)))
    assert y[1] - y[0] > .35  # el tope por tramo es 0,376


def test_lo_que_pasa_del_tope_se_queda_cerca():
    x, y = puntos(construir([5, 5, 5, 7, 7, 9, 9, 9], pregunta(0, 1000)))
    assert np.interp(40, x, y) > .9


def test_rechaza_unidades_equivocadas():
    with pytest.raises(RespuestaIlegible):
        construir([v * 1000 for v in range(1, 9)], pregunta(0, 100, (False, False)))
