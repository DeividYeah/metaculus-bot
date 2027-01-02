"""Lectura de respuestas, cupo de Gemini y noticias, sin red."""
import pytest
import requests

from metaculus_bot import bot, lectura, modelos, noticias
from metaculus_bot.lectura import RespuestaIlegible


class Resp:
    def __init__(self, codigo=200, datos=None, cabeceras=None):
        self.status_code, self._datos, self.headers = codigo, datos or {}, cabeceras or {}
        self.text = str(datos)

    def json(self):
        return self._datos

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def ok(texto):
    return Resp(datos={"candidates": [{"content": {"parts": [{"text": "x", "thought": True}, {"text": texto}]}}]})


def limite(cuota, espera="3s", valor="20"):
    return Resp(429, {"error": {"details": [
        {"violations": [{"quotaId": cuota, "quotaValue": valor}]}, {"retryDelay": espera}]}})


def test_binaria_usa_la_ultima_linea_final_y_recorta():
    assert lectura.binaria('FINAL: {"probability": 90}\nmejor no\nFINAL: {"probability": 7.5}') == 0.075
    assert lectura.binaria('FINAL: {"probability": 0}') == 0.02
    assert lectura.binaria('FINAL: {"probability": 100}') == 0.98


@pytest.mark.parametrize("texto", [
    "Creo que 30 %", "FINAL: nada", 'FINAL: {"probability": 130}', 'FINAL: {"probability": "treinta"}',
    'FINAL: {"probability": NaN}', 'FINAL: {"probability": true}', 'FINAL: {"probability"', 'FINAL: {}',
])
def test_binaria_ilegible(texto):
    with pytest.raises(RespuestaIlegible):
        lectura.binaria(texto)


def test_opciones():
    r = lectura.opciones('FINAL: {"B": 100, "A": 0}', ["A", "B"]).predicted_options
    assert [o.option_name for o in r] == ["A", "B"]
    assert r[0].probability == pytest.approx(0.01)
    for malo in ('{"A": 100}', '{"A": 50, "B": 20}', '{"A": 50, "C": 50}', '{"A": -5, "B": 105}'):
        with pytest.raises(RespuestaIlegible):
            lectura.opciones("FINAL: " + malo, ["A", "B"])


def test_percentiles():
    claves = lectura.PERCENTILES
    bien = "FINAL: {" + ", ".join(f'"{p}": {p * 2}' for p in claves) + "}"
    assert [x.value for x in lectura.percentiles(bien)] == [p * 2 for p in claves]
    with pytest.raises(RespuestaIlegible):  # al revés
        lectura.percentiles("FINAL: {" + ", ".join(f'"{p}": {-p}' for p in claves) + "}")
    with pytest.raises(RespuestaIlegible):  # falta alguno
        lectura.percentiles('FINAL: {"5": 1}')
    dias = "FINAL: {" + ", ".join(f'"{p}": "2027-01-{i + 1:02d}"' for i, p in enumerate(claves)) + "}"
    assert lectura.percentiles(dias, fechas=True)[0].value == 1798761600
    assert lectura._fecha(">May 28, 2027") == lectura._fecha("2027-05-29")
    with pytest.raises(RespuestaIlegible):
        lectura._fecha("pronto")


def gemini_con(monkeypatch, contestar):
    pedidos, siestas = [], []

    def post(url, **kw):
        modelo = url.split("/")[-1].split(":")[0]
        pedidos.append(modelo)
        r = contestar(modelo, len(pedidos))
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(modelos.requests, "post", post)
    return modelos.Gemini("clave", dormir=siestas.append), pedidos, siestas


def test_sin_cupo_del_dia_pasa_al_siguiente_y_no_insiste(monkeypatch):
    g, pedidos, _ = gemini_con(monkeypatch, lambda m, n: limite("X-PerDay-FreeTier") if m == "gemini-helium" else ok("si"))
    for _ in range(2):
        assert g.preguntar("t", ("gemini-helium",)) == ("si", "gemini-4-hydrogen")
    assert pedidos == ["gemini-helium", "gemini-4-hydrogen", "gemini-4-hydrogen"]
    g.olvidar_agotados()
    g.preguntar("t", ("gemini-helium",))
    assert pedidos[-2] == "gemini-helium"


def test_limite_por_minuto_espera_lo_que_pide(monkeypatch):
    g, _, siestas = gemini_con(monkeypatch, lambda m, n: limite("X-PerMinute") if n == 1 else ok("si"))
    assert g.preguntar("t", ("gemini-helium",)) == ("si", "gemini-helium")
    assert siestas == [4.0]


def test_todo_agotado_para(monkeypatch):
    g, pedidos, _ = gemini_con(monkeypatch, lambda m, n: limite("X-PerDay"))
    with pytest.raises(modelos.SinCupo):
        g.preguntar("t", ("gemini-helium",))
    assert sorted(pedidos) == sorted(modelos.MODELOS_GRATIS)


def test_corte_de_red_se_reintenta(monkeypatch):
    g, _, _ = gemini_con(monkeypatch, lambda m, n: requests.ConnectionError() if n == 1 else ok("si"))
    assert g.preguntar("t", ("gemini-helium",))[0] == "si"


def test_saturado_o_lento_cambia_de_modelo(monkeypatch):
    fallo = {"gemini-helium": Resp(503), "gemini-4-hydrogen": requests.Timeout()}
    g, pedidos, _ = gemini_con(monkeypatch, lambda m, n: fallo.get(m) or ok("si"))
    assert g.preguntar("t", ("gemini-helium",)) == ("si", "gemini-3.8-flash")
    assert pedidos == ["gemini-helium"] * 2 + ["gemini-4-hydrogen", "gemini-3.8-flash"]
    g.preguntar("t", ("gemini-helium",))  # los dos primeros descansan
    assert pedidos[4:] == ["gemini-3.8-flash"]


def test_sin_ligeros_no_los_usa(monkeypatch):
    g, pedidos, _ = gemini_con(monkeypatch, lambda m, n: ok("si") if "lite" in m else Resp(503))
    with pytest.raises(modelos.SinCupo):
        g.preguntar("t", ("gemini-helium",), bot.BUENOS)
    assert not any("lite" in m for m in pedidos)


def test_clave_mala_y_modelo_de_pago(monkeypatch):
    g, pedidos, _ = gemini_con(monkeypatch, lambda m, n: Resp(403))
    with pytest.raises(modelos.ErrorDeClave):
        g.preguntar("t", ("gemini-helium",))
    assert len(pedidos) == len(modelos.MODELOS_GRATIS) and "403" in g.clave_rechazada
    with pytest.raises(ValueError):
        g.preguntar("t", ("gemini-3.1-pro-preview",))


def test_noticias_mezcla_consultas_sin_repetir(monkeypatch):
    def pedir(metodo, url, headers, **kw):
        assert headers == {"X-Keenable-Title": "metaculus-bot"} and url.endswith("/public")
        if "fetch" in url:
            return Resp(datos={"content": "pagina " + kw["params"]["url"]})
        if kw["json"]["query"] == "rota":
            return Resp(400)
        q = kw["json"]["query"]
        return Resp(datos={"results": [{"url": f"http://{q}{i}", "title": q, "snippet": f"s{q}{i}"} for i in range(3)]
                           + [{"url": "http://comun", "title": "c", "snippet": "scomun"}]})

    monkeypatch.setattr(noticias.requests, "request", pedir)
    informe = noticias.Buscador(dormir=lambda s: None).informe(["a", "rota", "b"])
    assert informe.index("http://a0") < informe.index("http://b0") < informe.index("http://a1")
    assert informe.count("scomun") == 1 and informe.count("pagina ") == 3
    assert noticias.Buscador(dormir=lambda s: None).informe(["rota"]) == ""


def test_pide_razonar_y_si_no_se_admite_pregunta_sin_ello(monkeypatch):
    niveles = []

    def post(url, **kw):
        nivel = kw["json"].get("generationConfig", {}).get("thinkingConfig", {}).get("thinkingLevel")
        niveles.append(nivel)
        return Resp(400, {"error": {"message": "Thinking level is not supported"}}) if nivel else ok("si")

    monkeypatch.setattr(modelos.requests, "post", post)
    g = modelos.Gemini("clave", dormir=lambda s: None)
    assert g.preguntar("t", ("gemini-helium",)) == ("si", "gemini-helium")
    g.preguntar("t", ("gemini-helium",))
    assert niveles == ["high", None, None]  # la segunda vez ya no gasta un intento


@pytest.mark.parametrize("valor", [0.85, 0.3, 1])
def test_una_fraccion_no_se_toma_por_porcentaje(valor):
    with pytest.raises(RespuestaIlegible):
        lectura.binaria(f'FINAL: {{"probability": {valor}}}')


def test_lectura_admite_variantes_de_formato():
    for texto in ('**FINAL**: {"probability": 40}', 'Final: {"probability": "40%"}', 'FINAL:\n```json\n{"probability": 40}\n```'):
        assert lectura.binaria(texto) == 0.4
    for dia in ("Jan 5, 2027", "5 January 2027"):
        assert lectura._fecha(dia) == lectura._fecha("2027-01-05")
    r = lectura.opciones('FINAL: {"Sí": 60, "it\'s no": 40}', ["Sí ", "It’s no"]).predicted_options
    assert [o.option_name for o in r] == ["Sí ", "It’s no"] and r[0].probability > 0.5


def test_los_errores_no_enseñan_el_valor():
    for leer, texto in (
        (lectura.binaria, 'FINAL: {"probability": 777}'),
        (lambda t: lectura.opciones(t, ["A", "B"]), 'FINAL: {"A": 777, "B": 1}'),
        (lectura.percentiles, 'FINAL: {"5": 777}'),
    ):
        with pytest.raises(RespuestaIlegible) as e:
            leer(texto)
        assert "777" not in str(e.value)


def test_respuesta_cortada_vacia_o_rara_cambia_de_modelo(monkeypatch):
    class NoJson(Resp):
        def json(self):
            raise ValueError("no es JSON")

    cortada = ok('FINAL: {"probability": 0}')
    cortada._datos["candidates"][0]["finishReason"] = "MAX_TOKENS"
    fallo = {"gemini-helium": cortada, "gemini-4-hydrogen": ok(""), "gemini-3.8-flash": NoJson(),
             "gemini-3.6-flash": Resp(429, {"error": {"details": None}})}
    g, pedidos, _ = gemini_con(monkeypatch, lambda m, n: fallo.get(m) or ok("si"))
    assert g.preguntar("t", ("gemini-helium",)) == ("si", "gemini-3.5-flash-lite")
    assert pedidos[:3] == ["gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash"]


def test_un_modelo_prohibido_no_es_una_clave_mala(monkeypatch):
    g, _, _ = gemini_con(monkeypatch, lambda m, n: Resp(403) if m == "gemini-helium" else ok("si"))
    assert g.preguntar("t", ("gemini-helium",)) == ("si", "gemini-4-hydrogen")
    assert g.clave_rechazada == ""


def test_un_modelo_colgado_descansa_mas_que_el_plazo():
    assert modelos.DESCANSO_LENTO > 4 * modelos.Gemini("clave")._plazo


def test_noticias_reintenta_un_corte_de_red(monkeypatch):
    veces = []

    def pedir(metodo, url, headers, **kw):
        veces.append(url)
        if len(veces) == 1:
            raise requests.ConnectionError
        return Resp(datos={"results": []})

    monkeypatch.setattr(noticias.requests, "request", pedir)
    assert noticias.Buscador(dormir=lambda s: None).buscar("a") == [] and len(veces) == 2


def test_si_el_modelo_se_corrige_no_vale_lo_anterior():
    with pytest.raises(RespuestaIlegible):
        lectura.binaria('FINAL: {"probability": 50}\nWait, I change my mind.\nFINAL: 90%')


def test_429_sin_detalle_y_modelos_que_no_sirven(monkeypatch):
    raro = Resp(429, {"error": {"details": [{"violations": None, "retryDelay": "1s"}]}})
    g, _, _ = gemini_con(monkeypatch, lambda m, n: raro if n == 1 else Resp(400))
    with pytest.raises(modelos.SinCupo):
        g.preguntar("t", ("gemini-helium",))
    assert g.no_sirven == set(modelos.MODELOS_GRATIS)
