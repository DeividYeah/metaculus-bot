"""Recorrido entero contra un Metaculus de mentira que corre en este ordenador."""
import asyncio
import json
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from forecasting_tools import BinaryQuestion

import main
from metaculus_bot.bot import BUENOS, MARGEN, BotGratis, Memoria, _cierra_en
from metaculus_bot.lectura import PERCENTILES
from metaculus_bot.metaculus import Cliente
from metaculus_bot.modelos import MODELOS_GRATIS, ErrorDeClave, SinCupo
from metaculus_bot.revision import revisar


def post(i, tipo, **extra):
    pregunta = {
        "id": 1000 + i, "type": tipo, "status": "open", "title": f"Pregunta {i}", "description": "fondo",
        "resolution_criteria": "criterio", "fine_print": "", "unit": "", "my_forecasts": {"history": []},
        "scheduled_close_time": "2027-01-05T00:00:00Z", "scheduled_resolve_time": "2027-01-10T00:00:00Z",
        "open_time": "2027-01-04T00:00:00Z", "aggregations": {}, "options": None, "group_variable": "", **extra,
    }
    return {"id": i, "title": pregunta["title"], "published_at": "2027-01-04T00:00:00Z", "question": pregunta,
            "projects": {"default_project": {"id": 1, "visibility": "normal"}, "tournament": [{"slug": "minibench"}]}}


HECHO = {"history": [{"forecast_values": [0.5, 0.5], "start_time": 1.0, "end_time": None}]}


def escala(lo, hi, cero=None, n=200):
    return {"scaling": {"range_min": lo, "range_max": hi, "nominal_min": None, "nominal_max": None,
                        "zero_point": cero, "inbound_outcome_count": n, "continuous_range": None},
            "open_lower_bound": True, "open_upper_bound": False, "inbound_outcome_count": n}


@pytest.fixture
def metaculus():
    posts = [
        post(1, "binary"),
        post(2, "multiple_choice", options=["Rojo", "Azul, claro", "Otro"]),
        post(3, "numeric", **escala(0.0, 100.0)),
        post(4, "date", **escala(1798761600.0, 1830297600.0)),
        post(5, "binary", my_forecasts=HECHO),
    ]
    cerrada = post(6, "binary", resolution="yes", my_forecasts={"score_data": {"spot_peer_score": 31.0}})
    enviado = {"pronosticos": {}, "comentarios": {}, "comentario_roto": False, "por_pagina": Cliente.MAX_QUESTIONS_FROM_QUESTION_API_PER_REQUEST, "posts": posts}

    class Servidor(BaseHTTPRequestHandler):
        def _responder(self, datos):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(datos).encode())

        def do_GET(self):
            assert self.headers["Authorization"] == "Token t"
            salto = int(parse_qs(urlparse(self.path).query).get("offset", ["0"])[0])
            ruta = self.path.split("?")[0]
            if ruta.endswith("/users/me"):
                self._responder({"id": 7})
            elif "/leaderboards/" in ruta:
                self._responder({"entries": [{"user": {"id": 7}, "rank": 3, "score": 12.5}, {"user": None}]})
            elif "/comments/" in ruta:
                self._responder({"results": [{"text": "Model: gemini-3.8-flash"}]})
            elif ruta.endswith("/posts/6/"):
                self._responder(cerrada)
            else:
                self._responder({"results": posts[salto:salto + enviado["por_pagina"]]})

        def do_POST(self):
            datos = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/forecast/"):
                enviado["pronosticos"][datos[0]["question"]] = datos[0]
                for p in posts:  # Metaculus recuerda lo contestado
                    if p["question"]["id"] == datos[0]["question"]:
                        p["question"]["my_forecasts"] = HECHO
            elif enviado["comentario_roto"]:
                self.send_response(400)
                self.end_headers()
                return
            else:
                enviado["comentarios"][datos["on_post"]] = datos
            self._responder({})

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), Servidor)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    cliente = Cliente(
        f"http://127.0.0.1:{s.server_port}/api", token="t",
        sleep_seconds_between_requests=0, sleep_jitter_seconds=0,
    )
    yield cliente, enviado
    s.shutdown()


class GeminiFalso:
    """Contesta según lo que pide el texto. La primera respuesta binaria es ilegible a propósito."""

    def __init__(self):
        self.probabilidades = iter([None, 10, 30, 90])
        self.cerrojo = threading.Lock()
        self.sin_cupo = False

    def preguntar(self, texto, preferidos, admitidos=MODELOS_GRATIS):
        if self.sin_cupo:
            raise SinCupo("todo agotado")
        if "search queries" in texto:
            return "- una\n- dos\n- tres", preferidos[0]
        if '"probability"' in texto:
            with self.cerrojo:
                p = next(self.probabilidades)
            return ("no sé" if p is None else f'FINAL: {{"probability": {p}}}'), preferidos[0]
        if "Rojo" in texto:
            return 'FINAL: {"Rojo": 70, "Azul, claro": 30, "Otro": 0}', preferidos[0]
        if "YYYY" in texto:
            dias = {str(p): f"2027-0{i + 1}-01" for i, p in enumerate(PERCENTILES)}
            return "FINAL: " + json.dumps(dias), preferidos[0]
        return "FINAL: " + json.dumps({str(p): p for p in PERCENTILES}), preferidos[0]


class BuscadorFalso:
    def __init__(self, texto="# Titular\nnoticia"):
        self.texto = texto

    def informe(self, consultas):
        self.consultas = consultas
        return self.texto


def test_contesta_todo_una_vez(metaculus):
    cliente, enviado = metaculus
    pendientes = {}
    gemini, buscador = GeminiFalso(), BuscadorFalso()
    # Dos vueltas con bots nuevos, como en main: la segunda no debe repetir nada.
    for esperadas in (4, 0):
        bot = BotGratis(gemini, buscador, publish_reports_to_metaculus=True, metaculus_client=cliente)
        assert main.vuelta(bot, cliente, "minibench", pendientes) == esperadas
    assert pendientes == {}
    assert buscador.consultas == ["una", "dos", "tres"]

    p = enviado["pronosticos"]
    assert set(p) == {1001, 1002, 1003, 1004}  # la 5 ya estaba contestada
    assert p[1001]["probability_yes"] == pytest.approx(0.30)  # mediana
    assert sum(p[1002]["probability_yes_per_category"].values()) == pytest.approx(1)
    for q in (1003, 1004):
        cdf = p[q]["continuous_cdf"]
        assert len(cdf) == 201 and cdf[-1] == pytest.approx(1) and cdf == sorted(cdf)
    assert 0.4 < p[1003]["continuous_cdf"][100] < 0.6

    assert set(enviado["comentarios"]) == {1, 2, 3, 4}
    assert all(c["is_private"] and "Model: gemini-" in c["text"] for c in enviado["comentarios"].values())


def test_ensayo_no_envia(metaculus):
    cliente, enviado = metaculus
    bot = BotGratis(GeminiFalso(), BuscadorFalso(""), False, publish_reports_to_metaculus=False, metaculus_client=cliente)
    assert main.vuelta(bot, cliente, "minibench", {}) == 4
    assert enviado["pronosticos"] == enviado["comentarios"] == {}
    assert bot.sin_noticias == 4


def test_sin_cupo_no_envia_y_queda_anotado(metaculus):
    cliente, enviado = metaculus
    gemini, pendientes = GeminiFalso(), {}
    gemini.sin_cupo = True
    bot = BotGratis(gemini, BuscadorFalso(), publish_reports_to_metaculus=True, metaculus_client=cliente)
    assert main.vuelta(bot, cliente, "minibench", pendientes) == 0
    assert len(pendientes) == 4
    assert enviado["pronosticos"] == {}


def test_solo_acepta_ligeros_cerca_del_cierre():
    ahora = datetime.now(UTC)
    q = BinaryQuestion(question_text="x", close_time=ahora + timedelta(hours=2))
    assert not _cierra_en(q, MARGEN)
    q.close_time = ahora + timedelta(minutes=30)
    assert _cierra_en(q, MARGEN)


def test_estado(metaculus, capsys):
    main.estado(metaculus[0], "minibench")
    salida = capsys.readouterr().out
    assert "5 preguntas leídas, 1 contestadas" in salida and "cierra 05/01 00:00" in salida


def test_reintento_aprovecha_lo_conseguido(metaculus):
    cliente, enviado = metaculus
    memoria, pedidos = Memoria(), []

    class SoloUna(GeminiFalso):
        """Contesta un pronóstico y se queda sin cupo hasta que se le repone."""
        cupo = 1

        def preguntar(self, texto, preferidos, admitidos=MODELOS_GRATIS):
            if "search queries" in texto:
                pedidos.append("noticias")
                return "una", preferidos[0]
            if self.cupo == 0:
                raise SinCupo("agotado")
            self.cupo -= 1
            pedidos.append("pronostico")
            return 'FINAL: {"probability": 40}', preferidos[0]

    gemini = SoloUna()
    pregunta = next(q for q in cliente.preguntas("x", abiertas=True) if q.id_of_question == 1001)
    for cupo in (1, 2):
        gemini.cupo = cupo
        bot = BotGratis(gemini, BuscadorFalso(), True, memoria, publish_reports_to_metaculus=True,
                        metaculus_client=cliente)
        asyncio.run(bot.forecast_questions([pregunta], return_exceptions=True))
        assert bool(enviado["pronosticos"]) == (cupo == 2)
    assert pedidos == ["noticias"] + ["pronostico"] * 3
    assert memoria.pronosticos == {} and memoria.noticias == {}


def test_revision_lee_notas_y_puesto(metaculus):
    cliente, _ = metaculus
    contestada = next(q for q in cliente.preguntas("x") if q.already_forecasted)
    abierta = contestada.model_copy(update={"close_time": datetime.now(UTC) + timedelta(hours=1)})
    cerrada = contestada.model_copy(update={
        "id_of_post": 6, "id_of_question": 1006, "close_time": datetime.now(UTC) - timedelta(hours=1)})
    texto = revisar(cliente, [abierta, cerrada])
    assert "puesto 3, 12.5 puntos, 2 participantes" in texto
    assert "Contestadas y cerradas: 1. Todas: 1 con nota, +31.0" in texto
    assert "+31.0 binary, salió yes, buenos" in texto


def poner_cierre(enviado, cuando, solo=(1,)):
    enviado["posts"][:] = [p for p in enviado["posts"] if p["id"] in solo]
    for p in enviado["posts"]:
        p["question"]["scheduled_close_time"] = p["scheduled_close_time"] = cuando.isoformat()


def hacer_bot(gemini, buscador, memoria, cliente):
    return BotGratis(gemini, buscador, True, memoria, publish_reports_to_metaculus=True, metaculus_client=cliente)


def test_sin_noticias_espera_si_hay_tiempo(metaculus):
    cliente, enviado = metaculus
    gemini, memoria = GeminiFalso(), Memoria()
    poner_cierre(enviado, datetime.now(UTC) + timedelta(hours=5))
    for texto, contestadas in (("", 0), ("noticia", 1)):  # la fuente vuelve en la segunda vuelta
        bot = hacer_bot(gemini, BuscadorFalso(texto), memoria, cliente)
        assert main.vuelta(bot, cliente, "minibench", {}) == contestadas
        assert bot.sin_noticias == 0


def test_cerca_del_cierre_vale_un_pronostico(metaculus):
    cliente, enviado = metaculus

    class Uno(GeminiFalso):
        cupo = 1

        def preguntar(self, texto, preferidos, admitidos=MODELOS_GRATIS):
            if "search queries" not in texto:
                if self.cupo == 0:
                    raise SinCupo("agotado")
                self.cupo -= 1
                return 'FINAL: {"probability": 40}', preferidos[0]
            return "una", preferidos[0]

    gemini, memoria = Uno(), Memoria()
    for minutos, contestadas in ((60, 0), (20, 1)):  # el pronóstico de la primera vuelta se aprovecha
        poner_cierre(enviado, datetime.now(UTC) + timedelta(minutes=minutos))
        assert main.vuelta(hacer_bot(gemini, BuscadorFalso(), memoria, cliente), cliente, "x", {}) == contestadas
    assert enviado["pronosticos"][1001]["probability_yes"] == pytest.approx(0.4)


def test_pregunta_ilegible_no_se_come_el_cupo_bueno(metaculus):
    cliente, enviado = metaculus
    poner_cierre(enviado, datetime.now(UTC) + timedelta(hours=40))
    memoria, buenas, todas = Memoria(), [], []

    class Mudo(GeminiFalso):
        def preguntar(self, texto, preferidos, admitidos=MODELOS_GRATIS):
            if "search queries" in texto:
                return "una", preferidos[0]
            todas.append(1)
            if "lite" not in preferidos[0]:
                buenas.append(1)
            return "no sé", preferidos[0]

    for _ in range(30):
        main.vuelta(hacer_bot(Mudo(), BuscadorFalso(), memoria, cliente), cliente, "x", {})
    assert len(buenas) <= 6 and len(todas) <= 13


def test_lee_todas_las_paginas_y_avisa_de_las_ilegibles(metaculus, monkeypatch):
    cliente, enviado = metaculus
    enviado["por_pagina"] = 2
    monkeypatch.setattr(Cliente, "MAX_QUESTIONS_FROM_QUESTION_API_PER_REQUEST", 2)
    enviado["posts"].append(post(9, "tipo nuevo"))
    enviado["posts"].append(post(10, "binary"))
    assert {q.id_of_post for q in cliente.preguntas("x")} == {1, 2, 3, 4, 5, 10}
    assert cliente.ilegibles == set()  # en el listado general no se avisa: puede ser una ya cerrada
    cliente.preguntas("x", abiertas=True)
    assert cliente.ilegibles == {9}


def test_comentario_que_falla_se_repite_sin_repetir_el_pronostico(metaculus, monkeypatch):
    cliente, enviado = metaculus
    monkeypatch.setattr("time.sleep", lambda s: None)
    poner_cierre(enviado, datetime.now(UTC) + timedelta(hours=5))
    enviado["comentario_roto"], pendientes, memoria = True, {}, Memoria()
    assert main.vuelta(hacer_bot(GeminiFalso(), BuscadorFalso(), memoria, cliente), cliente, "x", pendientes) == 1
    assert len(cliente.comentarios) == 1 and pendientes == {}
    enviado["comentario_roto"] = False
    assert main.vuelta(hacer_bot(GeminiFalso(), BuscadorFalso(), memoria, cliente), cliente, "x", pendientes) == 0
    assert cliente.comentarios == [] and "Model: " in enviado["comentarios"][1]["text"]


def correr_main(monkeypatch, cliente, gemini):
    monkeypatch.setattr(main, "Cliente", lambda: cliente)
    monkeypatch.setattr(main, "Gemini", lambda clave: gemini)
    monkeypatch.setattr(main, "Buscador", lambda clave: BuscadorFalso())
    monkeypatch.setattr(main.dotenv, "load_dotenv", lambda: None)
    monkeypatch.setenv("METACULUS_TOKEN", "t")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setattr("sys.argv", ["main.py"])
    return main.main()


def test_sale_en_rojo_si_se_pierde_una_entre_ejecuciones(metaculus, monkeypatch, capsys):
    cliente, enviado = metaculus
    gemini = GeminiFalso()
    gemini.olvidar_agotados, gemini.clave_rechazada, gemini.no_sirven = (lambda: None), "", set()
    poner_cierre(enviado, datetime.now(UTC) + timedelta(hours=5), solo=(2, 5))
    assert correr_main(monkeypatch, cliente, gemini) == 0
    perdida = post(1, "binary", scheduled_close_time=(datetime.now(UTC) - timedelta(minutes=10)).isoformat())
    enviado["posts"].append({**perdida, "scheduled_close_time": perdida["question"]["scheduled_close_time"]})
    monkeypatch.setattr(main, "vuelta", lambda *a: 0)  # ya cerrada: la vuelta no la ve
    assert correr_main(monkeypatch, cliente, gemini) == 1
    assert "PERDIDA" in capsys.readouterr().out


def test_sale_en_rojo_si_google_rechaza_la_clave(metaculus, monkeypatch, capsys):
    cliente, _ = metaculus

    class Rechaza(GeminiFalso):
        clave_rechazada, no_sirven = "", set()

        def olvidar_agotados(self):
            pass

        def preguntar(self, texto, preferidos, admitidos=MODELOS_GRATIS):
            self.clave_rechazada = "Google rechaza la clave (HTTP 403)"
            raise ErrorDeClave(self.clave_rechazada)

    assert correr_main(monkeypatch, cliente, Rechaza()) == 1
    assert "rechaza la clave" in capsys.readouterr().out


def test_comentarios_caidos_no_hacen_esperar(metaculus, monkeypatch):
    cliente, enviado = metaculus
    esperas = []
    monkeypatch.setattr("time.sleep", esperas.append)
    enviado["comentario_roto"] = True
    cliente.comentarios = [(i, "x") for i in range(20)]
    cliente.reintentar_comentarios()
    assert sum(esperas) < 5 and len(cliente.comentarios) == 20


def test_sale_en_rojo_si_ningun_modelo_bueno_sirve(metaculus, monkeypatch, capsys):
    cliente, enviado = metaculus
    gemini = GeminiFalso()
    gemini.olvidar_agotados, gemini.clave_rechazada, gemini.no_sirven = (lambda: None), "", set(BUENOS)
    poner_cierre(enviado, datetime.now(UTC) + timedelta(hours=5), solo=(5,))
    assert correr_main(monkeypatch, cliente, gemini) == 1
    assert "AVERÍA" in capsys.readouterr().out
