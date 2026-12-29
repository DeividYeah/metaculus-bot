from metaculus_bot.revision import MODELO, Respuesta, informe, resumen


def test_modelos_del_comentario():
    texto = "## R1\nModel: gemini-3.8-flash\n\nrazón\n*Model: gemini-3.5-flash-lite\n"
    assert MODELO.findall(texto) == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


def test_informe_separa_por_modelo_y_ordena_las_peores():
    rs = [
        Respuesta("a", "binary", "yes", 20.0, ["gemini-3.8-flash"]),
        Respuesta("b", "binary", "no", -40.0, ["gemini-3.5-flash-lite"]),
        Respuesta("c", "numeric", "5", 10.0, ["gemini-3.8-flash", "gemini-3.5-flash-lite"]),
        Respuesta("d", "numeric", None, None),
    ]
    texto = informe(rs)
    assert "Contestadas y cerradas: 4. Todas: 3 con nota, media -3.3" in texto
    assert "modelos pequeños: 1 contestadas, 1 con nota, -40.0" in texto
    assert "modelos sin dato: 1 contestadas, 0 con nota" in texto
    assert texto.split("Las peores:\n")[1].startswith("  -40.0 binary, salió no, pequeños: b")


def test_resumen_sin_notas():
    assert resumen([]) == "0 con nota"
