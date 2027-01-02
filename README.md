# metaculus-bot

Bot que responde solo a las preguntas de los torneos de bots de [Metaculus](https://www.metaculus.com/futureeval/participate/) (FutureEval), sin gastar nada.

## Cómo funciona

1. Pide a Metaculus las preguntas abiertas que aún no ha contestado.
2. Un modelo pequeño escribe tres búsquedas y [Keenable](https://docs.keenable.ai) trae las noticias. Si hay clave de AskNews, también las suyas.
3. Pide tres pronósticos a modelos de Gemini con nivel gratis y envía la mediana (en las de opciones, la media), con el razonamiento en un comentario privado.

Si a un modelo se le acaba el cupo, contesta el siguiente. Los modelos pequeños solo pronostican si falta poco para que cierre la pregunta; si no, el bot espera a que haya uno bueno libre. Si se acaban todos, o no hay noticias, el bot lo reintenta en la vuelta siguiente. Hacen falta dos pronósticos; en los últimos 45 minutos vale con uno. Una respuesta que no se entiende se descarta.

| Archivo | Qué hace |
|---|---|
| `main.py` | Vueltas por las preguntas abiertas y resumen |
| `src/metaculus_bot/bot.py` | Une noticias, pronósticos y mediana |
| `src/metaculus_bot/modelos.py` | Gemini: lista de modelos gratis y cupos |
| `src/metaculus_bot/noticias.py` | Búsqueda en Keenable y AskNews |
| `src/metaculus_bot/textos.py` | Lo que se les pide a los modelos |
| `src/metaculus_bot/lectura.py` | Lee la respuesta y descarta las que no cuadran |
| `src/metaculus_bot/curva.py` | Convierte los percentiles en la curva que pide Metaculus |
| `src/metaculus_bot/metaculus.py` | Cliente de Metaculus: todas las páginas y comentarios que fallan |
| `src/metaculus_bot/revision.py` | Notas de una ronda, por tipo y por modelo |

## Ponerlo en marcha

Secretos, en `Settings > Secrets and variables > Actions`: `METACULUS_TOKEN` y `GEMINI_API_KEY`. Opcionales: `KEENABLE_API_KEY` y `ASKNEWS_API_KEY`.

Cupo gratis medido entre el 2026-12-24 y el 28: 20 peticiones al día en cada uno de los cuatro modelos buenos (Helium, 4 Hydrogen, 3.8 Flash y 3.6 Flash). La clave de Gemini tiene que ser de un proyecto **sin facturación**: es lo que garantiza los 0 €.

En `Actions`, `prueba` contesta las preguntas de prueba (sin enviarlas, salvo que lo marques; gasta del mismo cupo) y `minibench` es el horario real; cada ejecución deja lanzada la siguiente y `vigilante` retoma la cadena si se rompe. Para pararlo, `Actions > minibench > ... > Disable workflow`. Si se pierde una pregunta, falla la clave o algo queda a medias, la ejecución sale en rojo y GitHub avisa por correo. `revision` enseña las notas y `estado`, cuántas preguntas lleva contestadas.

GitHub apaga los horarios de un repo público tras 60 días sin cambios; se vuelven a encender en `Actions`.

## En local

```bash
uv sync
cp .env.template .env      # y pon tus claves
uv run python main.py --torneo prueba --ensayo
uv run pytest -q
```

Parte de la [plantilla de Metaculus](https://github.com/Metaculus/metac-bot-template) (MIT) y usa su librería `forecasting-tools`.
