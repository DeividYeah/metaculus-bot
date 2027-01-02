"""Cliente de Metaculus: el de la librería, sin perder nada en silencio."""
from __future__ import annotations

import asyncio
import logging

from forecasting_tools import ApiFilter, MetaculusClient, MetaculusQuestion

logger = logging.getLogger(__name__)

MUCHAS = 2000  # con un número, la librería recorre todas las páginas; sin él, solo la primera


class Cliente(MetaculusClient):
    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.ilegibles: set[int] = set()  # preguntas abiertas que la librería no sabe leer
        self._abiertas = False
        self.comentarios: list[tuple[int, str]] = []  # los que no entraron; el pronóstico sí

    def preguntas(self, torneo: int | str, abiertas: bool = False) -> list[MetaculusQuestion]:
        filtro = ApiFilter(allowed_tournaments=[torneo], group_question_mode="unpack_subquestions",
                           **({"allowed_statuses": ["open"]} if abiertas else {}))
        self._abiertas = abiertas
        return asyncio.run(self.get_questions_matching_filter(
            filtro, num_questions=MUCHAS, error_if_question_target_missed=False))

    def _post_json_to_questions_while_handling_groups(self, post: dict, modo) -> list[MetaculusQuestion]:
        try:
            return super()._post_json_to_questions_while_handling_groups(post, modo)
        except Exception:
            if self._abiertas:  # de una ya cerrada no hay nada que hacer: avisar cada vez sería ruido
                self.ilegibles.add(post["id"])
            raise  # la librería lo apunta en el registro y sigue con las demás

    def post_question_comment(self, post_id: int, comment_text: str, *a, **kw) -> None:
        """Si falla, el pronóstico ya está puesto: se guarda el comentario para la vuelta siguiente.

        Un solo intento (__wrapped__ se salta los de la librería, que esperan minutos): lo urgente es contestar.
        """
        try:
            MetaculusClient.post_question_comment.__wrapped__(self, post_id, comment_text, *a, **kw)
        except Exception as e:  # noqa: BLE001 - la librería lanza tipos muy distintos
            logger.warning("El comentario de %s no entra: %s", post_id, type(e).__name__)
            self.comentarios.append((post_id, comment_text))

    def reintentar_comentarios(self) -> None:
        faltan, self.comentarios = self.comentarios, []
        for i, (post_id, texto) in enumerate(faltan):
            self.post_question_comment(post_id, texto)
            if self.comentarios:  # sigue sin funcionar: los demás, otro rato
                self.comentarios += faltan[i + 1:]
                break
