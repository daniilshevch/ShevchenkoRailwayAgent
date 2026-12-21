"""Хто користувач: id з JWT, виданого .NET бекендом (аналог AddJwtBearer у .NET).

Агент перевіряє підпис тим самим ключем, що й бекенд, плюс видавця, аудиторію
і термін дії. Звертатися до бекенду «хто це?» на кожне повідомлення не потрібно.
"""

import jwt

from railway_agent.config import Settings

# .NET кладе ClaimTypes.NameIdentifier у JWT повною назвою; "nameid" і "sub" — на випадок,
# якщо бекенд перейде на стандартне коротке відображення claim'ів
USER_ID_CLAIMS = (
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/nameidentifier",
    "nameid",
    "sub",
)


class InvalidTokenError(Exception):
    """Токен є, але не наш, прострочений або без id користувача."""


def user_id_from_token(token: str | None, settings: Settings) -> int | None:
    """id користувача з токена; None — анонім (немає токена або перевірку не налаштовано)."""
    if token is None or settings.jwt_secret_key is None:
        return None
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=["HS256"],  # лише очікуваний алгоритм: без підміни на "none" тощо
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={"require": ["exp", "iss", "aud"]},
        )
    except jwt.PyJWTError as error:
        raise InvalidTokenError(str(error)) from error
    for claim in USER_ID_CLAIMS:
        value = claims.get(claim)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError) as error:
                raise InvalidTokenError(f"id користувача не число: {claim}") from error
    raise InvalidTokenError("у токені немає id користувача")
