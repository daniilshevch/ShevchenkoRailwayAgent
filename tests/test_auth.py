"""JWT від .NET бекенду -> id користувача (той самий формат claim'ів, що й у бекенді)."""

from datetime import UTC, datetime, timedelta

import jwt
import pytest

from railway_agent.auth import InvalidTokenError, user_id_from_token
from railway_agent.config import Settings

KEY = "test-secret-key-that-is-long-enough-for-hs256"
SETTINGS = Settings(jwt_secret_key=KEY)
NAME_ID = "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/nameidentifier"


def make_token(
    user_id: object = 42,
    *,
    key: str = KEY,
    audience: str = "RailwayAPI",
    issuer: str = "RailwayCore",
    expires_in: timedelta = timedelta(hours=1),
    claim: str = NAME_ID,
) -> str:
    """Як _GenerateJwtToken у .NET: id у claim NameIdentifier, HS256, iss/aud/exp."""
    payload = {
        claim: str(user_id),
        "iss": issuer,
        "aud": audience,
        "exp": datetime.now(UTC) + expires_in,
    }
    return jwt.encode(payload, key, algorithm="HS256")


def test_user_id_from_dotnet_token() -> None:
    assert user_id_from_token(make_token(42), SETTINGS) == 42


def test_no_token_or_no_key_means_anonymous() -> None:
    assert user_id_from_token(None, SETTINGS) is None
    assert user_id_from_token(make_token(42), Settings()) is None


@pytest.mark.parametrize(
    "token",
    [
        make_token(key="another-secret-key-that-is-long-enough-for-it"),
        make_token(audience="SomeoneElse"),
        make_token(issuer="SomeoneElse"),
        make_token(expires_in=timedelta(minutes=-5)),
        make_token(claim="unrelated"),
        make_token("not-a-number"),
        "not.a.jwt",
    ],
    ids=["key", "audience", "issuer", "expired", "no-id", "id-not-int", "garbage"],
)
def test_foreign_or_broken_token_is_rejected(token: str) -> None:
    with pytest.raises(InvalidTokenError):
        user_id_from_token(token, SETTINGS)


def test_unsigned_token_is_rejected() -> None:
    payload = {NAME_ID: "42", "iss": "RailwayCore", "aud": "RailwayAPI", "exp": 9999999999}
    unsigned = jwt.encode(payload, None, algorithm="none")
    with pytest.raises(InvalidTokenError):
        user_id_from_token(unsigned, SETTINGS)
