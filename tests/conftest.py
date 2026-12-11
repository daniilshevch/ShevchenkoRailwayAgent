"""Спільне налаштування тестів (pytest підхоплює цей файл автоматично)."""

import os

# Антивірус (напр. AVG) на Windows задає SSLKEYLOGFILE = свій named pipe, щоб перехоплювати TLS.
# httpx (і TestClient Starlette, що на ньому побудований) передає цю змінну в OpenSSL,
# і процес Python падає з "OPENSSL_Uplink: no OPENSSL_Applink". Тестам вона не потрібна.
os.environ.pop("SSLKEYLOGFILE", None)
