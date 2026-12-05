# syntax=docker/dockerfile:1
# Build context: корінь репозиторію ShevchenkoRailwayAgent

# ---------- build ----------
FROM python:3.12-slim AS build

# uv копіюємо з офіційного образу, версія та сама, що локально
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/uv

# UV_COMPILE_BYTECODE: компілювати .pyc одразу (швидший старт контейнера)
# UV_LINK_MODE=copy: кеш і .venv на різних шарах, жорсткі посилання неможливі
# UV_PYTHON_DOWNLOADS=0: використовувати Python з образу, нічого не завантажувати
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Спочатку лише опис залежностей, щоб шар з ними кешувався між збірками
# (аналог COPY *.csproj + dotnet restore)
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Потім код і встановлення самого пакета railway_agent у .venv
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---------- runtime ----------
FROM python:3.12-slim AS runtime

# Непривілейований користувач (аналог USER $APP_UID у бекенді)
RUN useradd --create-home --uid 1000 agent

WORKDIR /app
# У фінальний образ потрапляє лише готове .venv: без uv, вихідного коду і dev-залежностей
COPY --from=build --chown=agent:agent /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

EXPOSE 8000
USER agent

CMD ["uvicorn", "railway_agent.main:app", "--host", "0.0.0.0", "--port", "8000"]
