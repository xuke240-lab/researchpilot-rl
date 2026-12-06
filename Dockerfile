FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
COPY pyproject.toml README.md ./
COPY src ./src
COPY mini_llm ./mini_llm
COPY researchpilot_rl ./researchpilot_rl
COPY competition ./competition
COPY experiments ./experiments
COPY teaching ./teaching
COPY demo ./demo
RUN pip install --no-cache-dir .
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "researchpilot_rl.server.app:configured_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
