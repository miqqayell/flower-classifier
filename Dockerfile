FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PORT=8080
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt
COPY src/flowers/__init__.py src/flowers/predict.py src/flowers/flower_web.py src/flowers/index.html src/flowers/
COPY serving serving
RUN useradd --create-home app
USER app
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn flowers.flower_web:app --app-dir src --host 0.0.0.0 --port $PORT"]
