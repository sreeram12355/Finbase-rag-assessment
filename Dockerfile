FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["sh","-c","gunicorn -b 0.0.0.0:${PORT:-8000} app:app"]
