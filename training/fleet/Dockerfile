FROM python:3.12-slim
# The fleet coordinator: standard library only, so nothing to install.
WORKDIR /app
COPY server/ /app/
ENV FLEET_DATA=/data FLEET_PORT=8642 PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8642
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8642/api/state', timeout=4)"
CMD ["python", "app.py"]
