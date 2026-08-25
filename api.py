"""
REST API Backend for Scam & Cyber Harassment Detection.
Exports top-level `app` and `handler` variables for WSGI/ASGI serverless platforms (Vercel, AWS Lambda, FastAPI).
"""

import os
import sys
from detector import detect
from url_analyzer import analyze_url

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

try:
    from fastapi import FastAPI
    from pydantic import BaseModel

    class MessagePayload(BaseModel):
        text: str

    class URLPayload(BaseModel):
        url: str

    app = FastAPI(
        title="Scam & Cyber Harassment Detection API",
        description="Machine Learning and NLP detection service for cyber threats",
        version="2.0.0"
    )

    @app.get("/")
    def root():
        return {
            "status": "active",
            "service": "Scam & Cyber Harassment Detection API",
            "endpoints": ["/api/detect", "/api/analyze-url"]
        }

    @app.post("/api/detect")
    def detect_endpoint(payload: MessagePayload):
        return detect(payload.text)

    @app.post("/api/analyze-url")
    def url_endpoint(payload: URLPayload):
        return analyze_url(payload.url)

    # Export handler for Vercel / serverless runtime
    handler = app

except ImportError:
    # Lightweight WSGI fallback if fastapi is not installed
    def app(environ, start_response):
        status = '200 OK'
        headers = [('Content-type', 'application/json; charset=utf-8')]
        start_response(status, headers)
        return [b'{"status": "active", "service": "Scam & Cyber Harassment Detection API"}']

    handler = app
    application = app
