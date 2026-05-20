from __future__ import annotations

from fastapi import FastAPI

from server.api.routes import router


app = FastAPI(title="AI SQL Chatbot API")
app.include_router(router)
