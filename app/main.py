from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(
    title="Vodafone Retention Engine",
    description="AI-powered churn prediction + GenAI retention system",
    version="1.0.0"
)

app.include_router(router)


@app.get("/")
def health_check():
    return {"status": "Retention Engine is running"}