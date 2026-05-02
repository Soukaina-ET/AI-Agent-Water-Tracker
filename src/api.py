from fastapi import FastAPI
from pydantic import BaseModel
from src.agent import WaterIntakeAgent
from src.database import get_intake_history, get_today_intake_summary, log_intake
from src.logger import log_message

app = FastAPI(title="AI Water Tracker API", version="1.0.0")
agent = WaterIntakeAgent()

class WaterIntakeRequest(BaseModel):
    user_id: str
    intake_ml: int

@app.get("/")
async def root():
    return {"message": "AI Water Tracker API - LangChain + Hugging Face", "status": "running"}

@app.post("/log-intake")
async def log_water_intake(request: WaterIntakeRequest):
    log_intake(request.user_id, request.intake_ml)
    today_summary = get_today_intake_summary(request.user_id)
    analysis = agent.analyze_intake(
        latest_intake_ml=request.intake_ml,
        total_today_ml=today_summary["total_ml"],
        goal_ml=2000,
        entry_count=today_summary["entry_count"],
        last_logged_at=today_summary["last_logged_at"],
    )
    log_message(f"User {request.user_id} logged {request.intake_ml}ml")
    return {"message": "Success", "analysis": analysis, "today_summary": today_summary}

@app.get("/history/{user_id}")
async def get_history(user_id: str):
    history = get_intake_history(user_id)
    return {"user_id": user_id, "history": history}
