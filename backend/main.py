from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio
import random

app = FastAPI(title="Deep RL EV Charging API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SimulationParams(BaseModel):
    num_agents: int = 5
    episodes: int = 100
    arrival_hr: int | None = None
    departure_hr: int | None = None

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Deep RL EV Charging Backend is running."}

@app.post("/simulate")
async def run_simulation(params: SimulationParams):
    from rl.federated import simulate_federated_learning
    # Run the simulation asynchronously
    results = simulate_federated_learning(
        params.num_agents, 
        params.episodes,
        params.arrival_hr,
        params.departure_hr
    )
    return {"status": "success", "results": results}
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
