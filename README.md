# Deep Reinforcement Learning EV Charging Optimization

This application implements a complete Deep Reinforcement Learning (DRL) framework for Electric Vehicle charging, addressing continuous power control, safe battery constraints (CMDP), and Attention-Weighted Federated Learning (AW-FRL) as described in the case study.

## Architecture
- **Backend**: Python, FastAPI, PyTorch, Gymnasium. Runs the actual RL simulations and SAC agents.
- **Frontend**: Next.js, React, TailwindCSS, Spline3D, Recharts. Provides a stunning glassmorphism dashboard to visualize the training.

---

## How to Run the Application

You will need to run both the Backend (FastAPI) and the Frontend (Next.js) simultaneously in two different terminal windows.

### 1. Start the Backend (FastAPI + PyTorch)
Open a new terminal and run:
```bash
cd backend
python -m venv venv
.\venv\Scripts\activate   # For Windows
pip install -r requirements.txt
python -m uvicorn main:app --port 8080 --reload
```
*The backend should now be running at `http://localhost:8080`.*

### 2. Start the Frontend (Next.js + React)
Open a second terminal window and run:
```bash
cd frontend
npm install
npm run dev
```
*The frontend should now be running at `http://localhost:3001`.*

### 3. Use the Dashboard
Once both servers are running:
1. Open your web browser and navigate to **[http://localhost:3001](http://localhost:3001)**.
2. Click the **Initialize Simulation** button on the control panel.
3. Watch the Federated Learning convergence and the agent's continuous power/Soc graphs populate in real time!
