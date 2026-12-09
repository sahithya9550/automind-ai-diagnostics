# AutoMind

AutoMind is a vehicle telemetry simulation and anomaly-detection prototype. It generates synthetic OBD-II readings, highlights unusual behavior with Isolation Forest, and uses a Streamlit dashboard to show sensor trends and alerts. The diagnostic chat generates explanations from those simulated readings using GPT-4o.

![AutoMind dashboard with simulated telemetry](screenshots/dashboard_image.png)

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'langchain>=0.3,<1'
streamlit run backend/app.py
```

Set `OPENAI_API_KEY` in your shell or in `backend/.env` before launching the current dashboard. Select a simulated vehicle, enable fault injection, and load telemetry to see how anomaly detection behaves.

## Architecture

```mermaid
flowchart TD
    A["Simulated OBD-II readings"] --> B["Isolation Forest"]
    A --> C["Streamlit dashboard"]
    B --> C
    B --> D["GPT-4o diagnostic explanation"]
```
