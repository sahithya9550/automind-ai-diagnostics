<div align="center">

# AutoMind

**Explore vehicle telemetry and detect anomalies with Isolation Forest.**

<img alt="Python" src="https://img.shields.io/badge/Python-1d4ed8">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-0f766e">
<img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-334155">
<img alt="Plotly" src="https://img.shields.io/badge/Plotly-5b21b6">

[Open live demo](https://sahithya-automind.onrender.com/) · [Try the workflow](#try-the-workflow) · [Architecture](#architecture) · [Quick start](#quick-start)

</div>

![AutoMind dashboard showing synthetic vehicle telemetry and anomaly results](docs/demo.webp)

## Try the workflow

Open **Review and export flagged readings** to inspect ranked anomaly events or save the sensor readings and scores as a CSV. Threshold alerts use the latest reading, while Isolation Forest runs on the most recent analysis window.

1. Open the demo and select a simulated vehicle.
2. Compare a run with fault injection to a run without it.
3. Inspect recent readings, temperature and battery charts, and the anomaly summary.

The hosted demo runs the simulator and detector on synthetic data. The local app can also open an optional GPT-4o diagnostic chat.

## Architecture

```mermaid
flowchart TD
    A["Choose vehicle and fault settings"] --> B["Generate synthetic OBD-II data"]
    B --> C["Detect anomalies with Isolation Forest"]
    C --> D["Inspect dashboard and alerts"]
    C --> E["Optional local GPT-4o chat"]
```

## Quick start

From a checkout of this repository, run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'langchain>=0.3,<1'
streamlit run backend/app.py
```

Set `OPENAI_API_KEY` in your shell or `backend/.env` only if you want to enable local chat. The simulated output is intended for exploring model behavior.

## Project structure

| Path | Purpose |
| --- | --- |
| [backend/telemetry_simulator.py](backend/telemetry_simulator.py) | Synthetic telemetry and fault injection |
| [backend/anomaly_detector.py](backend/anomaly_detector.py) | Isolation Forest and anomaly summaries |
| [backend/app.py](backend/app.py) | Interactive dashboard |
| [backend/diagnostic_agent.py](backend/diagnostic_agent.py) | Optional model-backed diagnostic chat |
