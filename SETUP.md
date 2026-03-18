# SETUP.md — Step-by-Step Installation & Run Guide

## Prerequisites
- Python 3.11+
- ~4 GB free disk space (for Ollama model)
- Internet connection for first-time setup

---

## 1. Unzip and enter the project

```bash
unzip crop_ai_system_v2.zip
cd crop_ai_system
```

---

## 2. Create and activate virtual environment

```bash
# Create
python -m venv venv

# Activate — Linux / macOS
source venv/bin/activate

# Activate — Windows
venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

---

## 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

For audio input support (optional):
```bash
pip install faster-whisper
```

---

## 4. Add the crop dataset

Place `Crop_recommendation.csv` in the `data/` folder.
Required columns: `N, P, K, temperature, humidity, ph, rainfall, label`

Download from Kaggle: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

> If no file is present, the training script synthesises a realistic dataset automatically.

---

## 5. Train the ML model

```bash
python -m training.train_model
```

This saves three files to `models/`:
- `xgb_model.pkl`
- `scaler.pkl`
- `label_encoder.pkl`

---

## 6. Install and start Ollama (for AI Advisor)

### Install Ollama

```bash
# Linux / macOS
curl -fsSL https://ollama.com/install.sh | sh

# Windows — download installer from:
# https://ollama.com/download
```

### Start Ollama server

```bash
ollama serve
```

Keep this terminal open.

### Pull the llama3.2 model (~2 GB, one-time)

```bash
ollama pull llama3.2
```

### Verify it works

```bash
ollama run llama3.2 "Say hello in one sentence."
```

---

## 7. Start the FastAPI backend

Open a **new terminal**, activate venv, then:

```bash
python -m backend.main
```

API docs available at: http://localhost:8000/docs

---

## 8. Start the Streamlit frontend

Open a **third terminal**, activate venv, then:

```bash
streamlit run frontend/app.py
```

Dashboard opens at: http://localhost:8501

---

## 9. Using the AI Advisor Tab

1. Click the **🤖 AI Advisor** tab in the dashboard
2. Select your **Response Language** (English / Bengali / Hindi)
3. Choose input mode:
   - **Text**: Type your question in the chat box
   - **Audio**: Upload a voice recording (wav/mp3/m4a/ogg)
4. Ask questions like:
   - *"What crops should I grow in Mumbai this week based on weather?"*
   - *"Which crops have rising market demand?"*
   - *"How much nitrogen does rice need?"*
   - *"What is the MSP for chickpea?"*

### Upload your own documents
Use the **📄 Add Your Own Document** expander to upload `.txt` or `.md` files.
The AI will use them to answer your questions during this session.

---

## Running tests

```bash
pytest tests/ -v
```

---

## Project structure summary

```
crop_ai_system/
├── backend/          FastAPI yield prediction + optimization API
├── training/         XGBoost training pipeline + feature engineering
├── frontend/         Streamlit dashboard (4 tabs)
├── agent/
│   ├── agent_core.py     Intent detection, tool orchestration, Ollama LLM
│   ├── tools/
│   │   ├── weather_tool.py   Open-Meteo live forecast (free API)
│   │   ├── market_tool.py    MSP prices + demand intelligence
│   │   └── audio_tool.py     Whisper audio transcription
│   └── rag/
│       └── retriever.py      TF-IDF retrieval over knowledge base
├── knowledge_base/   3 document files (crop guide, soil, govt advisory)
├── models/           Trained model artifacts (generated after training)
├── data/             Crop dataset CSV
├── utils/            Config, paths, pricing helpers
└── tests/            pytest suites for ML pipeline + agent
```

---

## Ports used

| Service | Port |
|---|---|
| Ollama LLM server | 11434 |
| FastAPI backend | 8000 |
| Streamlit frontend | 8501 |

---

## Troubleshooting

**"Cannot reach backend"**
→ Make sure `python -m backend.main` is running in a separate terminal.

**"Ollama is not running"**
→ Run `ollama serve` in a separate terminal, then refresh the page.

**"Model not found"**
→ Run `ollama pull llama3.2` to download the model first.

**Audio transcription says "unavailable"**
→ Run `pip install faster-whisper` in your virtual environment.

**Slow responses from AI Advisor**
→ llama3.2 (3B) runs on CPU. Responses typically take 15–60 seconds without a GPU.
   For faster responses with GPU: `ollama pull llama3.2` automatically uses CUDA if available.
