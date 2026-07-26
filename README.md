# 🤖 Data Extraction Agent

An AI-powered data extraction system built with **LangGraph**, **FastAPI**, and **MongoDB**. It accepts unstructured text or PDF documents and extracts structured data using the **Llama 3.3 70B** model hosted on NVIDIA's API.

---

## 🏗️ Architecture

```
Text / PDF Input
      ↓
POST /extract  (FastAPI)
      ↓
 LangGraph Pipeline
      ├── Planner Node      → analyzes input, builds extraction strategy
      ├── Extractor Node    → calls Llama 3.3 70B via NVIDIA API
      ├── Validator Node    → validates output against Pydantic schema
      ├── Storage Node      → saves result to MongoDB
      └── Error Handler     → retries up to 3 times on failure
      ↓
MongoDB (stores all extraction results)
```

---

## ✨ Features

- 📄 Accepts **plain text** or **PDF** uploads
- 🧠 Uses **Llama 3.3 70B** (via NVIDIA API) for intelligent extraction
- 🔁 **Automatic retry** mechanism (up to 3 retries on failure)
- ✅ **Pydantic schema validation** on every extraction
- 💾 Stores results in **MongoDB**
- 📊 Built-in **evaluation pipeline** with field accuracy, exact match, and LLM-as-judge metrics
- 📖 **Few-shot prompting** for improved extraction accuracy

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| AI Agent | LangGraph |
| LLM | Llama 3.3 70B (NVIDIA API) |
| Backend | FastAPI + Uvicorn |
| Validation | Pydantic |
| Database | MongoDB |
| PDF Parsing | PyPDF |

---

## 📁 Project Structure

```
project/
├── api.py              # FastAPI endpoints (extract, records, eval)
├── graph.py            # LangGraph pipeline assembly
├── nodes.py            # Planner, extractor, validator, storage, error handler nodes
├── state.py            # Shared AgentState definition
├── llm.py              # NVIDIA API + few-shot prompt setup
├── validate.py         # Pydantic schema models
├── metrics.py          # Field accuracy and exact match functions
├── evaluate.py         # Full evaluation pipeline
├── fewshot_examples.json   # Few-shot examples for LLM
├── eval_dataset.json       # Ground truth test dataset
└── requirements.txt
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.12+
- MongoDB Community Server
- NVIDIA API Key → https://build.nvidia.com

### 1. Clone the repository
```bash
git clone https://github.com/Sundhar-Raj/agent-api.git
cd agent-api/project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Create a `.env` file in the `project/` folder:
```
NVIDIA_API_KEY=your_nvidia_api_key_here
MONGO_URL=mongodb://127.0.0.1:27017
```

### 4. Start MongoDB
```bash
mongod
```

### 5. Start the backend
```bash
uvicorn api:app --reload --port 8000
```

Backend will be live at **http://localhost:8000**

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/extract` | Extract data from text or PDF |
| `GET` | `/records` | List all saved extractions |
| `GET` | `/records/{id}` | Get a specific extraction by ID |
| `DELETE` | `/records/{id}` | Delete a specific extraction |
| `GET` | `/eval` | Run evaluation and return metrics |

### Example Request
```bash
curl -X POST "http://localhost:8000/extract" \
  -H "Content-Type: application/json" \
  -d '{"text": "Dear John, Please find the invoice for January attached."}'
```

### Example Response
```json
{
  "basic_info": {
    "sender": "Accounts Team",
    "recipient": "John",
    "date": "2024-01-01"
  },
  "classification": {
    "category": "invoice",
    "priority": "normal"
  },
  "content": {
    "summary": "Invoice for January",
    "key_points": ["Invoice attached", "Monthly billing"]
  }
}
```

---

## 📊 Evaluation Metrics

The system uses three metrics to measure extraction accuracy:

- **Field Accuracy** — Percentage of individual fields correctly extracted
- **Exact Match** — Whether the full extracted structure matches expected output perfectly
- **LLM-as-Judge (0–10)** — LLM scores the extraction quality semantically

Run evaluation:
```bash
GET http://localhost:8000/eval
```

---

## 🔄 Retry Flow

```
Extraction attempt
      ↓
Pydantic validation
      ↓
   Failed? ──→ Retry (max 3 attempts)
      ↓
  Success? ──→ Save to MongoDB
```

---

## 🚀 Deployment

This project is containerized with Docker. See `Dockerfile.backend` and `docker-compose.yml` for deployment configuration.

---

## 📝 Environment Variables

| Variable | Description |
|----------|-------------|
| `NVIDIA_API_KEY` | Your NVIDIA API key for Llama 3.3 70B access |
| `MONGO_URL` | MongoDB connection string |

---

## ⚠️ Known Limitations & Planned Improvements

- No timeout handling on NVIDIA API calls (planned: exponential backoff)
- Evaluation relies on static test dataset (planned: human feedback loop)
- No authentication on API endpoints (planned: API key middleware)
- LLM message history is not isolated per request (planned: per-request history)
