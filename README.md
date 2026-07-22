# AthleteIQ AI – Intelligent Athlete Performance Analysis Assistant

A multi-agent AI web application powered by **IBM watsonx.ai Granite Models**.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure credentials
copy .env.example .env
# Edit .env and add your IBM watsonx.ai API key and project ID

# 3. Run
python app.py

# 4. Open browser
# http://localhost:5000
```

## Architecture

| Agent | Route | Description |
|-------|-------|-------------|
| Athlete Data Retrieval | `/athlete-data` | RAG-powered athlete profile search |
| Performance Analysis  | `/performance`  | Trend analysis, performance scores |
| Training Advisor      | `/training`     | Personalised weekly training plans |
| Coaching Insights     | `/coaching`     | Executive coaching reports |

## Environment Variables

| Variable | Description |
|----------|-------------|
| `WATSONX_API_KEY` | IBM Cloud API key |
| `WATSONX_PROJECT_ID` | watsonx.ai project ID |
| `WATSONX_URL` | Regional endpoint (default: `https://us-south.ml.cloud.ibm.com`) |

## Technology Stack
- Python 3.x + Flask
- IBM watsonx.ai (`ibm/granite-13b-instruct-v2`)
- Bootstrap 5 + Bootstrap Icons
- Jinja2 (DictLoader template rendering)
- RAG (Retrieval-Augmented Generation)
