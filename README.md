# NER & Sentiment Analysis API

An NLP pipeline that combines **GLiNER, spaCy, regex-based fallbacks, and Gemma 3n** to detect named entities and analyze sentiment at both the sentence and text-chunk level. The pipeline is exposed through a **FastAPI** endpoint.

## Workflow

```text
Input Text
    ↓
Sentence & Chunk Detection
    ↓
GLiNER Entity Detection
    ↓
spaCy Fallback
    ↓
Regex Fallback
    ↓
Conflict Resolution & Deduplication
    ↓
Gemma 3n Sentiment Analysis
    ↓
Entity + Context + Sentiment
    ↓
Grouped JSON Response
Entity Detection

The pipeline identifies entities such as:

Person
Organization
Location
Event
Date
Product
Law
Money
Percentage
Time
Quantity
Language
Facility
Group

GLiNER is used as the primary NER model, with spaCy and regex-based detection as fallbacks.

Sentiment Analysis

Gemma 3n classifies text as:

Positive
Negative
Neutral
Mixed

For each entity, sentiment can be provided for both its containing sentence and text chunk, along with confidence scores.

API
POST /analyse

Analyzes input text for entities and sentiment.

Request:

{
  "text": "On 14 March 2024, the IMF revised its global growth forecast downward to 2.9 percent."
}

Response structure:

{
  "entities_by_label": {
    "organization": [],
    "date": [],
    "percent": []
  },
  "total_labels": 3,
  "total_entities": 3
}

Each detected entity includes its label, confidence, source, context, occurrence count, and sentiment information.

GET /health

Returns the service status, loaded models, and configured thresholds.

Tech Stack
Python
FastAPI
GLiNER
spaCy
Gemma 3n
PyTorch
Hugging Face Transformers
Uvicorn