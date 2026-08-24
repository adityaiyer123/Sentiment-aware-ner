
import re
import os
import json
import spacy
import torch
from gliner import GLiNER
from transformers import AutoProcessor, Gemma3nForConditionalGeneration
from huggingface_hub import login
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn


HF_TOKEN = os.getenv("HF_TOKEN", "")
if not HF_TOKEN:
    raise ValueError("Please set HF_TOKEN environment variable with a valid Hugging Face token.")

login(token=HF_TOKEN)


nlp = spacy.load("en_core_web_sm")   

GLINER_MODEL_NAME = os.getenv("GLINER_MODEL_NAME", "urchade/gliner_large-v2.1")
gliner_model = GLiNER.from_pretrained(GLINER_MODEL_NAME)
print("GLiNER loaded ✓")


GEMMA_MODEL_ID       = os.getenv("GEMMA_MODEL_ID", "google/gemma-3n-e2b-it")
GEMMA_DEVICE         = os.getenv("GEMMA_DEVICE", "cuda")
GEMMA_MAX_NEW_TOKENS = int(os.getenv("GEMMA_MAX_NEW_TOKENS", "80"))
GEMMA_TEMPERATURE    = float(os.getenv("GEMMA_TEMPERATURE", "0.1"))

gemma_model = Gemma3nForConditionalGeneration.from_pretrained(
    GEMMA_MODEL_ID,
    token=HF_TOKEN,
    device_map=GEMMA_DEVICE,
    torch_dtype=torch.bfloat16,
).eval()

gemma_processor = AutoProcessor.from_pretrained(
    GEMMA_MODEL_ID,
    token=HF_TOKEN,
)
print("Gemma3n sentiment model loaded ✓  (text-only mode)")



LABEL_MAP: dict[str, str] = {
    "person":      "person",
    "org":         "organization",
    "gpe":         "location",
    "loc":         "location",
    "event":       "event",
    "date":        "date",
    "law":         "law",
    "product":     "product",
    "norp":        "group",
    "fac":         "facility",
    "work_of_art": "work_of_art",
    "language":    "language",
    "money":       "money",
    "percent":     "percent",
    "time":        "time",
    "quantity":    "quantity",
    "ordinal":     "ordinal",
    "cardinal":    "cardinal",
}

GLINER_LABELS: list[str] = [
    "person",
    "organization",
    "location",
    "event",
    "date",
    "law",
    "product",
    "group",
    "facility",
    "work of art",
    "language",
    "money",
    "percent",
    "time",
    "quantity",
    "ordinal number",
    "cardinal number",
]

GLINER_LABEL_MAP: dict[str, str] = {
    "person":         "person",
    "organization":   "organization",
    "location":       "location",
    "event":          "event",
    "date":           "date",
    "law":            "law",
    "product":        "product",
    "group":          "group",
    "facility":       "facility",
    "work of art":    "work_of_art",
    "language":       "language",
    "money":          "money",
    "percent":        "percent",
    "time":           "time",
    "quantity":       "quantity",
    "ordinal number": "ordinal",
    "cardinal number":"cardinal",
}


SPACY_LABEL_MAP: dict[str, str] = {
    "PERSON":    "person",
    "ORG":       "organization",
    "GPE":       "location",
    "LOC":       "location",
    "FAC":       "facility",
    "EVENT":     "event",
    "DATE":      "date",
    "TIME":      "time",
    "MONEY":     "money",
    "PERCENT":   "percent",
    "QUANTITY":  "quantity",
    "ORDINAL":   "ordinal",
    "CARDINAL":  "cardinal",
    "LAW":       "law",
    "PRODUCT":   "product",
    "LANGUAGE":  "language",
    "NORP":      "group",
    "WORK_OF_ART": "work_of_art",
}

VALID_ENTITY_LABELS: set[str] = set(LABEL_MAP.values())


NER_CONFIDENCE_THRESHOLD  = float(os.getenv("NER_CONFIDENCE_THRESHOLD",  "0.50"))
SPACY_FALLBACK_SCORE      = float(os.getenv("SPACY_FALLBACK_SCORE",      "0.60"))
REGEX_FALLBACK_SCORE      = float(os.getenv("REGEX_FALLBACK_SCORE",      "0.70"))
CONTEXT_WINDOW_CHARS      = int(os.getenv("CONTEXT_WINDOW_CHARS",        "300"))


MIXED_MIN_POLE = float(os.getenv("MIXED_MIN_POLE", "0.35"))


def build_sentence_spans(text: str) -> list[tuple]:
    doc = nlp(text)
    return [
        (sent.start_char, sent.end_char, sent.text.strip())
        for sent in doc.sents
        if sent.text.strip()
    ]

def split_sentence_on_commas(sentence_text: str, sentence_start: int) -> list[tuple]:
    chunks, cursor = [], 0
    for match in re.finditer(r",", sentence_text):
        chunk = sentence_text[cursor : match.start()].strip()
        if chunk:
            chunks.append((
                sentence_start + cursor,
                sentence_start + match.start(),
                chunk,
            ))
        cursor = match.end()
    last = sentence_text[cursor:].strip()
    if last:
        chunks.append((
            sentence_start + cursor,
            sentence_start + len(sentence_text),
            last,
        ))
    return chunks


def build_fine_spans(text: str) -> list[tuple]:
    final = []
    for s_start, s_end, s_text in build_sentence_spans(text):
        chunks = split_sentence_on_commas(s_text, s_start)
        final.extend(
            chunks if len(chunks) > 1 else [(s_start, s_end, s_text)]
        )
    return final


def normalize_label(raw: str) -> str:
    key = raw.lower().strip()
    return GLINER_LABEL_MAP.get(key, key)


def get_context_window(candidate: dict, full_text: str) -> tuple[str, int]:
    c_start = candidate["start"]
    c_end   = candidate["end"]
    win_start = max(0, c_start - CONTEXT_WINDOW_CHARS)
    win_end   = min(len(full_text), c_end + CONTEXT_WINDOW_CHARS)
    while win_start > 0 and full_text[win_start - 1] not in (" ", "\n"):
        win_start -= 1
    while win_end < len(full_text) and full_text[win_end] not in (" ", "\n"):
        win_end += 1
    return full_text[win_start:win_end], win_start


def find_containing_sentence(entity: dict, sentences: list) -> tuple | None:
    for s in sentences:
        if entity["start"] >= s[0] and entity["end"] <= s[1]:
            return s
    return None

def find_containing_chunk(entity: dict, chunks: list) -> tuple | None:
    for c in chunks:
        if entity["start"] >= c[0] and entity["end"] <= c[1]:
            return c
    return None


def verify_span(entity: dict, full_text: str) -> bool:
    extracted = full_text[entity["start"] : entity["end"]]
    if extracted.strip() != entity["text"].strip():
        print(f"  [SPAN MISMATCH] entity='{entity['text']}' "
              f"but full_text[{entity['start']}:{entity['end']}]='{extracted}'")
        return False
    return True


def resolve_span_conflicts(entities: list[dict]) -> list[dict]:
    entities = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    kept = []
    for ent in entities:
        overlap = False
        for k in kept:
            if ent["start"] < k["end"] and ent["end"] > k["start"]:
                overlap = True
                if ent["score"] > k["score"]:
                    kept.remove(k)
                    kept.append(ent)
                break
        if not overlap:
            kept.append(ent)
    return sorted(kept, key=lambda e: e["start"])


def deduplicate_entities(entities: list[dict]) -> list[dict]:
    seen: dict[tuple, dict] = {}
    for ent in entities:
        key = (ent["text"].strip().lower(), ent["label"])
        if key not in seen:
            seen[key] = {**ent, "occurrences": 1, "all_starts": [ent["start"]]}
        else:
            existing = seen[key]
            existing["occurrences"] += 1
            existing["all_starts"].append(ent["start"])
            if ent["score"] > existing["score"]:
                existing["score"]  = ent["score"]
                existing["start"]  = ent["start"]
                existing["end"]    = ent["end"]
    return list(seen.values())


def run_gliner(text_window: str, char_offset: int = 0) -> list[dict]:
    raw_entities = gliner_model.predict_entities(
        text_window,
        GLINER_LABELS,
        threshold=NER_CONFIDENCE_THRESHOLD,
    )
    results = []
    for ent in raw_entities:
        score        = round(float(ent["score"]), 4)
        raw_label    = ent["label"]
        mapped_label = normalize_label(raw_label)
        if mapped_label not in VALID_ENTITY_LABELS:
            continue
        surface = ent["text"].strip()
        if not surface:
            continue
        results.append({
            "text":      surface,
            "label":     mapped_label,
            "raw_label": raw_label,
            "start":     char_offset + ent["start"],
            "end":       char_offset + ent["end"],
            "score":     score,
            "source":    "gliner",
        })
    return results


def get_spacy_fallback_entities(full_text: str, existing: list[dict]) -> list[dict]:
    doc = nlp(full_text)
    fallback = []
    for ent in doc.ents:
        label = SPACY_LABEL_MAP.get(ent.label_)
        if not label or label not in VALID_ENTITY_LABELS:
            continue
        surface = ent.text.strip()
        if not surface:
            continue
        start, end = ent.start_char, ent.end_char
        overlaps = any(
            e["start"] < end and e["end"] > start
            for e in existing
        )
        if overlaps:
            continue
        fallback.append({
            "text":      surface,
            "label":     label,
            "raw_label": ent.label_.lower(),
            "start":     start,
            "end":       end,
            "score":     SPACY_FALLBACK_SCORE,
            "source":    "spacy_fallback",
        })
    return fallback


_REGEX_PATTERNS: list[tuple] = [
    (re.compile(
        r"[\$£€¥₹]\s*[\d,]+(?:\.\d+)?\s*(?:billion|million|trillion|thousand|bn|mn|k)?\b",
        re.IGNORECASE,
    ), "money", "money"),
    (re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:percent|%)\b",
        re.IGNORECASE,
    ), "percent", "percent"),
    (re.compile(
        r"\b\d[\d,]*(?:\.\d+)?\s+(?:calendar\s+)?(?:days?|weeks?|months?|years?|units?|GW|MW|km|miles?|tonnes?|kg|lbs?|hours?|minutes?|seconds?)\b",
        re.IGNORECASE,
    ), "quantity", "quantity"),
    (re.compile(
        r"\bover\s+[\d,]+\b|\b[\d,]{4,}\b",
        re.IGNORECASE,
    ), "cardinal", "cardinal number"),
]

def get_regex_fallback_entities(full_text: str, existing: list[dict]) -> list[dict]:
    fallback = []
    for pattern, label, raw_label in _REGEX_PATTERNS:
        for match in pattern.finditer(full_text):
            surface = match.group().strip()
            if not surface:
                continue
            start, end = match.start(), match.end()
            overlaps = any(
                e["start"] < end and e["end"] > start
                for e in existing + fallback
            )
            if overlaps:
                continue
            fallback.append({
                "text":      surface,
                "label":     label,
                "raw_label": raw_label,
                "start":     start,
                "end":       end,
                "score":     REGEX_FALLBACK_SCORE,
                "source":    "regex_fallback",
            })
    return fallback


def get_all_entities(full_text: str) -> list[dict]:
    gliner_ents = run_gliner(full_text, char_offset=0)
    print(f"  GLiNER raw detections      : {len(gliner_ents)}")

    gliner_ents = resolve_span_conflicts(gliner_ents)
    print(f"  After conflict resolution  : {len(gliner_ents)}")

    spacy_ents = get_spacy_fallback_entities(full_text, gliner_ents)
    print(f"  spaCy fallback additions   : {len(spacy_ents)}")

    combined = gliner_ents + spacy_ents

    regex_ents = get_regex_fallback_entities(full_text, combined)
    print(f"  Regex fallback additions   : {len(regex_ents)}")

    combined = combined + regex_ents

    for ent in combined:
        verify_span(ent, full_text)

    combined = deduplicate_entities(combined)
    print(f"  After deduplication        : {len(combined)}")

    combined.sort(key=lambda e: e["start"])
    return combined



_sentiment_cache: dict[str, dict] = {}

_SENTIMENT_SYSTEM_PROMPT = """\
You are a precise sentiment classifier. Analyse the emotional tone of the text and respond with ONLY a valid JSON object — no explanation, no markdown, no extra text.

LABEL DEFINITIONS:
- "positive"  : the text expresses mainly positive emotions (optimism, praise, excitement, satisfaction, confidence, achievement)
- "negative"  : the text expresses mainly negative emotions (fear, criticism, concern, alarm, disappointment, uncertainty, warning, failure)
- "neutral"   : the text is purely factual, descriptive, or shows no clear emotional polarity
- "mixed"     : BOTH positive AND negative emotions are clearly and strongly present at the same time — both poles must be clearly evident, not just faint undertones

SCORE GUIDELINES:
- score (0.0–1.0): confidence in the chosen label (0.55=mild, 0.70=moderate, 0.85=strong, 0.95=very strong)
- positive_score / negative_score: strength of each pole on 0–1 scale; set these even for non-mixed labels
- For "mixed": both positive_score AND negative_score must be above 0.35; if not, choose the stronger pole instead

JSON FORMAT:
{"label": "<label>", "score": <float>, "positive_score": <float>, "negative_score": <float>}

FEW-SHOT EXAMPLES:

Text: "The new product launch exceeded all expectations and customers loved it."
{"label": "positive", "score": 0.92, "positive_score": 0.92, "negative_score": 0.05}

Text: "The factory was shut down due to repeated safety violations."
{"label": "negative", "score": 0.88, "positive_score": 0.05, "negative_score": 0.88}

Text: "The meeting was held on Tuesday at the downtown conference centre."
{"label": "neutral", "score": 0.90, "positive_score": 0.05, "negative_score": 0.05}

Text: "The vaccine showed remarkable efficacy but serious side effects were reported in some patients."
{"label": "mixed", "score": 0.85, "positive_score": 0.70, "negative_score": 0.65}

Text: "Researchers praised the progress as groundbreaking, yet warned it could become dangerous if left unchecked."
{"label": "mixed", "score": 0.88, "positive_score": 0.72, "negative_score": 0.68}

Text: "Officials raised serious concerns about fairness and regulation."
{"label": "negative", "score": 0.82, "positive_score": 0.10, "negative_score": 0.82}

Text: "Parliament would be dissolved and an election called if no confidence motion passes."
{"label": "negative", "score": 0.80, "positive_score": 0.05, "negative_score": 0.80}

Text: "There is massive uncertainty about the future of the country."
{"label": "negative", "score": 0.85, "positive_score": 0.05, "negative_score": 0.85}

Text: "The CEO announced record revenues and praised the team's exceptional performance."
{"label": "positive", "score": 0.94, "positive_score": 0.94, "negative_score": 0.04}

Text: "The acquisition will accelerate clinical trials and help transform cancer treatment."
{"label": "positive", "score": 0.88, "positive_score": 0.88, "negative_score": 0.08}

Text: "Critics argued the claims were misleading and demanded a formal inquiry."
{"label": "negative", "score": 0.87, "positive_score": 0.08, "negative_score": 0.87}

Text: "The country pledged billions toward decarbonisation but warned timelines were at risk."
{"label": "mixed", "score": 0.82, "positive_score": 0.65, "negative_score": 0.60}

Now classify the text provided by the user.\
"""


def _build_sentiment_messages(text: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": _SENTIMENT_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": f'Text: "{text}"'}],
        },
    ]


def _apply_mixed_guard(label: str, score: float,
                       positive_score: float, negative_score: float) -> dict:
    if label == "mixed":
        if positive_score < MIXED_MIN_POLE or negative_score < MIXED_MIN_POLE:
            if positive_score >= negative_score:
                return {"positive": positive_score, "negative": None,
                        "neutral": None, "mixed": None}
            else:
                return {"positive": None, "negative": negative_score,
                        "neutral": None, "mixed": None}
        return {
            "positive": None, "negative": None, "neutral": None,
            "mixed": {"positive": positive_score, "negative": negative_score},
        }
    elif label == "positive":
        return {"positive": score, "negative": None, "neutral": None, "mixed": None}
    elif label == "negative":
        return {"positive": None, "negative": score, "neutral": None, "mixed": None}
    else:
        return {"positive": None, "negative": None, "neutral": score, "mixed": None}


def _parse_gemma_sentiment_response(raw: str) -> dict:
    try:
        cleaned    = re.sub(r"```(?:json)?|```", "", raw).strip()
        json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not json_match:
            raise ValueError(f"No JSON object found in: {raw!r}")

        payload        = json.loads(json_match.group())
        label          = str(payload.get("label", "neutral")).lower().strip()
        score          = round(float(payload.get("score", 0.5)), 4)
        positive_score = round(float(payload.get("positive_score", 0.5)), 4)
        negative_score = round(float(payload.get("negative_score", 0.5)), 4)

        return _apply_mixed_guard(label, score, positive_score, negative_score)

    except Exception as exc:
        print(f"[WARN] Sentiment parse failed ({exc!r}), defaulting to neutral=0.5")
        print(f"       Raw model output was: {raw!r}")
        return {"positive": None, "negative": None, "neutral": 0.5, "mixed": None}


def get_sentiment(text: str) -> dict:
    empty = {"positive": None, "negative": None, "neutral": None, "mixed": None}
    if not text or not text.strip():
        return empty

    cleaned = text.strip()
    if cleaned in _sentiment_cache:
        return _sentiment_cache[cleaned]

    messages  = _build_sentiment_messages(cleaned)
    inputs    = gemma_processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(gemma_model.device, dtype=torch.bfloat16)

    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        generation = gemma_model.generate(
            **inputs,
            max_new_tokens=GEMMA_MAX_NEW_TOKENS,
            do_sample=True,
            temperature=GEMMA_TEMPERATURE,
        )
        generation = generation[0][input_len:]

    raw_output = gemma_processor.decode(generation, skip_special_tokens=True)
    result     = _parse_gemma_sentiment_response(raw_output)
    _sentiment_cache[cleaned] = result
    return result



def format_sentiment(s: dict) -> str:
    if s.get("mixed") is not None:
        return (f"mixed  (positive={s['mixed']['positive']},  "
                f"negative={s['mixed']['negative']})")
    if s.get("positive") is not None:
        return f"positive={s['positive']}"
    if s.get("negative") is not None:
        return f"negative={s['negative']}"
    if s.get("neutral") is not None:
        return f"neutral={s['neutral']}"
    return "unknown"

def select_primary_sentiment(chunk_sent: dict, sent_sent: dict,
                              chunk_text: str, sent_text: str) -> dict:
    if chunk_text and chunk_text.strip() != sent_text.strip():
        if any(v is not None for v in chunk_sent.values()):
            return chunk_sent
    return sent_sent


def build_grouped_json(results: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}

    for r in results:
        label = r["label"]
        grouped.setdefault(label, [])

        primary_sent = select_primary_sentiment(
            r["chunk_sentiment"],
            r["sentence_sentiment"],
            r["chunk"],
            r["sentence"],
        )

        grouped[label].append({
            "entity":              r["entity"],
            "raw_label":           r["raw_label"],
            "confidence":          r["confidence"],
            "occurrences":         r.get("occurrences", 1),
            "source":              r["source"],
            "sentence":            r["sentence"],
            "sentence_sentiment":  r["sentence_sentiment"],
            "chunk":               r["chunk"],
            "chunk_sentiment":     r["chunk_sentiment"],
            "primary_sentiment":   primary_sent,
        })

    return dict(sorted(grouped.items()))


def run_pipeline(text: str) -> dict:
    print("\n" + "=" * 60)
    print("STEP 1 — Entity Detection")
    print("=" * 60)

    sentences    = build_sentence_spans(text)
    chunks       = build_fine_spans(text)
    all_entities = get_all_entities(text)

    print(f"\nTotal entities after full pipeline : {len(all_entities)}")
    all_entities.sort(key=lambda e: e["start"])

    print("\nPre-computing sentiment for all unique sentences and chunks...")
    unique_texts: set[str] = set()
    for ent in all_entities:
        sent  = find_containing_sentence(ent, sentences)
        chunk = find_containing_chunk(ent, chunks)
        if sent:
            unique_texts.add(sent[2])
        if chunk:
            unique_texts.add(chunk[2])

    for i, t in enumerate(unique_texts, 1):
        print(f"  [{i}/{len(unique_texts)}] Scoring: {t[:60]}{'...' if len(t) > 60 else ''}")
        get_sentiment(t)

    print(f"Sentiment cache populated with {len(_sentiment_cache)} unique texts.\n")

    results = []
    for ent in all_entities:
        sent  = find_containing_sentence(ent, sentences)
        chunk = find_containing_chunk(ent, chunks)

        sent_text  = sent[2]  if sent  else ""
        chunk_text = chunk[2] if chunk else ""

        results.append({
            "entity":             ent["text"],
            "label":              ent["label"],
            "raw_label":          ent["raw_label"],
            "confidence":         ent["score"],
            "occurrences":        ent.get("occurrences", 1),
            "source":             ent["source"],
            "sentence":           sent_text,
            "chunk":              chunk_text,
            "sentence_sentiment": get_sentiment(sent_text),
            "chunk_sentiment":    get_sentiment(chunk_text),
        })

    grouped_output = build_grouped_json(results)

    
    output_path = os.getenv("OUTPUT_JSON_PATH", "")
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(grouped_output, f, indent=2, ensure_ascii=False)
        print(f"\nGrouped JSON saved to: {output_path}")

    return grouped_output


app = FastAPI(
    title="NER & Sentiment Analysis API",
    description=(
        "Accepts raw text and returns named entities grouped by label, "
        "each annotated with GLiNER-detected NER confidence and "
        "Gemma3n-based sentiment scores at sentence and chunk level."
    ),
    version="1.0.0",
)


class AnalyseRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="The input text to analyse for named entities and sentiment.",
        examples=[
            "On 14 March 2024, the IMF revised its global growth forecast downward to 2.9 percent."
        ],
    )


class AnalyseResponse(BaseModel):
    entities_by_label: dict = Field(
        description=(
            "Detected entities grouped by their canonical label. "
            "Each entry contains entity text, confidence, occurrence count, "
            "source model, sentence/chunk context, and sentiment scores."
        )
    )
    total_labels: int = Field(description="Number of distinct entity labels detected.")
    total_entities: int = Field(description="Total number of unique entities detected.")


@app.post(
    "/analyse",
    response_model=AnalyseResponse,
    summary="Run NER + Sentiment pipeline on input text",
    description=(
        "Runs the full pipeline: GLiNER primary NER → spaCy fallback → "
        "regex fallback → span conflict resolution → deduplication → "
        "Gemma3n sentiment scoring at sentence and chunk level. "
        "Returns entities grouped by label."
    ),
)
def analyse(request: AnalyseRequest) -> AnalyseResponse:
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Input text must not be empty or whitespace only.")

    try:
        grouped = run_pipeline(request.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc

    total_entities = sum(len(v) for v in grouped.values())

    return AnalyseResponse(
        entities_by_label=grouped,
        total_labels=len(grouped),
        total_entities=total_entities,
    )


@app.get(
    "/health",
    summary="Health check",
    description="Returns 200 OK with status info when the service is running.",
)
def health() -> dict:
    return {
        "status": "ok",
        "models": {
            "gliner": GLINER_MODEL_NAME,
            "gemma":  GEMMA_MODEL_ID,
        },
        "thresholds": {
            "ner_confidence":  NER_CONFIDENCE_THRESHOLD,
            "spacy_fallback":  SPACY_FALLBACK_SCORE,
            "regex_fallback":  REGEX_FALLBACK_SCORE,
            "mixed_min_pole":  MIXED_MIN_POLE,
        },
    }



if __name__ == "__main__":
    host = os.getenv("APP_HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)