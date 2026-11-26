
from pathlib import Path
import re

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from transformers import T5ForConditionalGeneration, T5Tokenizer


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_summary_model"

app = FastAPI(title="Text Summarizer App", description="Text summarization using T5", version="1.0")

model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR)
tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)

# device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

templates = Jinja2Templates(directory=str(BASE_DIR))


class DialogueInput(BaseModel):
    dialogue: str = Field(..., min_length=1, max_length=10000)

def clean_data(text: str) -> str:
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def summarize_dialogue(dialogue: str) -> str:
    dialogue = clean_data(dialogue)
    if not dialogue:
        raise ValueError("Text cannot be empty")

    inputs = tokenizer(
        dialogue,
        max_length=512,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    model.eval()
    with torch.inference_mode():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            num_beams=4,
            early_stopping=True,
        )

    return tokenizer.decode(targets[0], skip_special_tokens=True).strip()

# API endpoints
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    try:
        summary = summarize_dialogue(dialogue_input.dialogue)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"summary": summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")

