# service.py
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, uvicorn

MODEL_DIR = "./fake-news-bert"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

class Item(BaseModel):
    text: str
    threshold: float = 0.5

app = FastAPI(title="Real-time Fake News Detector")

def predict(text: str):
    enc = tokenizer([text], return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1).numpy()[0]
    label = int(probs.argmax())  # 0 REAL, 1 FAKE
    return label, float(probs[1])

@app.post("/classify")
def classify(item: Item):
    label, p_fake = predict(item.text)
    pred = 1 if p_fake >= item.threshold else 0
    return {
        "prediction": "FAKE" if pred==1 else "REAL",
        "fake_probability": p_fake,
        "threshold": item.threshold
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080)
