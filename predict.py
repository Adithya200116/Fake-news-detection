import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "./fake-news-bert"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

def predict(text: str):
    enc = tokenizer([text], return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1).numpy()[0]
    label = int(np.argmax(probs))      # 0=REAL, 1=FAKE
    return label, float(probs[1])      # fake probability

if __name__ == "__main__":
    while True:
        t = input("\nEnter a news text: ")
        y, p = predict(t)
        print("Prediction:", "FAKE" if y==1 else "REAL")
        print("Fake Probability:", round(p, 3))
