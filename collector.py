# collector.py
import time, feedparser, requests, hashlib
from trafilatura import fetch_url, extract

FEEDS = [
  "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en",
  "https://www.thehindu.com/news/national/?service=rss",
  # add more feeds here
]
API = "http://127.0.0.1:8080/classify"
THRESHOLD = 0.5

seen = set()

def clean_article(url):
    html = fetch_url(url)
    if not html: return None
    text = extract(html, include_comments=False, include_tables=False)
    return text

while True:
    for feed in FEEDS:
        d = feedparser.parse(feed)
        for entry in d.entries[:20]:
            url = entry.get("link")
            if not url: continue
            key = hashlib.md5(url.encode()).hexdigest()
            if key in seen: continue

            art = clean_article(url)
            if not art or len(art) < 60:
                continue

            r = requests.post(API, json={"text": art[:4000], "threshold": THRESHOLD}, timeout=15)
            if r.ok:
                out = r.json()
                print(f"[{out['prediction']}] {url} | p_fake={out['fake_probability']:.3f}")
            else:
                print("API error", r.status_code)
            seen.add(key)
    time.sleep(30)  # poll interval
