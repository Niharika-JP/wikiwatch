import json
import time
import requests
from pathlib import Path

OUT_PATH = Path("data/raw/wiki_sample.jsonl")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# 1) Get random article titles
def get_random_titles(n=200, retries=5):
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "list": "random",
        "rnnamespace": 0,
        "rnlimit": min(n, 500),
    }

    headers = {
        "User-Agent": "WikiWatch/1.0 (learning project; contact: local)"
    }

    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=30)
            r.raise_for_status()
            return [x["title"] for x in r.json()["query"]["random"]]

        except Exception as e:
            print(f"Random-title request failed (attempt {attempt}/{retries}): {e}")
            time.sleep(2)

    raise RuntimeError("Failed to fetch random titles after retries")


# 2) Fetch page summary + metadata for each title
def fetch_page(title: str):
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}"

    headers = {
        "User-Agent": "WikiWatch/1.0 (learning project; contact: local)"
    }

    r = requests.get(url, headers=headers, timeout=30)
    if r.status_code != 200:
        return None

    data = r.json()
    return {
        "title": data.get("title"),
        "pageid": data.get("pageid"),
        "description": data.get("description"),
        "extract": data.get("extract"),
        "lang": "en",
        "timestamp": data.get("timestamp"),
        "content_urls": data.get("content_urls", {}).get("desktop", {}).get("page"),
    }


def main():
    titles = get_random_titles(n=200)
    kept = 0

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for i, t in enumerate(titles, start=1):
            obj = fetch_page(t)
            if obj:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                kept += 1

            # be nice to the API
            time.sleep(0.1)

    print(f"Saved {kept} records to {OUT_PATH}")

if __name__ == "__main__":
    main()
