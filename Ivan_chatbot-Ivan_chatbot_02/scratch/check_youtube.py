import httpx

def check_youtube():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    url = "https://www.youtube.com/@TheNavThethiShow/videos"
    r = httpx.get(url, headers=headers, follow_redirects=True, timeout=20.0)
    idx = r.text.find("FrhkVtVsGK0")
    print(r.text[idx + 4500: idx + 6500])

if __name__ == "__main__":
    check_youtube()
