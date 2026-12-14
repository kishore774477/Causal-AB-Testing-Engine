import os
import webbrowser
import uvicorn

PORT = int(os.environ.get("CAUSAL_PORT", 8410))

if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}/web/index.html"
    print(f"Causal running at {url}")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    uvicorn.run("causal.server:app", host="127.0.0.1", port=PORT, reload=False)
