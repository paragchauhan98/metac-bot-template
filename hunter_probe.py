"""Read-only Metaculus connectivity check. No LLM or submission calls."""
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

def main():
    token = os.getenv("METACULUS_TOKEN", "").strip()
    if not token or token == "REPLACE_ME":
        print("METACULUS_TOKEN is missing.")
        return 2
    query = urlencode({"limit": 1, "tournaments": "bot-testing-area",
                       "statuses": "open"})
    request = Request("https://www.metaculus.com/api/posts/?" + query,
                      headers={"Authorization": "Token " + token,
                               "Accept": "application/json"}, method="GET")
    try:
        with urlopen(request, timeout=20) as response:
            payload = json.load(response)
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            print("Unexpected API response shape.")
            return 1
        print("Read-only API request succeeded. No forecasts submitted.")
        print("Returned posts:", len(payload["results"]))
        print("A public read endpoint alone does not prove bot identity or write authorization.")
        return 0
    except HTTPError as exc:
        print("Metaculus API HTTP status:", exc.code)
        return 1
    except (URLError, TimeoutError, ValueError):
        print("Read-only API request failed.")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
