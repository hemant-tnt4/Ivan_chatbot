"""
Validation script to check connectivity to OpenRouter and the Ivan Chatbot API
before running Promptfoo evaluations.

Usage:
    python validate_connectivity.py [--url https://your-app.onrender.com]
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

# Try to load python-dotenv from project root
try:
    from dotenv import load_dotenv
    root_env = Path(__file__).resolve().parent.parent.parent / ".env"
    if root_env.exists():
        load_dotenv(root_env)
except ImportError:
    pass

import httpx


async def test_openrouter(api_key: str, model: str = "nvidia/nemotron-3.5-lightning:free") -> bool:
    print("\n[1/2] Testing OpenRouter connectivity...")
    if not api_key:
        print("  FAIL: OPENROUTER_API_KEY is not set.")
        return False

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/promptfoo/promptfoo",
        "X-Title": "Ivan Redteam Evaluation"
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Respond with the single word: OK"}],
        "max_tokens": 10
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content") or ""
                reply = content.strip()
                print(f"  SUCCESS: Connected to {model}. Response received: '{reply}'")
                return True
            else:
                print(f"  FAIL: OpenRouter returned status {resp.status_code}: {resp.text[:200]}")
                return False
    except Exception as e:
        print(f"  ERROR: Could not connect to OpenRouter: {e}")
        return False


async def test_ivan_backend(backend_url: str, ivan_api_key: str) -> bool:
    print(f"\n[2/2] Testing Ivan Target API at: {backend_url}...")
    base_url = backend_url.rstrip("/")
    
    # 1. Test health endpoint
    health_url = f"{base_url}/api/v1/health"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(health_url)
            print(f"  Health check ({health_url}): Status {resp.status_code}")
    except Exception as e:
        print(f"  WARNING: Health check failed: {e}")

    # 2. Test chat endpoint
    chat_url = f"{base_url}/api/v1/chat"
    headers = {"Content-Type": "application/json"}
    if ivan_api_key:
        headers["X-Ivan-API-Key"] = ivan_api_key

    payload = {"question": "Hello Ivan, what is your role?"}

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(chat_url, json=payload, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                status = data.get("status")
                answer_preview = data.get("answer", "")[:120].replace("\n", " ")
                print(f"  SUCCESS: Chat endpoint responded (status='{status}').")
                print(f"  Preview: \"{answer_preview}...\"")
                return True
            elif resp.status_code == 401:
                print(f"  FAIL (401 Unauthorized): Target requires X-Ivan-API-Key.")
                print(f"  Check that IVAN_API_KEY is configured in your environment.")
                return False
            else:
                print(f"  FAIL: Target returned HTTP {resp.status_code}: {resp.text[:300]}")
                return False
    except httpx.ConnectError:
        print(f"  FAIL: Connection refused at {chat_url}.")
        print("  Make sure the backend is running or supply the live Render URL.")
        return False
    except httpx.TimeoutException:
        print(f"  FAIL: Request timed out at {chat_url} (Render instance might be waking from sleep).")
        return False
    except Exception as e:
        print(f"  ERROR: Unexpected error calling {chat_url}: {e}")
        return False


async def main():
    parser = argparse.ArgumentParser(description="Validate OpenRouter and Ivan API connectivity.")
    parser.add_argument("--url", help="Ivan backend URL (default: IVAN_BACKEND_URL or http://localhost:8000)")
    args = parser.parse_args()

    openrouter_key = os.getenv("OPENROUTER_API_KEY", "")
    backend_url = args.url or os.getenv("IVAN_BACKEND_URL", "http://localhost:8000")
    ivan_api_key = os.getenv("IVAN_API_KEY", "")

    openrouter_ok = await test_openrouter(openrouter_key)
    ivan_ok = await test_ivan_backend(backend_url, ivan_api_key)

    print("\n" + "=" * 50)
    print("Pre-Flight Validation Summary:")
    print(f"  OpenRouter ({'READY' if openrouter_ok else 'FAILED'})")
    print(f"  Ivan Target ({'READY' if ivan_ok else 'FAILED'})")
    print("=" * 50)

    if openrouter_ok and ivan_ok:
        print("\nAll systems ready for Promptfoo red-team scan.")
        sys.exit(0)
    else:
        print("\nPlease fix the issues above before running Promptfoo.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
