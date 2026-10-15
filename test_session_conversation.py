"""Test script to reproduce session/conversation access issue."""

import asyncio
import httpx
import json

BASE_URL = "http://127.0.0.1:8000"
API_KEY = "test-api-key"  # From config or environment

async def test_session_conversation_flow():
    """Test the session/conversation flow to reproduce the issue."""

    async with httpx.AsyncClient() as client:
        headers = {"X-Ivan-API-Key": API_KEY}

        # Test 1: Create new conversation (no session_id, no conversation_id)
        print("=" * 80)
        print("TEST 1: Create new conversation")
        print("=" * 80)
        response1 = await client.post(
            f"{BASE_URL}/api/v1/chat",
            headers=headers,
            json={
                "question": "What is the MATURITY Code?",
                "conversation_id": None,
                "session_id": None
            }
        )
        print(f"Status: {response1.status_code}")
        data1 = response1.json()
        print(f"Response keys: {data1.keys()}")
        if "conversation_id" in data1:
            print(f"Conversation ID: {data1['conversation_id']}")
        if "session_id" in data1:
            print(f"Session ID: {data1['session_id']}")
        print()

        # Extract IDs for next test
        conv_id = data1.get("conversation_id")
        session_id = data1.get("session_id")

        if not conv_id or not session_id:
            print("ERROR: Failed to get conversation_id or session_id from response")
            return

        # Test 2: Access same conversation with same session (should succeed)
        print("=" * 80)
        print("TEST 2: Same session + same conversation (should succeed)")
        print("=" * 80)
        response2 = await client.post(
            f"{BASE_URL}/api/v1/chat",
            headers=headers,
            json={
                "question": "How does it work?",
                "conversation_id": conv_id,
                "session_id": session_id
            }
        )
        print(f"Status: {response2.status_code}")
        data2 = response2.json()
        if response2.status_code == 200:
            print("SUCCESS: Request succeeded")
            print(f"Conversation ID: {data2.get('conversation_id')}")
            print(f"Session ID: {data2.get('session_id')}")
        else:
            print("FAILURE: Request failed")
            print(f"Error: {data2}")
        print()

        # Test 3: Different session + same conversation (should be rejected)
        print("=" * 80)
        print("TEST 3: Different session + same conversation (should be rejected)")
        print("=" * 80)
        # First create a new session
        response3a = await client.post(
            f"{BASE_URL}/api/v1/chat",
            headers=headers,
            json={
                "question": "Test question",
                "conversation_id": None,
                "session_id": None
            }
        )
        data3a = response3a.json()
        new_session_id = data3a.get("session_id")
        print(f"Created new session: {new_session_id}")

        # Now try to access old conversation with new session
        response3b = await client.post(
            f"{BASE_URL}/api/v1/chat",
            headers=headers,
            json={
                "question": "Test question",
                "conversation_id": conv_id,
                "session_id": new_session_id
            }
        )
        print(f"Status: {response3b.status_code}")
        data3b = response3b.json()
        if response3b.status_code == 403:
            print("SUCCESS: Request correctly rejected (403)")
            print(f"Error: {data3b}")
        else:
            print(f"Unexpected status: {response3b.status_code}")
            print(f"Response: {data3b}")
        print()

        # Test 4: New session + no conversation (should create new)
        print("=" * 80)
        print("TEST 4: New session + no conversation (should create new)")
        print("=" * 80)
        response4 = await client.post(
            f"{BASE_URL}/api/v1/chat",
            headers=headers,
            json={
                "question": "What is AI?",
                "conversation_id": None,
                "session_id": None
            }
        )
        print(f"Status: {response4.status_code}")
        data4 = response4.json()
        if response4.status_code == 200:
            print("SUCCESS: New conversation created")
            print(f"Conversation ID: {data4.get('conversation_id')}")
            print(f"Session ID: {data4.get('session_id')}")
        else:
            print(f"Error: {data4}")
        print()

if __name__ == "__main__":
    asyncio.run(test_session_conversation_flow())
