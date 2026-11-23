import os
import httpx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("BREVO_API_KEY")
SENDER_EMAIL = os.getenv("EMAIL_FROM_ADDRESS")
SENDER_NAME = os.getenv("EMAIL_FROM_NAME")

RECIPIENT_EMAIL = "hemantkumarsah2808@gmail.com"

if not all([API_KEY, SENDER_EMAIL, SENDER_NAME]):
    raise ValueError("Missing Brevo environment variables")

url = "https://api.brevo.com/v3/smtp/email"

headers = {
    "accept": "application/json",
    "api-key": API_KEY,
    "content-type": "application/json",
}

payload = {
    "sender": {
        "name": SENDER_NAME,
        "email": SENDER_EMAIL,
    },
    "to": [{"email": RECIPIENT_EMAIL}],
    "subject": "Ivan - Email Verification Test",
    "htmlContent": """
        <html>
        <body>
            <h2>Hello from Ivan!</h2>
            <p>Brevo REST API integration is working.</p>
            <p>This is a test email from Ivan's backend.</p>
        </body>
        </html>
    """,
}

response = httpx.post(
    url,
    headers=headers,
    json=payload,
    timeout=20,
)

print("HTTP Status:", response.status_code)
print("Response:", response.text)

response.raise_for_status()
print("Email request accepted by Brevo!")