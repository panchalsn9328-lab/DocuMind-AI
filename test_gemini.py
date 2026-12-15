
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL")

if not api_key or api_key == "YOUR_REAL_API_KEY":
    raise ValueError("Please add your actual Gemini API key in .env")

if not model:
    raise ValueError("GEMINI_MODEL is missing from .env")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

print("Testing Gemini API...")
print(f"Model: {model}")

try:
    response = client.models.generate_content(
        model=model,
        contents="Reply with exactly: Gemini API connected successfully!"
    )

    print("\nSUCCESS!")
    print(response.text)

except Exception as error:
    print("\nAPI CONNECTION FAILED")
    print(type(error).__name__)
    print(error)
