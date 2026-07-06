import requests

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def get_explanation(prompt: str) -> str:
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            },
            timeout=20
        )

        data = response.json()

        # 🔥 SAFE parsing
        if "choices" in data:
            return data["choices"][0]["message"]["content"]
        elif "error" in data:
            return f"Groq API error: {data['error']['message']}"
        else:
            return f"Unexpected response: {data}"

    except Exception as e:
        return f"AI error: {str(e)}"