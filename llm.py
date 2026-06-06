import json, os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY"),
)

messages = [
    {
        "role": "system",
        "content": (
            "You are a data extraction agent. "
            "Extract structured information and return ONLY valid JSON. "
            "No explanations, no markdown fences, no extra text."
        ),
    }
]

_initialized = False

def _preprocess():
    global _initialized
    if _initialized:
        return
    with open("fewshot_examples.json") as f:
        examples = json.load(f)
    for ex in examples:
        messages.append({"role": "user",      "content": f"Extract info from: {ex['input']}"})
        messages.append({"role": "assistant", "content": json.dumps(ex["output"])})
    _initialized = True

_PROMPT = """Extract structured information from the input.
Return JSON matching the exact structure from the examples above.
Rules:
- Do NOT add extra fields
- Do NOT rename fields
- Give confidence score
- Use null for any missing values
- Return raw JSON only — no markdown, no explanation"""

def Data_Extraction(data: str) -> str:
    _preprocess()
    messages.append({"role": "user", "content": f"{_PROMPT}\n\nInput: {data}"})
    completion = client.chat.completions.create(
        model="meta/llama-3.3-70b-instruct",
        messages=messages,
        temperature=0.2,
        top_p=0.7,
        max_tokens=1024,
        stream=False,
    )
    response_text = completion.choices[0].message.content
    messages.append({"role": "assistant", "content": response_text})
    return response_text
