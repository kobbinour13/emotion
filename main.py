import os
import json
import csv
from tqdm import tqdm
from openai import OpenAI

#OPENAI_API_KEY = "  " #api key openai

#client = OpenAI(api_key=OPENAI_API_KEY)

def query_model(message: str, max_tokens=10, temperature=0.1):
    prompt = f"""
You are an expert in emotional analysis with 20 years of experience. 
Your task is to identify the **main emotion** expressed in a user's written message.

Message: "{message}"

Follow this reasoning step by step before giving your answer:

1. Analyze the overall tone of the message (positive, negative, neutral).
2. Identify explicit emotional cues (exclamations, strong vocabulary, complaints, etc.).
3. Identify implicit emotional cues (frustration, detachment, panic, etc.).
4. Compare the cues with the following emotions: joy, sadness, anger, anxiety, hostility, calm.
5. Select ONE single emotion that dominates.
6. If no clear emotion appears, choose "neutral".

Then respond with:
- ONE SINGLE emotion in lowercase (and nothing else).
- No punctuation, no explanation, no extra text.

Your goal: act as a strict and silent emotion classifier.
"""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo", 
        messages=[{"role": "user", "content": prompt.strip()}],
        max_tokens=max_tokens,
        temperature=temperature
    )
    return response.choices[0].message.content.strip()


def classify_messages_from_json(input_path: str, output_path: str):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Wrap single conversation in a list if needed
    if isinstance(data, dict) and "messages" in data:
        conversations = [data]
    elif isinstance(data, list):
        conversations = data
    else:
        raise ValueError("Unexpected JSON structure")

    results = []

    for conv_index, conv in tqdm(enumerate(conversations), total=len(conversations), desc="Processing conversations"):
        messages = conv.get("messages", [])
        for msg_index, msg in enumerate(messages):
            role = msg.get("role")
            content = msg.get("content", "").strip()
            if role == "user" and content:
                try:
                    emotion = query_model(content)
                except Exception as e:
                    print(f"Error in Conv {conv_index}, Msg {msg_index}: {repr(e)}")
                    emotion = "error"
                results.append({
                    "Conv": conv_index,
                    "Index": msg_index,
                    "Role": role,
                    "Message (shortened)": content[:60].replace("\n", " ") + ("..." if len(content) > 60 else ""),
                    "Emotion": emotion
                })

    with open(output_path, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=["Conv", "Index", "Role", "Message (shortened)", "Emotion"])
        writer.writeheader()
        writer.writerows(results)

# ======================
# Main
# ======================
if __name__ == "__main__":
    input_file = "data/input_conversations.json"  
    output_file = "outputs/emotions_output1.csv"  
    classify_messages_from_json(input_file, output_file)
