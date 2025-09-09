import ollama
from pathlib import Path

def load_prompt_template():
    template_path = Path("prompts/classify_emotion.txt")
    return template_path.read_text()
def build_prompt(message: str) -> str:
    return f"""### Instruction:
Tu es un expert en analyse émotionnelle. Identifie l'émotion principale dans le message ci-dessous. Choisis UNE seule émotion parmi : joie, tristesse, colère, anxiété, hostilité, calme. 
Réponds uniquement par le nom de l’émotion, sans explication, raisonnement, ni ponctuation.

### Input:
{message}

### Response:"""

from ollama import chat  # ou le bon import si tu utilises un wrapper HTTP ou autre

def classify_emotion(message: str) -> str:
    prompt = build_prompt(message)
    response = chat(
        model="llama3",  # adapte selon ton modèle
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response['message']['content'].strip().lower()
