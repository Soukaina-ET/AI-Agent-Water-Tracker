import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()


class WaterIntakeAgent:
    def __init__(self):
        self.api_key = os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN")
        self.model = os.getenv("HF_MODEL", "openai/gpt-oss-120b:cerebras")
        self.base_url = os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1")
        self.client = None

        if self.api_key:
            self.client = ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url,
                temperature=0.3,
                max_tokens=260,
                timeout=30,
            )

    def analyze_intake(self, intake_ml):
        if not self.client:
            return "Cle Hugging Face absente. Ajoutez `HUGGINGFACE_API_KEY` ou `HF_TOKEN` dans `.env`."

        try:
            messages = [
                SystemMessage(
                    content=(
                        "Tu es un coach d'hydratation. Reponds en francais naturel. "
                        "Donne un court bilan avec un statut parmi bon, attention ou critique, "
                        "puis un conseil pratique. N'indique jamais un nombre de caracteres, "
                        "ne parle pas de longueur de reponse, et termine toujours par une phrase complete."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Aujourd'hui, l'utilisateur a bu {intake_ml} ml d'eau. "
                        "Analyse sa situation de maniere simple, utile et non technique."
                    )
                ),
            ]
            response = self.client.invoke(messages)
            content = getattr(response, "content", "")
            if isinstance(content, list):
                return " ".join(str(part) for part in content if part).strip() or "Analyse indisponible."
            return str(content).strip() or "Analyse indisponible."
        except Exception as exc:
            return f"Erreur de connexion a l'API Hugging Face: {exc}"


if __name__ == "__main__":
    agent = WaterIntakeAgent()
    print(agent.analyze_intake(1500))
