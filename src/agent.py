import os
import re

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
                temperature=0.25,
                max_tokens=150,
                timeout=30,
            )

    def _build_context(self, intake_ml):
        if intake_ml < 0:
            return {
                "valid": False,
                "status": "invalide",
                "summary": "La consommation d'eau ne peut pas etre negative.",
                "advice_hint": "Demander une valeur egale ou superieure a 0 ml.",
                "remaining_ml": None,
                "target_ml": 2000,
                "band": "invalid",
            }

        target_ml = 2000
        remaining_ml = max(target_ml - intake_ml, 0)

        if intake_ml < 250:
            status = "critique"
            summary = "Vous etes encore tres loin d'un niveau d'hydratation satisfaisant."
            advice_hint = "Proposer une action immediate et simple."
            band = "critical_low"
        elif intake_ml < 500:
            status = "critique"
            summary = "L'apport reste trop faible pour couvrir les besoins de la journee."
            advice_hint = "Encourager une reprise progressive mais rapide."
            band = "critical_mid"
        elif intake_ml < 1000:
            status = "attention"
            summary = "L'hydratation a commence, mais elle reste nettement insuffisante."
            advice_hint = "Suggérer de petites prises regulieres sur le reste de la journee."
            band = "attention_low"
        elif intake_ml < 1500:
            status = "attention"
            summary = "Vous avancez dans la bonne direction, mais il manque encore une partie importante de l'objectif."
            advice_hint = "Donner un conseil concret pour combler l'ecart sans brusquer."
            band = "attention_mid"
        elif intake_ml < 1900:
            status = "bon"
            summary = "Le niveau d'hydratation devient confortable pour une journee classique."
            advice_hint = "Encourager a maintenir l'effort avec regularite."
            band = "good_near_target"
        elif intake_ml <= 2500:
            status = "bon"
            summary = "L'hydratation est globalement bien equilibree pour la journee."
            advice_hint = "Valoriser l'equilibre et conseiller le maintien."
            band = "good_target"
        elif intake_ml <= 3500:
            status = "bon"
            summary = "L'apport est eleve mais peut rester coherent selon l'activite ou la chaleur."
            advice_hint = "Conseiller de continuer sans se forcer."
            band = "good_high"
        else:
            status = "attention"
            summary = "L'apport devient tres eleve et merite d'etre reparti avec plus de prudence."
            advice_hint = "Ne pas encourager a boire plus; proposer de ralentir."
            band = "attention_high"

        return {
            "valid": True,
            "status": status,
            "summary": summary,
            "advice_hint": advice_hint,
            "remaining_ml": remaining_ml,
            "target_ml": target_ml,
            "band": band,
        }

    def _pick(self, options, intake_ml):
        if not options:
            return ""
        return options[intake_ml % len(options)]

    def _fallback_message(self, intake_ml, context):
        if not context["valid"]:
            return "Statut : invalide. La consommation saisie doit etre egale ou superieure a 0 ml."

        band = context["band"]
        remaining_ml = context["remaining_ml"]

        openings = {
            "critical_low": [
                "Statut : critique. Vous etes encore tres loin d'une hydratation correcte aujourd'hui.",
                "Statut : critique. Votre consommation reste beaucoup trop basse pour la journee.",
            ],
            "critical_mid": [
                "Statut : critique. L'apport en eau reste insuffisant pour bien soutenir la journee.",
                "Statut : critique. Vous avez commence a boire, mais le niveau reste vraiment trop faible.",
            ],
            "attention_low": [
                "Statut : attention. C'est un debut, mais l'hydratation reste encore insuffisante.",
                "Statut : attention. Vous avez avance, mais il manque encore une bonne partie de l'objectif.",
            ],
            "attention_mid": [
                "Statut : attention. Vous etes sur la bonne voie, mais il faut encore completer l'apport du jour.",
                "Statut : attention. La progression est correcte, mais l'objectif n'est pas encore atteint.",
            ],
            "good_near_target": [
                "Statut : bon. Votre hydratation devient confortable pour le reste de la journee.",
                "Statut : bon. Vous approchez d'un bon equilibre hydrique aujourd'hui.",
            ],
            "good_target": [
                "Statut : bon. Votre hydratation est bien equilibree aujourd'hui.",
                "Statut : bon. Vous etes dans une zone confortable pour une journee classique.",
            ],
            "good_high": [
                "Statut : bon. L'apport est soutenu mais reste plausible si la journee est chaude ou active.",
                "Statut : bon. Vous avez bien bu aujourd'hui, sans signe evident d'insuffisance.",
            ],
            "attention_high": [
                "Statut : attention. La quantite bue devient elevee pour une seule journee.",
                "Statut : attention. Votre consommation est haute et merite un peu de prudence.",
            ],
        }

        if band.startswith("critical"):
            advices = [
                "Buvez un verre d'eau maintenant, puis reprenez 150 a 250 ml toutes les 1 a 2 heures.",
                "Prenez un grand verre d'eau tout de suite, puis gardez une bouteille pres de vous pour boire regulierement.",
            ]
        elif band == "attention_low":
            advices = [
                f"Essayez d'ajouter encore environ {remaining_ml} ml aujourd'hui en plusieurs petites prises.",
                f"Visez encore environ {remaining_ml} ml d'ici la fin de la journee, par exemple un verre a chaque pause.",
            ]
        elif band == "attention_mid":
            advices = [
                f"Il vous reste environ {remaining_ml} ml a boire, idealement repartis sur l'apres-midi ou la soiree.",
                f"Ajoutez encore environ {remaining_ml} ml en douceur, avec un verre toutes les 1 a 2 heures.",
            ]
        elif band in {"good_near_target", "good_target"}:
            advices = [
                "Continuez a boire a petites gorgees dans la journee pour garder cet equilibre.",
                "Gardez simplement un rythme regulier jusqu'au soir, sans vous forcer.",
            ]
        elif band == "good_high":
            advices = [
                "Continuez a repartir votre eau tranquillement sans chercher a augmenter davantage.",
                "Maintenez ce rythme seulement si la chaleur ou l'activite le justifie, sans vous forcer.",
            ]
        else:
            advices = [
                "Ralentissez un peu et espacez votre consommation sur le reste de la journee.",
                "Evitez de boire davantage d'un seul coup et laissez votre consommation se repartir plus calmement.",
            ]

        opening = self._pick(openings.get(band, []), intake_ml)
        advice = self._pick(advices, intake_ml)
        return f"{opening} {advice}"

    def _sanitize_output(self, text, intake_ml, context):
        cleaned = str(text).strip()
        cleaned = re.sub(r"\*\*", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = cleaned.replace("Statut?:?", "Statut : ")
        cleaned = cleaned.replace("Bilan?:", "Bilan :")
        cleaned = cleaned.replace("?:", " :")
        cleaned = cleaned.strip()

        if not cleaned:
            return self._fallback_message(intake_ml, context)

        if cleaned.endswith(("et", "ou", "mais", "car", "donc", "que", "de", "du", "la", "le", "les")):
            return self._fallback_message(intake_ml, context)

        if context["remaining_ml"] == 0 and "0 ml" in cleaned:
            return self._fallback_message(intake_ml, context)

        if cleaned[-1] not in ".!?":
            cleaned += "."

        return cleaned

    def analyze_intake(self, intake_ml):
        context = self._build_context(intake_ml)

        if not context["valid"]:
            return self._fallback_message(intake_ml, context)

        if not self.client:
            return self._fallback_message(intake_ml, context)

        try:
            messages = [
                SystemMessage(
                    content=(
                        "Tu es un coach d'hydratation. Reponds en francais simple, naturel et chaleureux. "
                        "Tu dois respecter le statut fourni et ne pas le changer. "
                        "Donne exactement 2 phrases courtes sans markdown ni liste. "
                        "La premiere phrase commence par 'Statut : <statut>.' puis donne un bilan naturel. "
                        "La deuxieme phrase donne un seul conseil pratique, concret et termine proprement. "
                        "Evite les formulations robotiques et varie legerement le style."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Consommation du jour : {intake_ml} ml. "
                        f"Statut impose : {context['status']}. "
                        f"Contexte : {context['summary']} "
                        f"Orientation du conseil : {context['advice_hint']} "
                        f"Objectif de reference : {context['target_ml']} ml. "
                        f"Reste a boire estime : {context['remaining_ml']} ml. "
                        "Le ton doit rester utile, humain et non technique."
                    )
                ),
            ]
            response = self.client.invoke(messages)
            content = getattr(response, "content", "")
            if isinstance(content, list):
                content = " ".join(str(part) for part in content if part).strip()
            cleaned = self._sanitize_output(content, intake_ml, context)

            if len(cleaned.split()) < 8:
                return self._fallback_message(intake_ml, context)

            return cleaned
        except Exception:
            return self._fallback_message(intake_ml, context)


if __name__ == "__main__":
    agent = WaterIntakeAgent()
    print(agent.analyze_intake(1500))
