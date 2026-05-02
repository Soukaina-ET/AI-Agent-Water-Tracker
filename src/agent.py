import os
import re
from datetime import datetime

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
                max_tokens=170,
                timeout=30,
            )

    def _get_time_context(self, last_logged_at):
        if last_logged_at:
            try:
                current_dt = datetime.fromisoformat(last_logged_at)
            except ValueError:
                current_dt = datetime.now()
        else:
            current_dt = datetime.now()

        hour = current_dt.hour
        if hour < 11:
            return current_dt, "matin", 0.35
        if hour < 15:
            return current_dt, "midi", 0.55
        if hour < 19:
            return current_dt, "apres-midi", 0.75
        return current_dt, "soir", 0.9

    def _build_context(self, latest_intake_ml, total_today_ml, goal_ml, entry_count, last_logged_at):
        if latest_intake_ml < 0:
            return {
                "valid": False,
                "status": "invalide",
                "band": "invalid",
                "summary": "La consommation d'eau ne peut pas etre negative.",
                "advice_hint": "Demander une valeur egale ou superieure a 0 ml.",
            }

        _, day_period, expected_ratio = self._get_time_context(last_logged_at)
        progress_ratio = (total_today_ml / goal_ml) if goal_ml else 0
        expected_ml_now = int(goal_ml * expected_ratio)
        remaining_ml = max(goal_ml - total_today_ml, 0)
        gap_now = max(expected_ml_now - total_today_ml, 0)

        if total_today_ml < 250:
            status = "critique"
            band = "critical_low"
            summary = "Le total du jour est encore tres faible pour soutenir une bonne hydratation."
            advice_hint = "Encourager une action immediate et facile a suivre."
        elif progress_ratio < expected_ratio - 0.2:
            status = "attention"
            band = "behind_schedule"
            summary = f"Vous etes en retard sur votre rythme d'hydratation pour le {day_period}."
            advice_hint = "Aider l'utilisateur a rattraper progressivement sans le brusquer."
        elif total_today_ml < goal_ml * 0.75:
            status = "attention"
            band = "attention_mid"
            summary = "La progression du jour est correcte, mais l'objectif est encore assez loin."
            advice_hint = "Donner un conseil concret base sur le reste a boire."
        elif total_today_ml <= goal_ml * 1.15:
            status = "bon"
            band = "good_target"
            summary = "Le suivi du jour est bien engage et l'hydratation est sur une bonne trajectoire."
            advice_hint = "Motiver l'utilisateur a maintenir ce rythme regulier."
        elif total_today_ml <= goal_ml * 1.6:
            status = "bon"
            band = "good_high"
            summary = "Le total du jour est eleve mais reste plausible selon l'activite et la chaleur."
            advice_hint = "Conseiller de maintenir sans pousser davantage."
        else:
            status = "attention"
            band = "attention_high"
            summary = "Le total du jour devient tres eleve et merite plus de prudence."
            advice_hint = "Ne pas encourager a boire plus; proposer de ralentir."

        return {
            "valid": True,
            "status": status,
            "band": band,
            "summary": summary,
            "advice_hint": advice_hint,
            "goal_ml": goal_ml,
            "latest_intake_ml": latest_intake_ml,
            "total_today_ml": total_today_ml,
            "remaining_ml": remaining_ml,
            "entry_count": entry_count,
            "day_period": day_period,
            "expected_ml_now": expected_ml_now,
            "gap_now": gap_now,
        }

    def _pick(self, options, seed_value):
        if not options:
            return ""
        return options[seed_value % len(options)]

    def _fallback_message(self, context):
        if not context["valid"]:
            return "Statut : invalide. La consommation saisie doit etre egale ou superieure a 0 ml."

        band = context["band"]
        total_today_ml = context["total_today_ml"]
        remaining_ml = context["remaining_ml"]
        entry_count = context["entry_count"]
        day_period = context["day_period"]
        seed = total_today_ml + entry_count + context["latest_intake_ml"]

        openings = {
            "critical_low": [
                f"Statut : critique. Vous n'avez bu que {total_today_ml} ml depuis le debut de la journee, ce qui reste tres insuffisant.",
                f"Statut : critique. Votre total du jour est encore beaucoup trop bas avec seulement {total_today_ml} ml.",
            ],
            "behind_schedule": [
                f"Statut : attention. Pour le {day_period}, vous etes en retard sur votre rythme d'hydratation avec {total_today_ml} ml au total.",
                f"Statut : attention. Votre progression reste un peu faible pour le {day_period}, avec {total_today_ml} ml bus jusque-la.",
            ],
            "attention_mid": [
                f"Statut : attention. Vous avancez bien, mais {total_today_ml} ml ne suffisent pas encore pour atteindre votre objectif du jour.",
                f"Statut : attention. Le suivi est lance, mais votre total du jour reste a {total_today_ml} ml pour l'instant.",
            ],
            "good_target": [
                f"Statut : bon. Votre total du jour atteint {total_today_ml} ml, ce qui vous place sur une bonne trajectoire.",
                f"Statut : bon. Avec {total_today_ml} ml aujourd'hui, votre hydratation reste bien engagee.",
            ],
            "good_high": [
                f"Statut : bon. Vous avez deja bu {total_today_ml} ml aujourd'hui, ce qui est soutenu mais encore plausible.",
                f"Statut : bon. Le total du jour monte a {total_today_ml} ml, un niveau eleve mais encore coherent selon le contexte.",
            ],
            "attention_high": [
                f"Statut : attention. Vous avez deja atteint {total_today_ml} ml aujourd'hui, ce qui commence a etre vraiment eleve.",
                f"Statut : attention. Le total du jour de {total_today_ml} ml merite un peu plus de prudence maintenant.",
            ],
        }

        if band == "critical_low":
            advices = [
                f"Buvez un verre d'eau maintenant, puis essayez d'ajouter encore environ {remaining_ml} ml d'ici ce soir par petites prises.",
                "Commencez par un grand verre d'eau tout de suite, puis gardez une bouteille pres de vous pour reprendre un rythme regulier.",
            ]
        elif band == "behind_schedule":
            advices = [
                f"Pour rattraper doucement, visez encore environ {remaining_ml} ml sur le reste du {day_period}, sans boire trop vite d'un seul coup.",
                f"Essayez d'ajouter encore {remaining_ml} ml avant la fin de la journee, par exemple un verre a chaque pause.",
            ]
        elif band == "attention_mid":
            advices = [
                f"Il vous reste environ {remaining_ml} ml a boire, idealement repartis sur les prochaines heures.",
                f"Ajoutez encore environ {remaining_ml} ml tranquillement pour terminer la journee dans une meilleure zone.",
            ]
        elif band == "good_target":
            advices = [
                f"Continuez a boire regulierement pour garder cet equilibre, surtout apres cette derniere prise de {context['latest_intake_ml']} ml.",
                "Gardez simplement un rythme souple jusqu'au soir, sans vous forcer davantage.",
            ]
        elif band == "good_high":
            advices = [
                "Continuez seulement si la chaleur ou l'activite le justifie, sans chercher a augmenter encore votre total.",
                "Maintenez un rythme calme sur la suite de la journee sans vous pousser a boire plus.",
            ]
        else:
            advices = [
                "Ralentissez un peu sur les prochaines heures et espacez votre consommation plutot que d'ajouter de grosses quantites d'un coup.",
                "Inutile de boire davantage tout de suite; laissez plutot votre consommation se stabiliser tranquillement.",
            ]

        opening = self._pick(openings.get(band, []), seed)
        advice = self._pick(advices, seed)
        return f"{opening} {advice}"

    def _sanitize_output(self, text, context):
        cleaned = str(text).strip()
        cleaned = re.sub(r"\*\*", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = cleaned.replace("?:", " :")
        cleaned = cleaned.strip()

        if not cleaned:
            return self._fallback_message(context)

        if cleaned.endswith(("et", "ou", "mais", "car", "donc", "que", "de", "du", "la", "le", "les")):
            return self._fallback_message(context)

        if context["remaining_ml"] == 0 and "0 ml" in cleaned:
            return self._fallback_message(context)

        if cleaned[-1] not in ".!?":
            cleaned += "."

        return cleaned

    def analyze_intake(self, latest_intake_ml, total_today_ml=None, goal_ml=2000, entry_count=1, last_logged_at=None):
        if total_today_ml is None:
            total_today_ml = latest_intake_ml

        context = self._build_context(
            latest_intake_ml=latest_intake_ml,
            total_today_ml=total_today_ml,
            goal_ml=goal_ml,
            entry_count=entry_count,
            last_logged_at=last_logged_at,
        )

        if not context["valid"] or not self.client:
            return self._fallback_message(context)

        try:
            messages = [
                SystemMessage(
                    content=(
                        "Tu es un coach d'hydratation qui suit la journee en temps reel. "
                        "Reponds en francais simple, naturel et motivant. "
                        "Tu dois absolument tenir compte du total bu aujourd'hui, de la derniere prise, du moment de la journee et du reste a boire. "
                        "Respecte le statut fourni. "
                        "Donne exactement 2 phrases courtes sans markdown ni liste. "
                        "La premiere phrase commence par 'Statut : <statut>.' et commente la progression du jour. "
                        "La deuxieme phrase donne un conseil concret pour la suite de la journee."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Derniere prise : {context['latest_intake_ml']} ml. "
                        f"Total de la journee : {context['total_today_ml']} ml. "
                        f"Objectif du jour : {context['goal_ml']} ml. "
                        f"Nombre d'entrees aujourd'hui : {context['entry_count']}. "
                        f"Moment de la journee : {context['day_period']}. "
                        f"Reste a boire : {context['remaining_ml']} ml. "
                        f"Retard estime a ce moment de la journee : {context['gap_now']} ml. "
                        f"Statut impose : {context['status']}. "
                        f"Contexte : {context['summary']} "
                        f"Orientation du conseil : {context['advice_hint']}"
                    )
                ),
            ]
            response = self.client.invoke(messages)
            content = getattr(response, "content", "")
            if isinstance(content, list):
                content = " ".join(str(part) for part in content if part).strip()
            cleaned = self._sanitize_output(content, context)

            if len(cleaned.split()) < 8:
                return self._fallback_message(context)

            return cleaned
        except Exception:
            return self._fallback_message(context)


if __name__ == "__main__":
    agent = WaterIntakeAgent()
    print(agent.analyze_intake(latest_intake_ml=250, total_today_ml=1350, goal_ml=2000, entry_count=4))
