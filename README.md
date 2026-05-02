# AI Water Tracker

Application de suivi d'hydratation avec interface Streamlit, API FastAPI, stockage SQLite et analyse IA via LangChain connecte a Hugging Face.

Le projet permet d'enregistrer la quantite d'eau bue par utilisateur, de visualiser l'evolution journaliere, et d'obtenir un retour IA simple et actionnable sur le niveau d'hydratation. L'agent ne raisonne plus seulement sur la derniere saisie : il tient compte du total bu dans la journee, du nombre d'entrees, de la derniere prise et du moment de la journee pour produire un suivi plus precis.

## Apercu

### Ecran d'accueil

![Ecran d'accueil](screenshots/image.png)

### Dashboard de suivi

![Dashboard de suivi](screenshots/image2.png)

## Fonctionnalites

- Enregistrement de la consommation d'eau par utilisateur
- Historique stocke dans une base SQLite locale
- Tableau de bord Streamlit avec indicateurs, progression et courbe journaliere
- Analyse IA en francais avec conseil pratique
- Suivi quasi temps reel base sur le total bu dans la journee
- Conseils adaptes au matin, midi, apres-midi ou soir
- Prise en compte du nombre d'entrees et de la derniere prise
- API REST FastAPI pour journaliser les entrees et recuperer l'historique
- Journalisation simple des actions dans `app.log`

## Cas d'usage

Ce projet peut servir a :

- apprendre a relier une interface Python a une API IA moderne
- prototyper une application sante ou bien-etre
- illustrer l'utilisation combinee de Streamlit, FastAPI, SQLite et LangChain
- construire une base de projet pour un assistant personnel de suivi d'habitudes

## Architecture du projet

Le projet est organise autour de quatre briques principales :

- `dashboard.py` : interface utilisateur Streamlit
- `src/api.py` : API REST FastAPI
- `src/database.py` : persistance SQLite
- `src/agent.py` : couche IA qui envoie la demande a Hugging Face via LangChain

Flux general :

1. L'utilisateur saisit une quantite d'eau dans le dashboard.
2. La consommation est enregistree dans SQLite.
3. L'agent IA recupere le contexte du jour : total cumule, objectif, nombre d'entrees et dernier horodatage.
4. L'agent IA genere une analyse courte en francais adaptee a la progression reelle de la journee.
5. Le dashboard affiche l'historique, les KPI et le retour IA.

## Stack technique

| Composant | Technologie |
| --- | --- |
| Interface | Streamlit |
| API backend | FastAPI + Uvicorn |
| IA | LangChain + Hugging Face Router |
| Modele par defaut | `openai/gpt-oss-120b:cerebras` |
| Base de donnees | SQLite |
| Configuration | python-dotenv |
| Data | pandas |

## Structure du repository

```text
water_tracker/
|-- .env
|-- dashboard.py
|-- README.md
|-- requirements.txt
|-- water_tracker.db
|-- screenshots/
|   |-- image.png
|   `-- image2.png
`-- src/
    |-- __init__.py
    |-- agent.py
    |-- api.py
    |-- database.py
    `-- logger.py
```

## Installation

### 1. Creer l'environnement

```powershell
conda create --name water_tracker python=3.10 -y
conda activate water_tracker
```

### 2. Installer les dependances

```powershell
pip install -r requirements.txt
```

## Configuration

Le projet utilise un fichier `.env` a la racine.

Exemple :

```env
DATABASE_URL=sqlite:///water_tracker.db
HUGGINGFACE_API_KEY=hf_xxxxxxxxxxxxxxxxxxxxxxxxx
HF_BASE_URL=https://router.huggingface.co/v1
HF_MODEL=openai/gpt-oss-120b:cerebras
```

Variables importantes :

- `HUGGINGFACE_API_KEY` : cle d'acces Hugging Face
- `HF_BASE_URL` : URL du routeur Hugging Face
- `HF_MODEL` : modele utilise pour l'analyse

## Lancer l'application

### Dashboard Streamlit

```powershell
streamlit run dashboard.py
```

Une fois lancee, l'interface est accessible en general sur :

- `http://localhost:8501`

### API FastAPI

```powershell
uvicorn src.api:app --reload
```

L'API est ensuite disponible sur :

- `http://127.0.0.1:8000`
- documentation Swagger : `http://127.0.0.1:8000/docs`

## Endpoints API

### `GET /`

Retourne l'etat de l'API.

Exemple de reponse :

```json
{
  "message": "AI Water Tracker API - LangChain + Hugging Face",
  "status": "running"
}
```

### `POST /log-intake`

Enregistre une consommation et renvoie l'analyse IA.

Exemple de payload :

```json
{
  "user_id": "Soukaina",
  "intake_ml": 500
}
```

Exemple de reponse :

```json
{
  "message": "Success",
  "analysis": "Statut : attention. Votre consommation reste faible pour la journee. Essayez de boire un verre d'eau maintenant puis un autre dans les deux prochaines heures."
}
```

### `GET /history/{user_id}`

Recupere l'historique de consommation d'un utilisateur.

## Fonctionnement du dashboard

Le dashboard Streamlit propose :

- une page d'accueil de presentation
- une saisie utilisateur dans la barre laterale
- un objectif journalier personnalisable
- des KPI sur la consommation du jour
- une barre de progression vers l'objectif
- une visualisation journaliere
- un tableau des entrees enregistrees
- une carte avec le dernier conseil IA
- l'heure des saisies pour mieux suivre la journee

## Analyse IA

L'agent IA est implemente dans [src/agent.py](src/agent.py).

Il :

- charge les variables d'environnement
- initialise un client LangChain compatible OpenAI
- recupere le total bu dans la journee, la derniere prise, le nombre d'entrees et le moment de la journee
- calcule un contexte metier avant l'appel au modele
- envoie les messages au routeur Hugging Face
- recupere une reponse en francais naturel
- retourne un bilan bref avec recommendation pratique et contextualisee

L'application n'utilise pas encore de RAG documentaire. Le comportement de l'agent repose ici sur les donnees metier de la base SQLite et sur un contexte temps reel injecte dans le prompt.

## Base de donnees

Les donnees sont stockees localement dans `water_tracker.db`.

La table `water_intake` contient :

- `id`
- `user_id`
- `intake_ml`
- `date`
- `created_at`

Le schema est cree automatiquement au demarrage via `create_tables()`. Une migration legere ajoute `created_at` pour permettre a l'agent de raisonner sur le moment de la journee et sur la derniere entree enregistree.

## Journalisation

Le fichier `app.log` conserve les actions importantes de l'application, notamment les enregistrements faits via l'API.

## Pourquoi ce projet est interessant

Ce projet montre une integration simple mais concrete entre :

- une interface data app
- une API backend
- une base embarquee
- une brique IA moderne

Il est donc bien adapte pour un portfolio, une demo de PFE, un mini-projet de sante connectee ou un prototype produit.

## Pistes d'amelioration

- gestion multi-utilisateur plus riche
- authentification
- objectifs personnalises selon profil
- statistiques hebdomadaires et mensuelles
- export CSV ou PDF
- notifications de rappel
- deploiement cloud

## Auteur

Projet realise autour d'un cas pratique de suivi d'hydratation assiste par IA.
