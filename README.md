# Lab 3 — Pipelines Hugging Face pour la classification de textes

Ce projet documente la réalisation du TP 3 sur les pipelines Hugging Face pour diverses tâches de TAL (Traitement Automatique des Langues).

## Contenu du projet

Le projet est divisé en plusieurs scripts correspondant aux étapes du TP :

1.  **Sentiment Analysis** (`step2_sentiment.py`) : Analyse de l'opinion (Positive/Négative) en utilisant DistilBERT.
2.  **Zero-Shot Classification** (`step3_zeroshot.py`) : Classification de textes dans des catégories non vues à l'entraînement.
3.  **QNLI (Question-Answering NLI)** (`step4_qnli.py`) : Vérification si une réponse est présente dans un passage.
4.  **QQP (Quora Question Pairs)** (`step5_qqp.py`) : Détection de paraphrases entre paires de questions.
5.  **CoLA (Corpus of Linguistic Acceptability)** (`step6_cola.py`) : Vérification de la grammaticalité des phrases.

## Installation

1. Créer un environnement virtuel :
   ```bash
   python -m venv .venv
   ```
2. Activer l'environnement :
   - Sous Windows : `.venv\Scripts\activate`
   - Sous Linux/Mac : `source .venv/bin/activate`
3. Installer les dépendances :
   ```bash
   pip install transformers scikit-learn torch
   ```

## Utilisation

Chaque script peut être exécuté individuellement :
```bash
python step2_sentiment.py
python step3_zeroshot.py
# ... etc.
```

## Analyse récapitulative

- **Sentiment Analysis** : Très efficace pour les phrases simples, mais peut être trompé par le sarcasme.
- **Zero-Shot** : Puissant et flexible. La formulation des labels influencia fortement les scores de confiance.
- **QNLI/QQP** : Utiles pour comparer des paires de textes. QNLI se base sur l'implication logique (entailment).
- **CoLA** : Évalue la structure syntaxique. Des phrases sémantiquement absurdes peuvent être jugées grammaticalement correctes.

## Limites et Améliorations

- **Contextualisation** : Les pipelines binaire manquent parfois de nuances.
- **Multilingue** : Utiliser des modèles comme `xlm-roberta-large-xnli` pour de meilleures performances sur des textes non anglo-saxons.
- **Seuils** : Pour des applications réelles, il est crucial de calibrer les seuils de confiance (scores).
