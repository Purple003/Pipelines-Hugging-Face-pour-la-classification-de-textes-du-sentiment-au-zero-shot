from transformers import pipeline
from sklearn.metrics import accuracy_score

# 1. Création du pipeline
print("Initialisation du pipeline de sentiment analysis...")
classification_pipeline = pipeline(
    task="sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

# 2. Inférence unitaire
print("\n--- Inférence unitaire ---")
text_unit = "I really liked the movie!!"
result_unit = classification_pipeline(text_unit)
print(f"Texte : {text_unit}")
print(f"Résultat : {result_unit}")

# 3. Traitement en lot
print("\n--- Traitement en lot ---")
texts = [
    "I really liked the movie!!",
    "Great job ruining my day.",
    "This product exceeded my expectations.",
    "Wow, just what I needed... another problem.",
    "Absolutely fantastic experience!"
]
results = classification_pipeline(texts)

for text, res in zip(texts, results):
    print(f"Texte : {text} | Label : {res['label']} | Score : {res['score']:.4f}")

# 4. Évaluation
print("\n--- Évaluation ---")
true_labels = ["POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE", "POSITIVE"]
predicted = [res['label'] for res in results]

accuracy = accuracy_score(true_labels, predicted)
print(f"Accuracy = {accuracy}")

if accuracy >= 0.8:
    print("Succès : L'accuracy est suffisante (>= 80%).")
else:
    print("Note : L'accuracy est inférieure à 80%.")
