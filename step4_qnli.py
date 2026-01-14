from transformers import pipeline
from sklearn.metrics import accuracy_score

# 1. Création du pipeline
print("Initialisation du pipeline QNLI...")
qnli_pipeline = pipeline(
    task="text-classification",
    model="cross-encoder/qnli-electra-base"
)

# 2. Test initial
print("\n--- Test Initial ---")
passage = "Penguins are found primarily in the Southern Hemisphere."
question1 = "Where do penguins live?"
question2 = "What is the capital of Paris?"

result1 = qnli_pipeline({"text": question1, "text_pair": passage})
result2 = qnli_pipeline({"text": question2, "text_pair": passage})

# Mapping LABEL_0 -> "Pas de réponse" (ou contradiction/neutral) 
# Mapping LABEL_1 -> "Réponse présente" (entailment)
# Note: Pour QNLI, LABEL_0 est souvent 'entailment' (réponse présente) 
# et LABEL_1 est 'not_entailment' (pas de réponse). 
# Vérifions les labels du modèle.

print(f"Question 1 : {question1} | Résultat : {result1}")
print(f"Question 2 : {question2} | Résultat : {result2}")

# 3. Mini-jeu d'essai
print("\n--- Mini-jeu d'essai (5 exemples) ---")
test_data = [
    {"q": "Who wrote 'Romeo and Juliet'?", "p": "William Shakespeare wrote many plays, including Romeo and Juliet.", "label": "LABEL_0"},
    {"q": "What is the speed of light?", "p": "Light travels at approximately 300,000 km/s.", "label": "LABEL_0"},
    {"q": "What is the capital of Japan?", "p": "Tokyo is the bustling capital of Japan.", "label": "LABEL_0"},
    {"q": "How many legs does a spider have?", "p": "Insects have six legs, while arachnids have eight.", "label": "LABEL_1"}, # Q asks for count, P says arachnids (spiders are arachnids) but doesn't explicitly name spiders
    {"q": "What color is the sky?", "p": "The ocean is deep and blue.", "label": "LABEL_1"}
]

# Note: LABEL_0 = Entailment (Réponse présente), LABEL_1 = Not Entailment (Pas de réponse)
# Pour le test 4: "spider" n'est pas dans le texte, donc c'est une déduction, QNLI devrait être strict.
# Pour le test 5: Hors sujet.

texts = [{"text": d["q"], "text_pair": d["p"]} for d in test_data]
results = qnli_pipeline(texts)

predicted = [res['label'] for res in results]
actual = [d["label"] for d in test_data]

for i, (p, a) in enumerate(zip(predicted, actual)):
    print(f"Exemple {i+1} | Prédit : {p} | Attendu : {a}")

accuracy = accuracy_score(actual, predicted)
print(f"Accuracy = {accuracy}")
