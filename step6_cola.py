from transformers import pipeline

# 1. Créer le pipeline CoLA
print("Initialisation du pipeline CoLA...")
cola_classifier = pipeline(
    task="text-classification",
    model="textattack/distilbert-base-uncased-CoLA"
)

# 2. Évaluer des phrases
print("\n--- Test de grammaticalité ---")
sentences = [
    "The cat sat on the mat.",       # Correct
    "The cat on sat mat the.",       # Incorrect (ordre des mots)
    "He go to school every day.",    # Incorrect (accord sujet-verbe)
    "She goes to school every day.", # Correct
    "I has a dream.",                # Incorrect (accord)
    "Colorless green ideas sleep furiously.", # Correct (grammatical mais absurde)
]

results = cola_classifier(sentences)

for sent, res in zip(sentences, results):
    status = "ACCEPTABLE" if res['label'] == 'LABEL_1' else "INACCEPTABLE"
    print(f"Phrase : {sent}")
    print(f"Résultat : {status} (Score : {res['score']:.4f})")
    print("-" * 20)
