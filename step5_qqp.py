from transformers import pipeline
from sklearn.metrics import accuracy_score

# 1. Initialiser le pipeline
print("Initialisation du pipeline QQP...")
qqp_pipeline = pipeline(
    task="text-classification",
    model="textattack/bert-base-uncased-QQP"
)

# 2. Test sur une paire similaire
print("\n--- Test Paraphrase ---")
question1 = "How can I learn Python?"
question2 = "What is the best way to study Python?"
result = qqp_pipeline({"text": question1, "text_pair": question2})
print(f"Q1 : {question1}")
print(f"Q2 : {question2}")
print(f"Résultat : {result}")

# 3. Test sur une paire dissemblable
print("\n--- Test Non-Paraphrase ---")
q3 = "What is the capital of France?"
result2 = qqp_pipeline({"text": question1, "text_pair": q3})
print(f"Q1 : {question1}")
print(f"Q3 : {q3}")
print(f"Résultat : {result2}")

# 4. Corpus de 8 couples de questions
print("\n--- Évaluation sur corpus (8 couples) ---")
corpus = [
    # Paraphrases (LABEL_1)
    {"q1": "How do I reset my password?", "q2": "I forgot my password, how to change it?", "label": "LABEL_1"},
    {"q1": "Where is the Eiffel Tower?", "q2": "In which city is the Eiffel Tower located?", "label": "LABEL_1"},
    {"q1": "Is it going to rain today?", "q2": "What is the weather forecast for today?", "label": "LABEL_1"},
    {"q1": "Who is the president of the US?", "q2": "Who currently holds the US presidency?", "label": "LABEL_1"},
    # Non-Paraphrases (LABEL_0)
    {"q1": "How old are you?", "q2": "How are you?", "label": "LABEL_0"},
    {"q1": "What is Python?", "q2": "What is a snake?", "label": "LABEL_0"},
    {"q1": "Can I have a coffee?", "q2": "Is tea better than coffee?", "label": "LABEL_0"},
    {"q1": "Where is the nearest bank?", "q2": "When does the library close?", "label": "LABEL_0"}
]

texts = [{"text": d["q1"], "text_pair": d["q2"]} for d in corpus]
results = qqp_pipeline(texts)

predicted = [res['label'] for res in results]
actual = [d["label"] for d in corpus]

for i, (p, a) in enumerate(zip(predicted, actual)):
    print(f"Paire {i+1} | Prédit : {p} | Attendu : {a}")

accuracy = accuracy_score(actual, predicted)
print(f"\nAccuracy = {accuracy}")
