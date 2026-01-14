from transformers import pipeline

# 1. Instanciation du pipeline
print("Initialisation du pipeline zero-shot-classification...")
zero_shot_classifier = pipeline(
    task="zero-shot-classification",
    model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
)

# 2. Définition des étiquettes candidates
print("\n--- Test Standard ---")
text = "The national football team won the cup yesterday."
candidate_labels = ["sports", "technology", "health"]
result = zero_shot_classifier(text, candidate_labels)

print(f"Texte : {text}")
for label, score in zip(result['labels'], result['scores']):
    print(f"Label : {label} | Score : {score:.4f}")

# 3. Variations : Impact de la formulation
print("\n--- Variations de labels ---")
candidate_labels_v2 = ["tech news", "sport news", "health"]
result_v2 = zero_shot_classifier(text, candidate_labels_v2)
print(f"Texte : {text}")
for label, score in zip(result_v2['labels'], result_v2['scores']):
    print(f"Label : {label} | Score : {score:.4f}")

# 4. Test en français (robustesse multilingue)
print("\n--- Test en Français ---")
text_fr = "L'équipe nationale de football a remporté la coupe hier."
candidate_labels_fr = ["sport", "technologie", "santé"]
result_fr = zero_shot_classifier(text_fr, candidate_labels_fr)
print(f"Texte : {text_fr}")
for label, score in zip(result_fr['labels'], result_fr['scores']):
    print(f"Label : {label} | Score : {score:.4f}")
