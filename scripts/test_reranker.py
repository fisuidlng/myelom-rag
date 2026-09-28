from sentence_transformers import CrossEncoder

print("Načítám reranker model (malá varianta pro test)...")
model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Model načten úspěšně.")

# Testovací dotaz a pár kandidátních textů
query = "jaké je dávkování lenalidomidu"
candidates = [
    "Lenalidomid se podává v dávce 25 mg denně po dobu 21 dnů v 28denním cyklu.",
    "Bortezomib je proteazomový inhibitor používaný v kombinované terapii.",
    "Pacienti s mnohočetným myelomem vyžadují pravidelné sledování renálních funkcí.",
]

scores = model.predict([(query, c) for c in candidates])

print("\nVýsledky (skóre relevance):")
for candidate, score in zip(candidates, scores):
    print(f"  {score:.4f} — {candidate}")

print("\nHotovo, reranker funguje.")