import numpy as np

# DEVELOPMENT STARTING VALUE ONLY. Calibrate with genuine and impostor test data. - this is fine for now
MATCH_THRESHOLD = 0.90
GROUPS = ("lbp", "gabor", "glcm")

def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Feature dimensions differ: {a.shape} vs {b.shape}")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))

def compare_palm(login_features, enrolled_samples):
    if len(enrolled_samples) != 3:
        raise ValueError("Expected three enrolled samples for this palm.")
    scores = []
    for sample in enrolled_samples:
        scores.append(float(np.mean([
            cosine_similarity(login_features[g], sample[g]) for g in GROUPS
        ])))
    # Average the two strongest of the three enrollment comparisons.
    return {"score": float(np.mean(sorted(scores, reverse=True)[:2])), "sample_scores": scores}
