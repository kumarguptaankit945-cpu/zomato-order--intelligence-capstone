from pathlib import Path
import json
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
R=Path(__file__).resolve().parents[1]; docs=json.load(open(R/'data/help_center.json')); texts=[f"{d['doc_id']}: {d['text']}" for d in docs]; v=TfidfVectorizer(ngram_range=(1,2),lowercase=True); X=v.fit_transform(texts); joblib.dump((v,X,texts),R/'models/policy_tfidf.joblib',compress=3); print(f'indexed_documents={len(texts)} feature_count={X.shape[1]}')
