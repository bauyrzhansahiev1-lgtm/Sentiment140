"""Inference using original trained Keras weights, without TensorFlow."""
import re
import string
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PUNCT = str.maketrans('', '', string.punctuation)

class SentimentModel:
    def __init__(self):
        with np.load(ROOT / 'sentiment_weights.npz', allow_pickle=False) as f:
            self.w = {k: f[k] for k in f.files}
        vocab = (ROOT / 'vocabulary.txt').read_text(encoding='utf-8').splitlines()
        self.vocab = {word: i for i, word in enumerate(vocab)}

    def words(self, text):
        text = text.lower()
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r"[^a-z\s']", ' ', text)
        return text.translate(PUNCT).split()[:50]

    def predict(self, texts):
        ids = np.zeros((len(texts), 50), dtype=np.int32)
        for i, text in enumerate(texts):
            seq = [self.vocab.get(word, 1) for word in self.words(text)]
            ids[i, :len(seq)] = seq
        w = self.w
        x = w['embedding'][ids]
        # Keras Conv1D, valid padding, stride 1, then ReLU and max pooling.
        conv = sum(x[:, k:k+48, :] @ w['conv_kernel'][k] for k in range(3)) + w['conv_bias']
        pool = np.maximum(conv, 0).max(axis=1)
        dense = np.maximum(pool @ w['dense_kernel'] + w['dense_bias'], 0)
        logits = dense @ w['out_kernel'] + w['out_bias']
        return (1 / (1 + np.exp(-np.clip(logits, -80, 80)))).ravel()

    def analyze(self, text):
        words = self.words(text)
        if not words:
            raise ValueError('Нет слов для анализа. Введите полноценное предложение.')
        clean = ' '.join(words)
        p = float(self.predict([clean])[0])
        positive = p >= 0.5
        fragments, variants = [], []
        for n in (1, 2):
            for i in range(len(words) - n + 1):
                fragments.append(' '.join(words[i:i+n]))
                variants.append(' '.join(words[:i] + words[i+n:]))
        scores = self.predict(variants)
        influence = (p - scores) if positive else (scores - p)
        best = {}
        for fragment, delta in zip(fragments, influence):
            best[fragment] = max(best.get(fragment, 0.0), float(delta))
        top = [(f, d) for f, d in sorted(best.items(), key=lambda x: -x[1]) if d > .01][:3]
        return positive, (p if positive else 1-p), top
