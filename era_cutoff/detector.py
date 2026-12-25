"""CPU bag-of-words detector: upstream's feature recipe + normalisation, but threshold-free C selection and
raw log-odds output. Training is deterministic, so vary the training sample, not a seed (trap 6)."""
from __future__ import annotations

import importlib.util
import resource
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import FeatureUnion

_UP = Path(__file__).resolve().parent.parent / "upstream"


def _load_upstream_normalize():
    spec = importlib.util.spec_from_file_location("wb_data_utils", _UP / "data_utils.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wb_data_utils"] = mod
    spec.loader.exec_module(mod)
    return mod.normalize_text


_normalize = _load_upstream_normalize()


# Typographic characters that some generators emit (e.g. gpt-oss: ~10 non-ASCII chars per 1k) and human arXiv text
# does not. Folded to the LaTeX/ASCII convention human abstracts already use, for BOTH classes. Accents are kept.
_FOLD = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-",     # hyphens, figure dash, minus sign
    "\u2013": "--", "\u2014": "---", "\u2015": "---",                # en dash, em dash, horizontal bar
    "\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u200a": " ", "\u2002": " ", "\u2003": " ",
    "\u200b": "", "\u00ad": "", "\ufeff": "",                        # zero-width / soft hyphen / BOM
})


def fold_ascii(text: str) -> str:
    return text.translate(_FOLD)


def normalize(texts, mask_digits: bool):
    """Upstream normalisation (NFKC, quotes, optional digit masking) followed by typographic ASCII folding."""
    return [fold_ascii(_normalize(t, mask_digits=mask_digits)) for t in texts]


def build_features(max_word_features=None, max_char_features=None) -> FeatureUnion:
    """Same recipe as upstream 03_train_bow.py build_features (min_df 3 / 5)."""
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=max_word_features,
                                 sublinear_tf=True, strip_accents=None, token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=max_char_features,
                                 lowercase=False, sublinear_tf=True)),
    ])


class Detector:
    def __init__(self, features, clf, C, dev_table, mask_digits):
        self.features, self.clf, self.C, self.dev_table, self.mask_digits = features, clf, C, dev_table, mask_digits

    def score(self, texts) -> np.ndarray:
        """Log-odds that the text is AI (decision function; no probability squashing, no floor)."""
        return self.clf.decision_function(self.features.transform(normalize(texts, self.mask_digits)))


def fit(train_human, train_ai, dev_human, dev_ai, mask_digits=True, C_grid=(0.3, 1, 3, 10, 30, 100),
        max_word_features=None, max_char_features=None) -> Detector:
    """Fit on human(0)/AI(1) text; choose C by dev AUC (threshold-free, so unaffected by calibration floors)."""
    tr = normalize(list(train_human) + list(train_ai), mask_digits)
    y = np.r_[np.zeros(len(train_human)), np.ones(len(train_ai))]
    feats = build_features(max_word_features, max_char_features)
    X = feats.fit_transform(tr)
    Xd = feats.transform(normalize(list(dev_human) + list(dev_ai), mask_digits))
    yd = np.r_[np.zeros(len(dev_human)), np.ones(len(dev_ai))]
    table, best = [], None
    for C in C_grid:
        clf = LogisticRegression(C=C, solver="lbfgs", tol=1e-6, max_iter=2000, random_state=1337).fit(X, y)
        auc = float(roc_auc_score(yd, clf.decision_function(Xd)))
        table.append({"C": C, "dev_auc": auc, "n_iter": int(clf.n_iter_[0])})
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    return Detector(feats, best[2], best[1], table, mask_digits)


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux: kilobytes
