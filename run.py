"""Run from any directory. Optional arguments form one review to triage."""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
with (ROOT / 'reviews.csv').open(encoding='utf8') as f:
    rows = list(csv.DictReader(f))
forms = ['original', 'alternate', 'noisy']
labels = sorted({r['topic'] for r in rows})


def write(name, header, data):
    with (OUT / (name + '.csv')).open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(data)


def subset(split, allowed=forms):
    return [r for r in rows if r['split'] == split and r['form'] in allowed]


def xy(records):
    return [r['text'] for r in records], np.array([r['topic'] for r in records])


# Verify family integrity and exact text uniqueness before fitting.
assert len(rows) == len(set(r['text'].lower().strip() for r in rows)) == 360
for key in {r['family'] for r in rows}:
    group = [r for r in rows if r['family'] == key]
    assert len({(r['split'], r['topic']) for r in group}) == 1
    assert sorted(r['form'] for r in group) == sorted(forms)
assert all(r['text'].strip() and r['topic'] for r in rows)
for split in ['train', 'validation', 'test']:
    data = subset(split, ['original'])
    print(split, Counter(r['topic'] for r in data))
    print('Words min/median/max', np.percentile([len(r['text'].split()) for r in data], [0, 50, 100]))
print('Training examples', [r['text'] for r in subset('train')[:3]])

x, y = xy(subset('train', forms[:2]))
baseline = DummyClassifier(strategy='most_frequent').fit(x, y)
model = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True),
                      LogisticRegression(C=6, max_iter=1000, random_state=42)).fit(x, y)


def scores(texts):
    p = model.predict_proba(texts)
    return model.classes_[p.argmax(axis=1)], p.max(axis=1)


# Select highest coverage meeting 90% validation accuracy and at least 12 decisions.
vx, vy = xy(subset('validation'))
vp, vs = scores(vx)
grid = []
threshold = 1.01
for step in range(30, 96, 5):
    t = step / 100
    take = vs >= t
    n = int(take.sum())
    a = accuracy_score(vy[take], vp[take]) if n else 0
    grid.append([t, n, n/len(vy), a if n else 'NA'])
    if n >= 12 and a >= .9 and threshold > 1:
        threshold = t
write('validation', 'threshold routed coverage routed_accuracy', grid)
print('Threshold', threshold)
test = subset('test')
tx, ty = xy(test)
pred, score = scores(tx)
dummy = baseline.predict(tx)
route = score >= threshold
decision = np.where(route, pred, 'REVIEW')
write('predictions', 'family form text truth baseline top_label score decision',
      ([r['family'], r['form'], r['text'], ty[i], dummy[i], pred[i], round(score[i], 6), decision[i]]
       for i, r in enumerate(test)))
summary, details, matrices = [], [], []
for name, allowed in [('all', forms), ('original', forms[:1]), ('misspelled', forms[1:]),
                      ('alternate', forms[1:2]), ('noisy', forms[2:])]:
    mask = np.array([r['form'] in allowed for r in test])
    for method, values, valid in [('majority', dummy, mask), ('logistic', pred, mask),
                                  ('selective', pred, mask & route)]:
        n = int(valid.sum())
        correct = int((values[valid] == ty[valid]).sum())
        p, r, f, support = precision_recall_fscore_support(
            ty[valid], values[valid], labels=labels, zero_division=0)
        summary.append([name, method, mask.sum(), n, correct, n-correct, mask.sum()-n,
                        round(n/mask.sum(), 4), round(correct/n, 4) if n else 'NA',
                        round(f.mean(), 4) if n else 'NA'])
        for k, lab in enumerate(labels):
            details.append([name, method, lab, support[k], round(p[k], 4), round(r[k], 4),
                            round(f[k], 4), int((mask & ~valid & (ty == lab)).sum())])
        output = decision if method == 'selective' else values
        cm = confusion_matrix(ty[mask], output[mask], labels=labels+['REVIEW'])
        matrices.extend([[name, method, lab, *line] for lab, line in zip(labels, cm)])
write('summary', 'slice method total routed correct wrong reviewed coverage accuracy macro_f1', summary)
write('per_class', 'slice method topic scored_support precision recall f1 reviewed', details)
write('confusion', 'slice method actual '+' '.join(labels)+' REVIEW', matrices)
for line in summary:
    print(*line)
if len(sys.argv) > 1:
    best, confidence = scores([' '.join(sys.argv[1:])])
    print('Decision', best[0] if confidence[0] >= threshold else 'REVIEW',
          'score', round(confidence[0], 3))

# Post-hoc diagnostic only. Nearest text is not the model's decision rule.
vectorizer = model[0]
similarity = (vectorizer.transform(tx) @ vectorizer.transform(x).T).toarray()
errors = []
for i in np.flatnonzero(pred != ty):
    j = int(similarity[i].argmax())
    errors.append([test[i]['family'], test[i]['form'], tx[i], ty[i], pred[i],
                   decision[i], x[j], y[j], round(similarity[i, j], 4)])
write('errors', 'family form text truth top_label decision nearest_train nearest_topic cosine', errors)

# Extra controlled examples, written after evaluation. Excluded from test metrics.
probes = [f'courier ka waqt {word} tha' for word in ['acha', 'achha', 'a6a']]
pp, ps = scores(probes)
write('demo', 'text intended score decision',
      ([s, 'Delivery', round(float(c), 4), p if c >= threshold else 'REVIEW']
       for s, p, c in zip(probes, pp, ps)))

# Portable inference bundle for offline use and GitHub Pages.
import json
bundle = dict(terms=vectorizer.get_feature_names_out().tolist(),
              idf=vectorizer.idf_.tolist(), weights=model[1].coef_.tolist(),
              bias=model[1].intercept_.tolist(), labels=model.classes_.tolist(),
              threshold=threshold)
for report in ['summary', 'per_class', 'confusion', 'predictions']:
    with (OUT / (report + '.csv')).open(encoding='utf8') as f:
        bundle[report] = list(csv.DictReader(f))
(ROOT / 'model.js').write_text('const MODEL = ' + json.dumps(bundle, separators=(',', ':')) + ';\n',
                               encoding='utf8')
