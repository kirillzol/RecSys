import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingClassifier


class I2IPipeline:
    def __init__(self, limit=100, seed=42):
        self.limit, self.seed = limit, seed

    def fit_features(self, history, catalog, metadata, graph):
        self.items = np.array(catalog)
        self.index = {i: j for j, i in enumerate(catalog)}
        title = TfidfVectorizer(max_features=20000, min_df=2, sublinear_tf=True)
        self.title = title.fit_transform(metadata.title)
        content = TfidfVectorizer(max_features=30000, min_df=3, sublinear_tf=True)
        self.text = content.fit_transform(metadata.title + ' ' + metadata.content.str[:4000])
        self.semantic = normalize(TruncatedSVD(64, random_state=self.seed).fit_transform(self.text))
        self.graph = normalize(graph.item_vectors)
        counts = history.groupby('item_id').rating.agg(['sum', 'count']).reindex(catalog, fill_value=0)
        self.pop = np.log1p(counts['sum'].to_numpy())
        self.rate = ((counts['sum'] + 1) / (counts['count'] + 5)).to_numpy()
        rows = []
        for start in range(0, len(catalog), 128):
            end = min(start + 128, len(catalog))
            g = self.graph[start:end] @ self.graph.T
            t = self.semantic[start:end] @ self.semantic.T
            for local, anchor in enumerate(range(start, end)):
                score = .5 * g[local] + .5 * t[local]
                score[anchor] = -np.inf
                candidates = np.lexsort((np.arange(len(catalog)), -score))[:self.limit]
                rows.extend((anchor, int(c), g[local, c], t[local, c]) for c in candidates)
        pairs = pd.DataFrame(rows, columns=['anchor', 'candidate', 'graph', 'semantic'])
        a, c = pairs.anchor.to_numpy(), pairs.candidate.to_numpy()
        # Не размножаем всю разреженную текстовую матрицу на L соседей.
        for name, matrix in [('lexical', self.title), ('content_cos', self.text)]:
            values = np.empty(len(pairs))
            for start in range(0, len(pairs), 4096):
                end = start + 4096
                values[start:end] = np.asarray(
                    matrix[a[start:end]].multiply(matrix[c[start:end]]).sum(1)
                ).ravel()
            pairs[name] = values
        # Лексический teacher; его точные признаки не подаются student-модели.
        pairs['related'] = ((pairs.lexical >= .12) | (pairs.content_cos >= .20)).astype(int)
        pairs['pop'] = self.pop[c]
        pairs['rate'] = self.rate[c]
        self.pairs = pairs
        self.features = ['graph', 'semantic', 'pop', 'rate']
        return self

    def fit_relevance(self):
        # Непересекающиеся множества объектов исключают утечку обратных пар.
        rng = np.random.default_rng(self.seed)
        partition = rng.integers(0, 10, len(self.items))
        p = self.pairs
        train = p.loc[(partition[p.anchor] < 6) & (partition[p.candidate] < 6)]
        valid = p.loc[(partition[p.anchor] >= 6) & (partition[p.anchor] < 8) & (partition[p.candidate] >= 6) & (partition[p.candidate] < 8)]
        holdout = p.loc[(partition[p.anchor] >= 8) & (partition[p.candidate] >= 8)]
        self.relevance = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, l2_regularization=1, random_state=self.seed).fit(train[self.features], train.related)
        p['relevance'] = self.relevance.predict_proba(p[self.features])[:, 1]
        # Порог выбирается по F1 только на отдельной validation-разметке.
        thresholds = np.linspace(.1, .8, 15)
        scores = []
        for threshold in thresholds:
            predicted = p.loc[valid.index, 'relevance'] >= threshold
            tp = (predicted & valid.related.eq(1)).sum()
            scores.append(2 * tp / max(predicted.sum() + valid.related.sum(), 1))
        self.threshold = float(thresholds[np.argmax(scores)])
        p['keep'] = p.relevance >= self.threshold
        self.relevance_holdout = p.loc[holdout.index].copy()
        self.relevance_sizes = {'train': len(train), 'validation': len(valid), 'holdout': len(holdout)}
        self.lists = {a: group.copy() for a, group in p.groupby('anchor')}
        return self

    def pair_examples(self, observations, history):
        rows = []
        histories = history.loc[history.rating.eq(1)].groupby('user_id').item_id.agg(list).to_dict()
        for user, group in observations.groupby('user_id'):
            ratings = {self.index[i]: r for i, r in zip(group.item_id, group.rating) if i in self.index}
            for item in histories.get(user, []):
                if item not in self.index:
                    continue
                anchor = self.index[item]
                pairs = self.lists[anchor]
                pairs = pairs.loc[pairs.keep & pairs.candidate.isin(ratings)].copy()
                if len(pairs):
                    pairs['user_id'] = user
                    pairs['rating'] = pairs.candidate.map(ratings)
                    rows.append(pairs)
        return pd.concat(rows, ignore_index=True)

    def fit_attractiveness(self, examples):
        self.attractive_features = self.features + ['relevance']
        self.attractiveness = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=5, random_state=self.seed).fit(examples[self.attractive_features], examples.rating)
        self.pairs['attractiveness'] = self.attractiveness.predict_proba(self.pairs[self.attractive_features])[:, 1]
        self.lists = {a: group.copy() for a, group in self.pairs.groupby('anchor')}
        return self

    def recommend(self, history, seen, users, score='relevance', filtered=True, limit=100):
        histories = history.loc[history.rating.eq(1)].groupby('user_id').item_id.agg(list).to_dict()
        result = {}
        for user in users:
            scores = {}
            for item in histories.get(user, []):
                if item not in self.index:
                    continue
                group = self.lists[self.index[item]]
                if filtered:
                    group = group.loc[group.keep]
                for candidate, value in zip(group.candidate, group[score]):
                    item_id = self.items[candidate]
                    if item_id not in seen.get(user, set()):
                        scores[item_id] = max(scores.get(item_id, -np.inf), value)
            result[user] = sorted(scores, key=lambda i: (-scores[i], i))[:limit]
        return result


def evaluate(predictions, targets, k=10):
    weights = 1 / np.log2(np.arange(2, k + 2))
    rows = []
    for user, relevant in targets.items():
        recs = predictions.get(user, [])[:k]
        hits = np.array([i in relevant for i in recs])
        rows.append((hits.sum() / len(relevant), np.dot(hits, weights[:len(hits)]) / weights[:min(k, len(relevant))].sum()))
    return {f'Recall@{k}': np.mean([r[0] for r in rows]), f'NDCG@{k}': np.mean([r[1] for r in rows])}


def targets_for(observations, catalog, seen):
    catalog = set(catalog)
    targets, stats = {}, {'positive_total': 0, 'outside_catalog': 0, 'already_seen': 0}
    for user, group in observations.groupby('user_id'):
        positive = set(group.loc[group.rating.eq(1), 'item_id'])
        stats['positive_total'] += len(positive)
        stats['outside_catalog'] += len(positive - catalog)
        stats['already_seen'] += len(positive & catalog & seen.get(user, set()))
        eligible = (positive & catalog) - seen.get(user, set())
        if eligible:
            targets[user] = eligible
    stats['users_total'] = observations.user_id.nunique()
    stats['users_evaluated'] = len(targets)
    stats['users_excluded'] = stats['users_total'] - len(targets)
    stats['targets_evaluated'] = sum(map(len, targets.values()))
    return targets, stats


def grouped_ndcg(examples, scores):
    rows = []
    frame = examples.copy()
    frame['score'] = scores
    total = frame.groupby(['user_id', 'anchor']).ngroups
    for _, group in frame.groupby(['user_id', 'anchor'], sort=False):
        positives = group.rating.sum()
        if not positives:
            continue
        ordered = group.sort_values(['score', 'candidate'], ascending=[False, True]).rating.to_numpy()[:10]
        weights = 1 / np.log2(np.arange(2, len(ordered) + 2))
        ideal = (1 / np.log2(np.arange(2, min(10, int(positives)) + 2))).sum()
        rows.append(np.dot(ordered, weights) / ideal)
    return {'NDCG@10': np.mean(rows), 'groups_evaluated': len(rows), 'groups_without_positive': total - len(rows)}
