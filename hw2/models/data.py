import ast
import hashlib
import heapq
from collections import Counter

import numpy as np
import pandas as pd


def stable_hash(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest()[:16], 16)


def load_data(path, n_users=1500, seed=42):
    selected = []
    all_items = set()
    totals = Counter()
    ratings = Counter()
    for chunk in pd.read_csv(path / 'user_ratings.gz', chunksize=500, dtype={'userId': str}):
        for row in chunk.itertuples():
            train = ast.literal_eval(row.trainRatings)
            test = ast.literal_eval(row.testRatings)
            totals['users'] += 1
            totals['train'] += len(train)
            totals['test'] += len(test)
            all_items.update(train)
            all_items.update(test)
            ratings.update(train.values())
            # Отбор зависит только от train и идентификатора пользователя.
            if len(train) >= 30 and sum(v == 1 for v in train.values()) >= 5:
                totals['eligible'] += 1
                key = stable_hash(f'{seed}:{row.userId}')
                entry = (-key, row.userId, train, test)
                if len(selected) < n_users:
                    heapq.heappush(selected, entry)
                elif entry > selected[0]:
                    heapq.heapreplace(selected, entry)
    rows = []
    for _, user, train, test in sorted(selected, reverse=True):
        items = sorted(train, key=lambda i: stable_hash(f'{seed}:{user}:{i}'))
        a, b = int(.6 * len(items)), int(.8 * len(items))
        for j, item in enumerate(items):
            rows.append((user, item, train[item], 'history' if j < a else 'fit' if j < b else 'validation'))
        rows.extend((user, item, value, 'test') for item, value in test.items())
    frame = pd.DataFrame(rows, columns=['user_id', 'item_id', 'rating', 'split'])
    totals['items'] = len(all_items)
    return frame, dict(totals), dict(ratings)


def load_metadata(path, catalog):
    parts = []
    for chunk in pd.read_csv(path / 'item_meta.gz', chunksize=3000, dtype={'itemId': str}):
        parts.append(chunk.loc[chunk.itemId.isin(catalog), ['itemId', 'title', 'content']])
    return pd.concat(parts).drop_duplicates('itemId').set_index('itemId').reindex(catalog).fillna('')
