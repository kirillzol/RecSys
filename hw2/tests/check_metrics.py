import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from models.pipeline import evaluate, targets_for, grouped_ndcg
m=evaluate({'u':['a', 'z']}, {'u':{'a','b','c'}}, 10)
assert np.isclose(m['Recall@10'], 1/3)
assert np.isclose(m['NDCG@10'],1/(1+1/np.log2(3)+.5))
assert evaluate({'u':[]},{'u':{'a'}})['NDCG@10']==0
obs=pd.DataFrame([('u','a',1),('u','b',1),('u','c',1),('v','a',0)],columns=['user_id','item_id','rating'])
t,s=targets_for(obs,['a','b'],{'u':{'a'}})
assert t=={'u':{'b'}} and s['outside_catalog']==1 and s['already_seen']==1 and s['users_excluded']==1
p=pd.DataFrame({'user_id':['u','u','v'], 'anchor':[0,0,1], 'candidate':[1,2,2], 'rating':[1,0,0]})
a=grouped_ndcg(p,[1,0,0]); b=grouped_ndcg(p,[0,1,0])
assert a['NDCG@10']==1 and np.isclose(b['NDCG@10'],1/np.log2(3))
assert a['groups_without_positive']==1
print('Metric checks passed')

# Изменение test не должно менять отбор пользователей и разбиение train.
from tempfile import TemporaryDirectory
from models.data import load_data
with TemporaryDirectory() as directory:
    path = Path(directory)
    source = pd.DataFrame([
        {'userId': str(u), 'trainRatings': repr({str(i): int(i % 3 == 0) for i in range(40)}), 'testRatings': repr({'100': 1})}
        for u in range(8)
    ])
    source.to_csv(path / 'user_ratings.gz', index=False)
    first, _, _ = load_data(path, n_users=4)
    source['testRatings'] = repr({'999': 0, '1000': 1})
    source.to_csv(path / 'user_ratings.gz', index=False)
    second, _, _ = load_data(path, n_users=4)
    pd.testing.assert_frame_equal(
        first.query("split != 'test'").reset_index(drop=True),
        second.query("split != 'test'").reset_index(drop=True),
    )
    assert first.user_id.nunique() == 4
    assert not first.query("split != 'test'").duplicated(['user_id', 'item_id']).any()
print('Split isolation checks passed')

# Выдача не возвращает известные объекты и не добавляет кандидатов вне i2i.
from models.pipeline import I2IPipeline
model = I2IPipeline()
model.items = np.array(['a', 'b', 'c'])
model.index = {'a': 0, 'b': 1, 'c': 2}
model.lists = {0: pd.DataFrame({'candidate': [1, 2], 'keep': [True, False], 'relevance': [.9, .8]})}
history = pd.DataFrame({'user_id': ['u'], 'item_id': ['a'], 'rating': [1]})
assert model.recommend(history, {'u': {'a', 'b'}}, ['u']) == {'u': []}
assert model.recommend(history, {'u': {'a', 'b'}}, ['u'], filtered=False) == {'u': ['c']}
assert model.recommend(history, {}, ['cold']) == {'cold': []}
print('Candidate isolation checks passed')
