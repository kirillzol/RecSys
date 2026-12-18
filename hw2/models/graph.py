import numpy as np
import torch
from scipy import sparse


class LightGCN:
    def __init__(self, factors=32, layers=2, epochs=20, seed=42):
        self.factors, self.layers, self.epochs, self.seed = factors, layers, epochs, seed

    def fit(self, history, users, items):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        ui, ii = {u: n for n, u in enumerate(users)}, {i: n for n, i in enumerate(items)}
        positives = history.loc[history.rating.eq(1) & history.item_id.isin(ii)]
        u = positives.user_id.map(ui).to_numpy()
        i = positives.item_id.map(ii).to_numpy()
        size = len(users) + len(items)
        adjacency = sparse.coo_matrix((np.ones(2 * len(u)), (np.r_[u, i + len(users)], np.r_[i + len(users), u])), shape=(size, size)).tocsr()
        degree = np.maximum(np.asarray(adjacency.sum(1)).ravel(), 1) ** -.5
        adjacency = (sparse.diags(degree) @ adjacency @ sparse.diags(degree)).tocoo()
        graph = torch.sparse_coo_tensor(np.vstack([adjacency.row, adjacency.col]), adjacency.data.astype('float32'), adjacency.shape).coalesce()
        embedding = torch.nn.Parameter(torch.randn(size, self.factors) * .1)
        optimizer = torch.optim.Adam([embedding], lr=.03)
        observed = {ui[user]: set(group.item_id.map(ii).dropna().astype(int)) for user, group in history.groupby('user_id')}

        def propagate():
            states = [embedding]
            for _ in range(self.layers):
                states.append(torch.sparse.mm(graph, states[-1]))
            return torch.stack(states).mean(0)

        self.losses = []
        for _ in range(self.epochs):
            # BPR negatives — только ненаблюдавшиеся в history объекты.
            negatives = rng.integers(len(items), size=len(u))
            for j, user in enumerate(u):
                while negatives[j] in observed[user]:
                    negatives[j] = rng.integers(len(items))
            vectors = propagate()
            uv, pv, nv = vectors[u], vectors[i + len(users)], vectors[negatives + len(users)]
            loss = torch.nn.functional.softplus(-(uv * (pv - nv)).sum(1)).mean() + 1e-4 * embedding.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.losses.append(float(loss.detach()))
        self.item_vectors = propagate().detach().numpy()[len(users):]
        return self
