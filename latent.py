import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd


class LatentReranker:
    """Train-prefix implicit factors over users and persistent streamer IDs."""

    def __init__(self, users, streamers, user_factors, streamer_factors, weight):
        self.users = {value: i for i, value in enumerate(users.tolist())}
        self.streamers = {value: i for i, value in enumerate(streamers.tolist())}
        self.user_factors = user_factors
        self.streamer_factors = streamer_factors
        self.weight = weight

    @classmethod
    def fit(cls, train, seed, max_factors=32, weight=0.35):
        valid = train[train[:, 4] == 1]
        users, rows = np.unique(valid[:, 1], return_inverse=True)
        streamers, columns = np.unique(valid[:, 3], return_inverse=True)
        rank = min(max_factors, min(len(users), len(streamers)) - 1)
        if rank <= 0:
            return cls(np.array([]), np.array([]), None, None, weight)
        interactions = csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, columns)),
            shape=(len(users), len(streamers)),
        )
        interactions.data = np.log1p(interactions.data)
        prevalence = np.bincount(interactions.indices, minlength=len(streamers))
        idf = (1 + np.log((1 + len(users)) / (1 + prevalence))).astype(np.float32)
        interactions.data *= idf[interactions.indices]
        normalize(interactions, copy=False)
        left, singular, right = randomized_svd(
            interactions, n_components=rank, n_iter=5, random_state=seed,
        )
        scale = np.sqrt(singular)
        return cls(users, streamers, left * scale, right.T * scale, weight)

    @property
    def dimensions(self):
        return self.user_factors.shape[1] if self.user_factors is not None else 0

    def rerank(self, user, shortlist, active):
        user_index = self.users.get(user)
        if user_index is None:
            return shortlist
        known_slots = [i for i, live in enumerate(shortlist) if active[live][0] in self.streamers]
        if len(known_slots) < 2:
            return shortlist
        columns = [self.streamers[active[shortlist[i]][0]] for i in known_slots]
        affinity = self.streamer_factors[columns] @ self.user_factors[user_index]
        latent_order = np.argsort(-affinity, kind="stable")
        latent_ranks = np.argsort(latent_order, kind="stable")
        blended = (1 - self.weight) * np.arange(len(known_slots)) + self.weight * latent_ranks
        ordered = np.argsort(blended, kind="stable")
        output = shortlist.copy()
        for slot, item in zip(known_slots, ordered):
            output[slot] = shortlist[known_slots[item]]
        return output
