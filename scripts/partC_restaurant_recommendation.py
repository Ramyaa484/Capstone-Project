from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


class ItemRecommender:
    def fit(self, ratings):
        self.global_mean = float(ratings['rating'].mean())
        self.matrix = ratings.pivot(index='user_id', columns='restaurant_id', values='rating').sort_index(axis=1)
        self.means = self.matrix.mean(axis=1)
        self.centered = self.matrix.sub(self.means, axis=0)
        self.similarity = pd.DataFrame(
            cosine_similarity(self.centered.fillna(0).to_numpy().T),
            index=self.matrix.columns, columns=self.matrix.columns
        )
        return self

    def predict(self, user, item):
        if user not in self.means.index:
            return self.global_mean
        mean = float(self.means.loc[user])
        if item not in self.similarity.index:
            return mean
        rated = self.centered.loc[user].dropna().drop(index=item, errors='ignore')
        weights = self.similarity.loc[item, rated.index]
        weights = weights[weights > 0].sort_index().sort_values(ascending=False, kind='stable').head(10)
        if weights.empty:
            return mean
        return mean + float(np.dot(weights, rated.loc[weights.index]) / weights.abs().sum())


def main():
    ratings = pd.read_csv('data/interactions.csv')
    assert not ratings.duplicated(['user_id', 'restaurant_id']).any()
    assert not ratings[['user_id', 'restaurant_id', 'rating']].isna().any().any()
    users = ratings['user_id'].nunique()
    items = ratings['restaurant_id'].nunique()
    sparsity = 1 - len(ratings) / (users * items)
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)
    model = ItemRecommender().fit(train)
    actual = test['rating'].to_numpy()
    predictions = np.array([model.predict(r.user_id, r.restaurant_id) for r in test.itertuples(index=False)])
    baseline = float(np.sqrt(np.mean((actual - model.global_mean) ** 2)))
    rmse = float(np.sqrt(np.mean((actual - predictions) ** 2)))
    print('Ratings:', len(ratings), 'Users:', users, 'Restaurants:', items)
    print(f'Matrix sparsity: {sparsity:.6f} ({sparsity:.2%})')
    print('Training ratings:', len(train), 'Test ratings:', len(test))
    print(f'Global-mean RMSE: {baseline:.6f}')
    print(f'Item-based RMSE: {rmse:.6f}')
    assert np.isfinite(predictions).all()
    assert rmse < baseline, 'Item-based RMSE did not improve on baseline'
    full = ItemRecommender().fit(ratings)
    lines = [
        '## Restaurant Recommendation', '',
        f'Ratings: {len(ratings)}; users: {users}; restaurants: {items}.',
        f'Matrix sparsity: {sparsity:.6f} ({sparsity:.2%}).', '',
        f'Training ratings: {len(train)}; test ratings: {len(test)} (seed 42).', '',
        'User means and item cosine similarities are fitted on training ratings only. Unrated centred entries are zero for cosine similarity. Predictions use up to 10 positively similar rated neighbours, with ties broken by smaller restaurant ID. The weighted centred ratings are divided by the sum of absolute similarities and added to the user mean. With no positive neighbour, use the user mean; with no training ratings, use the global training mean.', '',
        '| Method | Test RMSE |', '|---|---:|',
        f'| Global mean | {baseline:.6f} |', f'| Item-based | {rmse:.6f} |', '',
        f'Item-based RMSE is lower. Despite {sparsity:.2%} sparsity, shared ratings provide useful preference signals that the global mean ignores; sparse overlap can still make individual predictions unreliable.', '',
        '### Top-five recommendations after refitting on all ratings', '',
        '| User | Rank | Restaurant ID | Predicted rating |', '|---:|---:|---:|---:|'
    ]
    for user in [1, 2, 3]:
        known = set(ratings.loc[ratings['user_id'] == user, 'restaurant_id'])
        candidates = [(int(item), full.predict(user, item)) for item in full.matrix.columns if item not in known]
        top = sorted(candidates, key=lambda pair: (-round(pair[1], 6), pair[0]))[:5]
        assert len(top) == 5
        assert not known.intersection(item for item, _ in top)
        print(f'User {user}:')
        for rank, (item, prediction) in enumerate(top, 1):
            print(f'  {rank}. Restaurant {item}: {prediction:.6f}')
            lines.append(f'| {user} | {rank} | {item} | {prediction:.6f} |')
    path = Path('reports/partC_customer_intelligence.md')
    existing = path.read_text(encoding='utf-8').split('\n## Restaurant Recommendation\n', 1)[0].rstrip()
    assert '## Anomaly Detection' in existing
    path.write_text(existing + '\n\n' + '\n'.join(lines) + '\n', encoding='utf-8')
    print('Report updated:', path)
    print('Restaurant recommendation verification PASSED')


if __name__ == '__main__':
    main()
