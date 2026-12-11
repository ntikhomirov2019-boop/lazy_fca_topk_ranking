
import numpy as np
from scipy.stats import hypergeom
from collections import Counter

class Lazy_FCA():
    
    def fit(self, X, y, numeric_cols, categorical_cols):
        self.X_train = X.copy()
        self.y_train = y.copy()
        self.positive_train_mask = (self.y_train == 1)
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        self.set_parameters(**params)
        return self

    def set_parameters(self, k=None, min_precision=None, policy=None):
        if k is not None:
            self.k = k

        if min_precision is not None:
            self.min_precision = min_precision

        if policy is not None:
            self.top_k_candidates_politic = {
                'shared': self.top_k_candidates_shared_pool,
                'per_class': self.top_k_candidates_per_class,
                'random': self.top_k_candidates_random,
            }[policy]

    def create_description(self, q, g):
        pattern = {}

        for j, (qj, gj) in enumerate(zip(q, g)):
            if j in self.numeric_cols:
                qj, gj = float(qj), float(gj)
                pattern[j] = (min(qj, gj), max(qj, gj))

            elif j in self.categorical_cols and qj == gj:
                pattern[j] = qj

        return pattern

    def calculate_matches(self, description, x):
        mask = np.ones(len(x), dtype=bool)

        for pos, value in description.items():
            if pos in self.numeric_cols:
                low, high = value
                column = x[:, pos].astype(float)
                mask &= (column >= low) & (column <= high)

            elif pos in self.categorical_cols:
                mask &= (x[:, pos] == value)

        return np.count_nonzero(mask)

    def calculate_p_value(self, supporters, opposers, num_own, num_other):

        return hypergeom.sf(supporters - 2, num_own + num_other - 1, num_own - 1, supporters + opposers - 1)


    def create_candidate (self, x_train, query, mask):

        x_train_positive = x_train[mask]
        x_train_negative = x_train[~mask]

        candidate_positive = {'label': 'positive', 'counts': {}}

        candidate_negative = {'label': 'negative', 'counts': {}}

        for i in range(len( x_train_positive)):
            g =  x_train_positive[i]
            description = self.create_description(query, g)
            candidate_positive['counts'][i] = (self.calculate_matches(description, x_train_positive), self.calculate_matches(description,  x_train_negative))

            if candidate_positive['counts'][i][0] <= 0.02 * len(x_train):
                del candidate_positive['counts'][i]

        for i in range(len(x_train_negative)):
            g = x_train_negative[i]
            description = self.create_description(query, g)
            candidate_negative['counts'][i] = (self.calculate_matches(description, x_train_negative), self.calculate_matches(description, x_train_positive))

            if candidate_negative['counts'][i][0] <= 0.02 * len(x_train):
                del candidate_negative['counts'][i]

        return candidate_positive, candidate_negative

    def calculate_metrics (self, x, mask, candidate):
        
        if not candidate['counts']:
            return {candidate['label']: {}}
        
        num_positive = len(x[mask])
        num_negative = len(x[~mask])
        supporters, opposers = np.array(list(candidate['counts'].values())).T
        if candidate['label'] == 'positive':
            tp, fp = np.array(list(candidate['counts'].values())).T
            support =  tp/num_positive
            precision = tp/(tp+fp)
            p_value = self.calculate_p_value(supporters=tp, opposers=fp, num_own=num_positive, num_other=num_negative)
            lift = precision / (num_positive / (num_positive + num_negative))
            metric = 0.5 * (supporters / num_positive - opposers /num_negative + 1)
        else:
            tn, fn = np.array(list(candidate['counts'].values())).T
            support =  tn/num_negative
            precision = tn/(tn+fn)
            p_value = self.calculate_p_value(supporters=tn, opposers=fn, num_own=num_negative, num_other=num_positive)
            lift = precision / (num_negative / (num_positive + num_negative))
            metric = 0.5 * (supporters / num_negative - opposers /num_positive + 1)

        result = {candidate['label']: {i: {
            'support': round(float(s), 4),
            'precision': float(p),
            'p_value': float(p_v),
            'lift': float(l),
            'metric': float(m),
            'supporters': int(own),
            'opposers': int(other),
            }
            for i, s, p, p_v,  l, m, own, other in zip(
            candidate['counts'].keys(),
            support,
            precision,
            p_value,
            lift, 
            metric,
            supporters,
            opposers)}}

        return result

    
    def top_k_candidates_shared_pool(self, result, k=10, min_precision=0.7):

        candidates = [{'label': label, 'id': i, **metrics}
            for label, pool in result.items()
            for i, metrics in pool.items()
            if metrics['precision'] >= min_precision]

        return sorted(candidates, key=lambda candidate: candidate['p_value'])[:k]


    def top_k_candidates_per_class(self, result, k=10, min_precision=0.7):
        selected = []

        for label, pool in result.items():
            candidates = [{'label': label, 'id': i, **metrics}
                for i, metrics in pool.items()
                if metrics['precision'] >= min_precision]

            selected += sorted(
                candidates, key=lambda candidate: candidate['p_value']
            )[:k]

        return selected
    
    def top_k_candidates_random(self, result, k=10, min_precision=0.7):
        candidates = [{'label': label, 'id': i, **metrics}
            for label, pool in result.items()
            for i, metrics in pool.items()
            if metrics['precision'] >= min_precision]

        indices = np.random.choice(
            len(candidates), size=min(k, len(candidates)), replace=False
        )

        return [candidates[i] for i in indices]

    def show_top_k(self, query):
        positive, negative = self.create_candidate(self.X_train, query, self.positive_train_mask)

        result = {
            **self.calculate_metrics(
                self.X_train, self.positive_train_mask, positive
            ),
            **self.calculate_metrics(
                self.X_train, self.positive_train_mask, negative
            ),
        }

        top = self.top_k_candidates_politic(
            result, self.k, self.min_precision
        )

        if not top:
            print("Нет кандидатов после фильтрации — отказ от предсказания.")
            return top

        for rank, candidate in enumerate(top, start=1):
            mask = (
                self.positive_train_mask
                if candidate['label'] == 'positive'
                else ~self.positive_train_mask
            )

            g = self.X_train[mask][candidate['id']]
            description = self.create_description(query, g)

            print(f"\n#{rank} | Индекс: {candidate['id']} | Класс: {candidate['label']}")
            print("Описание:", description)
            print("Сторонники:", candidate['supporters'])
            print("Противники:", candidate['opposers'])
            print("Support:", candidate['support'])
            print("Precision:", candidate['precision'])
            print("p-value:", candidate['p_value'])

        return top

    
    def predict_class(self, top_candidates):
        if not top_candidates:
            return None

        votes = Counter(c['label'] for c in top_candidates)
        max_votes = max(votes.values())

        winners = [label for label, count in votes.items() if count == max_votes]

        return winners[0] if len(winners) == 1 else None

    def predict(self, query):
        positive, negative = self.create_candidate(self.X_train, query, self.positive_train_mask)

        result = {**self.calculate_metrics(self.X_train, self.positive_train_mask, positive), **self.calculate_metrics(self.X_train, self.positive_train_mask, negative)}

        top = self.top_k_candidates_politic(result, self.k, self.min_precision)

        label = self.predict_class(top)
        return {'positive': 1, 'negative': 0, None: None}[label]


