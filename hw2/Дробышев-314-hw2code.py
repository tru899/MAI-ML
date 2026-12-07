import numpy as np
from collections import Counter
from numbers import Integral, Real
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ

    values = np.asarray(feature_vector, dtype=float)
    target = np.asarray(target_vector)
    if values.ndim != 1 or target.ndim != 1 or len(values) != len(target):
        raise ValueError("признак и классы должны быть одномерными и одной длины")

    order = np.argsort(values)
    values = values[order]
    n = len(values)
    left_size = np.flatnonzero(values[:-1] < values[1:]) + 1
    if not len(left_size):
        return np.array([]), np.array([]), None, None

    low, high = values[left_size - 1], values[left_size]
    thresholds = low / 2 + high / 2
    thresholds = np.where(thresholds > low, thresholds, high)

    positives = np.cumsum(target[order] == 1, dtype=float)
    left_pos = positives[left_size - 1]
    right_pos = positives[-1] - left_pos
    right_size = n - left_size

    left_pairs = left_pos * (left_size - left_pos)
    right_pairs = right_pos * (right_size - right_pos)
    ginis = -2 * (left_pairs * right_size + right_pairs * left_size) / (float(n) * left_size * right_size)

    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        if isinstance(feature_types, str):
            feature_types = [feature_types]
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        self._depth = max(self._depth, depth)
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if (self._max_depth is not None and depth >= self._max_depth
                or len(sub_y) < max(self._min_samples_split, 2 * self._min_samples_leaf)):
            node["type"] = "terminal"
            node["class"] = Counter(sorted(sub_y)).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
                if feature_vector.dtype.kind not in "biuf":
                    feature_vector = feature_vector.astype(float)
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: (x[1], x[0]))))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            if np.all(feature_vector == feature_vector[0]):
                continue

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue
            if self._min_samples_leaf > 1:
                sizes = np.searchsorted(np.sort(feature_vector), thresholds)
                valid = (sizes >= self._min_samples_leaf) & (len(sub_y) - sizes >= self._min_samples_leaf)
                if not np.any(valid):
                    continue
                best = np.argmax(ginis[valid])
                threshold, gini = thresholds[valid][best], ginis[valid][best]
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sorted(sub_y)).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ

        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self._feature_types[feature] == "real":
                go_left = float(x[feature]) < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return self.classes_[node["class"]]


    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or not len(y) or len(X) != len(y):
            raise ValueError("нужны матрица признаков и один класс для каждой строки")
        self._feature_types = [self.feature_types] * X.shape[1] if isinstance(self.feature_types, str) else self.feature_types
        if len(self._feature_types) != X.shape[1]:
            raise ValueError("для каждого признака нужен тип real или categorical")
        if self.max_depth is not None and (not isinstance(self.max_depth, Integral) or self.max_depth < 1):
            raise ValueError("max_depth должен быть положительным целым числом")
        self.classes_, y = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError("дерево поддерживает только бинарную классификацию")

        self.n_features_in_ = X.shape[1]
        self._max_depth = self.max_depth
        self._min_samples_split = _sample_count(self.min_samples_split, len(y), 2)
        self._min_samples_leaf = _sample_count(self.min_samples_leaf, len(y), 1)
        self._tree = {}
        self._depth = 0
        self._fit_node(X, y, self._tree)
        return self


    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("число признаков должно совпадать с обучающей выборкой")
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)

    def get_depth(self):
        check_is_fitted(self, "classes_")
        return self._depth


def _sample_count(value, n, minimum):
    if value is None:
        return minimum
    
    if isinstance(value, Integral) and value >= minimum:
        return int(value)
    
    if isinstance(value, Real) and not isinstance(value, Integral):
        if 0 < value < 1 or (minimum == 2 and value == 1):
            return max(minimum, int(np.ceil(value * n)))
    
    raise ValueError("проверьте ограничение на количество объектов")
