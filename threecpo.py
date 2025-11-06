import numpy as np
from sklearn.datasets._base import Bunch
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.utils import check_random_state
from sklearn.cluster import KMeans, kmeans_plusplus as kpp
from sklearn.metrics.pairwise import pairwise_distances_argmin_min
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.preprocessing import normalize
from clustpy.utils import EvaluationAlgorithm, EvaluationDataset, EvaluationMetric, evaluate_multiple_datasets
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
from clustpy.data import load_optdigits as load_optdigits_clustpy, load_sport_articles as load_sport_articles_clustpy, \
        load_wholesale_customers as load_wholesale_customers_clustpy, \
        load_gene_expression_cancer_rna_seq as load_gene_expression_cancer_rna_seq_clustpy, \
        load_newsgroups as load_newsgroups_clustpy, load_reuters21578 as load_reuters21578_clustpy, \
        load_webkb as load_webkb_clustpy
import matplotlib.pyplot as plt
import time
from scipy.optimize import linear_sum_assignment

"""
=================
Distance Function
=================
"""

def poisson_dist(X: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate the Poisson-based distance between row x and row y.

    Parameters
    ----------
    X : np.ndarray
        The first row or an array containing multiple 'first' rows
    y : np.ndarray
        The second row

    Returns
    -------
    dist : float
        The distance between the rows
    """
    assert y.ndim == 1
    row_sum_y = y.sum()
    if X.ndim == 2:
        assert X.shape[1] == y.shape[0]
        row_sum_x = X.sum(1).reshape((-1, 1))
        column_sums = X + y.reshape((1, -1))
        N_xy = row_sum_x + row_sum_y
        dist_x = (X * np.log(N_xy * X / row_sum_x / column_sums)).sum(1)
        dist_y = (y * np.log(N_xy * y / row_sum_y / column_sums)).sum(1)
    else:
        assert X.shape == y.shape
        row_sum_x = X.sum()
        column_sums = X + y
        N_xy = row_sum_x + row_sum_y
        dist_x = (X * np.log(N_xy * X / row_sum_x / column_sums)).sum()
        dist_y = (y * np.log(N_xy * y / row_sum_y / column_sums)).sum()
    dist = np.maximum(0, dist_x + dist_y) # consider numerical issues
    return dist

def poisson_seeding(X: np.ndarray, n_clusters: int, random_state: np.random.RandomState | int) -> np.ndarray:
    """
    Apply a k-means++ like seeding based on the poisson dist to select rows.

    Parameters
    ----------
    X : np.ndarray
        The data matrix
    n_clusters : int
        The number of clusters
    random_state : np.random.RandomState | int
        The random state

    Returns
    -------
    selected_rows : np.ndarray
        The selected rows
    """
    random_state = check_random_state(random_state)
    selected_rows = np.zeros((n_clusters, X.shape[1]))
    # Get initial row randomly
    init_row_id = random_state.randint(X.shape[0])
    selected_rows[0] = X[init_row_id]
    distance_closest_row = np.ones(X.shape[0]) * np.inf
    # Add new rows
    for i in range(1, n_clusters):
        if X.shape[1] > 1:
            distance_closest_row = np.minimum(distance_closest_row, poisson_dist(X, selected_rows[i - 1]))
        else:
            distance_closest_row = np.minimum(distance_closest_row, np.abs(X[:, 0] - selected_rows[i - 1]))
        squared_distances = distance_closest_row ** 2
        if squared_distances.max() == 0:
            squared_distances += 1e-10
        probs = squared_distances / squared_distances.sum()
        new_row_id = random_state.choice(X.shape[0], p=probs)
        selected_rows[i] = X[new_row_id]
    return selected_rows


def initial_poisson_clustering_labels(X: np.ndarray, n_clusters: int, init_strat: str, random_state: np.random.RandomState | int) -> np.ndarray:
    """
    Initialize the labels for Poisson-based clustering.
    The initialization strategy can be:
    - random initialization (random)
    - labels obtained by a full kmeans run (kmeans)
    - labels obtained by kmeans++ seeding (kmeans++)
    - labels obtained by normalizing the rows considering relative frequencies followed by a full kmaens run (rf+kmeans)
    - labels obtained by normalizing the rows considering relative frequencies followed by kmeans++ seeding (rf+kmeans++)
    - labels obtained by kmeans++ seeding using the poisson distance (poisson++)

    Parameters
    ----------
    X : np.ndarray
        The data matrix
    n_clusters : int
        The number of clusters
    init_strat : str
        The initialization strategy. Can be 'random', 'kmeans', 'kmeans++', 'rf+kmeans', 'rf+kmeans++', or 'poisson++'
    random_state : np.random.RandomState | int
        The random state

    Returns
    -------
    labels : np.ndarray
        The initial cluster labels
    """
    assert init_strat in ["random", "kmeans", "kmeans++", "rf+kmeans", "rf+kmeans++", "poisson++"]
    random_state = check_random_state(random_state)
    if init_strat.startswith("rf+"):
        # Normalize rows by relative frequencies
        row_sums = X.sum(1).reshape((-1, 1))
        X = X / row_sums
    if init_strat == "random":
        labels = None
        while labels is None or np.unique(labels).shape[0] != n_clusters:
            labels = random_state.randint(0, n_clusters, size=X.shape[0])
    elif init_strat in ["kmeans", "rf+kmeans"]:
        km = KMeans(n_clusters, random_state=random_state)
        km.fit(X)
        labels = km.labels_
    elif init_strat in ["kmeans++", "rf+kmeans++"]:
        centers_kpp, _ = kpp(X, n_clusters, random_state=random_state)
        labels, _ = pairwise_distances_argmin_min(X=X, Y=centers_kpp, metric='euclidean', metric_kwargs={'squared': True})
    elif init_strat == "poisson++":
        centers_poisson = poisson_seeding(X, n_clusters, random_state)
        labels, _ = pairwise_distances_argmin_min(X=X, Y=centers_poisson, metric=poisson_dist)
    return labels

"""
=====================
Comparison Algorithms
=====================
"""

class SphericalKMeans(BaseEstimator, ClusterMixin):
    """
    The Spherical-k-Means algorithm.

    Parameters
    ----------
    n_clusters : int
        the number of clusters
    n_init : int
        The number of times the algorithm is executed using different seeds. Only the result with the lowest inertia will be returned
    max_iter : int
        maximum number of iterations for the algorithm
    random_state : np.random.RandomState | int
        The random state

    Attributes
    ----------
    inertia_ : float
        The final inertia
    labels_ : np.ndarray
        The cluster labels
    cluster_centers_ : np.ndarray
        The cluster centers
    n_iter_ : int
        The number of used iterations
    """
    def __init__(self, n_clusters: int, n_init: int = 10, max_iter: int = 300, random_state: np.random.RandomState | int = None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = check_random_state(random_state)

    def calculate_inertia(self, X: np.ndarray, centers: np.ndarray, labels: np.ndarray) -> float:
        """
        Calculate the inertia for Spherical-k-Means.
        It is based on the following formulation:
        Within-cluster-sum-of-squares (WCSS) corresponds to 2 * within-cluster-sum-of-cosine-dissimilarities

        Parameters
        ----------
        X : np.ndarray
            The data set
        centers : np.ndarray
            The cluster centers
        labels : np.ndarray
            The cluster labels

        Returns
        -------
        inertia : float
            The inertia with respect to the given clustering parameters
        """
        wcss = ((X-centers[labels])**2).sum()
        inertia = 0.5 * wcss
        return inertia

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> 'SphericalKMeans':
        """
        Fit Spherical-k-Means to the given data set.

        Parameters
        ----------
        X : np.ndarray
            The data set
        y : np.ndarray
            The labels

        Returns
        -------
        self : SphericalKMeans
            This instance of the Spherical-k-Means algorithm
        """
        assert self.n_clusters < X.shape[0]
        # Convert X to unit size vectors
        X = normalize(X)
        # Start clustering proocess
        self.inertia_ = np.inf
        for _ in range(self.n_init):
            # Initialize clusters
            centers = kpp(X, self.n_clusters, random_state=self.random_state)[0]
            centers = normalize(centers)
            labels, _ = pairwise_distances_argmin_min(X, centers, metric='euclidean', metric_kwargs={'squared': True})
            for iteration in range(self.max_iter):
                # Optimization step
                centers = np.array([np.mean(X[labels == cluster_id], axis=0) for cluster_id in range(self.n_clusters)])
                centers = normalize(centers)
                old_labels = labels
                labels, _ = pairwise_distances_argmin_min(X, centers, metric='euclidean', metric_kwargs={'squared': True})
                # Check convergence
                if np.array_equal(labels, old_labels):
                    break
            inertia_iter = self.calculate_inertia(X, centers, labels)
            # Check if run was better than other iterations
            if inertia_iter < self.inertia_:
                self.inertia_ = inertia_iter
                self.cluster_centers_ = centers
                self.labels_ = labels.astype(np.int32)
                self.n_iter_ = iteration + 1

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels for the given data set using Spherical-k-Means.

        Parameters
        ----------
        X : np.ndarray
            The data set

        Returns
        -------
        self : np.ndarray
            The predicted labels
        """
        labels, _ = pairwise_distances_argmin_min(X, self.cluster_centers_, metric='euclidean', metric_kwargs={'squared': True})
        return labels


def get_log_probs_poisson(X: np.ndarray, row_lambdas: np.ndarray, column_lambdas: np.ndarray) -> np.ndarray:
    """
    Calculate the relevant part of the loss for Poisson-based approaches.
    This is equal to: X_ij * log(lambda_j^C) - lambda_i^R * lambda_j^C.

    Parameters
    ----------
    X : np.ndarray
        The data matrix
    row_lambdas : np.ndarray
        The row lambdas
    column_lambdas : np.ndarray
        The cluster-specific column lambdas

    Returns
    -------
    log_probs : np.ndarray
        The log probabilites with respect to the given clustering parameters
    """
    assert not np.any(row_lambdas == 0) and not np.any(column_lambdas == 0), f"row_lambdas: {row_lambdas}, column_lambdas: {column_lambdas}"
    column_lambdas_log = np.log(column_lambdas)
    mus = row_lambdas.reshape((-1,1)) @ column_lambdas.reshape((1,-1))
    log_probs = X * column_lambdas_log.reshape((1,-1)) - mus
    return log_probs


class PoissonL(BaseEstimator, ClusterMixin):
    """
    The PoissonL algorithm.

    Parameters
    ----------
    n_clusters : int
        number of clusters
    n_init: int
        The number of times the algorithm is executed using different seeds. Only the result with the best reward will be returned
    max_iter : int
        Maximum number of iterations during the optimization
    init_strat : str
        The initialization strategy. Can be 'random', 'kmeans', 'kmeans++', 'rf+kmeans', 'rf+kmeans++', or 'poisson++'
    random_state : np.random.RandomState | int
        The random state

    Attributes
    ----------
    reward_ : float
        The final reward
    labels_ : np.ndarray
        The cluster labels
    column_lambdas_ : np.ndarray
        The cluster-specific column lambdas
    n_iter_ : int
        The number of used iterations
    """
    def __init__(self, n_clusters: int, n_init: int = 10, max_iter: int = 300, init_strat: str="poisson++", random_state: np.random.RandomState | int=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.init_strat = init_strat.lower()
        self.random_state = check_random_state(random_state)

    def update_column_lambdas(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Update the cluster-specific column lambdas.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        labels : np.ndarray
            The cluster labels

        Returns
        -------
        column_lambdas : np.ndarray
            The updated column lambdas
        """
        column_lambdas = np.ones((self.n_clusters, X.shape[1]), dtype=float)
        for clust in range(self.n_clusters):
            cluster_subset = X[labels == clust]
            if cluster_subset.shape[0] == 0:
                continue
            cluster_column_sum = cluster_subset.sum(0)
            column_lambdas[clust] = cluster_column_sum / cluster_column_sum.sum()
        return column_lambdas

    def update_labels(self, X: np.ndarray, row_lambdas: np.ndarray, column_lambdas: np.ndarray) -> np.ndarray:
        """
        Update the cluster labels using probabilities.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        row_lambdas : np.ndarray
            The row lambdas
        column_lambdas : np.ndarray
            The cluster-specific column lambdas

        Returns
        -------
        labels : np.ndarray
            The updated labels
        """
        probs = np.zeros((X.shape[0], self.n_clusters))
        for clust in range(self.n_clusters):
            probs_clust = get_log_probs_poisson(X, row_lambdas, column_lambdas[clust])
            probs[:, clust] = probs_clust.sum(1)
        labels = np.argmax(probs, axis=1)
        return labels

    def calculate_reward(self, X: np.ndarray, labels: np.ndarray, row_lambdas: np.ndarray, column_lambdas: np.ndarray) -> float:
        """
        Calculate the reward for PoissonL/PoissonC.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        labels : np.ndarray
            The cluster labels
        row_lambdas : np.ndarray
            The row lambdas
        column_lambdas : np.ndarray
            The cluster-specific column lambdas

        Returns
        -------
        reward : float
            The reward with respect to the given clustering parameters
        """
        reward = 0.
        for clust in range(self.n_clusters):
            in_cluster = (labels==clust)
            cluster_subset = X[in_cluster]
            if cluster_subset.shape[0] == 0:
                continue
            probs_clust = get_log_probs_poisson(cluster_subset, row_lambdas[in_cluster], column_lambdas[clust])
            reward += probs_clust.sum()
        return reward

    def fit(self, X: np.ndarray, y: np.ndarray=None) -> 'PoissonL':
        """
        Execute the actual PoissonL/PoissonC clustering process.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        y : np.ndarray
            The labels

        Returns
        -------
        self : PoissonL
            This instance of the PoissonL/PoissonC algorithm
        """
        assert self.n_clusters < X.shape[0]
        assert np.all(X >= 0)
        X = X.astype(float)
        X += 1e-10
        row_lambdas = X.sum(1)
        self.reward_ = -np.inf
        for _ in range(self.n_init):
            # Initialize
            labels  = initial_poisson_clustering_labels(X, self.n_clusters, self.init_strat, self.random_state)
            # Start procdeure
            for iteration in range(self.max_iter):
                column_lambdas = self.update_column_lambdas(X, labels)
                old_labels = labels 
                labels = self.update_labels(X, row_lambdas, column_lambdas)
                if np.array_equal(labels, old_labels):
                    break
            # Save result with best reward
            reward_iter = self.calculate_reward(X, labels, row_lambdas, column_lambdas)
            if reward_iter > self.reward_:
                self.reward_ = reward_iter
                self.labels_ = labels.astype(np.int32)
                self.column_lambdas_ = column_lambdas
                self.n_iter_ = iteration + 1

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels for the given data set using PoissonL.

        Parameters
        ----------
        X : np.ndarray
            The data matrix

        Returns
        -------
        self : np.ndarray
            The predicted labels
        """
        X = X.astype(float)
        X += 1e-10
        row_lambdas = X.sum(1)
        labels = self.update_labels(X, row_lambdas, self.column_lambdas_)
        return labels

class PoissonC(PoissonL):
    
    def update_labels(self, X: np.ndarray, row_lambdas: np.ndarray, column_lambdas: np.ndarray) -> np.ndarray:
        """
        Update the cluster labels using Chi-squared.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        row_lambdas : np.ndarray
            The row lambdas
        column_lambdas : np.ndarray
            The cluster-specific column lambdas

        Returns
        -------
        labels : np.ndarray
            The updated labels
        """
        diffs = np.zeros((X.shape[0], self.n_clusters))
        for clust in range(self.n_clusters):
            mus = row_lambdas.reshape((-1,1)) @ column_lambdas[clust].reshape((1,-1))
            diffs_clust = (X - mus)**2 / mus
            diffs[:, clust] = diffs_clust.sum(1)
        labels = np.argmin(diffs, axis=1)
        return labels

"""
====
3CPO
====
"""

def integer_penalty(integer: int) -> float:
    """
    Calculate a penalty for integer values based on the universal prior for integers.

    Parameters
    ----------
    integer : int
        The integer value

    Returns
    -------
    penalty : float
        The penalty
    """
    assert type(integer) is int or type(integer) is np.int32 or type(
        integer) is np.int64, "The input to calculate the penalty of must be an integer. Your input:\n{0} (type: {1})".format(
        integer, type(integer))
    penalty = 0
    if integer != 0:
        last_interim_result = np.log(integer)
        while last_interim_result > 0:
            penalty += last_interim_result
            last_interim_result = np.log(last_interim_result)
    penalty = penalty + np.log(2.865064)
    return penalty


class ThreeCPO(BaseEstimator, ClusterMixin):
    """
    The 3CPO algorithm.

    Parameters
    ----------
    n_clusters : int
        number of clusters
    n_init: int
        The number of times the algorithm is executed using different seeds. Only the result with the best reward will be returned
    max_iter : int
        Maximum number of iterations during the optimization
    outliers : bool
        Indicate if outltiers should be identified
    init_strat : str
        The initialization strategy for the labels. Can be 'random', 'kmeans', 'kmeans++', 'rf+kmeans', 'rf+kmeans++', or 'poisson++'
    init_strat_columns : str
        The initialization strategy for the columns in c_minus. Can be 'random' or 'strategy'
    column_bias_type : str
        Type of column bias. Can be 'none', 'mdl' or 'bic'
    ignore_c_minus : bool
        If true, C_minus will always be the empty set. Used for ablation study
    ignore_c_zero : bool
        If true, C_zero will always be the empty set. Used for ablation study
    track_reward : bool
        track a list of the reward after each operation
    random_state : np.random.RandomState | int
        The random state

    Attributes
    ----------
    reward_ : float
        The final reward
    labels_ : np.ndarray
        The cluster labels
    c_minus_ : np.ndarray
        Indicator array for columns in C_minus
    c_zero_ : np.ndarray
        Indicator array for columns in C_zero
    c_one_ : np.ndarray
        Indicator array for columns in C_one
    column_lambdas_minus_ : np.ndarray
        The cluster-specific column lambdas in C_minus
    column_lambdas_zero_ : np.ndarray
        The cluster-specific column lambdas in C_zero
    column_lambdas_one_ : np.ndarray
        The cluster-specific column lambdas in C_one
    n_c_minus_changes_ : int
        The number of changes in C_minus
    n_c_zero_changes_ : int
        The number of changes in C_zero
    n_iter_ : int
        The number of used iterations
    all_rewards_ : tuple
        Tuple containig build as follows: (reward after each operation, iteration of change in C_Minus, iteration of change in C_zero).
        Is None if track_reward is False
    """
    def __init__(self, n_clusters: int, n_init: int = 10, max_iter: int = 300, outliers: bool = False, init_strat: str = "poisson++", init_strat_columns: str = "random", column_bias_type: str = "mdl", ignore_c_minus: bool = False, 
                 ignore_c_zero: bool = False, track_reward: bool = False, random_state: np.random.RandomState | int = None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.outliers = outliers
        self.init_strat = init_strat.lower()
        self.init_strat_columns = init_strat_columns.lower()
        self.column_bias_type = column_bias_type.lower()
        self.ignore_c_minus = ignore_c_minus
        self.ignore_c_zero = ignore_c_zero
        self.track_reward = track_reward
        self.random_state = check_random_state(random_state)

    def init_column_partitions(self, X: np.ndarray, column_sums: np.ndarray, reward_in_c_minus: np.ndarray) -> (np.ndarray, np.ndarray, np.ndarray):
        """
        Initialize the column partition into c_minus, c_zero and c_one.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        column_sums : np.ndarray
            The column sums
        reward_in_c_minus : np.ndarray
            The rewards in c_minus

        Returns
        -------
        tuple : (np.ndarray, np.ndarray, np.ndarray)
            The partitions c_one, c_zero and c_minus
        """
        assert self.init_strat_columns in ["strategy", "random"]
        # Init selection for C_minus vs C_one
        if not self.ignore_c_minus:
            if self.init_strat_columns == "strategy":
                row_sums = X.sum(1)
                global_sum = row_sums.sum()
                row_sums_adj = (-X + row_sums.reshape((-1,1))) / (global_sum - column_sums.reshape((1,-1)))
                # Calculate rewards
                reward_in_c_zero = X*np.log(row_sums_adj) + X*np.log(column_sums).reshape((1,-1)) - row_sums_adj * column_sums.reshape((1,-1))
                reward_in_c_zero = reward_in_c_zero.sum(0)
                # Select column that have a higher reward in C_zero/C_one
                c_one = reward_in_c_zero > reward_in_c_minus
                # Add random columns to C_one
                min_value = min(reward_in_c_minus.min(), reward_in_c_zero.min(), 0)
                prob_random = (reward_in_c_zero + min_value) / (reward_in_c_minus + reward_in_c_zero + 2 * min_value)
                c_one[prob_random > self.random_state.rand(X.shape[1])] = True
                if not np.any(c_one):
                    # Set best value to True
                    c_one[np.argmax(reward_in_c_zero - reward_in_c_minus)] = True
            else:
                c_one = np.zeros(X.shape[1], dtype=bool)
                random_columns = self.random_state.rand(X.shape[1])
                c_one[random_columns >= min(0.5, random_columns.max())] = True
        else:
            c_one = np.ones(X.shape[1], dtype=bool)
        c_minus = ~c_one
        c_zero = np.zeros(X.shape[1], dtype=bool)
        return c_one, c_zero, c_minus

    def get_column_biases(self, column_sums: np.ndarray, n_samples: int) -> np.ndarray:
        """
        Calculate the biases for columns within c_one.

        Parameters
        ----------
        column_sums : np.ndarray
            The column sums
        n_samples : int
            The number of samples in the dataset

        Returns
        -------
        column_biases : np.ndarray
            The column biases
        """
        assert self.column_bias_type in ["none", "mdl", "bic"]
        if self.column_bias_type == "none":
            column_biases = np.zeros(column_sums.shape[0])
        elif self.column_bias_type == "mdl":
            column_biases = (self.n_clusters - 1) * np.log(column_sums)
        else:
            column_biases = np.zeros(column_sums.shape[0]) + 0.5 * self.n_clusters * np.log(n_samples)
        return column_biases

    def update_lambdas(self, X: np.ndarray, labels: np.ndarray, c_one: np.ndarray, c_zero: np.ndarray) -> (np.ndarray, np.ndarray):
        """
        Update row and the cluster-specific column lambdas in c_one.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        labels : np.ndarray
            The cluster labels
        c_one : np.ndarray
            Indicator array for columns in c_one
        c_zero : np.ndarray
            Indicator array for columns in c_zero

        Returns
        -------
        tuple : (np.ndarray, np.ndarray)
            The row lambdas, the column lambdas in c_one
        """
        column_lambdas_one = np.ones((self.n_clusters, X.shape[1]))
        X_one_zero = X[:, (c_one | c_zero)] # If no columns are in c_zero, this does not change this parameter 
        row_sums = X_one_zero.sum(1)
        row_lambdas = row_sums.copy()
        if np.any(c_zero):
            X_zero = X[:, c_zero]
            sum_c_zero = X_zero.sum()
            row_lambdas /= sum_c_zero
            column_lambdas_one *= sum_c_zero
            for clust in range(self.n_clusters):
                in_cluster = (labels == clust)
                cluster_subset = X[in_cluster]
                if cluster_subset.shape[0] == 0:
                    continue
                column_sum_cluster = cluster_subset.sum(0)
                sum_c_zero_cluster = column_sum_cluster[c_zero].sum()
                # Update column lambdas in C_one
                column_lambdas_one[clust] *= column_sum_cluster / sum_c_zero_cluster
                # Update row lambdas
                sum_c_one_zero_cluster = column_sum_cluster[(c_one | c_zero)].sum()
                row_lambdas[in_cluster] *= sum_c_zero_cluster / sum_c_one_zero_cluster
        else:
            sum_c_one = row_sums.sum()
            # Update row lambdas
            row_lambdas /= sum_c_one
            for clust in range(self.n_clusters):
                in_cluster = (labels == clust)
                cluster_subset = X[in_cluster]
                if cluster_subset.shape[0] == 0:
                    continue
                column_sum_cluster = cluster_subset.sum(0)
                # Update column lambdas in C_one
                column_lambdas_one[clust] *= column_sum_cluster * sum_c_one / column_sum_cluster[c_one].sum()
        sum_c_one_zero = 0
        if self.outliers and (-1 in labels):
            sum_c_one_zero = row_sums.sum()
            is_outlier = (labels == -1)
            row_lambdas[is_outlier] = row_sums[is_outlier] / sum_c_one_zero
        # Return row and column lambdas
        return row_lambdas, column_lambdas_one
    
    def update_column_partitions(self, X: np.ndarray, labels: np.ndarray, row_lambdas: np.ndarray, column_lambdas_one: np.ndarray, column_lambdas_zero: np.ndarray, reward_in_c_minus: np.ndarray, column_biases: np.ndarray) -> (np.ndarray, np.ndarray, np.ndarray):
        """
        Update the column partition into c_minus, c_zero and c_one.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        labels : np.ndarray
            The cluster labels
        row_lambdas : np.ndarray
            The row lambdas
        column_lambdas_one : np.ndarray
            The column lambdas in c_one
        column_lambdas_zero : np.ndarray
            The column lambdas in c_zero
        reward_in_c_minus : np.ndarray
            The reward of a column in c_zero
        column_biases : np.ndarray
            The column biases

        Returns
        -------
        tuple : (np.ndarray, np.ndarray, np.ndarray)
            The partitions c_one, c_zero and c_minus
        """
        reward_for_row_lambda = (X * np.log(row_lambdas).reshape((-1,1))).sum(0)
        # Get reward for c_zero
        if not self.ignore_c_zero:
            reward_in_c_zero = get_log_probs_poisson(X, row_lambdas, column_lambdas_zero).sum(0) + reward_for_row_lambda
        else:
            reward_in_c_zero = -np.ones(X.shape[1]) * np.inf
        # Get reward for c_one
        reward_in_c_one = reward_for_row_lambda - column_biases
        for clust in range(self.n_clusters):
            in_cluster = (labels == clust)
            cluster_subset = X[in_cluster]
            if cluster_subset.shape[0] == 0:
                continue
            reward_in_c_one = reward_in_c_one + get_log_probs_poisson(cluster_subset, row_lambdas[in_cluster], column_lambdas_one[clust]).sum(0)
        if self.outliers and -1 in labels:
            is_outlier = (labels == -1)
            reward_in_c_one_outliers = get_log_probs_poisson(X[is_outlier], row_lambdas[is_outlier], column_lambdas_zero).sum(0)
            reward_in_c_one = reward_in_c_one + reward_in_c_one_outliers
        # Get column partitions
        c_one = (reward_in_c_one > reward_in_c_zero) & (reward_in_c_one > reward_in_c_minus)
        c_zero = (~c_one) & (reward_in_c_zero > reward_in_c_minus)
        c_minus = ~(c_one | c_zero)
        # Check that at least one column is contained in c_one
        if not np.any(c_one):
            best_column = np.argmax(reward_in_c_one - np.maximum(reward_in_c_zero, reward_in_c_minus))
            c_one[best_column] = True
            c_zero[best_column] = False
            c_minus[best_column] = False
            print("force c_one to True at position", best_column)
        assert np.all((c_one.astype(int) + c_zero.astype(int) + c_minus.astype(int)) == 1)
        return c_one, c_zero, c_minus

    def update_labels_through_prob(self, X: np.ndarray, column_sums: np.ndarray, c_one: np.ndarray, c_zero: np.ndarray, old_labels: np.ndarray) -> np.ndarray:
        """
        Update the cluster labels using probabilities.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        column_sums : np.ndarray
            The columns sums (i.e., the column lambdas in c_zero). Only used if outliers are considered)
        c_one : np.ndarray
            Indicator array for columns in c_one
        c_zero : np.ndarray
            Indicator array for columns in c_zero
        old_labels : np.ndarray
            The cluster labels from the last iteration
        
        Returns
        -------
        labels : np.ndarray
            The updated labels
        """
        probs = np.zeros((X.shape[0], self.n_clusters))
        # Calculate probabilites using expected values mu
        only_c_one =  c_one[(c_one | c_zero)]
        X_one_zero = X[:, (c_one | c_zero)] # If no columns are in c_zero, this does not change this parameter
        X_one = X_one_zero[:, only_c_one]
        row_sums = X_one_zero.sum(1)
        for clust in range(self.n_clusters):
            in_cluster = (old_labels == clust)
            cluster_subset = X_one_zero[in_cluster]
            if cluster_subset.shape[0] == 0:
                continue
            column_sum_c_one_zero_cluster = cluster_subset.sum(0)
            sum_c_one_zero_cluster = column_sum_c_one_zero_cluster.sum()
            mu_cluster = (row_sums.reshape((-1, 1)) @ column_sum_c_one_zero_cluster[only_c_one].reshape((1, -1))) / sum_c_one_zero_cluster
            probs[:, clust] = (X_one * np.log(mu_cluster) - mu_cluster).sum(1)
        labels = np.argmax(probs, axis=1)
        if self.outliers:
            probs_max = probs[np.arange(X.shape[0]), labels]
            sum_c_one_zero = column_sums[(c_one | c_zero)].sum()
            mu_outlier = (row_sums.reshape((-1, 1)) @ column_sums[c_one].reshape((1, -1))) / sum_c_one_zero
            probs_outlier = (X_one * np.log(mu_outlier) - mu_outlier).sum(1)
            labels[probs_outlier > probs_max] = -1
        # Check for lost clusters
        labels_wo_outliers = labels[labels != -1] if self.outliers else labels
        unique_labels, cluster_sizes = np.unique(labels_wo_outliers, return_counts=True)
        if not np.array_equal(unique_labels, np.arange(self.n_clusters)):
            # Add random clusters
            missing_clusters = [a for a in np.arange(self.n_clusters) if a not in unique_labels]
            assert len(missing_clusters) > 0
            print("found missing clusters", missing_clusters, " - ", unique_labels, cluster_sizes)
            # Get probability of splitting a cluster based on cluster size
            replacement_probs_per_cluster = np.zeros(self.n_clusters)
            replacement_probs_per_cluster[unique_labels] = cluster_sizes / cluster_sizes.sum()
            replacement_probs = replacement_probs_per_cluster[labels_wo_outliers]
            replacement_probs = replacement_probs / replacement_probs.sum()
            for a in missing_clusters:
                random_sample = np.random.choice(np.where(labels != -1)[0], p=replacement_probs)
                print("set label of", random_sample, "with label", labels[random_sample], "to", a)
                labels[random_sample] = a
        return labels

    def calculate_reward(self, X: np.ndarray, labels: np.ndarray, row_lambdas: np.ndarray, column_lambdas_one: np.ndarray, column_lambdas_zero: np.ndarray, c_one: np.ndarray, c_zero: np.ndarray, c_minus: np.ndarray, reward_in_c_minus: np.ndarray, column_biases: np.ndarray) -> float:
        """
        Calculate the reward of 3CPO.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        labels : np.ndarray
            The cluster labels
        row_lambdas : np.ndarray
            The row lambdas
        column_lambdas_one : np.ndarray
            The column lambdas in c_one
        column_lambdas_zero : np.ndarray
            The column lambdas in c_zero
        c_one : np.ndarray
            Indicator array for columns in c_one
        c_zero : np.ndarray
            Indicator array for columns in c_zero
        c_minus : np.ndarray
            Indicator array for columns in c_minus
        reward_in_c_minus : np.ndarray
            The reward of a column in c_zero
        column_biases : np.ndarray
            The column biases

        Returns
        -------
        reward : float
            The reward with respect to the given clustering parameters
        """
        reward_for_row_lambda = (X[:, ~c_minus] * np.log(row_lambdas).reshape((-1,1))).sum()
        reward_minus = reward_in_c_minus[c_minus].sum()
        reward_zero = get_log_probs_poisson(X[:, c_zero], row_lambdas, column_lambdas_zero[c_zero]).sum()
        reward_one = 0
        for clust in range(self.n_clusters):
            in_cluster = (labels == clust)
            cluster_subset = X[in_cluster]
            if cluster_subset.shape[0] == 0:
                continue
            reward_clust = get_log_probs_poisson(cluster_subset[:, c_one], row_lambdas[in_cluster], column_lambdas_one[clust, c_one])
            reward_one += reward_clust.sum()
        if self.outliers and -1 in labels:
            is_outlier = (labels == -1)
            reward_one += get_log_probs_poisson(X[is_outlier][:, c_one], row_lambdas[is_outlier], column_lambdas_zero[c_one]).sum()
        reward = reward_for_row_lambda + reward_minus + reward_zero + reward_one
        # Add penalty for columns used for clustering
        reward = reward - column_biases[c_one].sum()
        # Add penalty for number of clusters
        reward = reward - integer_penalty(int(self.n_clusters)) - X.shape[0] * np.log(self.n_clusters)
        return reward

    def fit(self, X: np.ndarray, y:np.ndarray=None) -> 'ThreeCPO':
        """
        Fit 3CPO to the given data set.

        Parameters
        ----------
        X : np.ndarray
            The data matrix
        y : np.ndarray
            The labels

        Returns
        -------
        self : ThreeCPO
            This instance of the ThreeCPO algorithm
        """
        assert self.n_clusters < X.shape[0]
        assert np.all(X >= 0)
        X = X.astype(float)
        X += 1e-10
        column_sums = X.sum(0)
        column_lambdas_zero = column_sums
        column_lambdas_minus = column_sums / X.shape[0]
        if not self.ignore_c_minus:
            reward_in_c_minus = get_log_probs_poisson(X, np.ones(X.shape[0]), column_lambdas_minus).sum(0)
        else:
            reward_in_c_minus = -np.ones(X.shape[1]) * np.inf
        column_biases = self.get_column_biases(column_sums, X.shape[0])
        self.reward_ = -np.inf
        for run in range(self.n_init):
            all_rewards = ([], [], []) if self.track_reward else None
            n_c_zero_changes = 0
            n_c_minus_changes = 0
            # Initialize
            c_one, c_zero, c_minus = self.init_column_partitions(X, column_sums, reward_in_c_minus)
            labels = initial_poisson_clustering_labels(X[:, ~c_minus], self.n_clusters, self.init_strat, self.random_state)
            # Update lambdas
            row_lambdas, column_lambdas_one = self.update_lambdas(X, labels, c_one, c_zero)
            # Start optimization
            for iteration in range(self.max_iter):
                if self.track_reward:
                    all_rewards[0].append(self.calculate_reward(X, labels, row_lambdas, column_lambdas_one, column_lambdas_zero, c_one, c_zero, c_minus, reward_in_c_minus, column_biases))
                # Update column partition
                old_c_minus = c_minus
                old_c_zero = c_zero
                c_one, c_zero, c_minus = self.update_column_partitions(X, labels, row_lambdas, column_lambdas_one, column_lambdas_zero, reward_in_c_minus, column_biases)
                # Update labels
                old_labels = labels
                labels = self.update_labels_through_prob(X, column_sums, c_one, c_zero, old_labels)
                # Update lambdas
                row_lambdas, column_lambdas_one = self.update_lambdas(X, labels, c_one, c_zero)
                # Check column lambdas changes
                c_minus_not_changed = np.array_equal(old_c_minus, c_minus)
                c_zero_not_changed = np.array_equal(old_c_zero, c_zero)
                # Check for changes and convergence
                if not c_minus_not_changed:
                    n_c_minus_changes = n_c_minus_changes + 1
                    if self.track_reward:
                        all_rewards[1].append(iteration + 0.5)
                if not c_zero_not_changed:
                    n_c_zero_changes = n_c_zero_changes + 1
                    if self.track_reward:
                        all_rewards[2].append(iteration + 0.5)
                if np.array_equal(labels, old_labels) and c_zero_not_changed and c_minus_not_changed:
                    break
            # Save result with best reward
            reward_iter = self.calculate_reward(X, labels, row_lambdas, column_lambdas_one, column_lambdas_zero, c_one, c_zero, c_minus, reward_in_c_minus, column_biases)
            print(f"Finish run {run} in iteration {iteration} with reward {reward_iter}")
            if self.track_reward:
                all_rewards[0].append(reward_iter) 
            if reward_iter > self.reward_:
                self.reward_ = reward_iter
                self.labels_ = labels.astype(np.int32)
                self.c_minus_ = c_minus
                self.c_zero_ = c_zero
                self.c_one_ = c_one
                self.column_lambdas_minus_ = column_lambdas_minus
                self.column_lambdas_zero_ = column_lambdas_zero
                self.column_lambdas_one_ = column_lambdas_one
                self.n_iter_ = iteration + 1
                self.n_c_minus_changes_ = n_c_minus_changes
                self.n_c_zero_changes_ = n_c_zero_changes
                if self.track_reward:
                    self.all_rewards_ = (np.array(all_rewards[0]), np.array(all_rewards[1]), np.array(all_rewards[2]))
        return self

    def plot_reward(self, formulatea_as_reward: bool = True, add_column_changes: bool = True, save_path: str = None) -> None:
        """
        Plot the changes of the reward during optimization.

        Parameters
        ----------
        formulatea_as_reward : bool
            Defines whether the y-axis shows a reward or a loss (loss = -reward)
        add_column_changes : bool
            Add the column changes to the plot as vertical dashed lines
        save_path : str
            Path were the plot should be saved
        """
        assert hasattr(self, "all_rewards_"), "Make sure that the algorithm has been fitted with track_reward = True."
        y_values = self.all_rewards_[0] if formulatea_as_reward else -self.all_rewards_[0]
        plt.plot(np.arange(len(y_values)), y_values)
        plt.xlabel("Iteration", fontsize=20)
        plt.ylabel("Reward" if formulatea_as_reward else "Loss", fontsize=20)
        if add_column_changes:
            y_axis_limit = plt.ylim()
            for i, entry in enumerate(self.all_rewards_[1]):
                plt.plot([entry - 0.03] * 2, [y_axis_limit[0], y_axis_limit[1]], "r--", label="change of C_-" if i == 0 else None)
            for i, entry in enumerate(self.all_rewards_[2]):
                plt.plot([entry + 0.03] * 2, [y_axis_limit[0], y_axis_limit[1]], "g--", label="change of C_0" if i == 0 else None)
            #plt.legend(loc="best")
        plt.xticks(fontsize=15)
        plt.yticks([])
        if save_path is not None:
            plt.savefig(save_path, bbox_inches='tight')
        plt.show()


"""
========
Metrics
========
"""

def acc(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    if -1 in labels_pred:
        labels_pred = labels_pred.copy()
        labels_pred[labels_pred == -1] = labels_pred.max() + 1
    if -1 in labels_true:
        labels_true = labels_true.copy()
        labels_true[labels_true == -1] = labels_true.max() + 1
    max_label = int(max(labels_pred.max(), labels_true.max()) + 1)
    match_matrix = np.zeros((max_label, max_label), dtype=np.int64)
    for i in range(labels_true.shape[0]):
        match_matrix[int(labels_true[i]), int(labels_pred[i])] -= 1
    indices = linear_sum_assignment(match_matrix)
    acc = -np.sum(match_matrix[indices]) / labels_pred.size
    return acc


def _metric_wo_outliers(labels_true: np.ndarray, labels_pred: np.ndarray, metric):
    labels_pred = labels_pred.copy()
    labels_true = labels_true.copy()
    is_not_outlier = (labels_pred != -1)
    labels_true = labels_true[is_not_outlier]
    labels_pred = labels_pred[is_not_outlier]
    return metric(labels_true, labels_pred)


def acc_wo_outliers(labels_true: np.ndarray, labels_pred: np.ndarray):
    return _metric_wo_outliers(labels_true, labels_pred, acc)


def ari_wo_outliers(labels_true: np.ndarray, labels_pred: np.ndarray):
    return _metric_wo_outliers(labels_true, labels_pred, ari)


def nmi_wo_outliers(labels_true: np.ndarray, labels_pred: np.ndarray):
    return _metric_wo_outliers(labels_true, labels_pred, nmi)


def metric_n_outliers(labels_true, labels_pred):
    return (labels_pred == -1).sum()


def metric_n_iter(X, labels_true, labels_pred, algorithm_obj):
    if hasattr(algorithm_obj, "n_iter_"):
        return algorithm_obj.n_iter_
    else:
        return -1


def metric_n_features(X, labels_true, labels_pred, algorithm_obj):
    if hasattr(algorithm_obj, "c_one_"):
        return algorithm_obj.c_one_.sum()
    else:
        return -1

"""
===========
Experiments
===========
"""

def metric_n_iter(X, labels_true, labels_pred, algorithm_obj):
    if hasattr(algorithm_obj, "n_iter_"):
        return algorithm_obj.n_iter_
    else:
        return -1


def metric_n_features(X, labels_true, labels_pred, algorithm_obj):
    if hasattr(algorithm_obj, "c_one_"):
        return algorithm_obj.c_one_.sum()
    else:
        return -1


def transform_uni_length(X):
    X_uni_row = normalize(X)
    return X_uni_row


def transform_row_standardize(X):
    X_std = X.std(1)
    X_std[X_std == 0] = 1
    X_z_score_row = (X - X.mean(1).reshape(-1,1)) / X_std.reshape(-1,1)
    return X_z_score_row


def transform_row_min_max(X):
    X_min = X.min(1)
    X_range = X.max(1) - X_min
    X_range[X_range == 0] = 1
    X_min_max_row = (X - X_min.reshape(-1,1)) / X_range.reshape(-1,1)
    return X_min_max_row


def transform_rf(X):
    X_row_sums = X.sum(axis=1)
    X_row_sums[X_row_sums == 0] = 1
    X_rf = X / X_row_sums.reshape(-1, 1)
    return X_rf


def transform_rca(X):
    X = X.astype(float)
    X_row_sums = X.sum(axis=1)
    X_column_sums = X.sum(axis=0)
    X_total_sums = np.sum(X_column_sums)
    matrix_prod = (X_row_sums.reshape(-1,1) @ X_column_sums.reshape(1,-1))
    matrix_prod[matrix_prod == 0] = 1e-10
    X_rca = (X * X_total_sums) / matrix_prod
    return X_rca


def bm25(X, k=1.5, b=0.75):
    tfidf_trans = TfidfTransformer(smooth_idf=False)
    tfidf_trans.fit(X)
    idf = tfidf_trans.idf_
    length_D = X.sum(1)
    bm25 = X * (k + 1) / (X + k * (1 - b + b * length_D.reshape((-1, 1)) / length_D.mean()))
    bm25 = bm25 * idf.reshape((1, -1))
    return bm25


def experiment_table():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq)]
    algorithms =[EvaluationAlgorithm("3CPO", ThreeCPO, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("PoissonL", PoissonL, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("PoissonC", PoissonC, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("SKM", SphericalKMeans, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("KM", KMeans, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("STD+KM", KMeans, params={"n_clusters":None, "n_init":10}, preprocess_methods=transform_row_standardize),
                EvaluationAlgorithm("MM+KM", KMeans, params={"n_clusters":None, "n_init":10}, preprocess_methods=transform_row_min_max),
                EvaluationAlgorithm("RF+KM", KMeans, params={"n_clusters":None, "n_init":10}, preprocess_methods=transform_rf),
                EvaluationAlgorithm("RCA+KM", KMeans, params={"n_clusters":None, "n_init":10}, preprocess_methods=transform_rca)]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_table.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_text_data():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari)]
    datasets = [EvaluationDataset("WebKB+TF-IDF", load_webkb, data_loader_params={"use_tfidf":True}),
                EvaluationDataset("Reuters+TF-IDF", load_reuters21578, data_loader_params={"use_tfidf":True}),
                EvaluationDataset("Newsgroups+TF-IDF", load_newsgroups, data_loader_params={"use_tfidf":True}),
                EvaluationDataset("WebKB+BM25", load_webkb, data_loader_params={"use_tfidf":False}, preprocess_methods=bm25),
                EvaluationDataset("Reuters+BM25", load_reuters21578, data_loader_params={"use_tfidf":False}, preprocess_methods=bm25),
                EvaluationDataset("Newsgroups+BM25", load_newsgroups, data_loader_params={"use_tfidf":False}, preprocess_methods=bm25)]
    algorithms =[EvaluationAlgorithm("KM", KMeans, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("SKM", SphericalKMeans, params={"n_clusters":None, "n_init":10})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_text_data.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_ablations():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq)]
    algorithms =[EvaluationAlgorithm("3CPO", ThreeCPO, params={"n_clusters":None, "n_init":10}),
                EvaluationAlgorithm("3CPO_wo_c_minus", ThreeCPO, params={"n_clusters":None, "n_init":10, "ignore_c_minus":True}),
                EvaluationAlgorithm("3CPO_wo_c_zero", ThreeCPO, params={"n_clusters":None, "n_init":10, "ignore_c_zero":True}),
                EvaluationAlgorithm("3CPO_wo_bias", ThreeCPO, params={"n_clusters":None, "n_init":10, "column_bias_type":"none"}),
                EvaluationAlgorithm("3CPO_w_bic_bias", ThreeCPO, params={"n_clusters":None, "n_init":10, "column_bias_type":"bic"})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_ablations.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_outliers():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), 
               EvaluationMetric("ACC_wo_outliers", acc_wo_outliers), EvaluationMetric("NMI_wo_outliers", nmi_wo_outliers), EvaluationMetric("ARI_wo_outliers", ari_wo_outliers), 
               EvaluationMetric("|O|", metric_n_outliers), 
               EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq)]
    algorithms =[EvaluationAlgorithm("3CPO", ThreeCPO, params={"n_clusters": None, "n_init":10, "init_strat": "poisson++", "outliers": True})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_outliers.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_initializations():
    metrics = [EvaluationMetric("ACC", acc), EvaluationMetric("NMI", nmi), EvaluationMetric("ARI", ari), EvaluationMetric("iterations", metric_n_iter, metric_type="custom"), 
               EvaluationMetric("|C_1|", metric_n_features, metric_type="custom")]
    datasets = [EvaluationDataset("Synth", load_synth_data),
                EvaluationDataset("Wholesales", load_wholesale_customers),
                EvaluationDataset("SportA", load_sport_articles),
                EvaluationDataset("Optdigits", load_optdigits),
                EvaluationDataset("WebKB", load_webkb),
                EvaluationDataset("Reuters", load_reuters21578),
                EvaluationDataset("20NewsG", load_newsgroups),
                EvaluationDataset("GeneExp", load_gene_expression_cancer_rna_seq)]
    algorithms =[EvaluationAlgorithm("3CPO_poisson++", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat": "poisson++"}),
                 EvaluationAlgorithm("3CPO_random", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat": "random"}),
                 EvaluationAlgorithm("3CPO_kmeans++", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat": "kmeans++"}),
                 EvaluationAlgorithm("3CPO_kmeans_full", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat": "kmeans"}),
                 EvaluationAlgorithm("3CPO_RF+kmeans++", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat": "rf+kmeans++"}),
                 EvaluationAlgorithm("3CPO_RF+kmeans_full", ThreeCPO, params={"n_clusters":None, "n_init":10, "init_strat": "rf+kmeans"})]
    df_results = evaluate_multiple_datasets(datasets, algorithms, metrics, 10, (np.mean, np.std), save_path="3cpo_results/experiment_initializations.csv", save_intermediate_results=True, random_state=1)
    return df_results


def experiment_robustness_amount_noise_columns(save_path=None):
    if save_path is not None and "." not in save_path:
        save_path += ".pdf"
    threecpo_results =[]
    poissonL_results = []
    poissonC_results = []
    skm_results = []
    km_results = []
    std_km_results = []
    mm_km_results = []
    rf_km_results = []
    rca_km_results = []
    for i in range(0, 51):
        noise_random = [15] * i
        X, L = load_synth_data(noise_const=None, amount_jitter=0, max_noise_random=noise_random, random_state=1)
        print("Iteration", i, X.shape)
        # 3CPO
        threeCPO = ThreeCPO(3, n_init=10, random_state=1)
        threeCPO.fit(X)
        threecpo_results.append([acc(L, threeCPO.labels_), nmi(L, threeCPO.labels_), ari(L, threeCPO.labels_)])
        # PoissonL
        poissonL = PoissonL(3, n_init=10, random_state=1)
        poissonL.fit(X)
        poissonL_results.append([acc(L, poissonL.labels_), nmi(L, poissonL.labels_), ari(L, poissonL.labels_)])
        # PoissonC
        poissonC = PoissonC(3, n_init=10, random_state=1)
        poissonC.fit(X)
        poissonC_results.append([acc(L, poissonC.labels_), nmi(L, poissonC.labels_), ari(L, poissonC.labels_)])    
        # SKM
        skm = SphericalKMeans(3, n_init=10, random_state=1)
        skm.fit(X)
        skm_results.append([acc(L, skm.labels_), nmi(L, skm.labels_), ari(L, skm.labels_)])    
        # KM
        km = KMeans(3, n_init=10, random_state=1)
        km.fit(X)
        km_results.append([acc(L, km.labels_), nmi(L, km.labels_), ari(L, km.labels_)])
        # STD-KM
        std_km = KMeans(3, n_init=10, random_state=1)
        std_km.fit(transform_row_standardize(X))
        std_km_results.append([acc(L, std_km.labels_), nmi(L, std_km.labels_), ari(L, std_km.labels_)])
        # MM-KM
        mm_km = KMeans(3, n_init=10, random_state=1)
        mm_km.fit(transform_row_min_max(X))
        mm_km_results.append([acc(L, mm_km.labels_), nmi(L, mm_km.labels_), ari(L, mm_km.labels_)])
        # RF-KM
        rf_km = KMeans(3, n_init=10, random_state=1)
        rf_km.fit(transform_rf(X))
        rf_km_results.append([acc(L, rf_km.labels_), nmi(L, rf_km.labels_), ari(L, rf_km.labels_)])
        # RCA-KM
        rca_km = KMeans(3, n_init=10, random_state=1)
        rca_km.fit(transform_rca(X))
        rca_km_results.append([acc(L, rca_km.labels_), nmi(L, rca_km.labels_), ari(L, rca_km.labels_)])
    # Do plots
    for i, metric in enumerate(["ACC", "NMI", "ARI"]):
        plt.plot(np.arange(len(threecpo_results)), np.array(threecpo_results)[:, i], label="3CPO")
        plt.plot(np.arange(len(poissonL_results)), np.array(poissonL_results)[:, i], label="PoissonL")
        plt.plot(np.arange(len(poissonC_results)), np.array(poissonC_results)[:, i], label="PoissonC")
        plt.plot(np.arange(len(skm_results)), np.array(skm_results)[:, i], label="SKM")
        plt.plot(np.arange(len(km_results)), np.array(km_results)[:, i], label="KM")
        plt.plot(np.arange(len(std_km_results)), np.array(std_km_results)[:, i], label="STD+KM")
        plt.plot(np.arange(len(mm_km_results)), np.array(mm_km_results)[:, i], label="MM+KM")
        plt.plot(np.arange(len(rf_km_results)), np.array(rf_km_results)[:, i], label="RF+KM")
        plt.plot(np.arange(len(rca_km_results)), np.array(rca_km_results)[:, i], label="RCA+KM")
        #plt.legend(loc="lower right", fontsize=12)
        plt.ylim([-0.1,1.1])
        plt.xlabel("# Noise Columns", fontsize=15)
        plt.ylabel(metric, fontsize=15)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        if save_path is not None:
            plt.savefig(save_path.split(".")[0] + "_" + metric + "." + save_path.split(".")[1], bbox_inches='tight')
        plt.show()
    return threecpo_results, poissonL_results, poissonC_results, skm_results, km_results, std_km_results, mm_km_results, rf_km_results, rca_km_results


def experiment_robustness_maximum_noise_value(save_path=None):
    if save_path is not None and "." not in save_path:
        save_path += ".pdf"
    threecpo_results =[]
    poissonL_results = []
    poissonC_results = []
    skm_results = []
    km_results = []
    std_km_results = []
    mm_km_results = []
    rf_km_results = []
    rca_km_results = []
    step_size = 2
    for i in range(0, 101, step_size):
        noise_random = [i]
        X, L = load_synth_data(noise_const=None, amount_jitter=0, max_noise_random=noise_random, random_state=1)
        print("Iteration", i, X.shape)
        # 3CPO
        threeCPO = ThreeCPO(3, n_init=10, random_state=1)
        threeCPO.fit(X)
        threecpo_results.append([acc(L, threeCPO.labels_), nmi(L, threeCPO.labels_), ari(L, threeCPO.labels_)])
        # PoissonL
        poissonL = PoissonL(3, n_init=10, random_state=1)
        poissonL.fit(X)
        poissonL_results.append([acc(L, poissonL.labels_), nmi(L, poissonL.labels_), ari(L, poissonL.labels_)])
        # PoissonC
        poissonC = PoissonC(3, n_init=10, random_state=1)
        poissonC.fit(X)
        poissonC_results.append([acc(L, poissonC.labels_), nmi(L, poissonC.labels_), ari(L, poissonC.labels_)])    
        # SKM
        skm = SphericalKMeans(3, n_init=10, random_state=1)
        skm.fit(X)
        skm_results.append([acc(L, skm.labels_), nmi(L, skm.labels_), ari(L, skm.labels_)])    
        # KM
        km = KMeans(3, n_init=10, random_state=1)
        km.fit(X)
        km_results.append([acc(L, km.labels_), nmi(L, km.labels_), ari(L, km.labels_)])
        # STD-KM
        std_km = KMeans(3, n_init=10, random_state=1)
        std_km.fit(transform_row_standardize(X))
        std_km_results.append([acc(L, std_km.labels_), nmi(L, std_km.labels_), ari(L, std_km.labels_)])
        # MM-KM
        mm_km = KMeans(3, n_init=10, random_state=1)
        mm_km.fit(transform_row_min_max(X))
        mm_km_results.append([acc(L, mm_km.labels_), nmi(L, mm_km.labels_), ari(L, mm_km.labels_)])
        # RF-KM
        rf_km = KMeans(3, n_init=10, random_state=1)
        rf_km.fit(transform_rf(X))
        rf_km_results.append([acc(L, rf_km.labels_), nmi(L, rf_km.labels_), ari(L, rf_km.labels_)])
        # RCA-KM
        rca_km = KMeans(3, n_init=10, random_state=1)
        rca_km.fit(transform_rca(X))
        rca_km_results.append([acc(L, rca_km.labels_), nmi(L, rca_km.labels_), ari(L, rca_km.labels_)])

    for i, metric in enumerate(["ACC", "NMI", "ARI"]):
        plt.plot(np.arange(len(threecpo_results)) * step_size, np.array(threecpo_results)[:, i], label="3CPO")
        plt.plot(np.arange(len(poissonL_results)) * step_size, np.array(poissonL_results)[:, i], label="PoissonL")
        plt.plot(np.arange(len(poissonC_results))* step_size, np.array(poissonC_results)[:, i], label="PoissonC")
        plt.plot(np.arange(len(skm_results))* step_size, np.array(skm_results)[:, i], label="SKM")
        plt.plot(np.arange(len(km_results)) * step_size, np.array(km_results)[:, i], label="KM")
        plt.plot(np.arange(len(std_km_results))*step_size, np.array(std_km_results)[:, i], label="STD+KM")
        plt.plot(np.arange(len(mm_km_results))*step_size, np.array(mm_km_results)[:, i], label="MM+KM")
        plt.plot(np.arange(len(rf_km_results))* step_size, np.array(rf_km_results)[:, i], label="RF+KM")
        plt.plot(np.arange(len(rca_km_results))*step_size, np.array(rca_km_results)[:, i], label="RCA+KM")
        #ax.legend(loc="lower right", fontsize=12)
        plt.ylim([-0.1,1.1])
        plt.xlabel("Maximum Noise Value", fontsize=15)
        plt.ylabel(metric, fontsize=15)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        if save_path is not None:
            plt.savefig(save_path.split(".")[0] + "_" + metric + "." + save_path.split(".")[1], bbox_inches='tight')
        plt.show()
    return threecpo_results, poissonL_results, poissonC_results, skm_results, km_results, std_km_results, mm_km_results, rf_km_results, rca_km_results


def experiment_estimate_k(X, L, k_max=30, n_init=10, formulatea_as_reward: bool = False, save_path=None):
    rewards = []
    best_reward = -np.inf if formulatea_as_reward else np.inf
    best_3cpo = None
    k_max = k_max + 1
    for k in range(2,k_max):
        print("run with k =", k)
        threeCPO = ThreeCPO(k, n_init=n_init)
        threeCPO.fit(X)
        print("identified k", np.unique(threeCPO.labels_).shape[0],  " / Columns", threeCPO.c_one_.sum(), threeCPO.c_zero_.sum(), threeCPO.c_minus_.sum())
        print("ARI", ari(L, threeCPO.labels_))
        print("NMI", nmi(L, threeCPO.labels_))
        print("ACC", acc(L, threeCPO.labels_))
        my_reward = threeCPO.reward_
        print("Reward", my_reward)
        my_reward = my_reward if formulatea_as_reward else -my_reward
        rewards.append(my_reward)
        if (my_reward > best_reward and formulatea_as_reward) or (my_reward < best_reward and not formulatea_as_reward):
            best_reward = my_reward
            best_3cpo = threeCPO
    best_k = best_3cpo.n_clusters
    print("best k", best_k)
    min_reward = np.min(rewards) if formulatea_as_reward else np.max(rewards)
    plt.plot(range(2,k_max), rewards)
    plt.text(best_k + 0.2, min_reward - np.abs(min_reward - best_reward)*0.02, str(best_k), c="red", size=20)
    plt.plot([best_k, best_k], [min_reward, best_reward], ":", c="red")
    plt.xlabel("K", fontsize=20)
    plt.xticks(fontsize=15)
    if formulatea_as_reward:
        plt.ylabel("Reward", fontsize=20)
    else:
        plt.ylabel("Loss", fontsize=20)
    plt.yticks([])
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    return best_k, best_3cpo


def experiment_runtime_rows(save_path=None):
    threecpo_results = []
    poissonL_results = []
    poissonC_results = []
    for i in range(1, 51):
        X, L = load_synth_data(size = i*1000, random_state=1)
        print("Iteration", i, X.shape)
        # 3CPO
        a = time.time()
        threeCPO = ThreeCPO(3, n_init=10, random_state=1)
        threeCPO.fit(X)
        b = time.time()
        threecpo_results.append(b-a)
        # PoissonL
        a = time.time()
        poissonL = PoissonL(3, n_init=10, random_state=1)
        poissonL.fit(X)
        b = time.time()
        poissonL_results.append(b-a)
        # PoissonC
        a = time.time()
        poissonC = PoissonC(3, n_init=10, random_state=1)
        poissonC.fit(X)
        b = time.time()
        poissonC_results.append(b-a)    
    
    plt.plot(np.arange(len(threecpo_results)), np.array(threecpo_results), label="3CPO")
    plt.plot(np.arange(len(poissonL_results)), np.array(poissonL_results), label="PoissonL")
    plt.plot(np.arange(len(poissonC_results)), np.array(poissonC_results), label="PoissonC")
    #plt.legend(loc="lower right", fontsize=12)
    #plt.ylim([-0.1,1.1])
    plt.xlabel("# Rows (x1000)", fontsize=15)
    plt.ylabel("Runtime (s)", fontsize=15)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
    return threecpo_results, poissonL_results, poissonC_results


def experiment_runtime_columns(save_path=None):
    threecpo_results = []
    poissonL_results = []
    poissonC_results = []
    dims = []
    for i in range(0, 201):
        cluster_1 = [2,3,4,1] + [2] * i
        cluster_2 = [4,1,4,1] + [2] * i
        cluster_3 = [3,2,4,1] + [2] * i
        X, L = load_synth_data(size=1000, cluster_proportions=(cluster_1, cluster_2, cluster_3), random_state=1)
        print("Iteration", i, X.shape)
        dims.append(X.shape[1])
        # 3CPO
        a = time.time()
        threeCPO = ThreeCPO(3, n_init=10, random_state=1)
        threeCPO.fit(X)
        b = time.time()
        threecpo_results.append(b-a)
        # PoissonL
        a = time.time()
        poissonL = PoissonL(3, n_init=10, random_state=1)
        poissonL.fit(X)
        b = time.time()
        poissonL_results.append(b-a)
        # PoissonC
        a = time.time()
        poissonC = PoissonC(3, n_init=10, random_state=1)
        poissonC.fit(X)
        b = time.time()
        poissonC_results.append(b-a)    
    
    plt.plot(np.arange(len(threecpo_results)), np.array(threecpo_results), label="3CPO")
    plt.plot(np.arange(len(poissonL_results)), np.array(poissonL_results), label="PoissonL")
    plt.plot(np.arange(len(poissonC_results)), np.array(poissonC_results), label="PoissonC")
    #plt.legend(loc="lower right", fontsize=12)
    #plt.ylim([-0.1,1.1])
    plt.xlabel("# Columns", fontsize=15)
    plt.ylabel("Runtime (s)", fontsize=15)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
    return threecpo_results, poissonL_results, poissonC_results

"""
========
Datasets
========
"""

def load_optdigits(downloads_path: str = None):
    data, labels = load_optdigits_clustpy(return_X_y=True, downloads_path=downloads_path)
    return data, labels


def load_sport_articles(downloads_path: str = None):
    data, labels = load_sport_articles_clustpy(return_X_y=True, downloads_path=downloads_path)
    return data, labels


def load_gene_expression_cancer_rna_seq(downloads_path: str = None):
    data, labels = load_gene_expression_cancer_rna_seq_clustpy(return_X_y=True, downloads_path=downloads_path)
    data = np.round(data, 0)
    return data, labels


def load_wholesale_customers(downloads_path: str = None):
    data, labels = load_wholesale_customers_clustpy(return_X_y=True, downloads_path=downloads_path)
    labels = labels[:, 0]
    return data, labels
    

def load_newsgroups(use_tfidf: bool = False) -> Bunch:
    data, labels = load_newsgroups_clustpy(use_tfidf=use_tfidf, max_features=2000, return_X_y=True)
    return data, labels


def load_webkb(use_tfidf: bool = False, downloads_path: str = None) -> Bunch:
    data, labels = load_webkb_clustpy(use_tfidf=use_tfidf, use_universities=None, use_categories=("student", "staff", "project", "faculty", "department", "course"), min_df=1, max_features=2000, min_variance=0, return_X_y=True, downloads_path=downloads_path)
    labels = labels[:, 0]
    return data, labels


def load_reuters21578(use_tfidf: bool = False, downloads_path: str = None) -> Bunch:
    data, labels = load_reuters21578_clustpy(use_tfidf=use_tfidf, max_features=2000, return_X_y=True, downloads_path=downloads_path)
    return data, labels


def load_synth_data(size=1000, cluster_proportions = [(2,3,4,1), (4,1,4,1), (3,2,4,1)], max_cluster_random = 30, max_noise_random=15, 
                    noise_const=20, max_jitter=5, amount_jitter=.2, random_state = 42):
    random_state = check_random_state(random_state)
    n_clusters = len(cluster_proportions)
    n_cluster_features = len(cluster_proportions[0])
    if max_noise_random is None:
        max_noise_random = []
    elif type(max_noise_random) is int:
        max_noise_random = [max_noise_random]
    n_total_features = n_cluster_features + len(max_noise_random)
    avg_cluster_sizes = size // n_clusters
    labels = np.zeros(size, dtype=int) + n_clusters - 1
    data = np.zeros((size, n_total_features))
    for clust in range(n_clusters):
        labels[clust * avg_cluster_sizes:(clust+1) * avg_cluster_sizes] = clust
        cluster_size = (labels==clust).sum()
        basic_cluster_values = random_state.randint(1, max_cluster_random + 1, cluster_size)
        for i in range(n_cluster_features):
            data[labels==clust, i] = basic_cluster_values * cluster_proportions[clust][i]
    for i, max_random in enumerate(max_noise_random):
        data[:, -(i+1)] = random_state.randint(0, max_random + 1, size)
    if noise_const != None:
        data = np.c_[data, [noise_const] * size]
    # Add noise
    is_noise = random_state.rand(data.shape[0], data.shape[1]) < amount_jitter 
    noise_value = random_state.randint(1, max_jitter + 1, data.shape)
    data[is_noise] += noise_value[is_noise]
    # Shuffle data
    random_order = np.arange(size)
    random_state.shuffle(random_order)
    data = data[random_order]
    labels = labels[random_order]
    # Return data
    return data, labels


if __name__ == "__main__":
    pass