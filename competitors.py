import numpy as np
from sklearn.utils import check_random_state
from sklearn.cluster import kmeans_plusplus as kpp
from sklearn.metrics.pairwise import pairwise_distances_argmin_min
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.preprocessing import normalize
from threecpo import initial_poisson_clustering_labels, get_log_probs_poisson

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
    tol : float
        tolerance for convergence of the algorithm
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
    def __init__(self, n_clusters: int, n_init: int = 10, max_iter: int = 300, tol: float = 1e-5, random_state: np.random.RandomState | int = None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.tol = tol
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
            sum_of_distances = np.inf
            for iteration in range(self.max_iter):
                # Optimization step
                centers = np.array([np.mean(X[labels == cluster_id], axis=0) for cluster_id in range(self.n_clusters)])
                centers = normalize(centers)
                old_sum_of_distances = sum_of_distances
                labels, distances = pairwise_distances_argmin_min(X, centers, metric='euclidean', metric_kwargs={'squared': True})
                sum_of_distances = distances.sum()
                # Check convergence
                if sum_of_distances >= old_sum_of_distances - self.tol:
                    break
            inertia_iter = self.calculate_inertia(X, centers, labels)
            # Check if run was better than other iterations
            if inertia_iter < self.inertia_:
                self.inertia_ = inertia_iter
                self.cluster_centers_ = centers
                self.labels_ = labels.astype(np.int32)
                self.n_iter_ = iteration + 1
        return self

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
        probs = get_log_probs_poisson(X, row_lambdas, column_lambdas, "columns")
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
            reward += get_log_probs_poisson(cluster_subset, row_lambdas[in_cluster], column_lambdas[clust], "rows").sum()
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
        X += 1e-3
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
        return self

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
        X += 1e-3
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
