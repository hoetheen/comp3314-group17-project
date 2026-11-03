"""Spectral Embedded Clustering on a single dataset.

Implements the in-sample and out-of-sample SEC pipeline from Nie, Zeng,
Tsang, Xu, and Zhang, "Spectral Embedded Clustering," IEEE Transactions
on Neural Networks, 2011.

Two variants:
  SEC/SC  eigenvectors of L_tilde + mu * L_g
  SEC/LR  eigenvectors of L_l + mu * L_g

L_g is the global linearity term (equation 17). L_l is the local-regression
Laplacian obtained by substituting the optimal local coefficients from
equation (20) back into the local objective. Each block is

    H_k - G^T (G G^T + gamma_l I)^{-1} G

with G = X_i H_k the centered neighbor matrix. gamma_l = gamma_g = 1.
The local set has size k and contains the point itself: a set made only of
the other neighbors leaves some points in no block, and L_l then has a
kernel much larger than the constant vectors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


Array = NDArray[np.floating]


def load_optdigits(train_path: str, test_path: str) -> tuple[Array, NDArray[np.int64]]:
    """Pool the UCI train and test files. The last column is the digit label."""
    train = np.loadtxt(train_path, delimiter=",")
    test = np.loadtxt(test_path, delimiter=",")
    data = np.vstack([train, test])
    features = data[:, :-1].astype(np.float64)
    labels = data[:, -1].astype(np.int64)
    return features, labels


def load_coil20(
    image_dir: str,
    scale: float = 1.0 / 255.0,
) -> tuple[Array, NDArray[np.int64]]:
    """Load processed COIL-20 PNGs as flattened 128x128 grayscale vectors.

    Filenames look like obj7__10.png. The object id becomes the class label
    in 0..19. By default pixels are scaled to [0, 1]. With raw 0..255 values,
    gamma=1 makes L_g and L_l nearly degenerate, so the Table IV mu values
    are not transferable; [0, 1] keeps gamma=1 meaningful.
    """
    from PIL import Image

    paths = sorted(Path(image_dir).glob("obj*.png"))
    if not paths:
        raise FileNotFoundError(f"no COIL-20 PNGs under {image_dir}")

    features_list: list[Array] = []
    labels_list: list[int] = []
    for path in paths:
        object_id = int(path.stem.split("__")[0].replace("obj", ""))
        image = Image.open(path).convert("L")
        features_list.append(np.asarray(image, dtype=np.float64).ravel() * scale)
        labels_list.append(object_id - 1)
    return np.vstack(features_list), np.asarray(labels_list, dtype=np.int64)


def load_yaleb(
    image_dir: str,
    size: tuple[int, int] = (32, 32),
    scale: float = 1.0 / 255.0,
) -> tuple[Array, NDArray[np.int64]]:
    """Load Cropped Extended Yale-B frontal faces.

    Keeps only pose P00, drops Ambient images, resizes to `size` (default
    32x32 -> 1024 features), and maps the 38 subject folders to labels 0..37.
    yaleB14 is absent in the standard release. Pixels default to [0, 1].
    """
    from PIL import Image

    root = Path(image_dir)
    subjects = sorted(
        path for path in root.iterdir() if path.is_dir() and path.name.startswith("yaleB")
    )
    if not subjects:
        raise FileNotFoundError(f"no yaleB* subject folders under {image_dir}")

    features_list: list[Array] = []
    labels_list: list[int] = []
    for label, subject in enumerate(subjects):
        paths = sorted(
            path
            for path in subject.glob("*.pgm")
            if "P00" in path.name and "Ambient" not in path.name
        )
        for path in paths:
            image = Image.open(path).convert("L").resize(size, Image.BILINEAR)
            features_list.append(np.asarray(image, dtype=np.float64).ravel() * scale)
            labels_list.append(label)
    if not features_list:
        raise FileNotFoundError(f"no frontal P00 images under {image_dir}")
    return np.vstack(features_list), np.asarray(labels_list, dtype=np.int64)


def seen_unseen_split(
    features: Array,
    labels: NDArray[np.int64],
    seen_ratio: float = 0.6,
    seed: int = 0,
) -> tuple[Array, NDArray[np.int64], Array, NDArray[np.int64]]:
    """Random split, then center both parts with the seen-set mean.

    SEC assumes X 1 = 0. The unseen points use the seen mean so the same
    W and b apply out of sample. Feature values stay on the original 0-16 scale.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(features.shape[0])
    n_seen = int(round(features.shape[0] * seen_ratio))
    seen_idx = order[:n_seen]
    unseen_idx = order[n_seen:]
    mean = features[seen_idx].mean(axis=0)
    seen_x = features[seen_idx] - mean
    unseen_x = features[unseen_idx] - mean
    return seen_x, labels[seen_idx], unseen_x, labels[unseen_idx]


def clustering_accuracy(y_true: NDArray[np.int64], y_pred: NDArray[np.int64]) -> float:
    """Accuracy after the optimal cluster-to-class matching (Hungarian)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n_labels = int(max(y_true.max(), y_pred.max()) + 1)
    cost = np.zeros((n_labels, n_labels), dtype=np.int64)
    np.add.at(cost, (y_pred, y_true), 1)
    row, col = linear_sum_assignment(cost.max() - cost)
    return float(cost[row, col].sum() / y_true.size)


def knn_affinity(features: Array, n_neighbors: int = 5) -> Array:
    """Symmetrized self-tuning Gaussian affinity on a k-nearest-neighbor graph.

    sigma_i is the distance from point i to its k-th neighbor, as in
    Zelnik-Manor and Perona. An undirected edge keeps the average of the
    two directed weights.
    """
    n_samples = features.shape[0]
    neighbors = NearestNeighbors(
        n_neighbors=n_neighbors + 1,
        algorithm="brute",
        metric="euclidean",
    )
    neighbors.fit(features)
    distances, indices = neighbors.kneighbors(features)
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    local_scale = np.maximum(distances[:, n_neighbors - 1], 1e-12)

    rows = np.repeat(np.arange(n_samples), n_neighbors)
    cols = indices.ravel()
    scale = local_scale[rows] * local_scale[cols]
    weights = np.exp(-(distances.ravel() ** 2) / scale)

    affinity = np.zeros((n_samples, n_samples), dtype=np.float64)
    affinity[rows, cols] = weights
    affinity = 0.5 * (affinity + affinity.T)
    np.fill_diagonal(affinity, 0.0)
    return affinity


def normalized_laplacian(affinity: Array) -> Array:
    """L_tilde = I - D^{-1/2} A D^{-1/2}."""
    affinity = 0.5 * (affinity + affinity.T)
    degree = affinity.sum(axis=1)
    degree = np.maximum(degree, 1e-12)
    scale = 1.0 / np.sqrt(degree)
    normalized_affinity = scale[:, None] * affinity * scale[None, :]
    laplacian = np.eye(affinity.shape[0]) - normalized_affinity
    return 0.5 * (laplacian + laplacian.T)


def global_linearity_matrix(features: Array, gamma: float = 1.0) -> Array:
    """L_g = H_n - F (F^T F + gamma I)^{-1} F^T, with rows of `features` as samples.

    When d > n, use the Woodbury form
    F (F^T F + gamma I_d)^{-1} F^T = I - gamma (F F^T + gamma I_n)^{-1}
    so the linear solve is n-by-n instead of d-by-d.
    """
    n_samples, n_features = features.shape
    if n_features > n_samples:
        gram = features @ features.T
        low_rank = np.eye(n_samples) - gamma * np.linalg.solve(
            gram + gamma * np.eye(n_samples),
            np.eye(n_samples),
        )
    else:
        gram = features.T @ features
        low_rank = features @ np.linalg.solve(gram + gamma * np.eye(n_features), features.T)
    centering = np.eye(n_samples) - np.ones((n_samples, n_samples)) / n_samples
    linearity = centering - low_rank
    return 0.5 * (linearity + linearity.T)


def fit_linear_map(features: Array, embedding: Array, gamma: float = 1.0) -> tuple[Array, Array]:
    """W and b from equation (14). `features` is n by d and already centered."""
    n_samples, n_features = features.shape
    if n_features > n_samples:
        weight = features.T @ np.linalg.solve(
            features @ features.T + gamma * np.eye(n_samples),
            embedding,
        )
    else:
        weight = np.linalg.solve(
            features.T @ features + gamma * np.eye(n_features),
            features.T @ embedding,
        )
    bias = embedding.mean(axis=0)
    return weight, bias


def neighbor_indices(features: Array, n_neighbors: int) -> NDArray[np.int64]:
    """k nearest other points. The zero-distance self match is dropped."""
    neighbors = NearestNeighbors(
        n_neighbors=n_neighbors + 1,
        algorithm="brute",
        metric="euclidean",
    )
    neighbors.fit(features)
    indices = neighbors.kneighbors(features, return_distance=False)
    return indices[:, 1:]


def local_block(neighbor_features: Array, gamma: float) -> Array:
    """k-by-k local-regression block for one neighborhood.

    `neighbor_features` has shape (k, d). G = X_i H_k, with X_i storing
    neighbors as columns, and the block is H_k - G^T (G G^T + gamma I)^{-1} G.
    """
    k = neighbor_features.shape[0]
    centering = np.eye(k) - np.ones((k, k)) / k
    centered = neighbor_features.T @ centering
    small_gram = centered.T @ centered
    solved = np.linalg.solve(small_gram + gamma * np.eye(k), small_gram)
    return centering - solved.T


def local_regression_laplacian(features: Array, n_neighbors: int = 5, gamma: float = 1.0) -> Array:
    """Assemble L_l by scattering one local block onto each neighborhood.

    Neighborhood i is point i plus its k-1 nearest neighbors, so the block
    size is k. Dropping point i itself isolates every point that is not among
    anyone else's neighbors, and the smallest eigenvectors stop being a
    clustering embedding.
    """
    if n_neighbors < 2:
        raise ValueError("local neighborhood must include the point and at least one neighbor")
    n_samples = features.shape[0]
    others = neighbor_indices(features, n_neighbors - 1)
    indices = np.concatenate([np.arange(n_samples)[:, None], others], axis=1)
    laplacian = np.zeros((n_samples, n_samples), dtype=np.float64)
    for i in range(n_samples):
        chosen = indices[i]
        block = local_block(features[chosen], gamma)
        laplacian[np.ix_(chosen, chosen)] += block
    return 0.5 * (laplacian + laplacian.T)


def smallest_eigenvectors(matrix: Array, n_components: int) -> tuple[Array, Array]:
    """Eigenvectors for the n_components algebraically smallest eigenvalues."""
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = eigh(
        symmetric,
        subset_by_index=[0, n_components - 1],
        check_finite=False,
    )
    return eigenvalues, eigenvectors


def _one_hot(labels: NDArray[np.int64], n_clusters: int) -> Array:
    encoded = np.zeros((labels.shape[0], n_clusters), dtype=np.float64)
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded


def spectral_rotation(
    embedding: Array,
    n_init: int = 20,
    max_iter: int = 100,
    seed: int = 0,
) -> tuple[NDArray[np.int64], Array, float]:
    """Yu and Shi spectral rotation.

    Row-normalize the embedding to Y*, then alternate a discrete assignment
    with the orthogonal Procrustes solution for R. The returned labels are
    argmax of the rows of Y* R, and R is the one with the smallest residual.
    """
    row_norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    normalized = embedding / np.maximum(row_norm, 1e-12)
    n_samples, n_clusters = normalized.shape
    rng = np.random.default_rng(seed)

    best_labels: NDArray[np.int64] | None = None
    best_rotation: Array | None = None
    best_objective = np.inf

    for init in range(n_init):
        if init == 0:
            rotation = np.eye(n_clusters)
        else:
            draw = rng.normal(size=(n_clusters, n_clusters))
            rotation, _ = np.linalg.qr(draw)

        for _ in range(max_iter):
            labels = (normalized @ rotation).argmax(axis=1)
            assignment = _one_hot(labels, n_clusters)
            left, _, right = np.linalg.svd(normalized.T @ assignment, full_matrices=False)
            updated = left @ right
            if np.linalg.norm(updated - rotation) <= 1e-8:
                rotation = updated
                break
            rotation = updated

        labels = (normalized @ rotation).argmax(axis=1)
        assignment = _one_hot(labels, n_clusters)
        objective = float(np.sum((assignment - normalized @ rotation) ** 2))
        if objective < best_objective:
            best_objective = objective
            best_labels = labels.astype(np.int64, copy=False)
            best_rotation = rotation

    if best_labels is None or best_rotation is None:
        raise RuntimeError("spectral rotation did not produce an assignment")
    return best_labels, best_rotation, best_objective


def predict_out_of_sample(
    unseen: Array,
    weight: Array,
    bias: Array,
    rotation: Array,
) -> NDArray[np.int64]:
    """Assign unseen points by j = argmax (R^T y / ||y||), y = W^T x + b."""
    projected = unseen @ weight + bias
    norms = np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-12)
    scores = (projected / norms) @ rotation
    return scores.argmax(axis=1).astype(np.int64)


def embed_and_assign(
    matrix: Array,
    seen: Array,
    unseen: Array,
    n_clusters: int,
    gamma: float,
    n_init: int,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Smallest eigenvectors, spectral rotation, then the linear out-of-sample map."""
    _, embedding = smallest_eigenvectors(matrix, n_clusters)
    seen_labels, rotation, _ = spectral_rotation(embedding, n_init=n_init, seed=seed)
    weight, bias = fit_linear_map(seen, embedding, gamma=gamma)
    unseen_labels = predict_out_of_sample(unseen, weight, bias, rotation)
    return seen_labels, unseen_labels


def kmeans_labels(
    seen: Array,
    unseen: Array,
    n_clusters: int,
    seed: int,
    n_init: int = 20,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """K-means on the seen features. Unseen points go to the nearest center."""
    model = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed)
    seen_labels = model.fit_predict(seen)
    unseen_labels = model.predict(unseen)
    return seen_labels.astype(np.int64), unseen_labels.astype(np.int64)


def self_check() -> None:
    """Catch formula mistakes on a tiny synthetic matrix before any real run."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(30, 6))
    features -= features.mean(axis=0)
    linearity = global_linearity_matrix(features, gamma=1.0)
    if not np.allclose(linearity, linearity.T, atol=1e-8):
        raise AssertionError("L_g is not symmetric")
    if not np.allclose(linearity @ np.ones(features.shape[0]), 0.0, atol=1e-6):
        raise AssertionError("L_g does not annihilate the all-ones vector")

    weight_true = rng.normal(size=(features.shape[1], 3))
    embedding = features @ weight_true
    weight, bias = fit_linear_map(features, embedding, gamma=1e-10)
    rebuilt = features @ weight + bias
    if not np.allclose(rebuilt, embedding, atol=1e-5):
        raise AssertionError("linear map did not recover an exactly linear embedding")

    chosen = features[:5]
    gamma = 1.0
    block = local_block(chosen, gamma)
    centering = np.eye(5) - np.ones((5, 5)) / 5
    centered = chosen.T @ centering
    dense = centering - centered.T @ np.linalg.solve(
        centered @ centered.T + gamma * np.eye(features.shape[1]),
        centered,
    )
    if not np.allclose(block, dense, atol=1e-8):
        raise AssertionError("local block does not match the d-by-d form")

    cloud = rng.normal(size=(25, 4))
    cloud -= cloud.mean(axis=0)
    local = local_regression_laplacian(cloud, n_neighbors=5, gamma=1.0)
    local_eigenvalues = np.linalg.eigvalsh(local)
    kernel_dimension = int(np.sum(np.abs(local_eigenvalues) < 1e-7))
    if kernel_dimension != 1:
        raise AssertionError(f"L_l kernel dimension is {kernel_dimension}, expected 1")

    wide = rng.normal(size=(12, 40))
    wide -= wide.mean(axis=0)
    n_samples, n_features = wide.shape
    low_rank_d = wide @ np.linalg.solve(wide.T @ wide + np.eye(n_features), wide.T)
    centering = np.eye(n_samples) - np.ones((n_samples, n_samples)) / n_samples
    explicit = 0.5 * ((centering - low_rank_d) + (centering - low_rank_d).T)
    if not np.allclose(global_linearity_matrix(wide, gamma=1.0), explicit, atol=1e-6):
        raise AssertionError("Woodbury L_g does not match the d-by-d form")

    perfect = np.array([0, 1, 2, 0, 1, 2])
    if clustering_accuracy(perfect, np.array([2, 0, 1, 2, 0, 1])) != 1.0:
        raise AssertionError("Hungarian accuracy failed on a pure permutation")
