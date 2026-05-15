import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans as SklearnKMeans

iris = load_iris()
X_full = iris.data
X_2d = iris.data[:, :2]

scaler_full = StandardScaler()
X_full_scaled = scaler_full.fit_transform(X_full)
scaler_2d = StandardScaler()
X_2d_scaled = scaler_2d.fit_transform(X_2d)

print("=" * 60)
print("Часть 1: Определение оптимального k с помощью sklearn")
print("=" * 60)

k_range = range(2, 9)
silhouette_scores = []
inertias = []

for k in k_range:
    km = SklearnKMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_full_scaled)
    silhouette_scores.append(silhouette_score(X_full_scaled, km.labels_))
    inertias.append(km.inertia_)
    print(f"k = {k} -> силуэт = {silhouette_scores[-1]:.4f}, инерция = {inertias[-1]:.2f}")

k_silhouette = k_range[np.argmax(silhouette_scores)]
diffs = np.diff(inertias)
diffs2 = np.diff(diffs)
k_elbow = k_range[np.argmax(diffs2) + 1]
optimal_k = max(k_silhouette, k_elbow)

print(f"\n>>> Оптимальное количество кластеров: {optimal_k} (силуэт: {k_silhouette}, локоть: {k_elbow}) <<<\n")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(k_range, inertias, 'bo-')
ax1.axvline(optimal_k, color='r', linestyle='--', label=f'k = {optimal_k}')
ax1.set_xlabel('k')
ax1.set_ylabel('Инерция')
ax1.set_title('Метод локтя')
ax1.legend()
ax1.grid(True)
ax2.plot(k_range, silhouette_scores, 'go-')
ax2.axvline(optimal_k, color='r', linestyle='--', label=f'k = {optimal_k}')
ax2.set_xlabel('k')
ax2.set_ylabel('Силуэтный коэффициент')
ax2.set_title('Метод силуэта')
ax2.legend()
ax2.grid(True)
plt.tight_layout()
plt.show(block=True)

print("=" * 60)
print("Часть 2: Свой алгоритм KMeans")
print("=" * 60)

class MyKMeans:
    def __init__(self, n_clusters, max_iters=100, random_state=42):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.history = []

    def fit(self, X):
        np.random.seed(self.random_state)
        idx = np.random.choice(X.shape[0], self.n_clusters, replace=False)
        self.centroids = X[idx].copy()
        for it in range(self.max_iters):
            old_centroids = self.centroids.copy()
            distances = np.zeros((X.shape[0], self.n_clusters))
            for i in range(self.n_clusters):
                distances[:, i] = np.sqrt(np.sum((X - self.centroids[i]) ** 2, axis=1))
            self.labels_ = np.argmin(distances, axis=1)
            self.history.append({
                'iteration': it,
                'centroids': self.centroids.copy(),
                'labels': self.labels_.copy()
            })
            for i in range(self.n_clusters):
                if np.sum(self.labels_ == i) > 0:
                    self.centroids[i] = X[self.labels_ == i].mean(axis=0)
            self.history[-1]['centroids_after'] = self.centroids.copy()
            if np.allclose(old_centroids, self.centroids, rtol=1e-4):
                print(f"Сошлось на итерации {it + 1}")
                break
        return self

my_kmeans = MyKMeans(n_clusters=optimal_k, max_iters=20, random_state=42)
my_kmeans.fit(X_2d_scaled)

print(f"\nВсего итераций: {len(my_kmeans.history)}")
print("Закрывайте окно графика для перехода к следующему шагу\n")

for step in my_kmeans.history:
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5))
    ax_left.scatter(X_2d_scaled[:, 0], X_2d_scaled[:, 1], c=step['labels'], cmap='viridis', s=30, alpha=0.7)
    ax_left.scatter(step['centroids'][:, 0], step['centroids'][:, 1], c='red', marker='X', s=200, edgecolors='black')
    ax_left.set_title(f'Итерация {step["iteration"] + 1}: Назначение точек кластерам')
    ax_left.set_xlabel('Длина чашелистика')
    ax_left.set_ylabel('Ширина чашелистика')
    ax_left.grid(True)
    ax_right.scatter(X_2d_scaled[:, 0], X_2d_scaled[:, 1], c=step['labels'], cmap='viridis', s=30, alpha=0.7)
    ax_right.scatter(step['centroids_after'][:, 0], step['centroids_after'][:, 1], c='red', marker='X', s=200, edgecolors='black')
    ax_right.set_title(f'Итерация {step["iteration"] + 1}: Сдвиг центроидов')
    ax_right.set_xlabel('Длина чашелистика')
    ax_right.set_ylabel('Ширина чашелистика')
    ax_right.grid(True)
    plt.tight_layout()
    plt.show(block=True)
    plt.close(fig)

plt.figure(figsize=(10, 8))
plt.scatter(X_2d_scaled[:, 0], X_2d_scaled[:, 1], c=my_kmeans.labels_, cmap='viridis', s=50, alpha=0.8)
plt.scatter(my_kmeans.centroids[:, 0], my_kmeans.centroids[:, 1], c='red', marker='X', s=300, edgecolors='black', linewidths=3, label='Финальные центроиды')
plt.title(f'Финальная кластеризация датасета Iris (k = {optimal_k})')
plt.xlabel('Длина чашелистика')
plt.ylabel('Ширина чашелистика')
plt.legend()
plt.grid(True)
plt.show(block=True)

print("\n" + "=" * 60)
print("Задание выполнено")
print(f"Оптимальное k = {optimal_k}")
print(f"Количество итераций: {len(my_kmeans.history)}")
print(f"Количество рисунков: {len(my_kmeans.history) * 2}")
print("=" * 60)