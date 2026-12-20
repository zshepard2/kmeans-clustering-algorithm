# COMP 3305 - K-means clustering demo using 10,000 synthetic data records.
import csv
import math
import random
import time
from pathlib import Path

SEED = 42
N = 10_000
K = 3
MAX_ITERATIONS = 50
OUT = Path(__file__).resolve().parent


def create_data(n=N):
    """Make three groups of 2D points with 10,000 total records."""
    rng = random.Random(SEED)
    centers = [(2, 2), (8, 3), (5, 9)]
    points = []
    for i in range(n):
        cx, cy = centers[i % len(centers)]
        points.append((rng.gauss(cx, 1.05), rng.gauss(cy, 1.05)))
    rng.shuffle(points)
    return points


def squared_distance(p, c):
    return (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2


def kmeans(points, k, max_iterations=MAX_ITERATIONS):
    rng = random.Random(SEED)
    centers = rng.sample(points, k)
    labels = [-1] * len(points)
    for iteration in range(1, max_iterations + 1):
        new_labels = [min(range(k), key=lambda j: squared_distance(p, centers[j])) for p in points]
        groups = [[] for _ in range(k)]
        for p, label in zip(points, new_labels):
            groups[label].append(p)
        new_centers = []
        for j, group in enumerate(groups):
            if group:
                new_centers.append((sum(x for x, _ in group) / len(group),
                                    sum(y for _, y in group) / len(group)))
            else:
                new_centers.append(centers[j])
        moved = any(squared_distance(a, b) > 1e-12 for a, b in zip(centers, new_centers))
        labels, centers = new_labels, new_centers
        if not moved:
            break
    sse = sum(squared_distance(p, centers[label]) for p, label in zip(points, labels))
    return labels, centers, iteration, sse


def save_csv(points, labels):
    path = OUT / 'clustered_data.csv'
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Record_ID', 'X', 'Y', 'Cluster'])
        for i, ((x, y), cluster) in enumerate(zip(points, labels), 1):
            writer.writerow([i, f'{x:.5f}', f'{y:.5f}', cluster + 1])
    return path


def save_svg(points, labels, centers):
    """Save a graph viewable in any browser, without installing libraries."""
    w, h, margin = 900, 650, 70
    min_x = min(x for x, _ in points) - 1
    max_x = max(x for x, _ in points) + 1
    min_y = min(y for _, y in points) - 1
    max_y = max(y for _, y in points) + 1
    def xy(p):
        return (margin + (p[0] - min_x) / (max_x - min_x) * (w - 2 * margin),
                h - margin - (p[1] - min_y) / (max_y - min_y) * (h - 2 * margin))
    palette = ['#2563eb', '#ea580c', '#16a34a', '#a855f7', '#db2777', '#0891b2']
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
              '<rect width="100%" height="100%" fill="white"/>',
              '<text x="70" y="38" font-family="Arial" font-size="24" font-weight="bold">K-means: 10,000 data records</text>',
              f'<line x1="{margin}" y1="{h-margin}" x2="{w-margin}" y2="{h-margin}" stroke="#475569"/>',
              f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{h-margin}" stroke="#475569"/>']
    for p, label in zip(points, labels):
        x, y = xy(p)
        pieces.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" fill="{palette[label % len(palette)]}" opacity="0.48"/>')
    for j, center in enumerate(centers):
        x, y = xy(center)
        pieces.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="white" stroke="black" stroke-width="3"/>')
        pieces.append(f'<text x="{x+13:.1f}" y="{y-9:.1f}" font-family="Arial" font-size="17">Center {j+1}</text>')
    pieces.append('</svg>')
    path = OUT / 'cluster_plot.svg'
    path.write_text('\n'.join(pieces))
    return path


def main():
    points = create_data()
    start = time.perf_counter()
    labels, centers, iterations, sse = kmeans(points, K)
    elapsed = time.perf_counter() - start
    csv_path = save_csv(points, labels)
    plot_path = save_svg(points, labels, centers)
    print(f'Total records: {len(points):,}')
    print(f'Number of clusters (K): {K}')
    print(f'Iterations until convergence: {iterations}')
    print(f'Execution time (this computer): {elapsed:.4f} seconds')
    print(f'Sum of squared errors (SSE): {sse:.2f}')
    for j, center in enumerate(centers):
        print(f'Cluster {j+1}: {labels.count(j):,} records; center = ({center[0]:.2f}, {center[1]:.2f})')
    print(f'Dataset saved: {csv_path}')
    print(f'Graph saved: {plot_path}')


if __name__ == '__main__':
    main()
