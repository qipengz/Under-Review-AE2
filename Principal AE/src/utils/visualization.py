import torch
import matplotlib.pyplot as plt
import numpy as np

def get_plot_range_and_center_2D(X):
    max_range = np.array([X[:, 0].ptp(), X[:, 1].ptp()]).max() / 2.0
    mid_x = (X[:, 0].max() + X[:, 0].min()) * 0.5
    mid_y = (X[:, 1].max() + X[:, 1].min()) * 0.5
    return max_range, mid_x, mid_y

def get_plot_range_and_center_3D(X):
    max_range = np.array([X[:, 0].ptp(), X[:, 1].ptp(), X[:, 2].ptp()]).max() / 2.0
    mid_x = (X[:, 0].max() + X[:, 0].min()) * 0.5
    mid_y = (X[:, 1].max() + X[:, 1].min()) * 0.5
    mid_z = (X[:, 2].max() + X[:, 2].min()) * 0.5
    return max_range, mid_x, mid_y, mid_z

def plot2D(fig, X, color, position, title):
    max_range, mid_x, mid_y = get_plot_range_and_center_2D(X)

    # equalize the aspect ratio of ax1
    ax = fig.add_subplot(position)
    ax.set_aspect('equal', adjustable='box')
    ax.scatter(X[:, 0], X[:, 1], c=color, cmap='jet', s=1)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_xlim(mid_x - 1.1*max_range, mid_x + 1.1*max_range)
    ax.set_ylim(mid_y - 1.1*max_range, mid_y + 1.1*max_range)
    ax.set_title(title)

def plot3D(fig, X, color, position, title):
    max_range, mid_x, mid_y, mid_z = get_plot_range_and_center_3D(X)

    ax = fig.add_subplot(position, projection='3d')
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=color, cmap='jet', s=1)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.set_xlim(mid_x - 1.1*max_range, mid_x + 1.1*max_range)
    ax.set_ylim(mid_y - 1.1*max_range, mid_y + 1.1*max_range)
    ax.set_zlim(mid_z - 1.1*max_range, mid_z + 1.1*max_range)



def visualization(X, autoencoder, color):
    fig = plt.figure(figsize=(8, 8))
    lat = autoencoder.encoder(torch.from_numpy(X).float()).detach().numpy()
    recon = autoencoder.decoder(torch.from_numpy(lat).float()).detach().numpy()

    plot2D(fig, lat, color, 221, 'AE 2D Latent Space')
    if lat.shape[1] == 3:
        plot3D(fig, lat,  color, 222, 'AE 3D Latent Data')
    plot3D(fig, recon,  color, 223, 'AE Reconstructed Data')
    plot3D(fig, X,  color, 224, 'Original Data')
    plt.show()


def plot_distance_histogram(GeoD):
    distances = GeoD.flatten()
    
    # remove diagonal elements
    n = GeoD.shape[0]
    mask = ~np.eye(n, dtype=bool).flatten()
    distances = distances[mask]
    
    # plot histogram
    plt.figure(figsize=(5, 3))
    plt.hist(distances, bins=100, edgecolor='black')
    plt.title('distribution of pairwise distances')
    plt.xlabel('distance')
    plt.ylabel('number of pairs')
    plt.grid(True)
    plt.show()