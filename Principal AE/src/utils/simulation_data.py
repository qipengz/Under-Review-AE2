from sklearn.utils import check_array, check_random_state
from sklearn.datasets import make_swiss_roll, make_s_curve
import numpy as np

def normalize(X):
    X -= X.mean(axis=0)#center the data
    X /= np.max(np.abs(X))#scale the data by the maximum absolute value
    return X

def make_data(dataset, n_samples=100, noise=0.0, random_state=None, normalization=True, width=1.0):
    if dataset == 'swiss_roll':
        X, t = make_swiss_roll(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 's_curve':
        X, t = make_s_curve(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'spiral_curve':
        X, t = make_spiral_curve(n_samples=n_samples, noise=noise, random_state=random_state, width=width)
    elif dataset == 'cube':
        X, t = make_cube(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'mobius':
        X, t = generate_mobius(n_samples=n_samples, random_state=random_state)
    elif dataset == 'circle':
        X, t = make_circle(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'flower':
        X, t = generate_flower(n_samples=n_samples, noise=noise, random_state=random_state)
    else:
        raise ValueError('Invalid dataset: %s' % dataset)
    if normalization:
        X = normalize(X)
    return X, t

def make_spiral_curve(n_samples=100, *, noise=0.0, random_state=None, width=1.0):

    generator = check_random_state(random_state)

    t = 2 * np.pi * (generator.uniform(size=(1, n_samples)))
    s = width * generator.uniform(size=(n_samples))
    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    X[:, 0] = np.sin(t)  * (1 + s)
    X[:, 1] = np.cos(t)  * (1 + s)
    X[:, 2] = t/3
    #X[:, 2] = 2.0 * generator.uniform(size=n_samples)
    X += noise * generator.standard_normal(size=(3, n_samples)).T
    t = np.squeeze(t)

    return X, t

def make_cube(n_samples=100, *, noise=0.0, random_state=None):

    generator = check_random_state(random_state)
    #generate 3d uniform random points
    X = generator.uniform(size=(n_samples, 3))
    X[:,0] = X[:,0] * 0.8
    X[:,1] = X[:,1] * 1
    X[:,2] = X[:,2] * 4

    return X, X[:,2]

def generate_mobius(n_samples=1000,random_state=None):
    # t = np.linspace(0, 2 * np.pi, n_samples)
    # w = np.linspace(-1, 1, n_samples)
    # t, w = np.meshgrid(t, w)
    # t = t.flatten()
    # w = w.flatten()
    generator = check_random_state(random_state)
    t = 2*np.pi*generator.uniform(size=(1,n_samples))
    w = generator.uniform(size=(n_samples))-0.5

    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    X[:, 0] = (1 + 0.5 * w * np.cos(t / 2)) * np.cos(t)
    X[:, 1] = (1 + 0.5 * w * np.cos(t / 2)) * np.sin(t)
    X[:, 2] = 0.5 * w * np.sin(t / 2)
    t = np.squeeze(t)

    return X, t

def make_circle(n_samples=1000, noise=0.0, random_state=None):
    generator = check_random_state(random_state)
    t = 2*np.pi*generator.uniform(size=(1,n_samples))
    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    noise = noise * generator.uniform(size=(n_samples))
    X[:, 0] = (1/2 + noise) * np.cos(t)
    X[:, 1] = (1/2 + noise) * np.sin(t)
    X[:, 2] = 0
    t = np.squeeze(t)

    return X, t

def generate_flower(n_samples=1000, noise=0.0, random_state=None):
    generator = np.random.RandomState(random_state)
    t = 2 * np.pi * generator.uniform(size=n_samples)
    edge = 1 + 0.5 * np.sin(6 * t)
    r = edge * generator.uniform(size=n_samples)
    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    X[:, 0] = r * np.cos(t)
    X[:, 1] = r * np.sin(t)
    X[:, 2] = (r)**4/3  # 设置 Z 坐标为 r 的平方
    X[:,0:2] += noise * generator.uniform(size=(2, n_samples)).T
    
    return X, t

def rotation_matrix(gamma, beta, alpha):
    """
    Return the rotation matrix associated with counterclockwise rotation about
    the given axis by theta radians.
    
    gamma
    beta
    alpha
    """
    return np.array([
        [np.cos(gamma)*np.cos(beta), -np.sin(gamma)*np.cos(alpha) + np.cos(gamma)*np.sin(beta)*np.sin(alpha), np.sin(gamma)*np.sin(alpha) + np.cos(gamma)*np.sin(beta)*np.cos(alpha)],
        [np.sin(gamma)*np.cos(beta), np.cos(gamma)*np.cos(alpha) + np.sin(gamma)*np.sin(beta)*np.sin(alpha), -np.cos(gamma)*np.sin(alpha) + np.sin(gamma)*np.sin(beta)*np.cos(alpha)],
        [-np.sin(beta), np.cos(beta)*np.sin(alpha), np.cos(beta)*np.cos(alpha)]
    ])

