import numpy as np

def pi_mc(n, seed):
    xy = np.random.default_rng(seed).random((n, 2))
    inside = (xy**2).sum(axis=1) <= 1
    return xy, inside, 4*inside.mean()

def integral_mc(n, seed):
    x = np.random.default_rng(seed).random(n)
    return x, x*x

def caminata(n, seed):
    directions = np.array([[1,0],[-1,0],[0,1],[0,-1]])
    steps = directions[np.random.default_rng(seed).integers(0,4,n)]
    return np.vstack(([0,0], steps.cumsum(axis=0)))

def dados(n, seed):
    return np.random.default_rng(seed).integers(1,7,n)

def convergencia(seed, repetitions=100):
    rng = np.random.default_rng(seed)
    sizes = np.array([100, 500, 1000, 5000, 10000])
    errors = []
    for n in sizes:
        xy = rng.random((repetitions,n,2))
        estimates = 4*((xy**2).sum(axis=2)<=1).mean(axis=1)
        errors.append(np.sqrt(np.mean((estimates-np.pi)**2)))
    return sizes, np.array(errors)
