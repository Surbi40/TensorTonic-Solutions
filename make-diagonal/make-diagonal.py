import numpy as np 

def make_diagonal(v:list)->np.ndarray:
    """return n dimensional array of shape(n,n)"""
    v = np.asarray(v)

    n = len(v)
    D = np.zeros((n,n) , dtype= v.dtype)

    for k in range(n):
        D[k,k]=v[k]
    return D