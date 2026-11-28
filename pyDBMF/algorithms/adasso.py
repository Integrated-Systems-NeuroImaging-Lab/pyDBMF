import numpy as np
from .common import basis_key
    
def adasso(A, F, K, tau, err_ov):
    """
    ADASSO algorithm accelerated.
    https://github.com/Integrated-Systems-NeuroImaging-Lab/ISBI2025-ADASSO/blob/main/src/dasso.py

    Args:
        A (numpy.ndarray): (L, M) first input Boolean matrix in unipolar form {1,0}.
        F (numpy.ndarray): (L, N) second input Boolean matrix in unipolar form {1,0}.
        K (int): number of bases.
        tau (float): discriminative association confidence threshold.
        err_ov (float): tolerable overcoverage error ratio.

    Returns:
        B (numpy.ndarray): (L, K) basis Boolean matrix in unipolar form {1,0}.
        C (numpy.ndarray): (K, M) occurrence Boolean matrix corresponding to A in unipolar form {1,0}.
        D (numpy.ndarray): (K, N) occurrence Boolean matrix corresponding to F in unipolar form {1,0}.
        score (cupy.ndarray): (K, 1) optimization scores.
    """
    
    A = A.astype(bool)
    F = F.astype(bool)
    
    L, M = A.shape
    L_, N = F.shape
    
    if L_ != L:
        raise ValueError(f"A and F must have matched size L, got {L} and {L_}")


    # Initialize results
    B = np.zeros((L, K), dtype=int)
    C = np.zeros((K, M), dtype=int)
    score = np.zeros(K)
    D = np.zeros((K, N), dtype=int)

    # Convert err_ov to weight of overcoverage relative to coverage 
    if err_ov == 0.0:
        raise ValueError("err_ov=0 is not supported by ADASSO")
    else:
        w_ov = 1 / err_ov - 1

    # Weight for overcoverage error
    wA0 = w_ov * np.logical_not(A).astype(int)


    # If input is bool type, convert to float for calculating H
    A = A.astype(float)
    F = F.astype(float)
    
    # Row sums for foreground (A) and background (F)
    a = np.maximum(np.sum(A, axis=1), 1)  # Ensure non-zero values in the denominator
    f = np.maximum(np.sum(F, axis=1), 1)

    # Calculate H matrix and related terms
    conf_A = (A @ A.T) / a
    conf_F = (F @ F.T) / f
    conf_H = conf_A - conf_F
    
    # Candidate basis H through thresholding using tau
    H = (conf_H >= tau).astype(float)
    
    # print(H[:10, :10])
    Hn1 = np.sum(H, axis=1)
    R = H.T @ F
    R[R - w_ov * (H.T @ np.logical_not(F).astype(int)) < 0] = 0
    Rsum = np.sum(R, axis=1) / N

    INDS = np.arange(L)
    
    # Keep a set of selected basis to avoid duplication
    B_set = set()

    for k in range(K):
        # Calculate the Q matrix
        Q = np.maximum(H.T @ (A - wA0), 0)
        arg = np.sum(Q, axis=1) / M - Rsum

        # Find the index with the maximum argument value
        ind = arg == np.max(arg)

        if np.sum(ind) > 1:
            ind = np.logical_and(Hn1 == np.min(Hn1[ind]), ind)
            j = np.min(INDS[ind])
        else:
            j = INDS[ind][0]
            
        if basis_key(H[:,j]) in B_set:
            break
        else:
            B_set.add(basis_key(H[:,j]))
            # Update B, C, score, and D (if needed)
            B[:, k] = H[:, j] # Select basis from the candidate
            C[k, :] = (Q[j, :] > 0).astype(int)
            score[k] = arg[j]

            D[k, :] = (R[j, :] > 0).astype(int)

            # Update A for the next iteration
            A = np.logical_and(A, np.logical_not(np.outer(B[:, k], C[k, :]))).astype(int)

    return B, C, D, score