import numpy as np


def calculate_coverage(mat_gt, mat_recon):
    # Calculate confusion matrix (TP, FP, FN, TN)
    mat_gt = np.asarray(mat_gt, dtype=bool)
    mat_recon = np.asarray(mat_recon, dtype=bool)
    
    P = np.sum(mat_gt.astype(int))
    N = np.sum(np.logical_not(mat_gt).astype(int))
    TP = np.sum(np.logical_and(mat_gt, mat_recon).astype(int))
    FP = np.sum(np.logical_and(np.logical_not(mat_gt), mat_recon).astype(int))
    
    coverage = TP / P
    over_coverage = FP / N
    under_coverage = 1 - coverage
    
    norm_recon_err = np.sum(np.logical_xor(mat_gt, mat_recon).astype(float))/np.size(mat_gt,axis=1)
    
    
    ret = {
        'coverage': coverage,
        'over_coverage': over_coverage,
        "recon_err/n": norm_recon_err,
    }

    return ret


def calculate_sort_idxes(mat_gt, mat_recon):
    # Calculate per-channel coverage, generate sort index from high to low
    P = mat_gt.sum(axis=1)
    TP = np.logical_and(mat_gt, mat_recon).sum(axis=1)

    coverage = TP / (P + 1e-8)

    # Generate sort index from high to low
    # Sort on negative value to get descending order, use stable sort to keep original order for channels with same coverage
    sort_idxes = np.argsort(-coverage, stable=True)


    return sort_idxes



def calculate_score(A, A_recon, F, F_recon):
    A = np.asarray(A, dtype=bool)
    F = np.asarray(F, dtype=bool)
    
    A_recon = np.asarray(A_recon, dtype=bool)
    F_recon = np.asarray(F_recon, dtype=bool)
    
    L1_err_A = np.sum(np.logical_xor(A, A_recon).astype(float))
    
    L1_err_F = np.sum(np.logical_xor(F, F_recon).astype(float))
    
    norm_A = np.sum(A.astype(float))
    
    norm_F = np.sum(F.astype(float))
    
    ars = (L1_err_F / norm_F) - (L1_err_A / norm_A)
    
    return ars