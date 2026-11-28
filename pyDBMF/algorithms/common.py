import numpy as np

def residual(A, A_recon):
    """
    Determine residual of a boolean reconstruction
    
    Args:
        A: Boolean (n_feat, n_basis) full data matrix
        A_recon: Boolean (n_feat, n_basis) reconstructed data matrix (potentially with overcoverage)
        
    Returns:
        A_residual: Boolean (n_feat, n_basis) elements in A that are not covered by A_recon 
    """
    unseen = ~A_recon
    return (A & unseen)

def cover(B, A, A_recon, w_ov):
    """
    Determine the gain of each basis in B when adding them to
    current selection that reconstruct A as A_recon
    Corresponds to the cover function in Asso algorithm (Miettinen2018)
    
    Args:
        B: Boolean (n_feat, n_basis) column vector of candidate basis
        A: Boolean (n_feat, n_sample_A) data matrix A
        A_recon: Boolean (n_feat, n_sample_A) reconstruction of A using existing selection
        w_ov: float overcoverage weight
        
    Returns:
        score: float (n_basis,) weighted gain determined by coverage - w_ov * over_coverage
    """
    
    # Total coverage when adding each basis to reconstruct A
    # current_score = np.count_nonzero(A & A_recon)- w_ov * np.count_nonzero(~A & A_recon)
    
    unseen = ~A_recon
    new_coverage = B.astype(float).T @ (A & unseen).astype(float)
    new_overcoverage = B.astype(float).T @ (~A & unseen).astype(float)
    

    if w_ov == np.inf:
        gain_per_sample = np.where(new_overcoverage == 0.0, new_coverage, -np.inf)
    else:
        gain_per_sample = new_coverage - w_ov * new_overcoverage
        
    # The basis only occur if its gain on sample is positive, therefore the total gain
    # is the sum of all positive gains  
    score = np.sum(np.maximum(gain_per_sample,0),axis=1) # + current_score
    
    return score

def get_occur(B, A, w_ov):
    """Determine occurrence of each basis in B on A, under overcoverage weight w_ov
    A basis occur for a sample only when its coverage outweights overcoverage

    Args:
        B: Boolean (n_feat, n_basis) column vector of basis
        A: Boolean (n_feat, n_sample_A) data matrix A
        w_ov: float overcoverage weight

    Returns:
        C: Boolean (n_basis, n_sample_A) occurrence of each basis for each sample in A
    """
    
    # Number of elements in each basis
    B_count = np.sum(B.astype(int), axis=0) # (n_basis,)

    # Overlap of each basis with datapoint (coverage).
    coverage = B.astype(int).T @ A.astype(int) # (n_basis, n_sample)

    # Overcoverage: Each element of basis either cause coverage or over-coverage
    over_coverage = B_count[:, None] - coverage
    
    return is_occur(coverage,over_coverage,w_ov)

def is_occur(coverage, over_coverage, w_ov):
    """Determine if a basis can occur based on its incurred coverage and overcoverage under w_ov
    A basis occur for a sample only when its coverage outweights overcoverage
    Coverage must be larger than overcoverage to occur. if basis is all-zero, both of 
    its coverage and overcoverage are 0, and it will not occur.
    
    Args: 
        coverage: int (n_basis, n_sample) coverage induced by each basis on each sample
        over_coverage: int (n_basis, n_sample) overcoverage induced by each basis on each sample
        
    Returns:
        C: Boolean (n_basis, n_sample) occurrence of each basis on each sample
        
    """
    if w_ov == np.inf:
        C = np.logical_and(coverage > 0, over_coverage == 0)
    else:
        C = coverage > w_ov * over_coverage
    
    return C

def basis_key(b):
    """Return a hashable representation of a Boolean basis vector.
    
    Args:
        b: Any (n_feat,) a basis vector
        
    Returns:
        b: Boolean (n_feat,) a boolean basis vector put in tuple that is hashable
    
    """
    return tuple(np.flatnonzero(b.astype(bool)))