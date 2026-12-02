# pyDBMF: A Python Toolbox for Discriminative Boolean Matrix Factorization

`pyDBMF` provides visualization and algorithmic tools to discover Boolean feature patterns that occur in a target dataset $\mathbf{A}$ more frequently than in a contrastive dataset $\mathbf{F}$, using the asymmetric discriminative-associative (ADASSO) algorithm [1]. Empirical solutions $\mathbf{B}$, $\mathbf{C}$ and $\mathbf{D}$ are found for the following discriminative Boolean matrix factorization (DBMF) problem :

```math
\begin{aligned}
(\mathbf{B},\mathbf{C},\mathbf{D})&= \underset{\mathbf{B}',\mathbf{C}',\mathbf{D}'}{\text{arg\,max}}\frac{1}{N}
		\lVert
		\mathbf{F}\oplus(\mathbf{B}'\odot\mathbf{D}')
		\rVert		-
		\frac{1}{M}
		\lVert
		\mathbf{A}\oplus(\mathbf{B}'\odot\mathbf{C}')
		\rVert,\\
\text{s.t.} \quad \mathbf{C}'
		&= \underset{\mathbf{C}''}{\text{arg\,min}}
		\left\lVert
		\mathbf{A}\oplus(\mathbf{B}'\odot\mathbf{C}'')
		\right\rVert,\\
		\mathbf{D}'
		&= \underset{\mathbf{D}''}{\text{arg\,min}}
		\left\lVert
		\mathbf{F}\oplus(\mathbf{B}'\odot\mathbf{D}'')
		\right\rVert,
	\end{aligned}
```

where $\mathbf{B}$ contains the learned discriminative patterns, $\mathbf{C}$ and $\mathbf{D}$ show where each pattern occurs in the target and contrastive samples, respectively. $\oplus$ denotes Boolean XOR, and $\odot$ denotes Boolean matrix multiplication. 

## Setup

From the repository root, create the supplied Python environment to run the toolbox:

```bash
conda create -n pyDBMF python=3.10 numpy matplotlib pyqt superqt scipy ipykernel==6.31 mne -c conda-forge
conda activate pyDBMF
```

## Quick Start Guide

The included mushroom dataset can be used for a quick example. In a notebook cell, load the edible mushrooms as the target group and poisonous mushrooms as the contrast group:

```python
import numpy as np
from pyDBMF import AppSession

with np.load("databases/mushroom/mushroom.npz") as data:
    A = data["edible"].astype(bool)
    F = data["poisonous"].astype(bool)

%gui qt
session = AppSession(A, F)
```

In the **Parameters** window, choose the number of patterns `K`, association threshold `tau`, and tolerated over-coverage `err_ov`, then click **Calculate**. The main window displays:

- $\mathbf{A}$, $\mathbf{F}$: target and contrast data (or their reconstruction quality)
- $\mathbf{B}$: learned Boolean patterns, one per column
- $\mathbf{C}$, $\mathbf{D}$: occurrences of those patterns in $\mathbf{A}$ and $\mathbf{F}$, one per row

Click a column of $\mathbf{B}$ or the matching row of $\mathbf{C}$ or $\mathbf{D}$ to include or exclude that pattern. Use **Show** to switch between coverage and reconstruction, **Sort** to order features by coverage, and the range sliders to focus the view. **Crop to View** crops the datasets $\mathbf{A}$ and $\mathbf{F}$ to the visible region.

After calculation, retrieve the matrices from Python:

```python
A, F, B, C, D = session.values()
A_reconstructed = (np.asarray(B) @ np.asarray(C)).astype(bool)
F_reconstructed = (np.asarray(B) @ np.asarray(D)).astype(bool)
```

For examples of real-world use cases of the GUI and its extensible visualization, exemplary Jupyter notebooks are provided:

**Analyzing the TB-EEG Dataset**: Temporal Bisection-EEG (TB-EEG) is a self-collected 64-channel EEG dataset retrieved from 20 subjects performing temporal bisection tasks, in which temporal stimuli were presented through auditory and visual modalities to each subject to elicit judgments of whether the perceived stimulus duration is closer to the longer or shorter memorized anchor. The objective is to determine scalp activity patterns from the ERP that are specific to each sensory modality across subjects.

- [TB-EEG-Auditory vs. Visual](scripts/demo_eeg_aud-vis.ipynb): Finding auditory-specific patterns.
- [TB-EEG-Visual vs. Auditory](scripts/demo_eeg_vis-aud.ipynb): Finding visual-specifc patterns.

**Analyzing the UCI Mushroom Dataset**: The UCI Mushroom dataset [3] is a tabular categorical dataset widely used for discriminative analysis. It contains 22 categorical attributes describing character istics of 4,208 edible and 3,916 poisonous mushrooms, which were converted into 117 Boolean attributes for ADASSO analysis in this example. The objective is to identify patterns that distinguish edible from poisonous mushrooms, and vice versa.

- [Mushroom-edible vs. poisonous](scripts/demo_mushroom_edi-pos.ipynb): Finding patterns distinguishing edible from poisonous mushrooms.
- [Mushroom-poisonous vs. edible](scripts/demo_mushroom_pos-edi.ipynb): Finding patterns distinguishing poisonous from edible mushrooms.

## References

Please cite the following paper for the ADASSO algorithm:

> [1] A. E. Haddad and L. Najafizadeh, "The Discriminative Discrete Basis Problem: Definitions, Algorithms, Benchmarking, and Application to Brain's Functional Dynamics," *IEEE Transactions on Signal Processing*, vol. 71, pp. 1–16, 2023. [10.1109/TSP.2023.3238281](https://doi.org/10.1109/TSP.2023.3238281)

If you find the toolbox useful, please cite the paper:

> [2] W. Wang, S. Mai and L. Najafizadeh, "Systematic Analysis and Interactive Hyperparameter Tuning of the ADASSO Algorithm with Applications to Spatiotemporal Discrimination of Neural Activity Across Cognitive Tasks," *60th Asilomar Conference on Signals, Systems, and Computers*, 2026.

The original UCI Mushroom dataset is at 

> [3] Mushroom [Dataset]. (1981). UCI Machine Learning Repository. <https://doi.org/10.24432/C5959T>

## License

Original software in this repository is licensed under the [GNU General Public License v3.0 only](LICENSE). Third-party code, data, and dependencies retain their respective terms; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`databases/README.md`](databases/README.md).
