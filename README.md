# MODIS_GAP_FILLING

Course project for **CIVE 650 – Spatiotemporal Data Mining**  
Author: **Ramin Ahmadi**

This repository contains the code and data used to reconstruct missing MODIS land surface temperature (LST) over the western United States using:

1. A **sparse Gaussian Process (GP)** with a Matérn 3/2 kernel and 3,000 inducing points
2. A **tensor factorization (CP decomposition)** baseline

The project is organized into two main scripts:
- `train_sparse_gp.py` – trains the sparse GP model, runs the tensor-factorization baseline, and saves reconstruction files.
- `generate_results.py` – loads the saved reconstructions and generates all figures and statistics used in the report.

---

## 1. Repository Contents

- `MODIS_Aug.mat`  
  Original dataset for August MODIS LST.  
  Contains:
  - `training_tensor` – 3D tensor with observed values and zeros where LST is missing  
  - `test_tensor` – held-out validation data (non-zero entries)

- `train_sparse_gp.py`  
  - Loads `MODIS_Aug.mat`  
  - Builds the spatiotemporal coordinate grid (lat, lon, day)  
  - Standardizes inputs and outputs  
  - Uses **MiniBatch K-Means** to select **3,000 inducing points** (tested via sensitivity analysis from 500 to 4,000)  
  - Trains a **variational sparse GP with Matérn 3/2 kernel (ARD, 3 dims)**  
  - Evaluates the GP on the test set (RMSE, MAE, R², CRPS)  
  - Reconstructs the full 3D field (mean + uncertainty)  
  - Runs a **CP tensor factorization (rank = 10)** as a baseline  
  - Saves:
    - `MODIS_Final_3000IP_Matern_Reconstruction.mat` (`gp_mean`, `gp_std`, `lats`, `lons`, `days`)
    - `MODIS_TF_Reconstruction.mat` (full reconstructed tensor)
    - Prints TF vs GP performance in the console

- `generate_results.py`  
  - Loads:
    - `MODIS_Aug.mat`
    - `MODIS_Final_3000IP_Matern_Reconstruction.mat`
    - `MODIS_Final_RBF_Reconstruction.mat` *(optional – only if you also upload an RBF run)*
    - `MODIS_TF_Reconstruction.mat`
  - Computes RMSE, MAE, R², standard deviation, correlation, and centered RMSE
  - Produces all figures used in the report:
    - **Taylor diagram** comparing Tensor Factorization, Sparse GP (RBF), Sparse GP (Matérn 3/2)
    - **Scatter plots** (train vs. test) colored by predictive standard deviation (uncertainty)
    - **Spatial reconstruction maps** (raw MODIS, GP mean, GP uncertainty, and filled maps for selected days)
    - **Residual histogram**  
    - **Mean error map** (GP – MODIS)  
    - **Uncertainty histogram** over all imputed pixels
  - Saves the figures as `.png` files in the repository folder.

---

## 2. Requirements

Tested with Python 3.9+. Recommended packages:

```bash
pip install numpy scipy scikit-learn torch gpytorch tensorly matplotlib
