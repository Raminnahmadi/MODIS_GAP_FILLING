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
    - `MODIS_Final_RBF_Reconstruction.mat` 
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


3. How to Run
3.1. Clone or download the repository

Option 1 – Clone with git:

git clone https://github.com/Raminnahmadi/MODIS_GAP_FILLING.git
cd MODIS_GAP_FILLING


Option 2 – Download ZIP:

Click the green Code button → Download ZIP

Extract the ZIP (for example to D:\MODIS_GAP_FILLING)

Open that folder in your IDE (Spyder, VS Code, PyCharm, etc.)

Make sure that the following files are in the same folder as the scripts:

MODIS_Aug.mat

MODIS_Final_3000IP_Matern_Reconstruction.mat (optional – created by training script)

MODIS_Final_RBF_Reconstruction.mat (optional – if you want to compare with RBF GP)

MODIS_TF_Reconstruction.mat (optional – created by training script)



3.2. Train the Sparse GP and Run the Baseline

This step reconstructs the whole MODIS LST field from scratch and computes the metrics.

From a terminal (or your IDE) in the repository folder:

python train_sparse_gp.py


What this script does:

Loads MODIS_Aug.mat

Builds the 3D coordinate grid (lat, lon, time) and rescales time

Standardizes predictors and LST values

Uses MiniBatch K-Means to select 3,000 inducing points

The number 3,000 was chosen after a sensitivity analysis with
M = 500, 1000, 1500, …, 4000.
Very small M underfits and over-smooths; very large M becomes
computationally heavy with limited gain.

Trains a variational sparse GP with a Matérn 3/2 kernel (ARD)

Evaluates test performance (RMSE, MAE, R², CRPS)

Reconstructs the full spatiotemporal field (mean + uncertainty)

Runs a CP tensor factorization (rank = 10) as a baseline

Saves:

MODIS_Final_3000IP_Matern_Reconstruction.mat

variables: gp_mean, gp_std, lats, lons, days

MODIS_TF_Reconstruction.mat

full reconstructed tensor

You will see training loss per epoch and final metrics printed in the console.

Note: GPU is automatically used if available (via torch.cuda.is_available()); otherwise, computation runs on CPU.

3.3. Generate All Figures and Summary Statistics

Once the reconstruction .mat files exist, you can reproduce all the figures used in the report (Taylor diagram, scatter plots, maps, histograms) with:

python generate_results.py


This script:

Loads:

MODIS_Aug.mat

MODIS_Final_3000IP_Matern_Reconstruction.mat

MODIS_Final_RBF_Reconstruction.mat (if present)

MODIS_TF_Reconstruction.mat

Computes RMSE, MAE, R², standard deviation, correlation, and centered RMSE for:

Tensor Factorization

Sparse GP (RBF)

Sparse GP (Matérn 3/2)

Creates and saves the following figures in the repository folder:

Taylor_Diagram.png

Scatter_Uncertainty.png

Spatial_Maps_Day_1.png, Spatial_Maps_Day_5.png, Spatial_Maps_Day_30.png (depending on the selection)

Residual_Histograms.png

Mean_Error_Map.png

Uncertainty_Histograms.png

These files can be directly used in slides or reports.


