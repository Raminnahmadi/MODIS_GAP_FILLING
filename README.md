MODIS_GAP_FILLING

Course project for CIVE 650 – Spatiotemporal Data Mining
Author: Ramin Ahmadi

This repository contains the code and data used to reconstruct missing MODIS land surface temperature (LST) over the western United States using:

A sparse Gaussian Process (GP) with a Matérn 3/2 kernel and 3,000 inducing points

A tensor factorization (CP decomposition) baseline

The project is organized into two main scripts:

train_sparse_gp.py – trains the sparse GP model, runs the tensor-factorization baseline, and saves reconstruction files.

generate_results.py – loads the saved reconstructions and generates all figures and statistics used in the report.

1. Repository Contents

MODIS_Aug.mat
Original dataset for August MODIS LST.
Contains:

training_tensor – 3D tensor with observed values and zeros where LST is missing

test_tensor – held-out validation data (non-zero entries)

train_sparse_gp.py

Loads MODIS_Aug.mat

Builds the spatiotemporal coordinate grid (latitude, longitude, day)

Standardizes inputs and outputs

Uses MiniBatch K-Means to select 3,000 inducing points

Number of inducing points was selected after a sensitivity analysis from 500 to 4,000 (step 500)

Too few inducing points underfit the spatial structure; too many increase cost without clear gains

Trains a variational sparse GP with Matérn 3/2 kernel (ARD, 3 dimensions: lat, lon, time)

Evaluates the GP on the test set using:

RMSE

MAE

R²

CRPS (Continuous Ranked Probability Score)

Reconstructs the full 3D field (mean + uncertainty)

Runs a CP tensor factorization (rank = 10) as a baseline

Saves:

MODIS_Final_3000IP_Matern_Reconstruction.mat

Variables: gp_mean, gp_std, lats, lons, days

MODIS_TF_Reconstruction.mat

Full reconstructed tensor for the CP baseline

Prints tensor factorization vs sparse GP performance in the console

generate_results.py

Loads:

MODIS_Aug.mat

MODIS_Final_3000IP_Matern_Reconstruction.mat

MODIS_Final_RBF_Reconstruction.mat

MODIS_TF_Reconstruction.mat

Computes, for each model:

RMSE

MAE

R²

Standard deviation

Correlation

Centered RMSE (for the Taylor diagram)

Produces all figures used in the report:

Taylor diagram comparing:

Tensor Factorization

Sparse GP (RBF kernel)

Sparse GP (Matérn 3/2 kernel)

Scatter plots (training vs test predictions), colored by predictive standard deviation (uncertainty)

Spatial reconstruction maps for selected days:

Raw MODIS (with missing values in gray)

GP mean prediction

GP predictive standard deviation

Imputed map (raw + GP-filled pixels)

Residual histogram (prediction error distribution)

Mean error map (GP – MODIS)

Uncertainty histogram over all imputed pixels

Saves all figures as .png files in the repository folder.

2. Requirements

Tested with Python 3.9+.

Recommended packages:

pip install numpy scipy scikit-learn torch gpytorch tensorly matplotlib

3. How to Run
3.1. Get the repository

You can either clone the repo:

git clone https://github.com/Raminnahmadi/MODIS_GAP_FILLING.git
cd MODIS_GAP_FILLING


Or download it as a ZIP from GitHub and extract it, then open a terminal in the extracted folder.

Make sure that the following files are present in the same directory:

MODIS_Aug.mat

train_sparse_gp.py

generate_results.py

(and the precomputed .mat reconstructions if you only want to run the result generator).

3.2. Train the sparse GP model and tensor-factorization baseline

To train the sparse GP (Matérn 3/2) and run the CP tensor factorization baseline, run:

python train_sparse_gp.py


This script will:

Load MODIS_Aug.mat

Build the coordinate grid and standardize inputs/outputs

Select 3,000 inducing points using MiniBatch K-Means

Train the variational sparse GP with Matérn 3/2 kernel

Evaluate the model on the test set and print:

RMSE, MAE, R², CRPS

Reconstruct the full 3D LST field (mean + uncertainty)

Run the rank-10 CP decomposition baseline

Save the following files in the same folder:

MODIS_Final_3000IP_Matern_Reconstruction.mat

gp_mean, gp_std, lats, lons, days

MODIS_TF_Reconstruction.mat

Full reconstructed tensor for the CP baseline

If these files already exist, they will be overwritten by a new run of train_sparse_gp.py.

Note:
Training with 3,000 inducing points can be computationally intensive but is still practical on a modern laptop.
If a GPU is available, torch/gpytorch will use it automatically; otherwise, training will fall back to CPU.

3.3. Generate figures and final evaluation

Once the reconstruction files are available, you can generate all figures and summary statistics by running:

python generate_results.py


This script will:

Load:

MODIS_Aug.mat

MODIS_Final_3000IP_Matern_Reconstruction.mat

MODIS_Final_RBF_Reconstruction.mat

MODIS_TF_Reconstruction.mat

Compute and print, for each model (Tensor Factorization, Sparse GP–RBF, Sparse GP–Matérn 3/2):

RMSE

MAE

R²

Standard deviation

Correlation

Centered RMSE

Create and save the following figures in the repository folder:

Taylor_Diagram.png

Scatter_Uncertainty.png

Spatial_Maps_Day_*.png (for a few selected days)

Residual_Histograms.png

Mean_Error_Map.png

Uncertainty_Histograms.png

Running generate_results.py multiple times will overwrite the existing .png files with the same names.

4. Files Produced by the Scripts
4.1. Reconstruction .mat files

MODIS_Final_3000IP_Matern_Reconstruction.mat

gp_mean – Reconstructed LST (K)

gp_std – Predictive standard deviation (uncertainty, K)

lats, lons, days – Coordinate arrays used to build the grid

MODIS_TF_Reconstruction.mat

Full reconstructed tensor from the CP decomposition baseline

MODIS_Final_RBF_Reconstruction.mat

Optional reconstruction from the sparse GP with RBF kernel (used only for comparison in the Taylor diagram and metrics)

4.2. Figures (.png)

Taylor_Diagram.png – Model comparison in terms of correlation, standard deviation, and centered RMSE

Scatter_Uncertainty.png – Training and test scatter plots, colored by GP predictive standard deviation

Spatial_Maps_Day_*.png – For selected days:

GP mean

GP uncertainty

Raw MODIS

Imputed map (filled)

Residual_Histograms.png – Distribution of prediction errors

Mean_Error_Map.png – Spatial map of mean error (GP – MODIS)

Uncertainty_Histograms.png – Distribution of uncertainty for missing (imputed) pixels

5. Notes and Reproducibility

Randomness / Seeds

MiniBatch K-Means and CP decomposition use fixed random_state=42 for reproducibility.

GP weight initialization follows PyTorch defaults, so extremely small differences may occur between runs, but overall metrics should be very similar.

Inducing points (M = 3,000)

The number of inducing points was chosen after testing values from 500 to 4,000 in steps of 500.

Very small M underestimates spatial–temporal structure; very large M increases training cost without proportional accuracy gain.

Hardware

The code automatically uses GPU if available (torch.device("cuda")), otherwise CPU.

On CPU, training will be slower but still feasible for the chosen configuration.

Data convention

training_tensor contains observed MODIS values with zeros marking missing data.

test_tensor contains non-zero held-out values used only for evaluation.

6. Contact

If you have questions about the code, methodology, or results, feel free to contact:

Ramin Ahmadi
PhD Candidate, Concordia University
GitHub: @Raminnahmadi
