# -*- coding: utf-8 -*-
"""
Course Project - MODIS Temperature Filling Missing Data Using Gaussian Process
CIVE 650 - Spatiotemporal Data Mining
@author: Ramin

This script:
  - Loads MODIS_Aug.mat from the repository folder
  - Trains a sparse GP (Matérn 3/2) with 3000 inducing points
  - Reconstructs the full 3D grid (mean + std)
  - Runs a CP tensor factorization baseline
  - Saves the GP reconstruction as:
        MODIS_Final_3000IP_Matern_Reconstruction.mat
"""

# =========================================================
# IMPORTS
# =========================================================
import os
import numpy as np
import scipy.io as sio
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import TensorDataset, DataLoader
import torch
import gpytorch
from gpytorch.variational import VariationalStrategy, CholeskyVariationalDistribution
from gpytorch.models import ApproximateGP
from gpytorch.mlls import VariationalELBO
from scipy.stats import norm
from gpytorch.constraints import Interval
import tensorly as tl
from tensorly.decomposition import parafac

# =========================================================
# 0. BASE DIRECTORY (REPO-RELATIVE PATHS)
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
mat_path = os.path.join(BASE_DIR, "MODIS_Aug.mat")

data = sio.loadmat(mat_path)

# =========================================================
# 1. LOAD DATA
# =========================================================
mat_path = os.path.join(BASE_DIR, "MODIS_Aug.mat")

data = sio.loadmat(mat_path)
training_tensor = data["training_tensor"].astype(float)
test_tensor     = data["test_tensor"].astype(float)

print(f"Original Training Shape: {training_tensor.shape}")

# =========================================================
# 2. CREATE COORDINATE GRIDS
# =========================================================
nlat, nlon, ndays = training_tensor.shape

lats = np.linspace(35.0, 40.0, nlat)
lons = np.linspace(-115.0, -105.0, nlon)
days = np.arange(1, ndays + 1)

LAT, LON, DAY = np.meshgrid(lats, lons, days, indexing="ij")

coords = np.stack([LAT.ravel(), LON.ravel(), DAY.ravel()], axis=1)
coords[:, 2] = coords[:, 2] - 1   # day index 0–30
coords[:, 2] = coords[:, 2] * 10  # stretch distance between days

train_vals = training_tensor.ravel()
test_vals  = test_tensor.ravel()

train_mask = (train_vals != 0.0)
test_mask  = (test_vals  != 0.0)

X_train_raw = coords[train_mask]
y_train_raw = train_vals[train_mask]

X_test_raw  = coords[test_mask]
y_test_raw  = test_vals[test_mask]

print(f"Raw Training Samples: {X_train_raw.shape[0]}")
print(f"Raw Test Samples:     {X_test_raw.shape[0]}")

# =========================================================
# 3. STANDARDIZATION
# =========================================================
scaler_x = StandardScaler()
X_train_scaled = scaler_x.fit_transform(X_train_raw)
X_test_scaled  = scaler_x.transform(X_test_raw)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).ravel()
y_test_scaled  = scaler_y.transform(y_test_raw.reshape(-1, 1)).ravel()

# =========================================================
# 4. VERIFICATION
# =========================================================
print("\n--- VERIFICATION STATS ---")
print(f"y_train_scaled MEAN (should be ~0): {y_train_scaled.mean():.6f}")
print(f"y_train_scaled STD  (should be ~1): {y_train_scaled.std():.6f}")

print("\nSample Raw Input (Lat, Lon, Day):", X_train_raw[0])
print("Sample Scaled Input:             ", X_train_scaled[0])

print(f"\nSample Raw Temp:    {y_train_raw[0]}")
print(f"Sample Scaled Temp: {y_train_scaled[0]}")

# =========================================================
# GPU CHECK
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =========================================================
# 5. INDUCING POINTS (KMEANS ON TRAINING INPUTS)
# =========================================================
print("Clustering to find inducing points with MiniBatchKMeans...")

M = 3000   # chosen after sensitivity analysis (500–4000 by 500)

kmeans = MiniBatchKMeans(
    n_clusters=M,
    batch_size=10000,
    random_state=42
)
kmeans.fit(X_train_scaled)
inducing_points = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)

print(f"Inducing points found: {inducing_points.shape[0]}")

# =========================================================
# 6. MODEL CLASS (WITH LENGTHSCALE & NOISE CONSTRAINTS)
# =========================================================
class GPModel(ApproximateGP):
    def __init__(self, inducing_points):
        variational_distribution = CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        
        self.mean_module = gpytorch.means.ConstantMean()
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        
        # Noise constraint in standardized space
        self.likelihood.noise_covar.register_constraint(
            "raw_noise",
            Interval(1e-4, 0.2)
        )
        
        # Matérn 3/2 Kernel with ARD
        base_kernel = gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=3)
        
        # Lengthscale constraint (scaled space)
        base_kernel.register_constraint(
            "raw_lengthscale",
            Interval(0.01, 0.6)
        )
        
        self.covar_module = gpytorch.kernels.ScaleKernel(base_kernel)
        
        # Output scale constraint
        self.covar_module.register_constraint(
            "raw_outputscale",
            Interval(0.05, 2.0)
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

# =========================================================
# 7. METRICS
# =========================================================
def rmse(pred, true):
    return np.sqrt(np.mean((pred - true)**2))

def crps(y_true, mu, sigma):
    sigma = np.maximum(sigma, 1e-6)
    z = (y_true - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))

# =========================================================
# 9. FINAL MATÉRN TRAINING
# =========================================================
print("\n========================================")
print("Training FINAL MATÉRN 3/2 Model on ALL Data")
print("========================================")

X_full_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_full_t = torch.tensor(y_train_scaled, dtype=torch.float32)

train_dataset = TensorDataset(X_full_t, y_full_t)
train_loader  = DataLoader(train_dataset, batch_size=4096, shuffle=True)

final_model = GPModel(inducing_points).to(device)
final_likelihood = final_model.likelihood.to(device)

# Initialize to small lengthscales
final_model.covar_module.base_kernel.lengthscale = torch.tensor([0.1, 0.1, 0.1]).to(device)

optimizer = torch.optim.Adam(final_model.parameters(), lr=0.02)
mll = VariationalELBO(final_likelihood, final_model, num_data=len(X_full_t))

final_model.train()
final_likelihood.train()

epochs_final = 15
print(f"Starting training for {epochs_final} epochs...")

for epoch in range(epochs_final):
    running_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        output = final_model(bx)
        loss = -mll(output, by)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{epochs_final} - Loss: {running_loss:.2f}")

# =========================================================
# 10. FINAL TEST EVAL
# =========================================================
print("\nEvaluating on Test Set...")

final_model.eval()
final_likelihood.eval()

with torch.no_grad(), gpytorch.settings.fast_pred_var():
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    preds_test = final_likelihood(final_model(X_test_t))
    
    mu_test_scaled = preds_test.mean.cpu().numpy()
    std_test_scaled = preds_test.stddev.cpu().numpy()

mu_test_final = scaler_y.inverse_transform(mu_test_scaled.reshape(-1, 1)).ravel()
std_test_final = std_test_scaled * scaler_y.scale_[0]

test_rmse = rmse(mu_test_final, y_test_raw)
test_mae  = np.mean(np.abs(mu_test_final - y_test_raw))
test_crps = np.mean(crps(y_test_raw, mu_test_final, std_test_final))

ss_res = np.sum((y_test_raw - mu_test_final)**2)
ss_tot = np.sum((y_test_raw - y_test_raw.mean())**2)
test_r2 = 1 - ss_res / ss_tot

print(f"FINAL TEST RMSE : {test_rmse:.4f}")
print(f"FINAL TEST MAE  : {test_mae:.4f}")
print(f"FINAL TEST CRPS : {test_crps:.4f}")
print(f"FINAL TEST R^2  : {test_r2:.4f}")

# =========================================================
# 11. FULL GRID RECONSTRUCTION (FIXED)
# =========================================================
print("\nReconstructing full 3D grid with Matérn...")

coords_scaled = scaler_x.transform(coords)
coords_t = torch.tensor(coords_scaled, dtype=torch.float32).to(device)

chunk_size = 5000 
full_mean, full_std = [], []

final_model.eval()

# Exact latent variance (no fast_pred_var)
with torch.no_grad():
    for i in range(0, len(coords_t), chunk_size):
        if i % 100000 == 0:
            print(f"Reconstructing chunk {i}/{len(coords_t)}...")
        
        batch = coords_t[i:i+chunk_size]
        preds = final_model(batch)  # latent (signal only)
        
        full_mean.append(preds.mean.cpu().numpy())
        full_std.append(preds.stddev.cpu().numpy())

full_mean_scaled = np.concatenate(full_mean)
full_std_scaled  = np.concatenate(full_std)

full_mean_final = scaler_y.inverse_transform(full_mean_scaled.reshape(-1, 1)).ravel()
full_std_final  = full_std_scaled * scaler_y.scale_[0]

gp_mean_grid = full_mean_final.reshape(nlat, nlon, ndays)
gp_std_grid  = full_std_final.reshape(nlat, nlon, ndays)

out_path = os.path.join(BASE_DIR, "MODIS_Final_3000IP_Matern_Reconstruction.mat")
print(f"Saving GP reconstruction to: {out_path}")

sio.savemat(out_path, {
    "gp_mean": gp_mean_grid,
    "gp_std":  gp_std_grid,
    "lats": lats,
    "lons": lons,
    "days": days
})

# =========================================================
# 12. TENSOR FACTORIZATION BASELINE
# =========================================================
print("\n========================================")
print("Running TENSOR FACTORIZATION Baseline...")
print("========================================")

tensor_filled = training_tensor.copy()
global_mean = training_tensor[training_tensor != 0].mean()
tensor_filled[training_tensor == 0] = global_mean

print(f"Data Loaded. Global Mean Init: {global_mean:.2f}")

rank = 10
print(f"Factorizing Tensor (Rank {rank})...")

weights, factors = parafac(tensor_filled, rank=rank, n_iter_max=100,
                           init='random', random_state=42)
tensor_reconstructed = tl.cp_to_tensor((weights, factors))

test_indices = np.where(test_tensor != 0)
y_true = test_tensor[test_indices]
y_pred = tensor_reconstructed[test_indices]

tf_rmse = np.sqrt(np.mean((y_pred - y_true)**2))
tf_mae  = np.mean(np.abs(y_pred - y_true))

ss_res = np.sum((y_true - y_pred)**2)
ss_tot = np.sum((y_true - y_true.mean())**2)
tf_r2  = 1 - ss_res / ss_tot

print("\n--- TENSOR FACTORIZATION RESULTS ---")
print(f"TF RMSE : {tf_rmse:.4f}")
print(f"TF MAE  : {tf_mae:.4f}")
print(f"TF R^2  : {tf_r2:.4f}")
print("------------------------------------")

# (Optional) Save TF reconstruction
tf_out_path = os.path.join(BASE_DIR, "MODIS_TF_Reconstruction.mat")
print(f"Saving TF reconstruction to: {tf_out_path}")
sio.savemat(tf_out_path, {"tf_reconstructed": tensor_reconstructed})

# =========================================================
# 13. MODEL INTERPRETATION
# =========================================================
print("\n--- MODEL INTERPRETATION ---")
lengthscales = final_model.covar_module.base_kernel.lengthscale.cpu().detach().numpy().ravel()
print(f"Latitude  : {lengthscales[0]:.4f}")
print(f"Longitude : {lengthscales[1]:.4f}")
print(f"Time      : {lengthscales[2]:.4f}")

