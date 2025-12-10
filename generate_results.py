# -*- coding: utf-8 -*-
"""
CIVE 650 - Spatiotemporal Data Mining Course Project - Final Results Generator
Author: Ramin Ahmadi

Description: 
    Generates all figures and statistics for the final report.
    Loads pre-computed results for:
    1. Sparse GP (Matérn 3/2)
    2. Sparse GP (RBF) - optional file
    3. Tensor Factorization (CP Decomposition)
"""

import os
import sys
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from matplotlib.projections import PolarAxes
import mpl_toolkits.axisartist.floating_axes as floating_axes
import mpl_toolkits.axisartist.grid_finder as grid_finder
from scipy.stats import norm

# Set global font
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

# =========================================================
# 1. FILE PATHS (REPO-RELATIVE)
# =========================================================
BASE = os.path.dirname(os.path.abspath(__file__))

files = {
    "RAW":    "MODIS_Aug.mat",
    "RBF":    "MODIS_Final_RBF_Reconstruction.mat",            
    "MATERN": "MODIS_Final_3000IP_Matern_Reconstruction.mat", 
    "TF":     "MODIS_TF_Reconstruction.mat"
}

paths = {k: os.path.join(BASE_DIR, v) for k, v in files.items()}

print("=======================================================")
print("   CIVE 650: Spatiotemporal Data Mining Project")
print("   Final Evaluation")
print("=======================================================")

# Check required files (RAW, MATERN, TF). RBF is optional.
required_keys = ["RAW", "MATERN", "TF"]
missing = [paths[k] for k in required_keys if not os.path.exists(paths[k])]

if missing:
    print("[ERROR] The following required files are missing in the repo folder:")
    for m in missing:
        print(f" - {os.path.basename(m)}")
    sys.exit()

# Warn if RBF is missing (but continue)
if not os.path.exists(paths["RBF"]):
    print("[WARNING] RBF reconstruction file not found. RBF stats/point in Taylor diagram will be skipped.")
    has_rbf = False
else:
    has_rbf = True

# =========================================================
# 2. LOAD DATA
# =========================================================
print("[INFO] Loading Datasets...")

# RAW DATA
raw = sio.loadmat(paths["RAW"])
training_tensor = raw["training_tensor"].astype(float)
test_tensor     = raw["test_tensor"].astype(float)

raw_full = training_tensor + test_tensor
flat_true = test_tensor.ravel()
mask = flat_true != 0
y_test_raw = flat_true[mask]

nlat, nlon, ndays = training_tensor.shape
days = np.arange(1, ndays + 1)

# RBF GP (optional)
if has_rbf:
    rbf = sio.loadmat(paths["RBF"])
    gp_rbf = rbf["gp_mean"]
    rbf_pred = gp_rbf.ravel()[mask]
else:
    gp_rbf = None
    rbf_pred = None

# MATERN GP (Winner)
matern = sio.loadmat(paths["MATERN"])
gp_mean = matern["gp_mean"]
gp_std  = matern["gp_std"]
matern_pred = gp_mean.ravel()[mask]

# CP DECOMPOSITION
tf_file = sio.loadmat(paths["TF"])
if "tf_reconstructed" in tf_file:
    tensor_reconstructed = tf_file["tf_reconstructed"]
else:
    # Fallback if saved differently
    keys = [k for k in tf_file.keys() if not k.startswith("__")]
    key = max(keys, key=lambda k: tf_file[k].size)
    tensor_reconstructed = tf_file[key]

tf_pred = tensor_reconstructed.ravel()[mask]

print("[SUCCESS] All models loaded.")

# =========================================================
# 3. CALCULATE & PRINT STATISTICS
# =========================================================
def get_stats(ref, pred):
    rmse = np.sqrt(np.mean((ref - pred)**2))
    mae = np.mean(np.abs(ref - pred))
    
    ss_res = np.sum((ref - pred)**2)
    ss_tot = np.sum((ref - np.mean(ref))**2)
    r2 = 1 - ss_res / ss_tot
    
    std = np.std(pred)
    corr = np.corrcoef(ref, pred)[0, 1]
    crmse = np.sqrt(np.mean(((pred - pred.mean()) - (ref - ref.mean()))**2))
    
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "STD": std, "CORR": corr, "CRMSE": crmse}

stats_ref = (np.std(y_test_raw), 1.0, 0.0)
s_mat = get_stats(y_test_raw, matern_pred)
s_tf  = get_stats(y_test_raw, tf_pred)
s_rbf = get_stats(y_test_raw, rbf_pred) if has_rbf else None

print("\n" + "="*65)
print(f"{'MODEL':<25} | {'RMSE (K)':<10} | {'R²':<8} | {'MAE (K)':<8}")
print("-" * 65)
print(f"{'Tensor Factorization':<25} | {s_tf['RMSE']:<10.4f} | {s_tf['R2']:<8.4f} | {s_tf['MAE']:<8.4f}")
if has_rbf:
    print(f"{'Sparse GP (RBF)':<25} | {s_rbf['RMSE']:<10.4f} | {s_rbf['R2']:<8.4f} | {s_rbf['MAE']:<8.4f}")
print(f"{'Sparse GP (Matérn 3/2)':<25} | {s_mat['RMSE']:<10.4f} | {s_mat['R2']:<8.4f} | {s_mat['MAE']:<8.4f}")
print("="*65 + "\n")

# =========================================================
# 4. FIGURE GENERATION
# =========================================================

# ---------------------------------------------------------
# 4.1 TAYLOR DIAGRAM 
# ---------------------------------------------------------
print("[INFO] Generating Figure 1: Taylor Diagram...")

class TaylorDiagram(object):
    def __init__(self, refstd, fig=None, rect=111, label='_'):
        self.refstd = refstd
        tr = PolarAxes.PolarTransform()

        # Correlation labels
        rlocs = np.array([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1])
        tlocs = np.arccos(rlocs)
        gl1 = grid_finder.FixedLocator(tlocs)
        tf1 = grid_finder.DictFormatter(dict(zip(tlocs, map(str, rlocs))))

        self.smin = 0
        self.smax = 1.6 * self.refstd
        
        ghelper = floating_axes.GridHelperCurveLinear(
            tr, extremes=(0, np.pi/2, self.smin, self.smax),
            grid_locator1=gl1, tick_formatter1=tf1)

        if fig is None:
            fig = plt.figure()
        ax = floating_axes.FloatingSubplot(fig, rect, grid_helper=ghelper)
        fig.add_subplot(ax)

        ax.axis["top"].set_axis_direction("bottom")
        ax.axis["top"].toggle(ticklabels=True, label=True)
        ax.axis["top"].major_ticklabels.set_color("#8f0303")
        ax.axis["top"].major_ticklabels.set_axis_direction("top")
        ax.axis["top"].major_ticklabels.set_fontsize(15)
        ax.axis["top"].label.set_axis_direction("top")
        ax.axis["top"].label.set_text("Correlation Coefficient")
        ax.axis["top"].label.set_fontsize(17)
        ax.axis["top"].label.set_pad(15)
        ax.axis["top"].label.set_fontweight("bold")

        ax.axis["left"].set_axis_direction("bottom")
        ax.axis["left"].major_ticklabels.set_fontsize(15)
        ax.axis["left"].label.set_text("Standard Deviation")
        ax.axis["left"].label.set_fontsize(14)
        ax.axis["left"].label.set_fontweight("bold")

        ax.axis["right"].set_axis_direction("top")
        ax.axis["right"].toggle(ticklabels=True)
        ax.axis["right"].major_ticklabels.set_axis_direction("left")
        ax.axis["bottom"].set_visible(False)
        self._ax = ax
        self.ax = ax.get_aux_axes(tr)

        # Reference circle
        t = np.linspace(0, np.pi/2)
        r = np.zeros_like(t) + self.refstd
        self.ax.plot(t, r, 'k--', label='_', linewidth=2.5, alpha=0.9)

        # RMSE contours
        rs, ts = np.meshgrid(np.linspace(self.smin, self.smax),
                             np.linspace(0, np.pi/2))
        rms = np.sqrt(self.refstd**2 + rs**2 - 2*self.refstd*rs*np.cos(ts))
        CS = self.ax.contour(ts, rs, rms, colors='#280abf',
                             linestyles='--', linewidths=1, alpha=0.8)
        self.ax.clabel(CS, inline=1, fontsize=12, fmt='%.1f RMSE')

        # Reference star
        self.ax.plot([0], self.refstd, 'k*', ls='', ms=25,
                     label=label, zorder=10, markeredgecolor='white',
                     markeredgewidth=1)

    def add_sample(self, stddev, corrcoef, *args, **kwargs):
        l, = self.ax.plot(np.arccos(corrcoef), stddev, *args, **kwargs)
        return l

fig = plt.figure(figsize=(11, 11))
dia = TaylorDiagram(stats_ref[0], fig=fig, label='Observed Data')

# 1. Tensor Factorization
dia.add_sample(s_tf['STD'], s_tf['CORR'],
               marker='s', color='#3498db', ms=22, ls='',
               label='Tensor Factorization', alpha=0.9,
               markeredgecolor='black', zorder=3)

# 2. RBF GP (if available)
if has_rbf:
    dia.add_sample(s_rbf['STD'], s_rbf['CORR'],
                   marker='^', color='#e67e22', ms=22, ls='',
                   label='Sparse GP (RBF)', alpha=0.9,
                   markeredgecolor='black', zorder=4)

# 3. Matérn GP
dia.add_sample(s_mat['STD'], s_mat['CORR'],
               marker='o', color='#2ecc71', ms=22, ls='',
               label='Sparse GP (Matérn 3/2)', alpha=1.0,
               markeredgecolor='black', markeredgewidth=1.5, zorder=5)

dia.ax.grid(True, color='#0abf98', linestyle=':', linewidth=0.8, alpha=1)

legend = plt.legend(loc='upper right', bbox_to_anchor=(1.33, 1.11),
                    fontsize=16, frameon=True, ncol=2, shadow=True, borderpad=1)
legend.get_frame().set_facecolor('white')
plt.tight_layout()
plt.savefig('Taylor_Diagram.png', dpi=500)
plt.show()

# ---------------------------------------------------------
# 4.2 SPATIAL MAPS
# ---------------------------------------------------------
print("[INFO] Generating Spatial Maps...")

missing_counts = np.sum(training_tensor == 0, axis=(0, 1))
worst_day_idx = np.argmax(missing_counts)
best_day_idx  = np.argmin(missing_counts)
selected_days = [1, worst_day_idx + 1, best_day_idx + 1, 30]  # convert back to 1-based for titles
vmin, vmax = 280, 320

for d in selected_days:
    idx = d - 1
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    cmap = plt.cm.RdYlBu_r
    cmap.set_bad(color='gray')

    # 1. GP Mean
    im1 = axes[0, 0].imshow(gp_mean[:, :, idx], cmap=cmap, origin="lower",
                            vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f"GP Mean Prediction – Day {d}")
    plt.colorbar(im1, ax=axes[0, 0], label="Temp (K)")

    # 2. GP Std (dynamic scale)
    current_std = gp_std[:, :, idx]
    im2 = axes[0, 1].imshow(current_std, cmap="plasma", origin="lower",
                            vmin=current_std.min(), vmax=current_std.max())
    axes[0, 1].set_title(f"GP Uncertainty (Std Dev) – Day {d}")
    plt.colorbar(im2, ax=axes[0, 1], label="Std Dev (K)")

    # 3. Raw MODIS (masked)
    raw_day = raw_full[:, :, idx]
    raw_masked = np.ma.masked_where(raw_day == 0, raw_day)
    
    im3 = axes[1, 0].imshow(raw_masked, cmap=cmap, origin="lower",
                            vmin=vmin, vmax=vmax)
    axes[1, 0].set_title(f"Raw MODIS (Gray = Missing) – Day {d}")
    plt.colorbar(im3, ax=axes[1, 0], label="Temp (K)")

    # 4. Filled Map
    filled_day = raw_day.copy()
    mask_missing = (raw_day == 0)
    filled_day[mask_missing] = gp_mean[:, :, idx][mask_missing]
    
    im4 = axes[1, 1].imshow(filled_day, cmap=cmap, origin="lower",
                            vmin=vmin, vmax=vmax)
    axes[1, 1].set_title(f"Imputed Map (Filled) – Day {d}")
    plt.colorbar(im4, ax=axes[1, 1], label="Temp (K)")

    plt.suptitle(f"Spatial Reconstruction Analysis - Day {d}", fontsize=16)
    plt.tight_layout()
    plt.savefig(f'Spatial_Maps_Day_{d}.png', dpi=500)
    plt.show()

# Quick uncertainty sanity check (one day)
idx = 0
obs_mask     = raw_full[:, :, idx] != 0
missing_mask = raw_full[:, :, idx] == 0

obs_std_mean     = np.nanmean(gp_std[:, :, idx][obs_mask])
missing_std_mean = np.nanmean(gp_std[:, :, idx][missing_mask])

print("Mean std at observed pixels: ", obs_std_mean)
print("Mean std at missing pixels:  ", missing_std_mean)

# ---------------------------------------------------------
# 4.3 SCATTER PLOTS (TRAIN vs TEST, colored by uncertainty)
# ---------------------------------------------------------
def rmse(a, b): return np.sqrt(np.mean((a - b)**2))
def mae(a, b):  return np.mean(np.abs(a - b))

def crps(y_true, mu, sigma):
    sigma = np.maximum(sigma, 1e-6)
    z = (y_true - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))

train_mask = training_tensor.ravel() != 0
test_mask  = test_tensor.ravel() != 0

# Training Data
y_train_true = training_tensor.ravel()[train_mask]
y_train_pred = gp_mean.ravel()[train_mask]
std_train    = gp_std.ravel()[train_mask]

# Test Data
y_test_true  = test_tensor.ravel()[test_mask]
y_test_pred  = gp_mean.ravel()[test_mask]
std_test     = gp_std.ravel()[test_mask]

# Metrics
rmse_train = rmse(y_train_pred, y_train_true)
mae_train  = mae(y_train_pred, y_train_true)
r2_train   = r2_score(y_train_true, y_train_pred)
crps_train = np.mean(crps(y_train_true, y_train_pred, std_train))

rmse_test = rmse(y_test_pred, y_test_true)
mae_test  = mae(y_test_pred, y_test_true)
r2_test   = r2_score(y_test_true, y_test_pred)
crps_test = np.mean(crps(y_test_true, y_test_pred, std_test))

fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

# TRAIN
sc1 = axes[0].scatter(y_train_true, y_train_pred,
                      c=std_train, cmap='plasma',
                      s=40, alpha=0.5, edgecolors='none')

lims_tr = [min(y_train_true.min(), y_train_pred.min()),
           max(y_train_true.max(), y_train_pred.max())]
axes[0].plot(lims_tr, lims_tr, 'r--', linewidth=2)

axes[0].set_xlabel("True Temp (K)")
axes[0].set_ylabel("Predicted Temp (K)")
axes[0].set_title("Training Set Predictions")

axes[0].text(0.02, 0.98,
             f"RMSE = {rmse_train:.2f} K\nMAE = {mae_train:.2f} K\nR² = {r2_train:.3f}\nCRPS = {crps_train:.3f}",
             transform=axes[0].transAxes, fontsize=13, verticalalignment='top',
             bbox=dict(facecolor='white', alpha=0.7))
axes[0].grid(alpha=0.3)

cbar1 = fig.colorbar(sc1, ax=axes[0])
cbar1.set_label("Uncertainty (Std Dev K)", rotation=90, labelpad=15)

# TEST
sc2 = axes[1].scatter(y_test_true, y_test_pred,
                      c=std_test, cmap='plasma',
                      s=40, alpha=0.5, edgecolors='none')

lims_te = [min(y_test_true.min(), y_test_pred.min()),
           max(y_test_true.max(), y_test_pred.max())]
axes[1].plot(lims_te, lims_te, 'r--', linewidth=2)

axes[1].set_xlabel("True Temp (K)")
axes[1].set_ylabel("Predicted Temp (K)")
axes[1].set_title("Test Set Predictions")

axes[1].text(0.02, 0.98,
             f"RMSE = {rmse_test:.2f} K\nMAE = {mae_test:.2f} K\nR² = {r2_test:.3f}\nCRPS = {crps_test:.3f}",
             transform=axes[1].transAxes, fontsize=13, verticalalignment='top',
             bbox=dict(facecolor='white', alpha=0.7))
axes[1].grid(alpha=0.3)

cbar2 = fig.colorbar(sc2, ax=axes[1])
cbar2.set_label("Uncertainty (Std Dev K)", rotation=90, labelpad=15)

plt.tight_layout()
plt.savefig("Scatter_Uncertainty.png", dpi=500)
plt.show()

# ---------------------------------------------------------
# 4.4 RESIDUAL HISTOGRAM
# ---------------------------------------------------------
print("[INFO] Generating Figure: Residual Histogram...")
residuals = y_test_pred - y_test_true

plt.figure(figsize=(7, 5))
plt.hist(residuals, bins=60, alpha=0.75, color="steelblue")
plt.axvline(0, color="k", linestyle="--")
plt.xlabel("Prediction Error (K)")
plt.ylabel("Frequency")
plt.title("Residual Distribution (Test Set)")
plt.grid(True)
plt.tight_layout()
plt.savefig('Residual_Histograms.png', dpi=500)
plt.show()

# ---------------------------------------------------------
# 4.5 MEAN ERROR MAP
# ---------------------------------------------------------
print("[INFO] Generating Figure: Mean Error Map...")
error_grid = np.zeros_like(gp_mean)
mask_valid = (raw_full != 0)
error_grid[mask_valid] = gp_mean[mask_valid] - raw_full[mask_valid]
mean_error_map = np.nanmean(error_grid, axis=2)

plt.figure(figsize=(7, 5))
plt.imshow(mean_error_map, cmap="bwr", vmin=-10, vmax=10, origin="lower")
plt.colorbar(label="Mean Error (K)")
plt.title("Mean Error Map (GP - MODIS)")
plt.tight_layout()
plt.savefig('Mean_Error_Map.png', dpi=500)
plt.show()

# ---------------------------------------------------------
# 4.6 UNCERTAINTY HISTOGRAM
# ---------------------------------------------------------
print("[INFO] Generating Figure: Uncertainty Histogram...")
missing_mask = (training_tensor == 0)
unc_missing = gp_std[missing_mask]
mean_unc = np.mean(unc_missing)
median_unc = np.median(unc_missing)

plt.figure(figsize=(8, 5))
plt.hist(unc_missing, bins=50, color='purple', alpha=0.6,
         edgecolor='black', label='Uncertainty Distribution')
plt.axvline(mean_unc, color='red', linestyle='dashed', linewidth=2.5,
            label=f'Mean: {mean_unc:.2f} K')
plt.axvline(median_unc, color='blue', linestyle='dashed', linewidth=2.5,
            label=f'Median: {median_unc:.2f} K')
plt.title("How Uncertain are the Imputed Values?")
plt.xlabel("Predictive Standard Deviation (K)")
plt.ylabel("Count of Missing Pixels")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('Uncertainty_Histograms.png', dpi=500)
plt.show()

print("\n[DONE] All figures generated successfully.")
