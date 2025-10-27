# DMoN–DPR

### 1. Setup

Set up a Conda environment using the provided `requirements.txt` file:

```bash
conda create --name dmon_dpr_env --file requirements.txt
conda activate dmon_dpr_env
```

---

### 2. Training DMoN–DPR

To train DMoN–DPR, run the following command with the appropriate hyperparameters:

```bash
python train_DMoN_DPR.py --dataset $name \
                         --num_layers 1 \
                         --hidden_channels 512 \
                         --num_clusters $num_clusters \
                         --epsilon_dpr $epsilon_val \
                         --dpr_weight_distance $dist_weight \
                         --dpr_weight_var $var_weight \
                         --dpr_weight_entropy $entropy_weight \
                         --seed $seed
```

#### Example:

```bash
python train_DMoN_DPR.py --dataset physics \
                         --num_layers 1 \
                         --hidden_channels 512 \
                         --num_clusters 5 \
                         --epsilon_dpr 10 \
                         --dpr_weight_distance 1 \
                         --dpr_weight_var 1 \
                         --dpr_weight_entropy 0.1 \
                         --seed 188 \
                         --plot True
```

To train DMoN, simply set the following hyperparameters to zero: dpr_weight_distance, dpr_weight_var, and dpr_weight_entropy

---

### Notes:
- The pipeline uses **1 layer** of `GCNConv` with **512 neurons** by default.
- Replace the placeholders with appropriate values:
  - `$name` → dataset name (e.g., `physics`)
  - `$num_clusters` → number of clusters
  - `$epsilon_val` → epsilon value for DPR
  - `$dist_weight`, `$var_weight`, `$entropy_weight` → weights for respective DPR components
  - `$seed` → random seed for reproducibility
- Add the flag `--plot True` at the end to visualize clustering results.
