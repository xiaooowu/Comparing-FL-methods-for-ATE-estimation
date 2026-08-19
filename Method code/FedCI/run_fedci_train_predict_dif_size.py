import torch
import pandas as pd
import numpy as np
from model import FederatedCausalNet
from model_utils import stats_data
from model_train import train_model

# Custom dataset loader from CSV




class MyDataset:
    def __init__(self, csv_path, site_sizes, split_ratios=0.7, test_ratios=0.0):
        self.data = pd.read_csv(csv_path)

        # Accept either a scalar (broadcast to all sites) or a list per site
        self.site_sizes = list(site_sizes)
        K = len(self.site_sizes)

        def _broadcast(x, K):
            if isinstance(x, (float, int)):
                return [float(x)] * K
            assert len(
                x) == K, "Length of split/test ratios must match number of sites"
            return [float(v) for v in x]

        self.split_ratios = _broadcast(split_ratios, K)   # train %
        self.test_ratios = _broadcast(test_ratios,  K)   # test % (keep 0.0)

        self.n_replicates = 1
        self.contfeats = list(range(0, 5))  # X1–X5
        self.binfeats = []

    def get_train_valid_test_combined(self, m_sources):
        for _ in range(self.n_replicates):
            df = self.data.copy().sort_values("Site").reset_index(drop=True)

            x = df[['X1', 'X2', 'X3', 'X4', 'X5']].values
            t = df['A'].values[:, np.newaxis]
            y = df['Y'].values[:, np.newaxis]
            tau = df['tau'].values[:, np.newaxis]
            y_cf = y - tau * (2 * t - 1)
            mu_0 = y - t * tau
            mu_1 = y + (1 - t) * tau

            itr, ite, iva = [], [], []
            cursor = 0
            for i in range(m_sources):
                n_total = int(self.site_sizes[i])
                n_tr = int(np.floor(n_total * self.split_ratios[i]))
                n_te = int(np.floor(n_total * self.test_ratios[i]))
                n_val = n_total - n_tr - n_te
                # guard rails
                n_tr = max(n_tr, 1) if n_total >= 1 else 0
                n_val = max(n_val, 0)

                itr += list(range(cursor, cursor + n_tr))
                ite += list(range(cursor + n_tr, cursor + n_tr + n_te))
                iva += list(range(cursor + n_tr + n_te,
                            cursor + n_tr + n_te + n_val))
                cursor += n_total

            train = (x[itr], t[itr], y[itr]), (y_cf[itr], mu_0[itr], mu_1[itr])
            valid = (x[iva], t[iva], y[iva]), (y_cf[iva], mu_0[iva], mu_1[iva])
            test = None if len(ite) == 0 else (
                (x[ite], t[ite], y[ite]), (y_cf[ite], mu_0[ite], mu_1[ite]))
            yield train, valid, test, self.contfeats, self.binfeats



def train_and_predict_site(csv_path, site_sizes, split_ratios=0.7, test_ratios=0.0, predict_site=1):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # K = len(site_sizes)

    # --- NEW: normalize inputs from reticulate to plain Python types ---
    # site_sizes → list[int]
    site_sizes_py = np.array(site_sizes, dtype=int).reshape(-1).tolist()

    # split_ratios → list[float] (broadcast if scalar)
    if isinstance(split_ratios, (float, int)):
        split_ratios_py = [float(split_ratios)] * len(site_sizes_py)
    else:
        split_ratios_py = np.array(
            split_ratios, dtype=float).reshape(-1).tolist()

    # test_ratios → list[float] (broadcast if scalar)
    if isinstance(test_ratios, (float, int)):
        test_ratios_py = [float(test_ratios)] * len(site_sizes_py)
    else:
        test_ratios_py = np.array(
            test_ratios, dtype=float).reshape(-1).tolist()

    predict_site = int(predict_site)
    K = len(site_sizes_py)
    # --- end NEW ---

    dataset = MyDataset(csv_path, site_sizes=site_sizes,
                        split_ratios=split_ratios, test_ratios=test_ratios)
    (train, valid, test, contfeats, binfeats) = list(
        dataset.get_train_valid_test_combined(K))[0]

    # unpack training tensors (NumPy)
    w = train[0][1].reshape(-1)
    y = train[0][2].reshape(-1)
    y_cf = train[1][0].reshape(-1)
    x = train[0][0]
    X = torch.from_numpy(x).float().to(device)
    W = torch.from_numpy(w.reshape(-1, 1)).float().to(device)
    Yobs = torch.from_numpy(y.reshape(-1, 1)).float().to(device)

    # Build train_idx_by_site from per-site train sizes (prefix sums over TRAIN rows only)
    # First recompute per-site train sizes from ratios to be explicit:
    train_sizes = [int(np.floor(int(site_sizes[i]) * (split_ratios if isinstance(split_ratios, (float, int)) else split_ratios[i])))
                   for i in range(K)]
    train_idx_by_site, start = [], 0
    for sz in train_sizes:
        train_idx_by_site.append(np.arange(start, start + sz))
        start += sz

    # Train
    model_server, model_sources = train_model(
        Yobs=Yobs, X=X, W=W,
        Yobste=None, Xte=None, Wte=None,
        y=y, y_cf=y_cf, x=x, w=w,
        yte=None, y_cfte=None, xte=None, wte=None,
        train_idx_by_site=train_idx_by_site,
        test_idx_by_site=None,
        dim_h=200, n_iterations=1000, learning_rate=1e-3,
        display_per_iter=50, inter_dependency=True,
        bin_feats_4moments=True, cont_feats=contfeats, bin_feats=binfeats
    )

    # ATE on the FULL site (train+val+test) slice for predict_site
    df_full = dataset.data.copy().sort_values("Site").reset_index(drop=True)
    # compute start offset within the full, site-sorted df
    start_full = sum(int(s) for s in site_sizes[:predict_site-1])
    n_this = int(site_sizes[predict_site-1])
    idx_full = range(start_full, start_full + n_this)

    X_full = torch.from_numpy(
        df_full.loc[idx_full, ['X1', 'X2', 'X3', 'X4', 'X5']].values).float().to(device)
    W_full = torch.from_numpy(
        df_full.loc[idx_full, 'A'].values.reshape(-1, 1)).float().to(device)
    Y_full = torch.from_numpy(
        df_full.loc[idx_full, 'Y'].values.reshape(-1, 1)).float().to(device)

    ate_mean, ate_var, _, _ = model_server.predictATE(
        Yobs=Y_full, X=X_full, W=W_full, idx_source=predict_site-1)
    # return float(ate_mean), float(ate_var)

    # ============================================================
    # >>> NEW: Compute confidence interval using model.sampleATE
    # ============================================================
    # This is the change requested
    with torch.no_grad():
        ate_samples = model_server.sampleATE(
            Yobs=Y_full, X=X_full, W=W_full,
            idx_source=predict_site - 1,
            n_samples=200              # You can increase to 2000 for smoother CI
        ).cpu().numpy()

    ate_ci_low = np.percentile(ate_samples, 2.5)
    ate_ci_high = np.percentile(ate_samples, 97.5)

    # Return everything: point estimate, variance, 95% CI
    return {
        "ate_mean": float(ate_mean),
        "ate_var": float(ate_var),
        "ate_ci_low": float(ate_ci_low),
        "ate_ci_high": float(ate_ci_high)
    }

