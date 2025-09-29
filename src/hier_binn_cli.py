# -*- coding: utf-8 -*-
import os
import argparse
import random
import numpy as np
import pandas as pd
from itertools import combinations
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .ontology_build import build_reactome_hierarchy, build_gobp_hierarchy
from .binn_hier import PNetHier

SEED = 17
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def parse_args():
    ap = argparse.ArgumentParser(
        description="Hierarchical P-NET/BINN with per-layer heads (Reactome/GO)"
    )
    # data
    ap.add_argument("--expr", required=True)
    ap.add_argument("--cna", required=True)
    ap.add_argument("--maf", required=True)
    ap.add_argument("--labels", required=True, help="CSV g1,g2,label (HGNC symbols)")
    # hierarchy
    ap.add_argument("--source", choices=["reactome", "gobp"], required=True)
    ap.add_argument("--reactome-gmt", default=None)
    ap.add_argument("--reactome-edges", default=None, help="TSV: parent\\tchild")
    ap.add_argument("--gobp-gmt", default=None)
    ap.add_argument("--go-obo", default=None)
    # model/training
    ap.add_argument("--max-genes", type=int, default=1500)
    ap.add_argument("--max-pairs", type=int, default=200000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--neg-sampling", choices=["none", "auto"], default="auto")
    ap.add_argument("--neg-pos-ratio", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main():
    args = parse_args()

    # Load omics (align samples & genes)
    df_expr = pd.read_csv(args.expr).set_index("Gene").T
    df_cna = pd.read_csv(args.cna).set_index("Gene").T
    maf = pd.read_csv(args.maf, low_memory=False)
    assert {"SYMBOL", "group_name"}.issubset(maf.columns)
    mut = (
        maf.assign(present=1)
        .pivot_table(
            index="group_name",
            columns="SYMBOL",
            values="present",
            aggfunc="sum",
            fill_value=0,
        )
        .gt(0)
        .astype(int)
    )

    samples = list(set(df_expr.index) & set(df_cna.index) & set(mut.index))
    df_expr = df_expr.loc[samples]
    df_cna = df_cna.loc[samples]
    mut = mut.loc[samples]

    genes_all = sorted(
        set(df_expr.columns) & set(df_cna.columns) & set(mut.columns)
    )
    df_expr = df_expr[genes_all]
    df_cna = df_cna[genes_all]
    mut = mut[genes_all]

    # Subsample genes for pair building (hierarchy will be built on the subsampled set)
    genes = genes_all
    if len(genes) > args.max_genes:
        genes = random.sample(genes, args.max_genes)
    df_expr = df_expr[genes]
    df_cna = df_cna[genes]
    mut = mut[genes]

    # Build hierarchy & masks from chosen source
    if args.source == "reactome":
        assert (
            args.reactome_gmt and args.reactome_edges
        ), "Reactome requires --reactome-gmt and --reactome-edges"
        levels, masks_np, names_per_level = build_reactome_hierarchy(
            args.reactome_gmt, args.reactome_edges, genes
        )
    else:
        assert (
            args.gobp_gmt and args.go_obo
        ), "GO BP requires --gobp-gmt and --go-obo"
        levels, masks_np, names_per_level = build_gobp_hierarchy(
            args.gobp_gmt, args.go_obo, genes
        )

    # Convert masks to tensors
    masks = [torch.tensor(M, dtype=torch.float32) for M in masks_np]

    # Build pair universe (limited)
    G = len(genes)
    idx = list(range(G))
    pairs = list(combinations(idx, 2))
    if len(pairs) > args.max_pairs:
        pairs = random.sample(pairs, args.max_pairs)

    # Pair-level engineered features (expr corr, CNA co-occurrence, mutation rates, etc.)
    expr_vals = df_expr.values.T
    cna_vals = df_cna.values.T
    mut_mat = mut.values.T

    X_pairs = []
    pair_idx = []
    for i, j in tqdm(pairs, desc="Pairs"):
        xi = expr_vals[i]
        xj = expr_vals[j]
        ei, ej = xi.mean(), xj.mean()
        vi, vj = xi.var(), xj.var()
        xi_n = (xi - ei)
        xj_n = (xj - ej)
        r = float(
            (xi_n @ xj_n)
            / (np.linalg.norm(xi_n) * np.linalg.norm(xj_n) + 1e-8)
        )
        cna_i = cna_vals[i]
        cna_j = cna_vals[j]
        amp_both = int(((cna_i >= 1) & (cna_j >= 1)).sum())
        del_both = int(((cna_i <= -1) & (cna_j <= -1)).sum())
        mi = mut_mat[i]
        mj = mut_mat[j]
        mut_rate_i = mi.mean()
        mut_rate_j = mj.mean()

        X_pairs.append(
            [r, amp_both, del_both, ei, ej, vi, vj, mut_rate_i, mut_rate_j]
        )
        pair_idx.append((i, j))
    X_pairs = np.asarray(X_pairs, dtype=np.float32)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_pairs)

    # Pair gene one-hots for hierarchical P-NET input
    onehots = np.zeros((len(pair_idx), G), dtype=np.float32)
    for k, (i, j) in enumerate(pair_idx):
        onehots[k, i] = 1.0
        onehots[k, j] = 1.0

    # ----------------------- Load labels with robust fallbacks -----------------------
    lab = pd.read_csv(args.labels)
    assert {"g1", "g2", "label"}.issubset(lab.columns)
    lab["a"] = lab[["g1", "g2"]].min(axis=1)
    lab["b"] = lab[["g1", "g2"]].max(axis=1)
    lab = lab[["a", "b", "label"]]

    # overlap with current genes
    lab_in = lab[lab["a"].isin(genes) & lab["b"].isin(genes)].copy()
    ymap = {(row.a, row.b): int(row.label) for _, row in lab_in.iterrows()}
    has_pos = any(v == 1 for v in ymap.values())
    has_neg = any(v == 0 for v in ymap.values())

    keep = [False] * len(pair_idx)
    y = [0.0] * len(pair_idx)
    if has_neg:
        # if labels include negatives, keep only labeled pairs
        for k, (i, j) in enumerate(pair_idx):
            a = min(genes[i], genes[j])
            b = max(genes[i], genes[j])
            if (a, b) in ymap:
                keep[k] = True
                y[k] = ymap[(a, b)]
    else:
        # positives only: keep positives and auto-sample negatives
        pos_set = {k for k, v in ymap.items() if v == 1}
        for k, (i, j) in enumerate(pair_idx):
            a = min(genes[i], genes[j])
            b = max(genes[i], genes[j])
            if (a, b) in pos_set:
                keep[k] = True
                y[k] = 1.0
        if args.neg_sampling == "auto":
            n_pos = int(sum(y))
            n_neg = int(args.neg_pos_ratio * max(1, n_pos))
            cand = [k for k, flag in enumerate(keep) if not flag]
            random.shuffle(cand)
            cand = cand[:n_neg]
            for k in cand:
                keep[k] = True
                y[k] = 0.0

    keep = np.array(keep, dtype=bool)
    y = np.array(y, dtype=np.float32)

    # ---------- robust downgrade: if no samples or no positives ----------
    n_kept = int(keep.sum())
    n_pos = int(y[keep].sum()) if n_kept > 0 else 0

    if n_kept == 0 or n_pos == 0:
        print("[FALLBACK] Not enough labeled samples or positives; applying robust fallback.")
        # Try positives-only + auto negatives regardless of has_neg
        pos_pairs = {k for k, v in ymap.items() if v == 1}
        keep = [False] * len(pair_idx)
        y = [0.0] * len(pair_idx)
        for k, (i, j) in enumerate(pair_idx):
            a = min(genes[i], genes[j])
            b = max(genes[i], genes[j])
            if (a, b) in pos_pairs:
                keep[k] = True
                y[k] = 1.0

        if sum(y) == 0:
            # ultimate fallback: mutual exclusivity pseudo labels
            print("[FALLBACK] No overlapping labeled positives. Falling back to mutual-exclusivity heuristic labels.")
            from scipy.stats import fisher_exact

            def fisher_me(a, b, c, d):
                try:
                    return fisher_exact([[a, b], [c, d]], alternative="less")[1]
                except Exception:
                    return 1.0

            mut_mat = mut.values.T
            N = mut_mat.shape[1]
            pvals = []
            events = []
            for (i, j) in pair_idx:
                mi = mut_mat[i]
                mj = mut_mat[j]
                a = int(((mi == 1) & (mj == 1)).sum())
                b = int(((mi == 1) & (mj == 0)).sum())
                c = int(((mi == 0) & (mj == 1)).sum())
                d = int(N - (a + b + c))
                p = fisher_me(a, b, c, d)
                ev = (a + b + c)
                pvals.append(p)
                events.append(ev)
            pvals = np.array(pvals)
            events = np.array(events)

            thr_list = [0.01, 0.02, 0.05, 0.1]
            ev_list = [3, 2, 1]

            def make_binary(pvals, events, thr_list, ev_list, total):
                for pth in thr_list:
                    for ev in ev_list:
                        yb = ((pvals < pth) & (events >= ev)).astype(np.float32)
                        if yb.sum() >= max(50, total // 50):
                            return yb
                order = np.argsort(pvals)
                yb = np.zeros_like(pvals, dtype=np.float32)
                K = max(50, total // 100)
                yb[order[:K]] = 1.0
                return yb

            y = make_binary(pvals, events, thr_list, ev_list, len(pair_idx))
            keep = np.ones(len(pair_idx), dtype=bool)

        else:
            if args.neg_sampling == "auto":
                n_pos = int(sum(y))
                n_neg = int(args.neg_pos_ratio * max(1, n_pos))
                cand = [k for k, flag in enumerate(keep) if not flag]
                random.shuffle(cand)
                cand = cand[:n_neg]
                for k in cand:
                    keep[k] = True
                    y[k] = 0.0

        y = np.asarray(y, dtype=np.float32)
        keep = np.asarray(keep, dtype=bool)

    # final dataset
    Xs = X_scaled[keep]
    GH = onehots[keep]
    y = y[keep]

    # ----------------------- Model: hierarchical P-NET + pair head (logits) -----------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks_t = [m.to(device) for m in masks]
    core = PNetHier(masks_t, head_hidden=64).to(device)

    class Wrapper(nn.Module):
        def __init__(self, core_model, pair_dim: int):
            super().__init__()
            self.core = core_model
            self.pair = nn.Sequential(
                nn.Linear(pair_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 32),
                nn.Tanh(),
            )
            # raw logits (no Sigmoid here)
            self.head = nn.Linear(32 + 1, 1)

        def forward(self, gene_onehot, x_pair):
            pnet_score = self.core(gene_onehot)  # (B,) already in [0,1] from per-layer heads
            z = self.pair(x_pair)
            logits = self.head(torch.cat([z, pnet_score.unsqueeze(1)], dim=1)).squeeze(1)
            return logits

    wrapper = Wrapper(core, pair_dim=Xs.shape[1]).to(device)

    # Loss: BCEWithLogits + pos_weight
    pos_weight = torch.tensor([args.pos_weight], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(wrapper.parameters(), lr=1e-3, weight_decay=1e-5)

    # Train/val split
    Xtr, Xte, GHtr, GHte, ytr, yte = train_test_split(
        Xs,
        GH,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y if (y.sum() > 0 and (len(y) - y.sum()) > 0) else None,
    )

    tr = DataLoader(
        TensorDataset(torch.tensor(GHtr), torch.tensor(Xtr), torch.tensor(ytr)),
        batch_size=args.batch,
        shuffle=True,
    )
    te = DataLoader(
        TensorDataset(torch.tensor(GHte), torch.tensor(Xte), torch.tensor(yte)),
        batch_size=max(args.batch, 1024),
        shuffle=False,
    )

    best = 0.0
    for ep in range(args.epochs):
        wrapper.train()
        tot = 0.0
        for g, x, yb in tr:
            g = g.to(device)
            x = x.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = wrapper(g, x)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tot += loss.item() * g.size(0)

        # eval
        wrapper.eval()
        ys = []
        ps = []
        with torch.no_grad():
            for g, x, yb in te:
                g = g.to(device)
                x = x.to(device)
                yb = yb.to(device)
                logits = wrapper(g, x)
                prob = torch.sigmoid(logits)  # to probabilities
                ys.append(yb.cpu().numpy())
                ps.append(prob.cpu().numpy())
        ys = np.concatenate(ys)
        ps = np.concatenate(ps)
        try:
            auc = roc_auc_score(ys, ps)
            ap = average_precision_score(ys, ps)
        except Exception:
            auc = float("nan")
            ap = float("nan")

        metric = ap if not np.isnan(ap) else (auc if not np.isnan(auc) else 0.0)
        if metric > best:
            best = metric
            torch.save(
                wrapper.state_dict(),
                os.path.join(os.path.dirname(args.out), "pnet_hier.pt"),
            )
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"Epoch {ep:02d} AUC={auc:.3f} AP={ap:.3f}")

    # score and export
    wrapper.eval()
    with torch.no_grad():
        G_all = torch.tensor(GH, dtype=torch.float32).to(device)
        X_all = torch.tensor(Xs, dtype=torch.float32).to(device)
        logits = wrapper(G_all, X_all)
        scores = torch.sigmoid(logits).cpu().numpy()

    kept = np.array(pair_idx)[keep]
    out = pd.DataFrame(
        {
            "g1": [genes[i] for i, _ in kept],
            "g2": [genes[j] for _, j in kept],
            "score": scores,
            "label": y,
        }
    ).sort_values("score", ascending=False)

    os.makedirs(os.path.dirname(args.out), exist_ok=True
    )
    out.to_csv(args.out, index=False)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()

