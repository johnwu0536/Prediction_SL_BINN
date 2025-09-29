# BINN_HIER_PNET 🔬
[![Python](https://img.shields.io/badge/python-3.9-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/pytorch-%3E=1.9-red.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

> Biologically Informed Neural Network (BINN / P-NET) for **Synthetic Lethality Prediction**  
> Implementation inspired by *Elmarakeby et al., Nature 2021* and extended to SL tasks.

---

## 📖 Overview
This repository provides a **hierarchical P-NET (BINN)** implementation that integrates **omics data (expression, CNA, mutation)** with **biological pathway hierarchy** (Reactome or GO).  
It predicts **synthetic lethal (SL) gene pairs** with interpretable, biologically informed deep learning.

Key features:
- 🧬 **Biologically informed architecture**: Gene → Pathway → Higher-level → Root  
- 🗂️ Supports **Reactome** or **GO Biological Process** hierarchies  
- ⚖️ Handles class imbalance with `pos_weight` and negative sampling  
- 🛠️ Fallback strategies: mutual-exclusivity heuristic if no gold labels overlap  
- 💾 Outputs ranked SL candidates in CSV format

---

## 📦 Installation

```bash
git clone https://github.com/<your-username>/BINN_HIER_PNET.git
cd BINN_HIER_PNET
make install
```

This will create a local `.venv` with all required dependencies (PyTorch, pandas, scikit-learn, networkx, obonet, tqdm).

---

## 📊 Data Preparation

You need the following files under `data/`:

| File | Description |
|------|-------------|
| `GBM_expression.csv` | Expression matrix (`Gene` column + samples) |
| `GBM_CNA_discrete.csv` | CNA matrix (same format) |
| `GBM_mutations_MAFlike.csv` | Mutation table (`SYMBOL`, `group_name` columns) |
| `labels_gold.csv` | Gold-standard SL pairs (`g1,g2,label`) |
| `Reactome.gmt` | Gene sets from Reactome |
| `ReactomePathways.txt` & `ReactomePathwaysRelation.txt` | Pathway names + relations (download from [Reactome FTP](https://reactome.org/download/current/)) |
| `Reactome_hierarchy.tsv` | Converted parent-child hierarchy (see below) |

Generate the hierarchy TSV:
```bash
python tools/reactome_edges_to_names.py   --relations data/ReactomePathwaysRelation.txt   --pathways  data/ReactomePathways.txt   --species   "Homo sapiens"   --out       data/Reactome_hierarchy.tsv
```

Alternatively, use GO BP:
- `c5.go.bp.symbols.gmt`
- `go-basic.obo`

---

## 🚀 Usage

### Reactome example
```bash
. .venv/bin/activate
python -m src.hier_binn_cli   --expr data/GBM_expression.csv   --cna  data/GBM_CNA_discrete.csv   --maf  data/GBM_mutations_MAFlike.csv   --labels data/labels_gold.csv   --source reactome   --reactome-gmt   data/Reactome.gmt   --reactome-edges data/Reactome_hierarchy.tsv   --max-genes 100000   --max-pairs 400000   --neg-sampling auto   --neg-pos-ratio 3.0   --pos-weight 4.0   --epochs 20   --batch 256   --out data/PNET_SL_candidates.csv
```

### GO example
```bash
python -m src.hier_binn_cli   --expr data/GBM_expression.csv   --cna  data/GBM_CNA_discrete.csv   --maf  data/GBM_mutations_MAFlike.csv   --labels data/labels_gold.csv   --source gobp   --gobp-gmt data/c5.go.bp.symbols.gmt   --go-obo   data/go-basic.obo   --out data/PNET_SL_candidates.csv
```

---

## 📂 Output

The pipeline generates `PNET_SL_candidates.csv`:

| g1   | g2    | score | label |
|------|-------|-------|-------|
| TP53 | HDAC3 | 0.912 | 1 |
| PTEN | PSMA1 | 0.873 | 1 |
| …    | …     | …     | … |

- **score**: predicted SL probability  
- **label**: from gold-standard labels; if none overlapped, fallback pseudo-labels are used  

---

## ⚠️ Troubleshooting

- **Fallback messages**:
  ```
  [FALLBACK] Not enough labeled samples or positives; applying robust fallback.
  [FALLBACK] No overlapping labeled positives. Falling back to mutual-exclusivity heuristic labels.
  ```
  → Your `labels_gold.csv` gene pairs do not overlap with current genes.  
  Fixes:
  1. Make sure symbols are **HGNC official (uppercase)**.  
  2. Increase `--max-genes` to avoid sampling out label genes.  
  3. Pre-filter expression/CNA/mutation matrices to ensure label genes are present.  

- **Imbalance**: Use `--neg-sampling auto` and tune `--pos-weight` to balance.

---

## 📚 Citation

If you use this code, please cite:

- Elmarakeby et al., *Nature* 2021.  
  *Biologically informed deep neural network for prostate cancer discovery*  
- This repo: Implementation of hierarchical BINN/P-NET extended for SL prediction.

---

## 📜 License
MIT License. See [LICENSE](LICENSE).
