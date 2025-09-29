.PHONY: venv install run-reactome run-go clean
PY=python3.9
VENV=.venv
venv:
	$(PY) -m venv $(VENV)
install: venv
	. $(VENV)/bin/activate && pip install -U pip && pip install -r requirements.txt

# Reactome hierarchy + GMT
run-reactome:
	. $(VENV)/bin/activate && python -m src.hier_binn_cli \
	  --expr data/GBM_expression.csv \
	  --cna  data/GBM_CNA_discrete.csv \
	  --maf  data/GBM_mutations_MAFlike.csv \
	  --labels data/labels_gold.csv \
	  --source reactome \
	  --reactome-gmt data/Reactome.gmt \
	  --reactome-edges data/Reactome_hierarchy.tsv \
	  --out data/PNET_SL_candidates.csv

# GO BP hierarchy + GMT
run-go:
	. $(VENV)/bin/activate && python -m src.hier_binn_cli \
	  --expr data/GBM_expression.csv \
	  --cna  data/GBM_CNA_discrete.csv \
	  --maf  data/GBM_mutations_MAFlike.csv \
	  --labels data/labels_gold.csv \
	  --source gobp \
	  --gobp-gmt data/c5.go.bp.symbols.gmt \
	  --go-obo data/go-basic.obo \
	  --out data/PNET_SL_candidates.csv

clean:
	rm -rf $(VENV) __pycache__ src/__pycache__
