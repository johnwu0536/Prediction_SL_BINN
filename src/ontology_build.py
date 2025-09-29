# -*- coding: utf-8 -*-
from typing import Dict, List, Tuple, Set
import re

import numpy as np
import pandas as pd
import networkx as nx
import obonet


def read_gmt(path: str) -> Dict[str, Set[str]]:
    """
    Read a GMT file into a dict: term -> set(genes).
    Assumes tab-separated: <term>\t<url or desc>\t<gene1>\t<gene2>...
    """
    gs: Dict[str, Set[str]] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            term = parts[0]
            genes = [g.strip() for g in parts[2:] if g.strip()]
            if genes:
                gs[term] = set(genes)
    return gs


def build_reactome_hierarchy(
    reactome_gmt: str,
    reactome_edges_tsv: str,
    genes: List[str],
) -> Tuple[List[str], List[np.ndarray], List[List[str]]]:
    """
    Build a Reactome-based hierarchy and corresponding binary masks.

    Returns:
        levels:            names of levels (["GENE", "L1", "L2", ...])
        masks:             list of binary masks (as numpy arrays) for each edge layer
                           masks[k] has shape (n_k, n_{k+1}) mapping level k -> k+1
                           where level 0 is GENE, level 1 are leaf terms from GMT,
                           and higher levels are their ancestors.
        names_per_level:   list of node-name lists per level; names_per_level[0] == genes

    Notes:
        - We treat terms present in GMT (having overlap with the provided gene list)
          as leaf terms (level 1).
        - The TSV 'reactome_edges_tsv' must have two columns (parent[TAB]child).
        - Graph edges are assumed to be parent -> child.
        - For mask from level k (child) to level k+1 (parent), we set:
              M[i_child, j_parent] = 1  if parent -> child exists.
    """
    gene_set = set(genes)

    # Leaf terms from GMT that overlap the provided genes.
    term2genes_all = read_gmt(reactome_gmt)
    term_leaves = {t: (gset & gene_set) for t, gset in term2genes_all.items() if len(gset & gene_set) > 0}
    leaf_terms = sorted(term_leaves.keys())

    # Load parent->child edges
    edges = pd.read_csv(reactome_edges_tsv, sep="\t", header=None, names=["parent", "child"])
    G = nx.DiGraph()
    for _, r in edges.iterrows():
        p = str(r["parent"])
        c = str(r["child"])
        if p and c:
            G.add_edge(p, c)  # parent -> child

    # Keep only nodes that are leaf terms or their ancestors (upwards)
    keep_nodes: Set[str] = set(leaf_terms)
    for lt in leaf_terms:
        if lt in G:
            keep_nodes |= nx.ancestors(G, lt)
    H = G.subgraph(keep_nodes).copy()

    # Level 1 = leaf terms (in GMT)
    level_terms: List[List[str]] = [leaf_terms]

    # Build higher levels by repeatedly collecting parents of the current level
    current = set(leaf_terms)
    seen = set(current)
    while True:
        parents = set()
        for child in current:
            if child in H:
                parents |= set(H.predecessors(child))  # parents of child
        parents -= seen
        if not parents:
            break
        level_terms.append(sorted(list(parents)))
        seen |= parents
        current = parents

    # names per level (level 0 is GENE)
    names_per_level: List[List[str]] = [genes] + level_terms

    # ---- Build masks: level k -> level k+1 ----
    masks: List[np.ndarray] = []

    # gene (0) -> L1 by membership from GMT
    gene_index = {g: i for i, g in enumerate(genes)}
    L1 = names_per_level[1]
    L1_index = {t: j for j, t in enumerate(L1)}
    rows, cols = [], []
    for t, gset in term_leaves.items():
        j = L1_index.get(t)
        if j is None:
            continue
        for g in gset:
            i = gene_index.get(g)
            if i is not None:
                rows.append(i)
                cols.append(j)
    M01 = np.zeros((len(genes), len(L1)), dtype=np.float32)
    if rows:
        M01[rows, cols] = 1.0
    masks.append(M01)

    # For higher levels: child (src) -> parent (dst)
    # Because edges are parent -> child, we set M[src=child, dst=parent] = 1 when (parent -> child) exists.
    for k in range(1, len(names_per_level) - 1):
        src_nodes = names_per_level[k]      # child level
        dst_nodes = names_per_level[k + 1]  # parent level
        sidx = {n: i for i, n in enumerate(src_nodes)}
        didx = {n: j for j, n in enumerate(dst_nodes)}
        R, C = [], []
        for child in src_nodes:
            if child in H:
                for parent in H.predecessors(child):  # parent -> child exists
                    if parent in didx:
                        R.append(sidx[child])
                        C.append(didx[parent])
        Mk = np.zeros((len(src_nodes), len(dst_nodes)), dtype=np.float32)
        if R:
            Mk[R, C] = 1.0
        masks.append(Mk)

    levels = ["GENE"] + [f"L{k}" for k in range(1, len(names_per_level))]
    return levels, masks, names_per_level


def build_gobp_hierarchy(
    gmt_path: str,
    go_obo: str,
    genes: List[str],
) -> Tuple[List[str], List[np.ndarray], List[List[str]]]:
    """
    Build a GO BP-based hierarchy and corresponding binary masks.

    Returns:
        levels, masks, names_per_level (same conventions as build_reactome_hierarchy)

    Notes:
        - Leaves are GO terms that appear in GMT and overlap provided genes.
        - We read GO from OBO; use 'is_a' relations to define parent->child edges.
        - We try to match GMT terms to GO terms by GO:ID within the string, otherwise by exact name.
        - For masks between term levels we again set child->parent = 1 when (parent -> child) exists.
    """
    gene_set = set(genes)

    # GMT term -> genes
    term2genes_all = read_gmt(gmt_path)

    # Load GO OBO as a DiGraph (obonet uses edges parent -> child by default for is_a)
    G = obonet.read_obo(go_obo)

    # Build a mapping from GO name to GO id for fallback matching
    name_to_id: Dict[str, str] = {}
    for node, data in G.nodes(data=True):
        name = data.get("name")
        if name:
            name_to_id[name] = node

    # Map GMT terms to GO ids (prefer explicit GO:xxxxxxx in string)
    term_to_goid: Dict[str, str] = {}
    for t in term2genes_all.keys():
        m = re.search(r"GO:\d{7}", t)
        go_id = m.group(0) if m else None
        if (go_id is None) and (t in name_to_id):
            go_id = name_to_id[t]
        if go_id and go_id in G:
            term_to_goid[t] = go_id

    # Keep only leaves that overlap genes
    term_leaves: Dict[str, Set[str]] = {
        t: (term2genes_all[t] & gene_set) for t in term_to_goid.keys()
        if len(term2genes_all[t] & gene_set) > 0
    }
    leaf_terms = sorted(term_leaves.keys())
    leaf_ids = [term_to_goid[t] for t in leaf_terms]

    # Keep ancestors of leaf ids
    keep_ids: Set[str] = set(leaf_ids)
    for tid in leaf_ids:
        keep_ids |= nx.ancestors(G, tid)
    H = G.subgraph(keep_ids).copy()

    # Level 1 = leaf terms (store names as "GO:ID|Name" for uniqueness)
    def label(go_id: str) -> str:
        return f"{go_id}|{H.nodes[go_id].get('name', go_id)}"

    level_ids: List[List[str]] = [leaf_ids]
    seen_ids: Set[str] = set(leaf_ids)
    current = set(leaf_ids)
    while True:
        parents = set()
        for cid in current:
            parents |= set(H.predecessors(cid))  # parent -> child
        parents -= seen_ids
        if not parents:
            break
        level_ids.append(sorted(list(parents)))
        seen_ids |= parents
        current = parents

    # Build names_per_level
    names_per_level: List[List[str]] = [genes] + [[label(tid) for tid in L] for L in level_ids]

    # ---- Build masks ----
    masks: List[np.ndarray] = []

    # gene (0) -> L1 by membership (L1 order follows leaf_ids)
    gene_index = {g: i for i, g in enumerate(genes)}
    L1_labels = names_per_level[1]
    idpos = {tid: j for j, tid in enumerate(level_ids[0])}  # position of leaf id in level 1

    rows, cols = [], []
    for t, gset in term_leaves.items():
        tid = term_to_goid.get(t)
        if tid is None:
            continue
        j = idpos.get(tid)
        if j is None:
            continue
        for g in gset:
            i = gene_index.get(g)
            if i is not None:
                rows.append(i)
                cols.append(j)
    M01 = np.zeros((len(genes), len(L1_labels)), dtype=np.float32)
    if rows:
        M01[rows, cols] = 1.0
    masks.append(M01)

    # Lk -> Lk+1 (child -> parent)
    for k in range(1, len(names_per_level) - 1):
        src_ids = level_ids[k - 1]   # children ids
        dst_ids = level_ids[k]       # parent ids
        sidx = {tid: i for i, tid in enumerate(src_ids)}
        didx = {tid: j for j, tid in enumerate(dst_ids)}
        R, C = [], []
        for child in src_ids:
            for parent in H.predecessors(child):  # parent -> child exists
                if parent in didx:
                    R.append(sidx[child])
                    C.append(didx[parent])
        Mk = np.zeros((len(src_ids), len(dst_ids)), dtype=np.float32)
        if R:
            Mk[R, C] = 1.0
        masks.append(Mk)

    levels = ["GENE"] + [f"L{k}" for k in range(1, len(names_per_level))]
    return levels, masks, names_per_level

