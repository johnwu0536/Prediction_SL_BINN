# -*- coding: utf-8 -*-
import argparse, pandas as pd, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relations", required=True, help="ReactomePathwaysRelation.txt (parent_id\\tchild_id)")
    ap.add_argument("--pathways",  required=True, help="ReactomePathways.txt (id\\tname\\tspecies)")
    ap.add_argument("--species",   default="Homo sapiens", help="species filter, e.g. 'Homo sapiens'")
    ap.add_argument("--out",       required=True, help="output TSV: parent_name\\tchild_name")
    args = ap.parse_args()

    rel = pd.read_csv(args.relations, sep="\t", header=None, names=["parent_id","child_id"], dtype=str)
    pw  = pd.read_csv(args.pathways,  sep="\t", header=None, names=["id","name","species"], dtype=str)

    pw = pw[pw["species"] == args.species].copy()
    id2name = dict(zip(pw["id"], pw["name"]))

    # 映射 ID -> 名称；过滤掉缺名称的
    rel["parent_name"] = rel["parent_id"].map(id2name)
    rel["child_name"]  = rel["child_id"].map(id2name)
    rel = rel.dropna(subset=["parent_name","child_name"])

    # 去重并导出 name->name（与 GMT 术语命名保持一致）
    out = rel[["parent_name","child_name"]].drop_duplicates()
    out.to_csv(args.out, sep="\t", index=False, header=False)
    print(f"Saved: {args.out}  (rows={len(out)})")

if __name__ == "__main__":
    main()

