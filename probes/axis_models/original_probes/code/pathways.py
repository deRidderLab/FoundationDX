"""Pinned Reactome and KEGG annotations scored separately with shared neighbors."""
import numpy as np
from .common import ROOT, REPO, DATA, config, read_json, sha256, digest, atomic_json, atomic_npz


def prepare_pathways():
    cfg = config()['probe']; genes = (DATA/'gene_names.txt').read_text().splitlines()
    lookup = {g.upper():i for i,g in enumerate(genes)}
    if len(lookup) != len(genes):
        raise ValueError('Ambiguous case-insensitive canonical gene symbols')
    original = REPO/'fdx_attention_study/biology/prepared'
    reactome = np.load(original/'programs.npz')['reactome']
    names = read_json(original/'programs.json')['collections']['reactome']['names']
    if reactome.shape != (835, len(genes)) or len(names) != 835:
        raise ValueError('Pinned Reactome collection changed')
    kegg_file = REPO/cfg['kegg_source']; kegg=[]; seen=set(); omitted=[]
    for line in kegg_file.read_text().splitlines():
        parts=line.split('\t')
        members=tuple(sorted({lookup[g.upper()] for g in parts[2:] if g.upper() in lookup}))
        if not cfg['pathway_min_genes'] <= len(members) <= cfg['pathway_max_genes']:
            omitted.append({'pathway':parts[0], 'mapped_genes':len(members), 'reason':'size'})
            continue
        if members in seen:
            omitted.append({'pathway':parts[0], 'mapped_genes':len(members), 'reason':'duplicate mapped set'})
            continue
        seen.add(members); kegg.append((parts[0],members))
    km=np.zeros((len(kegg),len(genes)),dtype=np.uint8)
    for i,(_,members) in enumerate(kegg):km[i,list(members)]=1
    if len(kegg)!=267:
        raise ValueError('Registered KEGG eligibility count changed')
    membership=np.concatenate([reactome,km])
    collections=np.array(['Reactome']*len(reactome)+['KEGG']*len(kegg))
    names=list(names)+[n for n,_ in kegg]
    sources={str(original/'programs.npz'):sha256(original/'programs.npz'),
             str(original/'programs.json'):sha256(original/'programs.json'),
             str(kegg_file):sha256(kegg_file), str(DATA/'gene_names.txt'):sha256(DATA/'gene_names.txt')}
    rows=[{'collection':str(c), 'pathway':n, 'index':i, 'mapped_genes':int(membership[i].sum())}
          for i,(c,n) in enumerate(zip(collections,names))]
    metadata={'schema':'fdx_axis_pathways_v2', 'sources':sources, 'rows':rows,
              'counts':{'Reactome':835,'KEGG':len(kegg)}, 'kegg_library':'KEGG_2021_Human',
              'eligible_gene_union':int(membership.any(0).sum()),
              'covered_genes':{'Reactome':int(reactome.any(0).sum()),'KEGG':int(km.any(0).sum())},
              'kegg_omitted':omitted, 'kegg_mapping':'case-insensitive exact symbol match; no alias expansion',
              'aggregation':'separate equal-pathway mean per collection; never merge collections'}
    metadata['signature']=digest(metadata)
    atomic_npz(ROOT/'prepared/pathways.npz',membership=membership,collections=collections,names=np.array(names))
    atomic_json(ROOT/'prepared/pathways.json',metadata)
    return metadata


def load_pathways():
    value=np.load(ROOT/'prepared/pathways.npz',allow_pickle=False)
    return value['membership'],value['collections'],value['names']
