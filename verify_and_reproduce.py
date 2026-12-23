"""Verify the archive and optionally run a diagnostic on the frozen inputs."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def manifest_outputs(name):
    p=ROOT/name
    doc=json.loads(p.read_text(encoding='utf-8'))
    for key,value in doc['outputs'].items():
        path=p.parent/key.replace('\\','/')
        if digest(path)!=value:
            raise ValueError(f'Frozen output mismatch: {path.relative_to(ROOT)}')
    return len(doc['outputs'])

def frozen():
    return {'integrated_manifest.json':manifest_outputs('data/stage5/integrated_manifest.json'),
            'stage6_manifest.json':manifest_outputs('data/stage6/stage6_manifest.json')}

def verify():
    with (ROOT/'SHA256SUMS.tsv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    for r in rows:
        path=ROOT/r['relative_path']
        if digest(path)!=r['sha256'] or path.stat().st_size!=int(r['bytes']):
            raise ValueError(f'Archive file mismatch: {r["relative_path"]}')
    checks=frozen()
    checks['revision_stage1_manifest.json']=manifest_outputs('data/revision_stage1/revision_stage1_manifest.json')
    print(f'Verified {len(rows)} archive files and frozen manifests: {checks}',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--part',choices=['all','covariance','weights','window','local','capture','exposure'])
    args=parser.parse_args()
    if args.verify or not args.part:verify()
    if args.part:
        sys.path.insert(0,str(ROOT/'scripts'))
        import revision_stage1
        # Original manifest keys contain Windows separators; preserve the exact original bytes.
        revision_stage1.verify_frozen=frozen
        sys.argv=['revision_stage1.py','--part',args.part]
        revision_stage1.main()
