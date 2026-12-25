"""Exercise tied boundary recall and original-label export on a permuted native CAGRA input."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def fvecs(path, vectors):
    rows = np.empty((len(vectors), vectors.shape[1] + 1), dtype='<i4')
    rows[:, 0] = vectors.shape[1]
    rows[:, 1:] = vectors.view('<i4')
    rows.tofile(path)


def main(binary):
    rng = np.random.default_rng(511)
    centers = rng.normal(size=(256, 8)).astype('<f4')
    base = np.repeat(centers, 3, axis=0)
    queries = (centers[::8] + 0.025 * rng.normal(size=(32, 8))).astype('<f4')
    d2 = np.sum((queries[:, None, :].astype('f8') - base[None, :, :]) ** 2, axis=2)
    truth = np.argsort(d2, axis=1, kind='stable')[:, :10].astype('<u4')
    radii = np.take_along_axis(d2, truth[:, -1:], axis=1)
    with tempfile.TemporaryDirectory(prefix='pgim-cagra-labels-') as td:
        root = Path(td)
        fvecs(root/'base', base); fvecs(root/'query', queries)
        rng.permutation(len(base)).astype('<u4').tofile(root/'mapping')
        truth.tofile(root/'truth')
        common = [binary,'--n',str(len(base)),'--cut',str(len(base)//2),'--base',root/'base',
                  '--mapping',root/'mapping','--cache',root]
        subprocess.run([*common,'--action','prepare','--output',root/'prepared'],check=True)
        for method in ('PGIM-dual',):
            dest = root/method
            subprocess.run([*common,'--action','run','--method',method,'--seed','20261118',
                            '--queries','32','--validation','6','--batch','8','--query',root/'query',
                            '--truth',root/'truth','--answer-dir',dest,'--output',root/(method+'.jsonl')],check=True)
            rows = [json.loads(x) for x in (root/(method+'.jsonl')).read_text().splitlines()]
            points = [x for x in rows if x.get('split')=='test']
            assert len(points)==14
            for point in points:
                ids = np.fromfile(dest/f"{point['itopk']}-{point['max_iterations']}.u32",'<u4').reshape(26,10)
                assert np.all(ids<len(base)) and np.all(np.diff(np.sort(ids,axis=1).astype('i8'),axis=1)>0)
                strict = np.count_nonzero((ids[:,:,None]==truth[6:,None,:]).any(axis=2))
                hits = np.count_nonzero(np.take_along_axis(d2[6:],ids,axis=1)<=radii[6:])
                assert strict==point['id_hits'] and hits==point['hits']==point['radius_hits']
                assert abs(hits/ids.size-point['radius_recall'])<1e-10
            assert any(x['radius_hits']>x['id_hits'] for x in points)
            print(method,len(points),'mapped, independently scored budgets')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
