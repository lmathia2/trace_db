import json, random, sys
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from trace_db.bench.adapters.parquet_indexed import needles, literals
B='/Users/mathiasl/src/trace_db/data/stores/v3-full/parquet_unnested/batches/00000/'
f=pq.ParquetFile(B+'vocab.parquet'); N=f.metadata.num_row_groups
random.seed(21); S=sorted(random.sample(range(N),300))
q=json.load(open('/Users/mathiasl/src/trace_db/data/workload/v3-full/queries.json'))['queries']
words={}
for a in q:
    if a['class'][:3] in('Q4_','Q10','Q13','Q16'):
        p=a['params']; ks=[]
        if 'pattern' in p: ks=[max(literals(p['pattern']),key=len,default='')]
        for k in('phrase','a','b','without'):
            if k in p and isinstance(p[k],str): ks.append(p[k])
        for k in ks:
            for w,b,e in needles(k):
                if b and len(w)<=64: words[(a['qid'],len(w),b,e,w)]=1
cache={}; tot={k:[0,0,0] for k in words}
for gi in S:
    t=f.read_row_group(gi,columns=['term']).column('term').combine_chunks()
    for k in words:
        w=k[4]; rw=w[::-1]
        if len(rw)>=3:
            ok=True
            for i in range(len(rw)-2):
                g=rw[i:i+3]
                c=(gi,g)
                if c not in cache: cache[c]=pc.any(pc.match_substring(t,g)).as_py()
                if not cache[c]: ok=False;break
            tot[k][0]+=ok
        else: tot[k][0]+=1
        m=pc.sum(pc.match_substring(t,rw)).as_py() or 0
        tot[k][1]+= m>0; tot[k][2]+=m
for k,v in tot.items():
    print(k[0],'len',k[1],'infix' if k[3] else 'suffix','pass %.3f'%(v[0]/300),'true-group %.3f'%(v[1]/300),'terms-in-sample',v[2])
