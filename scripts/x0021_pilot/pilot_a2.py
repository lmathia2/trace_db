import json, random, sys
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from trace_db.bench.adapters.parquet_indexed import needles, literals
B='/Users/mathiasl/src/trace_db/data/stores/v3-full/parquet_unnested/batches/00000/'
f=pq.ParquetFile(B+'vocab.parquet'); N=f.metadata.num_row_groups
random.seed(22); S=sorted(random.sample(range(N),100))
q=json.load(open('/Users/mathiasl/src/trace_db/data/workload/v3-full/queries.json'))['queries']
words={}
for a in q:
    if a['qid'] in('Q4-003','Q13-002','Q10-004','Q10-009','Q10-010','Q13-003','Q4-000','Q4-002','Q16-001'):
        p=a['params']; ks=[]
        if 'pattern' in p: ks=[max(literals(p['pattern']),key=len,default='')]
        for k in('phrase','a','b','without'):
            if k in p and isinstance(p[k],str): ks.append(p[k])
        for k in ks:
            for w,b,e in needles(k):
                if b and len(w)>=5 and len(w)<=64: words[(a['qid'],len(w),b,e,w)]=1
lut=np.full(256,255,np.uint8)
for i,c in enumerate('abcdefghijklmnopqrstuvwxyz0123456789_'): lut[ord(c)]=i
def codes(t):
    t=t.combine_chunks() if hasattr(t,'combine_chunks') else t
    off=np.frombuffer(t.buffers()[1],np.int32)[t.offset:t.offset+len(t)+1]
    data=np.frombuffer(t.buffers()[2],np.uint8)
    c=lut[data[off[0]:off[-1]]].astype(np.int64); o=off-off[0]
    n=len(c); pos=np.arange(n-2)
    word=np.repeat(np.arange(len(t)),np.diff(o))
    ok=(word[:n-2]==word[2:])&(c[:n-2]<37)&(c[1:n-1]<37)&(c[2:]<37)
    g=(c[:n-2]*37+c[1:n-1])*37+c[2:]
    return g[ok], word[:n-2][ok]
def qg(w):
    rw=w[::-1]; return np.unique([ ((lut[ord(rw[i])]*37+lut[ord(rw[i+1])])*37+lut[ord(rw[i+2])]) for i in range(len(rw)-2)]).astype(np.int64)
for CH in (2000,500):
    tot={k:0 for k in words}; ng=0; dens=0; nz=0
    for gi in S:
        t=f.read_row_group(gi,columns=['term']).column('term').combine_chunks()
        g,w=codes(t); key=np.unique((w//CH)*50653+g)
        nch=(len(t)+CH-1)//CH; ng+=nch; dens+=len(key)
        have=set(key.tolist()) if False else None
        for k in words:
            qs=qg(k[4]); ok=np.ones(nch,bool)
            for x in qs:
                has=np.zeros(nch,bool); sel=key[(key%50653)==x]//50653; has[sel]=True; ok&=has
            tot[k]+=ok.sum()
    print('chunk',CH,'bitmap density %.4f'%(dens/(ng*50653)),'raw dense MB for all', round(612e6/CH*50653/8/1e6))
    for k,v in tot.items(): print(' ',k[0],k[1],'pass %.4f'%(v/ng))
