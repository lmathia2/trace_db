import random, time, io
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq, duckdb
B='/Users/mathiasl/src/trace_db/data/stores/v3-full/parquet_unnested/batches/00000/'
OUT='/private/tmp/claude-501/s/724600274567/scratchpad/pb/'
import os; os.makedirs(OUT,exist_ok=True)
random.seed(5)
sizes=duckdb.sql(f"select shard, searched from read_parquet('{B}sizes.parquet')").fetchall()
sz=np.ones(1242,np.int64)
for s,n in sizes: sz[s]=max(1,n)
# (b) vocab: 20 groups
v=pq.ParquetFile(B+'vocab.parquet'); gs=sorted(random.sample(range(v.metadata.num_row_groups),20))
t=pa.concat_tables([v.read_row_group(g) for g in gs])
old=sum(v.metadata.row_group(g).column(0).total_compressed_size for g in gs)
oldn=sum(v.metadata.row_group(g).column(1).total_compressed_size for g in gs)
def w(t,name,**kw):
    pq.write_table(t,OUT+name,row_group_size=60000,compression='zstd',**kw); m=pq.ParquetFile(OUT+name).metadata
    return sum(m.row_group(i).column(0).total_compressed_size for i in range(m.num_row_groups))
for nm,kw in (('v_plain.parquet',{}),('v_dba.parquet',dict(use_dictionary=False,column_encoding={'term':'DELTA_BYTE_ARRAY'}))):
    b=w(t,nm,**kw)
    t0=time.time(); [pq.read_table(OUT+nm) for _ in range(3)]; tp=(time.time()-t0)/3
    t0=time.time(); [duckdb.sql(f"select count(*), sum(length(term)) from read_parquet('{OUT+nm}')").fetchall() for _ in range(3)]; td=(time.time()-t0)/3
    print(nm,'term bytes',b,'(orig',old,') total file',os.path.getsize(OUT+nm),'pyarrow s %.3f duckdb s %.3f'%(tp,td))
# index: 20 groups spread over files
idx=[]
for part in random.sample(range(257),20):
    f=pq.ParquetFile(B+f'index/{part:03d}.parquet'); idx.append((part,random.randrange(f.metadata.num_row_groups)))
tabs=[];old_term=old_tot=0
for part,g in idx:
    f=pq.ParquetFile(B+f'index/{part:03d}.parquet'); tabs.append(f.read_row_group(g))
    rg=f.metadata.row_group(g); old_term+=rg.column(0).total_compressed_size; old_tot+=rg.total_byte_size and sum(rg.column(i).total_compressed_size for i in range(rg.num_columns))
t=pa.concat_tables(tabs)
def wi(t,name,term_dba):
    kw=dict(compression='zstd',write_statistics=['term'],column_encoding={'shard':'DELTA_BINARY_PACKED','ids.list.element':'DELTA_BINARY_PACKED'},data_page_size=1<<18)
    if term_dba:
        kw['use_dictionary']=False; kw['column_encoding']['term']='DELTA_BYTE_ARRAY'
    else: kw['use_dictionary']=['term']
    with pq.ParquetWriter(OUT+name,t.schema,**kw) as wr:
        for x in tabs if False else [t.slice(0,0)]: pass
        # one row group per original group
        o=0
        for a in tabs:
            wr.write_table(a if name!='i_c.parquet' and name!='i_cd.parquet' else dense(a),row_group_size=a.num_rows)
    m=pq.ParquetFile(OUT+name).metadata
    return sum(m.row_group(i).column(0).total_compressed_size for i in range(m.num_row_groups)), sum(sum(m.row_group(i).column(j).total_compressed_size for j in range(m.num_columns)) for i in range(m.num_row_groups))
def dense(a):
    shard=a.column('shard').to_numpy().astype(np.int64); n=a.column('n').to_numpy()
    term=a.column('term')
    dn=(n>0.2*sz[shard])&np.array(pc.not_equal(term,pa.scalar(LONG)).to_numpy(zero_copy_only=False))
    ids=a.column('ids').combine_chunks()
    lens=np.diff(ids.offsets.to_numpy()); keep=~dn
    newlens=np.where(keep,lens,0)
    flat=ids.flatten().to_numpy()
    mask=np.repeat(keep,lens)
    off=np.concatenate([[0],np.cumsum(newlens)]).astype(np.int32)
    new=pa.ListArray.from_arrays(pa.array(off),pa.array(flat[mask],pa.int32()))
    return a.set_column(3,'ids',new)
from trace_db.bench.indexed_build import LONG
for nm,d in (('i_plain.parquet',False),('i_dba.parquet',True),('i_c.parquet',False),('i_cd.parquet',True)):
    tb,tot=wi(t,nm,d); 
    t0=time.time(); [pq.read_table(OUT+nm) for _ in range(3)]; tp=(time.time()-t0)/3
    t0=time.time(); [duckdb.sql(f"select count(*), sum(length(term)) from read_parquet('{OUT+nm}')").fetchall() for _ in range(3)]; td=(time.time()-t0)/3
    print(nm,'term bytes',tb,'total',tot,'pyarrow s %.3f duckdb s %.3f'%(tp,td),'| orig term',old_term,'orig total',old_tot)
