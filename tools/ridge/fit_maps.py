# fit_maps.py OUT SPLIT LAMBDA HELD[,HELD2...] TRAIN[,TRAIN2...] : maps for one split from the added sums of several captures
import numpy as np,sys,time
d,o,L=6656,512,52
def load(p,s):
    n,ns=map(int,np.fromfile(p,np.int64,2)); sp=list(map(int,np.fromfile(p,np.int64,ns,offset=16))); i=sp.index(s); a=np.memmap(p,np.float32,'r',offset=16+8*ns)
    base=ns*d*d+ns*d; off=sum(L-x for x in sp[:i]); pairs=sum(L-x for x in sp); k=L-s
    X=np.triu(a[i*d*d:(i+1)*d*d].reshape(d,d)); X=X+np.triu(X,1).T
    return n,X.astype(np.float64),a[ns*d*d+i*d:ns*d*d+(i+1)*d].astype(np.float64),np.array(a[base+off*o*d:base+(off+k)*o*d]).reshape(k*o,d),a[base+pairs*o*d:].reshape(L,2,o)[s:].astype(np.float64)
out,s,lam,held=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; t=time.time(); k=L-s
n=0; C=0; mu=0; B=0; ys=0
for f in sys.argv[5].split(','):
    a=load(f,s); print(f,'rows',a[0],flush=True); n+=a[0]; C=C+a[1]; mu=mu+a[2]; B=B+a[3]; ys=ys+a[4]
C/=n; mu/=n; ym=(ys[:,0]/n).reshape(-1); C-=np.outer(mu,mu); tr=np.trace(C); C[np.diag_indices(d)]+=lam*tr/d
Ci=np.linalg.inv(C).astype(np.float64); del C
A=np.empty((k*o,d),np.float32)
for i in range(k): A[i*o:(i+1)*o]=(B[i*o:(i+1)*o].astype(np.float64)/n-np.outer(ym[i*o:(i+1)*o],mu))@Ci
del Ci,B
b=ym-A.astype(np.float64)@mu
for hf in held.split(','):
    m,H,hm,XY,hy=load(hf,s); H=H.astype(np.float32); r=[]
    for i in range(k):
        a=A[i*o:(i+1)*o]; bi=b[i*o:(i+1)*o]; yy=hy[i,1]; y1=hy[i,0]
        sse=yy-2*((a.astype(np.float64)*XY[i*o:(i+1)*o]).sum(1)+bi*y1)+((a@H).astype(np.float64)*a).sum(1)+2*bi*(a@hm)+m*bi*bi; v=yy-y1*y1/m
        r.append((1-sse[:256].sum()/v[:256].sum(),1-sse[256:].sum()/v[256:].sum()))
    assert np.max(r)<=1; print('split',s,'held',hf,'mean R2 %.4f |'%np.mean(r),' '.join('L%d %.3f/%.3f'%(s+i,*x) for i,x in enumerate(r) if (s+i)%4==3),'| %.0f s'%(time.time()-t),flush=True)
nr=np.linalg.norm(A,axis=1)
with open(out,'wb') as f:
    np.array([s],np.int32).tofile(f); (A/nr[:,None]).astype(np.float16).tofile(f)
    for i in range(k): nr[i*o:(i+1)*o].astype(np.float32).tofile(f); b[i*o:(i+1)*o].astype(np.float32).tofile(f)
