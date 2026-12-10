"""Load a PyTorch .pt checkpoint without torch (zip + pickle)."""
import zipfile,pickle,numpy as np,collections
DT={'FloatStorage':np.float32,'DoubleStorage':np.float64,'LongStorage':np.int64,'IntStorage':np.int32,'HalfStorage':np.float16,'BoolStorage':np.bool_,'ByteStorage':np.uint8}
class Stor:
    def __init__(s,dt,key):s.dt=dt;s.key=key
def load(path):
    z=zipfile.ZipFile(path);names=z.namelist();root=names[0].split('/')[0]
    pkl=[n for n in names if n.endswith('data.pkl')][0];root=pkl[:-len('data.pkl')]
    cache={}
    def rebuild(storage,offset,size,stride,*a):
        if storage.key not in cache: cache[storage.key]=np.frombuffer(z.read(root+'data/'+storage.key),dtype=storage.dt)
        buf=cache[storage.key]
        if len(size)==0: return buf[offset:offset+1].reshape(()).copy()
        n=1
        for s in size:n*=s
        it=buf.itemsize
        return np.lib.stride_tricks.as_strided(buf[offset:],shape=tuple(size),strides=tuple(x*it for x in stride)).copy()
    class U(pickle.Unpickler):
        def find_class(s,mod,name):
            if name=='_rebuild_tensor_v2':return rebuild
            if name=='_rebuild_parameter':return lambda d,*a:d
            if name in DT: return name
            if mod=='collections' and name=='OrderedDict':return collections.OrderedDict
            if mod.startswith('torch') or mod.startswith('numpy') or mod.startswith('src') or mod.startswith('pathlib'):
                try: return super().find_class(mod,name)
                except Exception:
                    return lambda *a,**k:('<%s.%s>'%(mod,name),a)
            return super().find_class(mod,name)
        def persistent_load(s,pid):
            typ,dt,key,loc,n=pid
            return Stor(DT.get(dt if isinstance(dt,str) else getattr(dt,'__name__',str(dt)),np.float32),key)
    return U(z.open(pkl)).load()
