import numpy as np
def read_fits(path):
    b=open(path,'rb').read();pos=0
    while pos<len(b):
        hdr={};
        while True:
            card=b[pos:pos+80].decode('ascii','replace');pos+=80
            k=card[:8].strip()
            if k=='END':break
            if card[8:10]=='= ':
                v=card[10:].split('/')[0].strip()
                hdr[k]=v
        pos=((pos+2879)//2880)*2880
        bp=int(hdr.get('BITPIX',8));n=int(hdr.get('NAXIS',0))
        dims=[int(hdr['NAXIS%d'%(i+1)]) for i in range(n)]
        cnt=int(hdr.get('GCOUNT',1))*(int(hdr.get('PCOUNT',0))+(int(np.prod(dims)) if n else 0))
        size=abs(bp)//8*cnt
        xt=hdr.get('XTENSION',"'IMAGE'").strip("' ")
        if n>=2 and xt=='IMAGE':
            dt={8:'>u1',16:'>i2',32:'>i4',64:'>i8',-32:'>f4',-64:'>f8'}[bp]
            a=np.frombuffer(b[pos:pos+size],dtype=dt).astype(np.float64).reshape(dims[::-1])
            a=a*float(hdr.get('BSCALE',1))+float(hdr.get('BZERO',0))
            return np.nan_to_num(a.astype(np.float32))
        pos+=((size+2879)//2880)*2880
    raise ValueError('no image')
