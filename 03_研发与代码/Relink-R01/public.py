"""PhysioNet EEGMMIDB 1.0.0 only. See guide for credit and labels."""
from pathlib import Path
import urllib.request
import numpy as np
channels="FZ C3 CZ C4 PZ PO7 OZ PO8".split()
folder=Path(__file__).resolve().parent/'eeg'

def read_edf(b):
    """Narrow EDF+ reader for PhysioNet EEGMMIDB at 160 Hz only."""
    n, size, count, dur = int(b[252:256]),int(b[184:192]),int(b[236:244]),float(b[244:252])
    if not 1<n<100 or size!=256*(n+1) or dur<=0 or count<=0:
        raise ValueError('Unexpected EDF header')
    fields=[]; k=256
    for w in (16,80,8,8,8,8,8,80,8,32):
        fields.append([b[k+i*w:k+(i+1)*w].decode('ascii').strip() for i in range(n)])
        k+=w*n
    labels=[s.upper().strip('.') for s in fields[0]]
    nums=np.array(fields[8],int)
    idx=[labels.index(c) for c in channels]
    if np.any(nums[idx]!=160*dur) or np.any(nums<=0):
        raise ValueError('Unexpected sample rate')
    off=np.r_[0,nums.cumsum()]
    a=labels.index('EDF ANNOTATIONS')
    raw=np.frombuffer(b,dtype='<i2',offset=size).reshape(count,int(off[-1]))
    data=[]
    for j in idx:
        lo,hi,dlo,dhi=[float(fields[z][j]) for z in (3,4,5,6)]
        x=raw[:,off[j]:off[j+1]].ravel().astype(float)
        data.append((x-dlo)*(hi-lo)/(dhi-dlo)+lo)
    x=np.array(data); segments=[]; target=[]
    for row in raw[:,off[a]:off[a+1]]:
        for tal in row.tobytes().split(bytes([0])):
            parts=tal.split(bytes([20]))
            if len(parts)<2 or parts[1] not in (b'T0',b'T1',b'T2'):continue
            onset,duration,*_=parts[0].split(bytes([21]))+[b'']
            if duration and float(duration)<3:continue
            start=round((float(onset)+1)*160)
            if start>=0 and start+320<=x.shape[1]:
                segments.append(x[:,start:start+320]);target.append(int(parts[1][-1:]))
    if len(set(target))!=3:raise ValueError('Missing rest/left/right EEGMMIDB labels')
    return np.array(segments),np.array(target)

def acquire(subject,run,download):
    sid=f'S{subject:03d}';name=f'{sid}R{run:02d}.edf'
    path=folder/name
    if not path.exists() and (folder/sid/name).exists():path=folder/sid/name
    if path.exists():return read_edf(path.read_bytes())
    if not download:raise FileNotFoundError(f'{path} 缺失，联网后可加 --download')
    url=f'https://physionet.org/files/eegmmidb/1.0.0/{sid}/{name}'
    print('读取',url)
    with urllib.request.urlopen(url,timeout=30) as r:blob=r.read()
    result=read_edf(blob)
    folder.mkdir(exist_ok=True);path.write_bytes(blob)
    return result

