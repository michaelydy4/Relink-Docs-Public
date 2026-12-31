"""Relink R01: offline channel-layout comparison, not a device benchmark.
Python 3 + numpy. python3 Relink-R01.py --test
python3 Relink-R01.py --download --subjects 1 2 3
Or place S001R04.edf etc in eeg/ next to the script.
Data: Schalk (2009), EEG Motor Movement/Imagery Dataset, PhysioNet.
https://physionet.org/content/eegmmidb/1.0.0/  DOI 10.13026/C28G6P
See dataset for citations/license. Only runs 4,8,12 (T1 left, T2 right).
"""
from pathlib import Path
import argparse, urllib.request
import numpy as np

layouts = {
    'C3+C4': 'C3 C4',
    'Unicorn-8': 'FZ C3 CZ C4 PZ PO7 OZ PO8',
    'Ultracortex-8': 'FP1 FP2 C3 C4 P7 P8 O1 O2',
    'Ultracortex-16': 'FP1 FP2 F3 F4 F7 F8 T7 T8 C3 C4 P7 P8 P3 P4 O1 O2',
}
runs = (4,8,12)
channels = sorted(set(' '.join(layouts.values()).split()))
folder = Path(__file__).resolve().parent/'eeg'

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
            if len(parts)<2 or parts[1] not in (b'T1',b'T2'):continue
            onset,duration,*_=parts[0].split(bytes([21]))+[b'']
            if duration and float(duration)<3.5:continue
            start=round((float(onset)+1)*160)
            if start>=0 and start+400<=x.shape[1]:
                segments.append(x[:,start:start+400]);target.append(int(parts[1][-1:])-1)
    if len(set(target))!=2:raise ValueError('Missing left/right EEGMMIDB labels')
    return np.array(segments),np.array(target)

def features(x):
    x=x-x.mean(axis=-1,keepdims=True)
    p=abs(np.fft.rfft(x*np.hanning(x.shape[-1])))**2
    f=np.fft.rfftfreq(x.shape[-1],1/160)
    return np.stack([np.log(p[:,:,(f>=l)&(f<h)].sum(-1)+1e-12)
                     for l,h in [(8,13),(13,30)]],axis=2)

def compare(blocks):
    # Each subject is separate. Each round holds out one full recording.
    y=np.concatenate([b[1] for b in blocks])
    g=np.concatenate([np.full(len(b[1]),i) for i,b in enumerate(blocks)])
    X=features(np.concatenate([b[0] for b in blocks]))
    scores={}
    for name,layout in layouts.items():
        x=X[:,[channels.index(c) for c in layout.split()]].reshape(len(y),-1)
        pred=np.zeros_like(y)
        for i in range(3):
            train=g!=i; a=x[train]; b=x[~train]
            mu=a.mean(0);sd=a.std(0)+1e-8
            a=(a-mu)/sd;b=(b-mu)/sd
            # Ridge-regularized linear discriminant with equal priors.
            means=np.array([a[y[train]==c].mean(0) for c in (0,1)])
            residual=a-means[y[train]]
            cov=residual.T@residual/(len(a)-2)+.3*np.eye(a.shape[1])
            w=np.linalg.solve(cov,means[1]-means[0])
            pred[~train]=((b-means.mean(0))@w>0)
        scores[name]=np.mean([np.mean(pred[y==c]==c) for c in (0,1)])
    return scores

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

def test():
    rng=np.random.default_rng(21); t=np.arange(400)/160
    y=np.tile([0,1],8);blocks=[]
    for _ in runs:
        x=rng.normal(size=(len(y),len(channels),400))
        for j,c in enumerate(['C3','C4']):
            x[y==j,channels.index(c),:]+=4*np.sin(2*np.pi*10*t)
        blocks.append((x,y.copy()))
    assert min(compare(blocks).values())>.95
    print('模拟自测通过。仅检验频带特征和按记录分组的分类逻辑，未测量真人或硬件。')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--subjects',nargs='+',type=int,default=[1,2,3])
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--test',action='store_true')
    opt=cli.parse_args()
    if opt.test:test();raise SystemExit
    print('离线左右手二分类，按记录留一验证，平衡准确率。无静息类，未测实时误触发。')
    print('各布局仅选取同一份脑电的不同通道，不能代表真机性能。')
    for subject in opt.subjects:
        if not 1<=subject<=109:cli.error('受试者编号范围 1–109')
        try:blocks=[acquire(subject,i,opt.download) for i in runs]
        except (OSError,ValueError) as e:raise SystemExit(f'没有完整数据，停止比较：{e}')
        print(f'S{subject:03d}',sum(len(y) for _,y in blocks),'trials')
        for name,score in compare(blocks).items():print(f'  {name:20s} {score:.1%}')
