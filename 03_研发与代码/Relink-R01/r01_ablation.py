"""R01 exploratory offline study. Run inside Relink-R01 with S001–S003 cached.
No downloads, live connection, model changes, or use of S004–S006.
Data: Schalk (2009), EEGMMIDB 1.0.0, https://doi.org/10.13026/C28G6P
"""
import numpy as np
from r01 import acquire, feature, predict, train

def no_margin(m, x):
    # Only remove the score gap rule. Preserve the original outlier guard.
    z = (x - m['mu']) / m['sd']
    if not np.isfinite(z).all() or np.max(abs(z)) > 7:
        return 3
    return int((z @ m['w'] + m['b']).argsort()[-1])

def hand_only(x, y, test):
    # Separate cued binary task. Cannot detect idle or operate continuously.
    tr = (~test) & (y != 0)
    a, b = x[tr], x[test & (y != 0)]
    mu, sd = a.mean(0), a.std(0) + 1e-8
    a, b = (a-mu)/sd, (b-mu)/sd
    truth = y[tr] - 1
    centers = np.array([a[truth == j].mean(0) for j in range(2)])
    residual = a - centers[truth]
    cov = residual.T @ residual / (len(a)-2) + .5*np.eye(a.shape[1])
    w = np.linalg.solve(cov, centers.T)
    scores = b @ w - .5*(centers*w.T).sum(1)
    return scores.argmax(1)+1

def subject(s):
    blocks = [acquire(s, run, False) for run in (4,8,12)]
    x = np.array([feature(seg,160) for signals,_ in blocks for seg in signals])
    y = np.concatenate([labels for _,labels in blocks])
    groups = np.repeat(np.arange(3), [len(labels) for _,labels in blocks])
    cm = np.zeros((2,3,4),int)
    hands = np.zeros((2,2),int)
    for i in range(3):
        test = groups == i
        model = train(x[~test], y[~test])
        for k,fn in enumerate((predict,no_margin)):
            p = np.array([fn(model,v) for v in x[test]])
            np.add.at(cm[k], (y[test],p), 1)
        p = hand_only(x,y,test)
        np.add.at(hands, (y[test & (y!=0)]-1,p-1), 1)
    assert np.array_equal(cm[0].sum(1),cm[1].sum(1))
    assert np.array_equal(hands.sum(1),cm[0].sum(1)[1:])
    return cm,hands

def ba(m):
    return (m.diagonal()/m.sum(1)).mean()

def main():
    results = [subject(s) for s in (1,2,3)]
    for i,(cm,h) in enumerate(results,1):
        print(f'S{i:03d} | 原模型 {ba(cm[0]):.1%} | 去掉分差门槛 {ba(cm[1]):.1%} | 另训左右二分类 {ba(h):.1%}')
    for k,name in enumerate(('原模型','去掉分差门槛')):
        c = sum(cm[k] for cm,h in results)
        print(name, '三人等权平衡准确率',format(np.mean([ba(cm[k]) for cm,h in results]),'.1%'))
        print('行 IDLE LEFT RIGHT，列 IDLE LEFT RIGHT UNKNOWN')
        print(c)
        print(f'拒判 {c[:,3].sum()}/{c.sum()}，静息误判为动作 {c[0,1:3].sum()}/{c[0].sum()}')
    print('另训左右二分类，仅限已提示动作的片段，不能判断静息')
    print('三人等权平衡准确率',format(np.mean([ba(h) for cm,h in results]),'.1%'))
    print(sum(h for cm,h in results))
if __name__=='__main__':
    main()
