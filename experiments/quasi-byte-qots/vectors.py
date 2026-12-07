"""Generate independently reproducible test vectors with public test seeds."""
import csv, hashlib, itertools
def walk(seed, n):
    for _ in range(n):
        seed = hashlib.sha256(seed).digest()
    return seed
with open("vectors.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["profile","byte","sk_hex","pk_hex","sig_hex"])
    for tag,(name,lens,total) in enumerate([("paper",(255,255),255),("three",(19,19,19),22),("four",(7,7,8,8),10)]):
        words=[v for v in itertools.product(*(range(x+1) for x in lens)) if sum(v)==total]
        assert len(words)==(256 if tag==0 else 258)
        for b in (0,127,255):
            r=(255-b,b) if tag==0 else words[b]
            sk=[hashlib.sha256(bytes([tag,b,i])).digest() for i in range(len(lens))]
            pk=[walk(a,n) for a,n in zip(sk,lens)]
            sig=[walk(a,n-rem) for a,n,rem in zip(sk,lens,r)]
            w.writerow([name,b,*[b"".join(v).hex() for v in [sk,pk,sig]]])
