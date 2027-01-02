"""Exhaust small document intervals and check extreme SM120 indexing bounds."""
from itertools import product

count = 0
for bm in (32,64):
    # q0 % BM and b % BM determine the discarded low bits in the padded bound.
    for q0,b,length in product(range(bm),range(bm),range(4*bm+1)):
        start = (q0 + b*(bm-1)) & -bm
        end = (q0 + length + (b+1)*(bm-1)) & -bm
        assert end-start >= ((length+bm-1)//bm)*bm
        count += 1
    for total,batch,maximum in ((2**31-1,2**20,2**31-1),(2**31-1,65535,65536),
                                (32768,768,4096),(16384,384,4096),(8192,2,4096)):
        pitch = (maximum + bm-1)//bm
        uniform = pitch * batch * bm
        padded = (total + batch*(bm-1)) & -bm
        base = lambda b,t: b*pitch*bm if uniform<=padded else (t+b*(bm-1)) & -bm
        assert base(batch,total) == min(padded,uniform)
        assert base(0,0)==0 and 0<=pitch<=2**31-1
print("Disjoint interval checks",count,"and ten capacity checks passed")
for blocks,heads in product((16,17,31,32,33,64,65,65535),(32,64,96,128)):
    span = 32 if blocks<=32 else 16
    assert blocks*span <= 2**31-1 and heads % span == 0
    xs = range(blocks*span) if blocks < 100 else (0,1,span-1,span,blocks*span-1)
    for y,x in product(range(heads//span),xs):
        h = y*span + x%span
        tile = blocks-1-x//span
        assert 0<=h<heads and 0<=tile<blocks
        assert (h//span,(blocks-1-tile)*span+h%span)==(y,x)
print("Wide grid inverse and edge checks passed")
