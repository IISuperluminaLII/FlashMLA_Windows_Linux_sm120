import re
needle=r'#pragma unroll\n +for \(int ch = 0; ch < D(?:QK|VO) / 64; \+\+ch\)\n +mma_fwd::tma_load_3d\(cvta_shared\((\w+) \+ ch \* \(BM \* 64\)\), (\w+), ch \* 64, h, q0 \+ m0, (\w+(?:\(s\))?)\);'
text,n=re.subn(needle,r'mma_fwd::tma_load_4d(cvta_shared(\1), \2, h, q0 + m0, \3);',text)
assert n==3,n
