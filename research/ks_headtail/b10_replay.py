from fractions import Fraction as F
D = 10**10
a, *w = [F(v,D) for v in (
    3048631079, 28788373996, 15655671266, 9787355842, 1969598242,
    315322553, 59056252, 11232510, 2167853, 402299, 70330, 11915, 1978)]
U = F(11029177,100000)
nu = F(4,49)
d = lambda k: a*(nu*k**4-k*k)-F(1,2)
K = 48
H = [[F(0) for _ in range(K+1)] for _ in range(K+1)]
H[0][0] = U
for i in range(1,K+1):
    H[i][i] = d(i) - 500*(i>24)
s = F(0)
for t,c in enumerate(w,1):
    j = 2*t
    s += j*abs(c)/2
    H[0][j] = H[j][0] = c*(nu*j**4-j*j)/2
    for i in range(1,j):
        H[i][j-i] += j*c/4
    for i in range(1,K-j+1):
        H[i][i+j] -= j*c/4
        H[i+j][i] -= j*c/4
assert s < 10 and d(49)-s > 500 and a > 0
det = F(1)
for k in range(K+1):
    p = H[k][k]
    assert p > F(1,10)
    det *= p
    for i in range(k+1,K+1):
        for j in range(k+1,K+1):
            H[i][j] -= H[i][k]*H[k][j]/p
z = det*(196*D)**49
assert z.denominator == 1 and z.numerator % 1000000007 == 9571788
print("verified", U, s)
