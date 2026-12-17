from pathlib import Path
from itertools import permutations, product
from math import comb, factorial, gcd, lcm, prod
import sympy as sp
from sympy.polys.rings import ring

Q = sp.Rational
I = sp.I
E, eta, lam, d = ring("eta,lambda,d", sp.QQ)
R, x, y, L = ring("x,y,lambda", sp.ZZ)
orders = (2, 3, 4)
total = 0


def line(*items):
    print(*(str(item).replace("**","^") for item in items), file=out)


def group(number, title):
    line("\n[" + str(number) + "]", title)
    out.flush()


def require(condition, label):
    if not condition:
        raise ArithmeticError(label)


def equal(tag, left, right):
    global total
    diff = sp.simplify(left - right)
    require(diff == 0, (tag, diff))
    line(tag, left, "=", right, "|", diff)
    total += 1


def sign(tag, value, expected):
    global total
    require(sp.sign(value) == expected, (tag, value))
    line(tag, value, {-1: "<", 0: "=", 1: ">"}[expected], 0)
    total += 1


def rows(tag, variables, left, *right):
    global total
    keys = sorted(set(left).union(*right)) or [(0,)*len(variables)]
    line(tag, ",".join(map(str, variables)), "| L", *(f"R{j+1}" for j in range(len(right))), "| L-sum(R)")
    for key in keys:
        a = left.get(key, 0)
        b = [f.get(key, 0) for f in right]
        v = a - sum(b)
        require(v == 0, (tag, key, v))
        print(",".join(map(str,key)), "|", *(str(u).replace(" ","") for u in (a,*b)), "|", v, file=out)
    total += len(keys)
    return len(keys)


def compare(tag, left, *right):
    parent = left.ring
    return rows(tag, parent.symbols, left, *(parent(f) for f in right))


def poly(tag, left, *right):
    terms = [sp.expand(f) for f in (left,) + right]
    variables = sorted(set().union(*(f.free_symbols for f in terms)), key=str)
    if not variables:
        equal(tag, terms[0], sum(terms[1:]))
        return
    return rows(tag, variables, *(sp.Poly(f, *variables).as_dict() for f in terms))


def parity(p):
    return (-1)**sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1, len(p)))


def det(B):
    return sum(parity(p)*prod(B[i][j] for i, j in enumerate(p)) for p in permutations(range(len(B))))


def minor(B, i, j):
    return [row[:j]+row[j+1:] for row in B[:i]+B[i+1:]]


def adj(B):
    return [[(-1)**(i+j)*det(minor(B, j, i)) for j in range(len(B))] for i in range(len(B))]


def dot(a, b):
    return sum(u*v for u, v in zip(a, b))


def matvec(A, v):
    return [dot(row, v) for row in A]


def matrix_product(A, B):
    return [[dot(row, col) for col in zip(*B)] for row in A]


def moment(k):
    return (eta**(k+1)-(-1)**k*lam)/(k+1)


def hankel(n):
    return [[moment(i+j) for j in range(n)] for i in range(n)]


def kernel_data(n):
    M = hankel(n)
    return M, det(M), adj(M)


def power(z, k):
    return 1 if k == 0 else z**k


def evaluate(coeffs, z):
    return sum(a*power(z, k) for k, a in enumerate(coeffs))


def hankel_entries():
    group(1, "2a-2d A1-A3 A7-A15 | X=x^2 Y=y^2")
    moment_checks()
    identities()
    h, h1, h2, X, Y, l, s0, s1, s2, s3, s4, s5, s6 = sp.symbols("h h1 h2 X Y lambda s0:7")
    s = [s0,s1,s2,s3,s4,s5,s6]
    t = sp.symbols("t0:7")
    z = sp.Symbol("z")
    shifted = []
    for k in range(7):
        raw = sp.Poly(sp.expand((z-h)**k), z)
        tform = sum(raw.nth(i)*t[i] for i in range(k+1))
        poly(f"A9 s{k}", tform, sum(comb(k,j)*(-h)**(k-j)*t[j] for j in range(k+1)))
        base = [(X**(j+1)-1+l*(Y**(j+1)-1))*Q(1,j+1) for j in range(k+1)]
        actual = tform.subs(dict(zip(t,base)))
        direct = ((X-h)**(k+1)+l*(Y-h)**(k+1)-(1+l)*(1-h)**(k+1))/(k+1)
        poly(f"A2 m{k}", actual.diff(h), -k*shifted[-1] if k else 0)
        shifted.append(direct)
        for i in range(4):
            if 0 <= k-i < 4:
                poly(f"A10 (1+lambda)b[{i},{k-i}]", direct, actual)
    printed = {
        2: s0*s2-s1**2,
        3: s0*s2*s4-s0*s3**2-s1**2*s4+2*s1*s2*s3-s2**3,
        4: s0*(s2*s4*s6-s2*s5**2-s3**2*s6+2*s3*s4*s5-s4**3)
           -s1**2*s4*s6+s1**2*s5**2+2*s1*s2*s3*s6-2*s1*s2*s4*s5
           -2*s1*s3**2*s5+2*s1*s3*s4**2-s2**3*s6+2*s2**2*s3*s5
           +s2**2*s4**2-3*s2*s3**2*s4+s3**4
    }
    c = {
        2: [s2,-s1],
        3: [s2*s4-s3**2,s2*s3-s1*s4,s1*s3-s2**2],
        4: [s2*(s4*s6-s5**2)-s3*(s3*s6-s4*s5)+s4*(s3*s5-s4**2),
            -s1*(s4*s6-s5**2)+s2*(s3*s6-s4*s5)-s3*(s3*s5-s4**2),
            s1*(s3*s6-s4*s5)-s2*(s2*s6-s4**2)+s3*(s2*s5-s3*s4),
            -s1*(s3*s5-s4**2)+s2*(s2*s5-s3*s4)-s3*(s2*s4-s3**2)]
    }
    def H(n, k=0):
        return [[s[i+j+k] for j in range(n)] for i in range(n)]
    for n in orders:
        line("n =",n)
        B = H(n)
        for p in permutations(range(n)):
            line(p,parity(p)*prod(s[i+j] for i,j in enumerate(p)))
        poly("A11-A12",det(B),printed[n])
        for i,a in enumerate(adj(B)[0]):
            poly(f"A14-A15 c[{i}]",a,c[n][i])
        for k in range(2*(4-n)+1):
            poly(f"A8,A13 k={k}",det(H(n,k))*det(H(n-2,k+2)),
                 det(H(n-1,k))*det(H(n-1,k+2)),-det(H(n-1,k+1))**2)
    def shift(v):
        return sp.Matrix(4,4,lambda i,j: comb(i,j)*(-v)**(i-j) if j<=i else 0)
    lhs = shift(h1)*shift(h2)
    for i in range(4):
        for j in range(4):
            poly(f"A3 [{i},{j}]",lhs[i,j],shift(h1+h2)[i,j])


def positive_system():
    group(2, "1b 3-5 B C10")
    positivity_and_rank()
    for n in orders:
        line("n =",n)
        m = n-1
        M,T,K = kernel_data(n)
        G = [[moment(i+j+1) for j in range(m)] for i in range(m)]
        b = [-moment(i+n) for i in range(m)]
        D = det(G)
        for i in range(1,m+1):
            leading = det([r[:i] for r in G[:i]])
            line("G",i,leading)
            for key,a in sorted(leading.items()):
                sign(f"G{i} {key}",a,1)
        u = matvec(adj(G),b)+[D]
        c = K[0]
        C = c[m]
        compare("3b C",C,(-1)**m*D)
        for k in range(n):
            compare(f"4a C*a[{k}]",c[k],(-1)**m*u[k])
        for i,r in enumerate(M):
            compare(f"4b i={i}",dot(r,c),T if i==0 else 0)
        right_eta = [-eta**(i+1)*evaluate(u,eta) for i in range(m)]
        right_lam = [sum(u[k]*(-1)**(i+k+1)/(i+k+2) for k in range(n)) for i in range(m)]
        for v,rhs in [(eta,right_eta),(lam,right_lam)]:
            vcoeff = matvec(adj(G),rhs)+[E.zero]
            for k in range(n):
                compare(f"5 {v} D^2*a'[{k}]",u[k].diff(v)*D-u[k]*D.diff(v),vcoeff[k])


def cosgrove_dale():
    group(3, "6a-9 C1-C14")
    for n in orders:
        line("n =",n)
        M,T,K = kernel_data(n)
        quadrature(n)
        higher_checks(n)
        vector = [eta**k for k in range(n)]
        keta = matvec(K,vector)
        V = [(-1)**k for k in range(n)]
        A,B,J = keta[0],dot(V,K[0]),dot(V,keta)
        kminus = matvec(K,V)
        t1 = T.diff(eta)
        compare("6a trace", t1, dot(vector,keta))
        compare("6a Ward", n*n*T, (1+eta)*t1,-(1+lam)*K[0][0])
        for i in range(n):
            for j in range(n):
                kij = K[i][j]
                compare(f"C3 [{i},{j}]",kij.diff(eta)*T-kij*t1,-keta[i]*keta[j])
                for a,b in ((1,0),(0,1)):
                    k = i+j
                    boundary = (a*eta+b)*eta**k + lam*(b-a)*(-1)**k - ((1+lam)*b if k==0 else 0)
                    compare(f"C1 [{i},{j}] {a},{b}",a*(k+1)*M[i][j]+(b*k*moment(k-1) if k else 0),boundary)
                    flow = a*(k+1)*kij
                    if i+1<n:
                        flow += b*(i+1)*K[i+1][j]
                    if j+1<n:
                        flow += b*(j+1)*K[i][j+1]
                    compare(f"C2 [{i},{j}] {a},{b}",T*flow,(a*eta+b)*keta[i]*keta[j],
                            lam*(b-a)*kminus[i]*kminus[j],-(1+lam)*b*K[i][0]*K[0][j])
        compare("C5 K00",K[0][0]*T,eta*A*A,-lam*B*B)
        compare("C5 B",B.diff(eta)*T-B*t1,-A*J)
        compare("C5 Kee",t1*T,(1+lam)*eta*A*A,-lam*(1+eta)*J*J)
        Hdet = det([[E.one/(i+j+1) for j in range(n)] for i in range(n)])
        c = Hdet[(0,0,0)]
        U = eta*(1+eta)*t1-n*n*eta*T
        V1 = U.diff(eta)*T-U*t1
        V2 = V1.diff(eta)*T-2*V1*t1
        compare("6b H'",V1,-lam*(1+lam)*B**2)
        compare("6b eta H'-H",eta*V1-U*T,-(1+lam)*eta**2*A**2)
        compare("6b last factor",-n*n*T*T+U*T-(1+eta)*V1,lam*(1+eta)**2*J**2)
        compare("6b H''",V2,2*lam*(1+lam)*A*B*J)
        lhs = (eta*(1+eta)*V2)**2
        rhs = 4*V1*(eta*V1-U*T)*(-n*n*T*T+U*T-(1+eta)*V1)
        compare("6c (tau/det(H))^6",lhs.quo_ground(c**6),rhs.quo_ground(c**6))


def moment_checks():
    b,l,r,h,t,alpha,beta = sp.symbols("b lower upper h t alpha beta")
    for k in range(7):
        def f(w):
            return (w-h)**(k+1)/(k+1)
        g = alpha*sp.integrate((t-h)**k,(t,b,r))-beta*sp.integrate((t-h)**k,(t,l,b))
        poly(f"2b k={k}",g,alpha*(f(r)-f(b)),-beta*(f(b)-f(l)))
        poly(f"A1 k={k}",g.subs(h,b),(alpha*(r-b)**(k+1)+beta*(l-b)**(k+1))/(k+1))
    s = sp.symbols("s0:7")
    for j in (2,3,4):
        for k in range(2*(4-j)+1):
            B = [[s[i+v+k] for v in range(j)] for i in range(j)]
            Z = [rr[1:-1] for rr in B[1:-1]]
            for i,v in [(0,0),(j-1,j-1),(0,j-1)]:
                rows0 = [i]+list(range(1,j-1))
                cols0 = [v]+list(range(1,j-1))
                mixed = det([[B[a][g] for g in cols0] for a in rows0])
                a0 = 0 if i==0 and v==0 else 2 if i==v else 1
                other = det([[s[k+a0+a+g] for g in range(j-1)] for a in range(j-1)])
                poly(f"A7 j={j} k={k} S[{i},{v}]",mixed,(-1)**((j-2)*int(i!=v))*other)
                if j>2:
                    poly("A7 Schur",mixed,det(Z)*B[i][v],-dot(B[i][1:-1],matvec(adj(Z),[u[v] for u in B[1:-1]])))


def quadrature(n):
    line("7-9 C7-C14 n =",n)
    m = n-1
    M,T,K = kernel_data(n)
    c = K[0]
    Pe = evaluate(c,eta)
    for i in range(n):
        for j in range(n):
            compare(f"C10 [{i},{j}]",M[i][j]+lam*(-1)**(i+j)/(i+j+1),eta*eta**i*eta**j/(i+j+1))
            multiple(f"C8 [{i},{j}]",c[0]*K[i][j]-c[i]*c[j],T)
    m2 = sum(c[i]*c[j]*(-1)**(i+j)/(i+j+1) for i in range(n) for j in range(n))
    multiple("7b C8",c[0]*T.diff(eta)-Pe**2,T)
    multiple("7a C9",c[0]*T.diff(lam)+m2,T)
    multiple("7a implicit",T.diff(eta)*m2+T.diff(lam)*Pe**2,T)
    G = [[moment(i+j+1) for j in range(m)] for i in range(m)]
    for i,row in enumerate(matrix_product(adj(G),G)):
        for j,v in enumerate(row):
            compare(f"B7 [{i},{j}]",v,int(i==j)*det(G))
    rem = [E.one]+[E.zero]*(m-1)
    for k in range(2*m+2):
        diff = moment(k)*c[m]**k-dot(rem,[moment(i) for i in range(m)])
        if k==2*m+1:
            defect = sum(c[i]*c[j]*moment(i+j+1) for i in range(n) for j in range(n))
            diff -= c[m]**(k-2)*defect
        multiple(f"8a-8b C12-C13 u^{k}",diff,T)
        rem = [(rem[i-1]*c[m] if i else E.zero)-rem[-1]*c[i] for i in range(m)]
    t = sp.Symbol("u")
    nodes = sp.symbols(f"r1:{n}")
    weights = sp.symbols(f"w1:{n}")
    P = prod(t-r for r in nodes)
    seq = [sum(w*r**i for r,w in zip(nodes,weights)) for i in range(2*n-1)]
    for i in range(n):
        poly(f"1c i={i}",sum(seq[i+j]*sp.expand(P).coeff(t,j) for j in range(n)),0)
    for i,r in enumerate(nodes):
        q = sp.div(P,t-r,t)[0]
        poly(f"C13 L{i}^2",sum(w*q.subs(t,v)**2 for w,v in zip(weights,nodes)),weights[i]*P.diff(t).subs(t,r)**2)
    for k in range(m+1):
        pos = list(map(sp.Integer,range(1,k+1)))
        neg = list(map(sp.Integer,range(-1,-(m-k)-1,-1)))
        for z in [Q(-1,2),Q(1,2)]:
            args = neg+pos+[z]
            def g(u):
                return 1/(1+u) if u>0 else 0
            def interp(v):
                return sum(g(r)*prod((v-s)/(r-s) for s in args[:-1] if s!=r) for r in args[:-1])
            diff = sum(g(v)/prod(v-s for s in args if s!=v) for v in args)
            equal("D1",g(z)-interp(z),diff*prod(z-r for r in args[:-1]))
            posargs = [v for v in args if v>0]
            negargs = [v for v in args if v<0]
            mixed = sum(g(v)/prod(v-s for s in negargs)/prod(v-s for s in posargs if v!=s) for v in posargs)
            equal("D2",diff,mixed)
            sign("D3",(-1)**k*diff,sp.sign(z) if posargs else 0)


def certified_nodes(n,c,P,spin,j,lo,hi):
    e,t = eta.as_expr(),sp.Symbol("u")
    cp = sum(f.as_expr().subs(lam.as_expr(),spin)*t**k for k,f in enumerate(c))
    mid = (lo+hi)/2
    approx = sp.Poly(cp.subs(e,mid),t,domain=sp.QQ)
    boxes = approx.intervals(eps=Q(1,10**8))
    equal("B4 degree",len(boxes),n-1)
    last = -1
    positive = 0
    for (u,v),mul in boxes:
        pad = Q(1,10**6)
        u,v = u-pad,v+pad
        require(mul==1 and last<u<v<lo and u*v>0,"node isolation")
        vals = []
        for z in (u,v):
            g = sp.Poly(cp.subs(t,z),e)
            if hi!=lo:
                equal("B4 boundary",g.count_roots(lo,hi),0)
            vals.append(g.eval(lo))
        sign(f"B4 ({u},{v})",prod(vals),-1)
        positive += int(bool(u>0))
        last = v
    equal("8c C14 positive nodes",positive,j-1)
    if hi!=lo:
        equal("C8 derivative zeros",P.diff().count_roots(lo,hi),0)
    sign("C8 tau_eta",P.diff().eval(lo),(-1)**(n-j))
    return positive


def higher_checks(n):
    M,T,K = kernel_data(n)
    c = K[0]
    m = n-1
    G = [[moment(i+j+1) for j in range(m)] for i in range(m)]
    for i in range(m):
        for v,want in [(eta,-eta**(i+1)*evaluate(c,eta)),
                       (lam,sum(c[k]*(-1)**(i+k+1)/(i+k+2) for k in range(n)))]:
            test = sum(moment(i+k+1)*(c[k].diff(v)*c[m]-c[k]*c[m].diff(v)) for k in range(n))
            compare(f"B6 {v} i={i}",test,c[m]*want)
    Lk = matvec(adj(G),[eta**k for k in range(m)])
    for j in range(n):
        r = sum(c[k]*comb(k,j)*(-1)**(k-j)*d**(m-k)/(2*j+1) for k in range(j,n))
        ell = sum(Lk[k]*comb(k,j)*(-1)**(k-j)*d**(m-k)/(2*j+1) for k in range(j,m))
        compare(f"D6 z^{2*j+1}",r.diff(eta)*c[m]-r*c[m].diff(eta),-eta*evaluate(c,eta)*(-1)**m*ell)
    e = eta.as_expr()
    for spin in (sp.S.One,Q(9,16)):
        def isolate_order(k):
            f = sp.Poly(det(hankel(k)).as_expr().subs(lam.as_expr(),spin),e)
            return [val for val,mul in f.intervals(inf=0,eps=Q(1,10**9))]
        big,small = isolate_order(n),isolate_order(n-1)
        for j,(a,b) in enumerate(small):
            sign(f"C11 {spin} j={j+1} left",a-big[j][1],1)
            sign(f"C11 {spin} j={j+1} right",big[j+1][0]-b,1)
    count = n-1
    r = sp.symbols(f"r0:{count}")
    v = sp.symbols(f"v0:{count}")
    z,c0 = sp.symbols("z c")
    block = [[(r[i]-z)*int(i==j) for j in range(count)]+[v[i]] for i in range(count)]+[list(v)+[c0-z]]
    for i in range(count):
        poly(f"C11 arrow i={i}",det(block).subs(z,r[i]),-v[i]**2*prod(r[j]-r[i] for j in range(count) if j!=i))


def curve_checks(n):
    T,c,J,A,Z,B = forms(n)
    l,h = lam.as_expr(),d.as_expr()
    def specialize(p):
        return p.as_expr().subs(eta.as_expr(),1)
    tau = specialize(T)
    polynomials = [specialize(f) for f in (A,Z,B)]
    for k,f in enumerate(polynomials):
        cases = [sp.discriminant(f,h),f.subs(h,0),f.subs(h,1),f.subs(h,-1),sp.Poly(f,h).LC()]
        cases += [sp.resultant(f,g,h) for g in polynomials[:k]]
        for j,r in enumerate(cases):
            equal(f"F14 eta=1 S[{k}] gcd[{j}]",sp.degree(sp.gcd(tau,r),l),0)
    X,Y,d0,p,q,J0,g,Z0,a,b,Zd,ad,bd = sp.symbols("x y d p q J eta S0 Sp Sm S0d Spd Smd")
    rhs = -I*n*p*J0*d0**(n-1)/(q*X*Z0)
    real = p*X*a/Z0
    im = -q*Y*b/Z0
    def along(f):
        return f.diff(Y)-g*Y/X*f.diff(X)-2*Y*(ad*f.diff(a)+bd*f.diff(b)+Zd*f.diff(Z0))
    Wp = g*a*Z0+2*X**2*(ad*Z0-a*Zd)
    Wm = b*Z0-2*Y**2*(bd*Z0-b*Zd)
    rational(f"F19 real n={n}",along(real),-p*Y*Wp/(X*Z0**2))
    rational(f"F19 imag n={n}",along(im),-q*Wm/Z0**2)
    rational("20 F19 projection",rhs*(real+I*im),
             -n*p*J0*Y*d0**(n-1)*b/(X*Z0**2)-I*n*p**2*J0*d0**(n-1)*a/(q*Z0**2))
    rational("21 projection",along(real)/(-2*Y),p*Wp/(2*X*Z0**2))
    multiple("F22 pole S(1)",(1+eta)*A.compose([(d,E.one)])**2-(1+lam)*Z.compose([(d,E.one)])**2,T)


def independent_bounds(n):
    z = sp.Symbol("z")
    H = sp.Matrix(n,n,lambda i,j:Q(1,i+j+1))
    w = [prod(1-Q(j*j,n*n) for j in range(1,i+1))*z**i/factorial(i)**2 for i in range(n)]
    for i,wi in enumerate(w):
        wn = prod(1-Q(j*j,(n+1)**2) for j in range(1,i+1))*z**i/factorial(i)**2
        sign(f"35 weight {i}",(wn-wi).coeff(z,i),0 if i==0 else 1)
    comp = H*sp.diag(*w)
    l,e = lam.as_expr(),eta.as_expr()
    tau = det(hankel(n)).as_expr()
    normalized = sp.cancel(tau.subs(e,n*n/z)*(z/n**2)**(n*n)/H.det())
    poly("34d radial polynomial",normalized,(sp.eye(n)-l*z*comp**2).det(method="berkowitz"))
    poly("34b reciprocal",tau,sp.cancel((-l)**n*e**(n*n)*tau.subs({e:1/e,l:1/l},simultaneous=True)))
    for r in (Q(18,25),Q(3,4)):
        delta = Q(n*n-1,2*n*n)*Q(16,25)
        w0 = Q(16,25)/r**2
        trace = sp.trace(comp.subs(z,w0)**2)
        upper = sum((delta/r**2)**i for i in range(2*n-1))
        sign("38c trace",upper-trace,1)
        sign("38c geometric",r**2/(r**2-delta)-upper,1)
        sign("38c exclusion",2*r**2/Q(9,25)-r**2/(r**2-delta),1)


def primitive(n, h, z, scale):
    return [sum(comb(i,j)*(-h)**(i-j)*(scale//(2*j+1))*z**(2*j+1)
                for j in range(i+1)) for i in range(n)]


def block(n, h, scale):
    def entry(k):
        return (scale//k)*((x*x-h)**k+L*(y*y-h)**k-(1+L)*(1-h)**k)
    return [[entry(i+j+1) for j in range(n)] for i in range(n)]


def bordered(n, h):
    s = lcm(*range(1,2*n))
    B = block(n,h,s)
    r = [(1-h)**i for i in range(n)]
    values = []
    for z in (x,y,R.one):
        F = primitive(n,h,z,s)
        values.append(-det([row+[v] for row,v in zip(B,F)]+[r+[0]]))
    return values


def forms(n):
    M,T,K = kernel_data(n)
    c = K[0]
    m = n-1
    def S(v):
        return sum(c[k]*d**(m-k)*sum(comb(k,h)*(-1)**(k-h)*(1+v*d)**h/(2*h+1)
                                    for h in range(k+1)) for k in range(n))
    J = sum(c[k]*eta**(k+1)/(k+1) for k in range(n))
    return T,c,J,S(eta),S(0),S(-1)


def to_xy(f, degree, scale):
    z = R.zero
    for (i,j,k),v in f.items():
        require(degree+k-i >= 0 and (v*scale).denominator == 1, ("scaling",i,j,k,v))
        z += int(v*scale)*(x*x-1)**i*L**j*(1-y*y)**(degree+k-i)
    return z


def border_flow():
    h,x0,y0,z,l = sp.symbols("h x y z lambda")
    for i in range(4):
        F = sum(comb(i,k)*(-h)**(i-k)*z**(2*k+1)*Q(1,2*k+1) for k in range(i+1))
        poly(f"A5 F_z[{i}]",F.diff(z),(z*z-h)**i)
        poly(f"A5 F_h[{i}]",F.diff(h),-i*previous if i else 0)
        poly(f"A5 r_h[{i}]",sp.diff((1-h)**i,h),-i*(1-h)**(i-1) if i else 0)
        previous = F
        for j in range(4):
            k = i+j+1
            u,v = x0*x0-h,y0*y0-h
            f = (u**k+l*v**k-(1+l)*(1-h)**k)/k
            poly(f"A5 B_x[{i},{j}]",f.diff(x0),2*x0*u**i*u**j)
            poly(f"A5 B_y[{i},{j}]",f.diff(y0),2*l*y0*v**i*v**j)
            Bprev = (u**(k-1)+l*v**(k-1)-(1+l)*(1-h)**(k-1))/(k-1) if k>1 else 0
            poly(f"A5 B_h[{i},{j}]",f.diff(h),-i*Bprev,-j*Bprev)


def borders():
    group(4, "10-16 A4-A6 D6-D15 E1-E4 27e-27f")
    border_flow()
    charts()
    primitive_checks()
    mixed_jets()
    for n in orders:
        test_integrals(n)
        direct_slopes(n)
        s = lcm(*range(1,2*n))
        line("n =",n,"s =",s,"B*=s(1+lambda)B F*=sF Q*=s^n(1+lambda)^(n-1)Q")
        B0,B1 = block(n,0,s),block(n,1,s)
        P = [[comb(i,j)*(-1)**(i-j) if j<=i else 0 for j in range(n)] for i in range(n)]
        PT = list(zip(*P))
        transformed = matrix_product(matrix_product(P,B0),PT)
        for i in range(n):
            equal(f"10a r1[{i}]",sum(P[i]),int(i==0))
            for j in range(n):
                compare(f"10a B1[{i},{j}]",B1[i][j],transformed[i][j])
        for z in (x,y,R.one):
            res = matvec(P,primitive(n,0,z,s))
            for i,v in enumerate(primitive(n,1,z,s)):
                compare(f"10a F1({z})[{i}]", v,res[i])
        T,c,J,Sp,S0,Sm = forms(n)
        detB = det(B1)
        compare("10b detB",detB,det(B0))
        compare("10b tau",detB,to_xy(T,n*n,s**n))
        values = bordered(n,1)
        unshifted = bordered(n,0)
        K = adj(B1)
        for z,form,v,w in zip((x,y,R.one),(Sp,Sm,S0),values,unshifted):
            compare(f"10b Q1({z})=Q0({z})",v,w)
            compare(f"10b adj({z})",v,dot(K[0],primitive(n,1,z,s)))
            compare(f"10b C*I({z})",v,z*to_xy(form,n*n-n,s**n))
        X,Y,W = values
        cols = list(zip(primitive(n,1,x,s),primitive(n,1,y,s)))
        row1,row2 = [1]+[0]*(n-1),[0]*(n-1)+[1]
        double = det([r+list(c0) for r,c0 in zip(B1,cols)]+[row1+[0,0],row2+[0,0]])
        compare("A6",detB*double,X*dot(K[-1],primitive(n,1,y,s)),-Y*dot(K[-1],primitive(n,1,x,s)))
        compare("12b",X**2+L*Y**2,(1+L)*W**2,detB*W)
        Xst,Wst = [v.compose([(L,R.zero)]) for v in (X,W)]
        for v,st in zip(values,[Xst,Wst,Wst]):
            compare("27f axis",v.compose([(y,R.one)]),st)
        compare("27e static",(Xst-Wst)*(x+1)**n,(Xst+Wst)*(x-1)**n)
        a0,b0 = (x+1)**n,(x-1)**n
        Xax,Yax,Wax = [f.compose([(y,R.one)]) for f in unshifted]
        compare("E36 TS real",Xax*(a0-b0),Wax*(a0+b0))
        compare("E36 TS twist",Yax,Wax)
        compare("E32 direct",(x*x-1)*((Xst-Wst).diff(x)*(Xst+Wst)-(Xst-Wst)*(Xst+Wst).diff(x)),2*n*(Xst-Wst)*(Xst+Wst))
        compare("27e xi",Xst*((x+1)**n-(x-1)**n),Wst*((x+1)**n+(x-1)**n))


def rational(tag, left, right):
    a,b = sp.fraction(sp.together(left))
    c,f = sp.fraction(sp.together(right))
    poly(tag,a*f,b*c)


def frame():
    u,v,r,s,t = sp.symbols("x y w12 w13 w23")
    ax,ay = u**2-1,1-v**2
    p1,p2,p3 = sp.symbols("R1 R2 R3")
    flow_x = v*r*p2-s*p3
    flow_y = u*r*p1-t*p3
    lap = u*ay*r*t*p1-ax*s*flow_x+v*ax*r*s*p2-ay*t*flow_y
    poly("E15-E16",lap,(ax*s**2+ay*t**2)*p3)
    z,b,dz,db,ddz = sp.symbols("xi barxi dxi dbarxi Dxi")
    sigma = z*b-1
    ell = -2/sigma
    dell = ell.diff(z)*dz+ell.diff(b)*db
    rational("E17",ell**2*z*b,(1-ell)**2-1)
    rational("E18",(dell*z+ell*dz)*(dell*b+ell*db)-dell**2,ell**2*dz*db)
    rational("E19",2*dell*dz,ell**2*(b*dz**2+z*dz*db))
    rational("E20",ell**2*dz*db*z-2*dell*dz,-ell**2*b*dz**2)
    F,W,df,dw,Df,Dw = sp.symbols("N W dN dW DN DW")
    f = F/W
    dfw = f.diff(F)*df+f.diff(W)*dw
    lapf = f.diff(F)*Df+f.diff(W)*Dw+dfw.diff(F)*df+dfw.diff(W)*dw
    rational("E21 D",W**3*lapf,W**2*Df-W*F*Dw-2*W*df*dw+2*F*dw**2)
    rational("E21 Gamma",W**4*dfw**2,W**2*df**2-2*W*F*df*dw+F**2*dw**2)
    p,q,X,Y,w,xx,xy,yy = sp.symbols("p q X Y W Bxx Bxy Byy",real=True)
    N = p*X-I*q*Y
    normal = sp.expand(N*sp.conjugate(N)-w**2)
    B = p**2*xx-q**2*yy
    re,im = sp.expand(2*sp.conjugate(N)*(B-2*I*p*q*xy)).as_real_imag()
    poly("E22 norm",normal,p**2*X**2,q**2*Y**2,-w**2)
    poly("E22 Re RHS",re,2*p*X*B,4*p*q**2*Y*xy)
    poly("E22 Im RHS",im,2*q*Y*B,-4*p**2*q*X*xy)
    l = sp.Symbol("lambda")
    def scaled(value):
        return sp.cancel((1+l)*sp.expand(value).subs({p**2:1/(1+l),q**2:l/(1+l)}))
    poly("E22 scale",scaled(normal),X**2,l*Y**2,-(1+l)*w**2)
    poly("E22 p",scaled(sp.cancel(re/p)),2*X*(xx-l*yy),4*l*Y*xy)
    poly("E22 -iq",scaled(sp.cancel(-im/q)),-2*Y*(xx-l*yy),4*X*xy)
    cayley = (z-1)/(z+1)
    transformed = (cayley+cayley.subs(z,b))*(cayley.diff(z)*ddz+cayley.diff(z,2)*dz**2)-2*(cayley.diff(z)*dz)**2
    rational("E23",transformed,4*(sigma*ddz-2*b*dz**2)/((z+1)**3*(b+1)))


def D(f):
    return ((x*x-1)*f.diff(x)).diff(x)+((1-y*y)*f.diff(y)).diff(y)


def Gamma(a,b):
    return (x*x-1)*a.diff(x)*b.diff(x)+(1-y*y)*a.diff(y)*b.diff(y)


def ernst():
    group(5, "2g-2i 25-26 E5-E25 E33-E35")
    coordinate_checks()
    frame()
    for n in orders:
        frame_from_block(n)
        raw = bordered(n,1)
        c = gcd(*(a for f in raw for a in f.values()))
        X,Y,W = [f.quo_ground(c) for f in raw]
        line("n =",n,"(X,Y,W)=Q*(x,y,1)/",c,"N=pX-iqY Nbar=pX+iqY")
        T = X**2+L*Y**2-(1+L)*W**2
        def A(f):
            return W**2*D(f)-W*f*D(W)-2*W*Gamma(f,W)+2*f*Gamma(W,W)
        def V(f):
            return W*f.diff(x)-f*W.diff(x),W*f.diff(y)-f*W.diff(y)
        def inner(u,v):
            return (x*x-1)*u[0]*v[0]+(1-y*y)*u[1]*v[1]
        u,v = V(X),V(Y)
        B = inner(u,u)-L*inner(v,v)
        C = inner(u,v)
        AX,AY = A(X),A(Y)
        require(T and AX and AY and B and C,"E22")
        re = compare(f"E22 n={n} p",T*AX,2*X*B,4*L*Y*C)
        im = compare(f"E22 n={n} -iq",T*AY,-2*Y*B,4*X*C)
        line("E22",n,re,im,re+im)


def frame_from_block(n):
    s = lcm(*range(1,2*n))
    B = block(n,0,s)
    detB,K = det(B),adj(B)
    z = [x,y,R.one]
    a = [R.one,L,1+L]
    eps = [1,1,-1]
    v = [[w**(2*k) for k in range(n)] for w in z]
    F = [primitive(n,0,w,s) for w in z]
    KV = [matvec(K,r) for r in v]
    kernel = [[dot(v[i],KV[j]) for j in range(3)] for i in range(3)]
    S = [[z[i]*dot(KV[i],F[j]) for j in range(3)] for i in range(3)]
    H = [[int(i==j)*detB-2*eps[j]*a[j]*S[i][j] for j in range(3)] for i in range(3)]
    line("25 E6-E15 n =",n,"B*=s(1+lambda)B0 H=det(B*) diag(gamma)^-1 O diag(gamma)")
    for i in range(n):
        for j in range(n):
            compare(f"E6 [{i},{j}]",(2*i+2*j+2)*B[i][j],
                    *(2*s*eps[k]*a[k]*z[k]**(2*(i+j+1)) for k in range(3)))
        for j in range(3):
            compare(f"E6 LambdaF [{i},{j}]",(2*i+1)*F[j][i],s*z[j]*v[j][i])
    for i in range(3):
        for j in range(3):
            compare(f"E7 [{i},{j}]",detB*(S[i][j]+S[j][i]),
                    *(2*eps[k]*a[k]*S[k][i]*S[k][j] for k in range(3)))
            compare(f"E8 [{i},{j}]",sum(eps[k]*a[k]*H[k][i]*H[k][j] for k in range(3)),
                    eps[i]*a[i]*int(i==j)*detB**2)
    for j,f in enumerate(bordered(n,1)):
        compare(f"E9 [{j}]",H[2][j],int(j==2)*detB,-2*eps[j]*a[j]*f)
    for k in range(n):
        lhs = detB*((k+1)*KV[2][k]-(k+1)*KV[2][k+1] if k+1<n else (k+1)*KV[2][k])
        compare(f"E13 t^{k}",lhs,*(s*a[i]*(z[i]**2-1)*KV[i][k]*kernel[i][2] for i in (0,1)))
    for k in (0,1):
        w = z[k]
        def quotient(f):
            return f.diff(w)*detB-f*detB.diff(w)
        for i in range(n):
            for j in range(n):
                compare(f"E10 {w} [{i},{j}]",quotient(K[i][j]),-2*s*w*a[k]*KV[k][i]*KV[k][j])
        for i in range(3):
            for j in range(3):
                if i!=k:
                    compare(f"E11 {w} [{i},{j}]",quotient(H[i][j]),-2*s*z[i]*a[k]*kernel[i][k]*H[k][j])
                else:
                    compare(f"E12 {w} [{i},{j}]",quotient(H[i][j]),
                            *(2*s*eps[h]*z[h]*a[h]*kernel[k][h]*H[h][j] for h in range(3) if h!=k))
        partial = sum(j*w**(2*j-2)*KV[2][j] for j in range(1,n))
        compare(f"E14 {w}",quotient(kernel[k][2]),2*w*partial*detB,-2*w*s*a[k]*kernel[k][k]*kernel[k][2])
        i = 1-k
        weight = x*x-1 if k==0 else 1-y*y
        other = 1-y*y if k==0 else x*x-1
        compare(f"E15 {w}",quotient(weight*kernel[k][2]),-2*s*w*a[i]*other*kernel[k][i]*kernel[i][2])


def coordinate_checks():
    x,y,l,h,m,a,r,z = sp.symbols("x y L h M a r Z")
    d0 = 1-y*y
    D0 = x*x-1
    rho = l*sp.sqrt(D0*d0)
    Z = l*x*y
    rx,ry,zx,zy = rho.diff(x),rho.diff(y),Z.diff(x),Z.diff(y)
    rational("2h E5 orthogonal",rx*ry+zx*zy,0)
    hx,hy = rx**2+zx**2,ry**2+zy**2
    rational("2h E5 hx",hx,l**2*(x*x-y*y)/D0)
    rational("2h E5 hy",hy,l**2*(x*x-y*y)/d0)
    rational("2h volume^2",rho**2*hx*hy,l**6*(x*x-y*y)**2)
    rational("2h flux x",rho**2*hy/hx,l**2*D0**2)
    rational("2h flux y",rho**2*hx/hy,l**2*d0**2)
    poly("2g R^2",rho**2+Z**2,l**2*(x*x+y*y-1))
    e = D0/d0
    aa = D0*e.diff(x)**2+d0*e.diff(y)**2
    bb = d0*e.diff(y)
    rational("E24 eta,eta",aa,4*e*(1+e)/d0)
    rational("E24 eta,y",bb,2*y*e)
    rational("E25",aa*d0-bb**2,4*e*x**2)
    rational("26",aa**2/(aa*d0-bb**2),4*e*(1+e)**2/(d0**2*x**2))
    sigma = r*r+a*a*y*y
    delta = r*r-2*m*r+a*a
    tt = -1+2*m*r/sigma
    tp = -2*m*a*r*d0/sigma
    pp = d0*(r*r+a*a+2*m*a*a*r*d0/sigma)
    rational("1a E33",tp**2-tt*pp,delta*d0)
    poly("E33 Delta",delta.subs(r,m+l*x).subs(a**2,m**2-l**2),l*l*D0)
    def twist(v):
        return (tp*tt.diff(v)-tt*tp.diff(v))/(delta*d0)
    psi = -2*m*a*y/sigma
    rational("E34 r",d0*twist(y),psi.diff(r))
    rational("E34 y",-delta*twist(r),psi.diff(y))
    rational("E35",-tt+I*psi,1-2*m/(r-I*a*y))
    p,q = sp.symbols("p q")
    rational("E35 Kerr",1-2*m/(m+m*p*x-I*m*q*y),(p*x-I*q*y-1)/(p*x-I*q*y+1))


def charts():
    A,B,W,D0,a,b,c,w0,dd0 = sp.symbols("ReN ImN W D dA dB dW W0 dD")
    N,Nbar = A+I*B,A-I*B
    norm = N*Nbar-W*(W+D0)
    poly("15a D12",(N-W)*(Nbar+W),norm,D0*W,2*I*B*W)
    poly("16 cross",(N-W)*(W+D0+Nbar)-(N+W)*(W+D0-Nbar),2*norm)
    equal("16 common zero",((W+D0-Nbar)/(W+D0+Nbar)).subs({A:0,B:0,W:0}),1)
    poly("16 denominator",(W+D0+Nbar).subs({A:0,B:0,W:0}),D0)
    t = sp.Symbol("t")
    expr = (N-W)/(N+W)
    def flow(f):
        return sum(f.diff(v)*g for v,g in [(A,a),(B,b),(W,c),(D0,dd0)])
    rational("D6 Cayley",flow(expr),2*(W*(a+I*b)-N*c)/(N+W)**2)
    rational("15b",flow(D0*W/((A+W)**2+B**2)).subs(D0,0),dd0*W/((A+W)**2+B**2))
    for s in (-1,1):
        pos = {D0:0,A:s*W,B:0}
        slope = sp.solve(flow(norm).subs(pos),a)[0]
        poly(f"15c D13 {s}",slope-s*c,s*dd0/2)
        angle = (N-s*W)/(N+s*W)
        rational(f"D14 eta {s}",flow(angle).subs(pos).subs({a:slope,b:0}),dd0/(4*W))
        rational(f"D14 y {s}",flow(angle).subs(pos).subs({a:0,c:0}),I*b/(2*s*W))
        rational(f"D14 Jacobian {s}",dd0/(4*W)*b/(2*s*W),s*b*dd0/(8*W**2))
    z = sp.Symbol("z")
    M,T,K = kernel_data(3)
    cn = [r.compose([(eta,E.one),(lam,E.one)]).as_expr() for r in K[0]]
    P = sum(r*(z**2-1)**k for k,r in enumerate(cn))/cn[-1]
    f = sp.integrate(P,(z,0,z))
    poly("D15 I",f,z**5/5-2*z**3/3+z/2)
    equal("D15 W",f.subs(z,1),Q(1,30))
    equal("D15 n=3 N",f.subs(z,sp.sqrt(2))/sp.sqrt(2),-f.subs(z,1))
    equal("D15 n=1 N",sp.sqrt(2)/sp.sqrt(2),1)


def primitive_checks():
    w,z,u,r,h = sp.symbols("w z u r h",positive=True)
    a = sp.symbols("a0:4")
    for j in range(4):
        F = sp.integrate((w**2-1)**j,(w,0,z))
        f = sp.cancel(F/z)
        if j:
            poly(f"23 j={j}",(2*j+1)*f+2*j*last,(z**2-1)**j)
        last = f
        d1 = sp.binomial(-Q(1,2),j)
        e1 = (2*j+1)*d1
        if j:
            equal(f"E2 j={j}",e1/e0,-Q(2*j+1,2*j))
        e0 = e1
        poly(f"E3 24 j={j}",F*e1,z*sum(sp.binomial(-Q(1,2),k)*(z*z-1)**k for k in range(j+1)))
        rational(f"D11 k={j}",(-1)**j*sp.diff((1+h*u)**(-Q(1,2)),u,j)*sp.sqrt(1+h*u),
                 sp.rf(Q(1,2),j)*h**j/(1+h*u)**j)
    s = sp.Symbol("s")
    p = sum(v*s**k for k,v in enumerate(a))
    I0 = sp.integrate(p.subs(s,w**2),(w,0,z))
    R0 = sp.cancel(I0/z).subs(z,sp.sqrt(s))
    poly("12a R",R0+2*s*R0.diff(s),p)
    poly("12a D7",(s*R0**2).diff(s),p*R0)
    U = (s-1)*p
    quotient,rem = sp.div(U.subs(s,-r)-U,s+r,s)
    poly("12c D8 remainder",rem,0)
    poly("D8 value",(1+r)*quotient.subs(s,1),U.subs(s,-r))
    poly("D8 integrand",p*U.subs(s,-r),p*(s+r)*quotient,(s-1)*p**2)
    equal("D9",sp.integrate(2/(1+w*w),(w,0,sp.oo)),sp.pi)
    poly("D9 endpoint",sp.diff(2*I0,z),2*p.subs(s,z*z))
    C = sp.symbols("C1:5")
    Qz = sum(C[j]*sp.integrate((w*w-1)**j,(w,0,z)) for j in range(4))
    Hori = sum(z*C[j]/((2*j+1)*sp.binomial(-Q(1,2),j))*
               sum(sp.binomial(-Q(1,2),k)*(z*z-1)**k for k in range(j+1)) for j in range(4))
    poly("24 E3 YH",Qz,Hori)


def multiple(tag, f, T):
    q,r = f.div(T)
    require(not r, (tag,r))
    line(tag, "/tau =",q)
    compare(tag,f,T*q)
    return q


def coefficient_test(tag, parts, T, degree):
    diff = parts[0]-sum(parts[1:])
    require(diff.degree(d) <= degree, (tag,"degree"))
    count = 0
    for k in range(degree+1):
        v = [f.coeff_wrt(d,k) for f in parts]
        f = v[0]-sum(v[1:])
        q,r = f.div(T)
        require(not r,(tag,k,r))
        count += int(bool(q))
        line(tag,"d^"+str(k),"delta =",f,"| /tau =",q,"| rem =",r)
        compare(f"{tag} d^{k}",*v,T*q)
    line(tag,"powers",degree+1,"nonzero before tau=0",count)


def binomial_half(signum, k):
    return sp.QQ(prod(signum-2*j for j in range(k)),2**k*factorial(k))


def curve():
    group(6, "9 17-21 F1-F20 G2 G7-G8 G18-G19 | S*=C*S")
    conic_geometry()
    for n in orders:
        line("n =",n)
        m = n-1
        T,c,J,A,Z,B = forms(n)
        curve_checks(n)
        branch_signs(n,T,c,A,Z,B)
        arc_product(n)
        for e in (1,2):
            exact_conic(n,e)
        signed_curve(n,T,c,J,A,Z,B)
        S00 = Z.coeff_wrt(d,0)
        for v,S,name in [(eta,A,"+"),(0,Z,"0"),(-1,B,"-")]:
            line("F1",name,S)
            independent = sum(c[k]*comb(k,h)*power(v,h)*d**(m-k+h)*
                              sum((E.one*comb(k-h,j)*(-1)**(k-h-j))/(2*h+2*j+1) for j in range(k-h+1))
                              for k in range(n) for h in range(k+1))
            compare("F1 "+name,S,independent)
            compare("F2 constant "+name,S.coeff_wrt(d,0),c[m]*sum(E.one*comb(m,h)*(-1)**(m-h)/(2*h+1) for h in range(n)))
            compare("F2 leading "+name,S.coeff_wrt(d,m),sum(c[k]*power(v,k)/(2*k+1) for k in range(n)))
        a,b,z = (1+eta*d)*A*A,lam*(1-d)*B*B,(1+lam)*Z*Z
        compare("F3 free eta",a+b,z,T*d**n*Z)
        compare("F3 d^n",(a+b-z).coeff_wrt(d,n),T*S00)
        coefficient_test("F3",[a+b,z],T,2*m+1)
        compare("F4 p^2+q^2=1",a+b-T*d**n*Z,z)
        xp = []
        ym = []
        for v,S,name,terms in [(eta,A,"+",xp),(-1,B,"-",ym)]:
            for k in range(2*n+1):
                expansion = sum(S.coeff_wrt(d,j)*binomial_half(1,k-j)*power(v,k-j)
                                for j in range(min(k,m)+1))
                terms.append(expansion-Z.coeff_wrt(d,k))
                value = E.zero
                if k>=n:
                    r = k-n
                    value = sum(c[j]*power(v,j+r+1)/(j+r+1) for j in range(n))*binomial_half(-1,r)/2
                compare(f"F5 {name} d^{k}",expansion,Z.coeff_wrt(d,k),value)
        for a0 in (1,-1):
            for b0 in (1,-1):
                line("F6",a0,b0)
                for k in range(n+1):
                    compare(f"F6 2p d^{k}",2*a0*xp[k],a0*J if k==n else 0)
                    compare(f"F6 -2iq*lambda d^{k}",2*lam*b0*ym[k],-b0*J if k==n else 0,b0*T if k==n else 0)


def endpoint_signs(n,T,c,J,A,Z,B):
    e = eta.as_expr()
    def polynomial(f,spin):
        return sp.Poly(f.as_expr().subs(lam.as_expr(),spin),e,domain=sp.QQ)
    for spin in (sp.S.One,Q(9,16)):
        P = polynomial(T,spin)
        bound = P.intervals(eps=Q(1,10**9),inf=0)
        require(len(bound)==n,(n,spin,bound))
        line("F22 lambda =",spin)
        for j,((lo,hi),mult) in enumerate(bound,1):
            line("j =",j,"eta",lo,hi)
            equal("multiplicity",mult,1)
            count = certified_nodes(n,c,P,spin,j,lo,hi)
            eps = (-1)**(n-1-count)
            def at(tag,f,expected):
                g = polynomial(f,spin)
                if hi!=lo:
                    equal(tag+" zeros",g.count_roots(lo,hi),0)
                sign(tag,g.eval(lo),expected)
                return sp.sign(g.eval(lo))
            at("C",c[-1],(-1)**(n-1))
            at("C*J",J,eps)
            at("C*P(0)",c[0],eps)
            at("C*P(-1)",evaluate(c,-1),1)
            s0 = at("C*S0(1)",Z.compose([(d,E.one)]),1)
            spx = at("C*S+(1)",A.compose([(d,E.one)]),eps)
            at("C*S-(1)",B.compose([(d,E.one)]),1)
            actual = s0*spx
            equal("14 sign xi",actual,eps)
            line("xi =",actual,"E =",0 if actual==1 else "pole")


def wronskians():
    group(7, "F21-F26 | P*=C*P")
    for n in orders:
        line("n =",n)
        m = n-1
        T,c,J,A,Z,B = forms(n)
        Ap,Zp,Bp = A.diff(d),Z.diff(d),B.diff(d)
        leftp = eta*A*Z+2*(1+eta*d)*(Ap*Z-A*Zp)
        leftm = lam*(B*Z-2*(1-d)*(Bp*Z-B*Zp))
        rightp = n*J*d**m*B
        rightm = n*J*d**m*A
        Fp,Fm = leftp-rightp,leftm-rightm
        coefficient_test("F21+",[leftp,rightp],T,2*m)
        coefficient_test("F21-",[leftm,rightm],T,2*m)
        compare("F21+ d^m",Fp.coeff_wrt(d,m),0)
        compare("F21- d^m",Fm.coeff_wrt(d,m),-n*T*Z.coeff_wrt(d,0))
        Pe,P0,Pm = evaluate(c,eta),c[0],evaluate(c,-1)
        compare("F22 S-(1)",B.compose([(d,E.one)]),Pm)
        multiple("F22 d=1",lam*Pm*Z.compose([(d,E.one)])-n*J*A.compose([(d,E.one)]),T)
        multiple("F22 squared",(1+lam)*n**2*J**2-lam**2*(1+eta)*Pm**2,T)
        endpoint_signs(n,T,c,J,A,Z,B)
        multiple("F23 a=1",(1+eta)*Pe**2-(1+lam)*P0**2,T)
        multiple("F23 a=0",eta*Pe**2-lam*Pm**2,T)
        multiple("F24 product",n*Pe*J-(-1)**m*lam*P0*Pm,T)
        multiple("F24 square",n**2*J**2-lam*eta*P0**2,T)
        weighted = (1+eta*d)*A**2+lam*(1-d)*B**2
        norm = weighted-(1+lam)*Z**2
        compare("F25",weighted.diff(d),eta*A**2,-lam*B**2,2*(1+eta*d)*A*Ap,2*lam*(1-d)*B*Bp)
        compare("F26.1",A*Fp-B*Fm,Z*weighted.diff(d),-2*Zp*weighted)
        compare("F26.2",A*Fp-B*Fm,Z*norm.diff(d),-2*Zp*norm)
        compare("F26.3",A*Fp-B*Fm,T*d**m*Z*(n*Z-d*Zp))


def conic_geometry():
    t,e,Y,v = sp.symbols("t eta Y v")
    X = 1+t*(Y-1)
    poly("F7",X**2+e*Y**2-(1+e),(Y-1)*(2*(t+e)+(t*t+e)*(Y-1)))
    Y0 = 1-2*(t+e)/(t*t+e)
    X0 = sp.cancel(X.subs(Y,Y0))
    rational("F8 d",1-Y0**2,4*t*(t-1)*(t+e)/(t*t+e)**2)
    rational("F16",Y0.diff(t)/X0,-2/(t*t+e))
    for z,a,b in [(-e,1,1),(0,1,-1),(1,-1,-1),(sp.oo,-1,1)]:
        for f,expected in [(X0,a),(Y0,b)]:
            equal(f"F9 {z}",sp.limit(f,t,sp.oo) if z==sp.oo else sp.cancel(f.subs(t,z)),expected)
    p,q,Z,A,B,X,Y = sp.symbols("p q Z A B X Y")
    N = p*X*A-I*q*Y*B
    Nc = p*X*A+I*q*Y*B
    poly("F15 sum",N+Nc,2*p*X*A)
    poly("F15 difference",N-Nc,-2*I*q*Y*B)
    rational("F18",(p+I*p**2/q)/(p-I*q),I*p/q)
    e1,e2,e3,e4,z1,z2 = sp.symbols("a b c e z w")
    T = lambda z:(e1*z+e2)/(e3*z+e4)
    rational("G21",T(z1)-T(z2),(e1*e4-e2*e3)*(z1-z2)/((e3*z1+e4)*(e3*z2+e4)))
    for n in orders:
        k = 2*n-1
        u = sp.symbols(f"u0:{k+1}")
        w = sp.symbols(f"w0:{k+1}")
        f,g = [sum(co[j]*t**j*v**(k-j) for j in range(k+1)) for co in [u,w]]
        jac = f.diff(t)*g.diff(v)-f.diff(v)*g.diff(t)
        poly(f"homogeneous Jacobian n={n}",jac.subs(v,1),k*(f.diff(t)*g-f*g.diff(t)).subs(v,1))



def spectral_pair(n):
    e,b,t,l = sp.symbols("eta b2 t lambda")
    m,N = n-1,2*n-1
    A = t*(t-1)*(t+e)
    def op(f):
        return sp.expand(A*sp.diff(f,t,2)-m*A.diff(t)*sp.diff(f,t)+N*m*t*f)
    basis = [op(t**k) for k in range(N+1)]
    for k,col in enumerate(basis):
        expected = (k-m)*(k-N)*t**(k+1)+(e-1)*k*(k-N)*t**k
        if k:
            expected += e*k*(n-k)*t**(k-1)
        poly(f"G6 t^{k}",col,expected)
    D0 = sp.Matrix(n,n,lambda i,j:basis[j].coeff(t,i))
    Qb = sp.expand((D0+b*sp.eye(n)).det(method="berkowitz"))
    line("G8 det(D+b2 I) =",Qb)
    def solve(lo,hi):
        w = [sp.S.Zero]*(N+2)
        w[hi] = sp.S.One
        for k in range(hi,lo,-1):
            w[k-1] = sp.expand(-((b+basis[k].coeff(t,k))*w[k]+e*(k+1)*(m-k)*w[k+1])/basis[k-1].coeff(t,k))
        f = sum(w[k]*t**k for k in range(lo,hi+1))
        line("G4",lo,hi,f)
        full = sp.expand(op(f)+b*f)
        div,rem = sp.div(full,Qb,b)
        require(rem==0 and div!=0,("G4",lo,hi,rem))
        poly(f"G4 {lo}..{hi}",full,div*Qb)
        return f
    V,U = solve(0,m),solve(n,N)
    W = sp.expand(U.diff(t)*V-U*V.diff(t))
    div,rem = sp.div(W-n*A**m,Qb,b)
    poly("G1,G3 W",W,n*A**m,div*Qb)
    require(rem==0,"Wronskian")
    B = sp.diff(U,t,2)*V.diff(t)-U.diff(t)*sp.diff(V,t,2)
    rel = A*B-(N*m*t+b)*W
    div,rem = sp.div(sp.expand(rel),Qb,b)
    require(rem==0,"accessory")
    poly("G3 accessory",A*B,(N*m*t+b)*W,div*Qb)
    chi = sp.Symbol("chi")
    pts = [(U.subs(t,z),V.subs(t,z)) for z in (-e,0,1)]+[(1,0)]
    def wedge(i,j):
        x1,y1 = pts[i]
        x2,y2 = pts[j]
        return x1*y2-y1*x2
    cross = sp.expand(chi*wedge(0,3)*wedge(1,2)-wedge(0,2)*wedge(1,3))
    cross = sp.rem(cross,Qb,b)
    line("28a from U,V",cross,"= 0")
    elim = sp.Poly(sp.resultant(Qb,cross,b),chi)
    require(elim.degree()==n,"G resultant")
    line("G20 leading",sp.factor(elim.LC()))
    line("G20 spectrum",sp.cancel(elim.as_expr()/elim.LC()))
    return e,b,t,l,U,V,Qb,elim


def conic_two(e,b,t,l,U,V,Qb):
    U,V,Qb = [sp.expand(f.subs(e,1)) for f in (U,V,Qb)]
    line("G22-G31 n=2 eta=1")
    poly("G22",Qb,b**2-3)
    poly("G23 U",U,t**2*(t+b))
    poly("G23 V",V,t-b/3)
    def mod(tag,left,right):
        L0 = sp.expand(left)
        R0 = sp.expand(right)
        quotient,rem = sp.div(L0-R0,Qb,b)
        require(rem==0,(tag,rem))
        poly(tag,L0,R0,quotient*Qb)
    mod("G23 W",sp.diff(U,t)*V-U*sp.diff(V,t),2*t*(t-1)*(t+1))
    mod("G23 U(b/3)",U.subs(t,b/3),4*b/9)
    vals = [(U.subs(t,j),V.subs(t,j)) for j in (-1,0,1)]+[(sp.S.One,sp.S.Zero)]
    for j,v in enumerate([3-2*b,0,3+2*b]):
        mod(f"G24 w{j+1}",vals[j][0],v*vals[j][1])
    def wedge(j,k):
        return vals[j][0]*vals[k][1]-vals[k][0]*vals[j][1]
    mod("G24 chi",wedge(0,2)*wedge(1,3),(8-4*b)*wedge(0,3)*wedge(1,2))
    pencil = sp.Matrix(2,2,lambda j,k:(1-(-1)**(j+k)*l)/(j+k+1))
    eq = sp.expand(12*pencil.det())
    poly("G25",eq,l**2-14*l+1)
    chi = sp.rem(wedge(0,2)*wedge(1,3)*sp.invert(wedge(0,3)*wedge(1,2),Qb,b),Qb,b)
    p2 = sp.invert(chi,Qb,b)
    q2 = 1-p2
    rhs = sp.rem(q2*sp.invert(p2,Qb,b),Qb,b)
    mod("G25 lambda",eq.subs(l,rhs),0)
    roots = [(beta,sp.sqrtdenest(sp.sqrt(rhs.subs(b,beta)))) for beta in sp.solve(Qb,b)]
    r = sp.simplify(sp.interpolate(roots,b))
    line("G26 chi p^2 q^2 q/p",chi,p2,q2,r)
    poly("G26 p2",p2,(2+b)/4)
    poly("G26 q2",q2,(2-b)/4)
    poly("G26 q/p",r,2-b)
    mod("G26 p",p2*(1+r**2),1)
    mod("G26 q",q2,p2*r**2)
    mod("G26 p/q",(2+b)*r,1)
    z,h = sp.symbols("z d")
    B = sp.Matrix(2,2,lambda i,j:(p2*h**(i+j+1)+q2*(-h)**(i+j+1))/(i+j+1))
    F = sp.Matrix([z,z**3/3-z])
    Q1 = sp.expand(F.row_join(B[:,1:]).det())
    mod("G27 det",B.det(),0)
    poly("G27 Q1",Q1,h**2*z*(3+b*h-z**2)/6)
    A,g = t*(t**2-1),t**2+1
    X0,Y0 = -t**2-2*t+1,t**2-2*t-1
    poly("F8 X",X0**2-g**2,4*A)
    poly("F8 Y",g**2-Y0**2,4*A)
    mod("G28 U^2",U**2,t**6+2*b*t**5+3*t**4)
    mod("G28 3V^2",3*V**2,3*t**2-2*b*t+1)
    mod("G28 UV",U*V,t**4+2*b*t**3/3-t**2)
    mod("G29 D",g*(g**2+2*b*A),U**2+3*V**2)
    mod("G29 X",X0*(g**2+2*(b-1)*A),3*V**2-U**2-2*b*r*U*V)
    mod("G29 Y",Y0*(g**2+2*(b+1)*A),U**2-3*V**2-2*b*(2+b)*U*V)
    def border(w):
        return Q1.subs({h:4*A/g**2,z:w})
    left = (border(X0/g)-I*r*border(Y0/g))*(U+I*b*V)
    right = border(1)*(1+I*r)*(I*b*V-U)
    al,bl = sp.fraction(sp.together(left))
    ar,br = sp.fraction(sp.together(right))
    mod("G30 Xi/p",al*br,ar*bl)
    for beta in sp.solve(Qb,b):
        pv = sp.sqrt(p2.subs(b,beta))
        line("G31 b2 =",beta,"chi =",chi.subs(b,beta),"lambda =",rhs.subs(b,beta))
        sign("p^2",p2.subs(b,beta),1)
        sign("q^2",q2.subs(b,beta),1)
        Qe = Q1.subs({h:1,b:beta})
        W = Qe.subs(z,1)
        N0 = pv*Qe.subs(z,sp.sqrt(2))
        sign("W",W,1)
        equal("xi^2",N0**2,W**2)
        sign("N",N0,sp.sign(beta))
        equal("xi",sp.sqrtdenest(N0/W).simplify(),sp.sign(beta))
        equal("N-W" if beta>0 else "N+W",sp.sqrtdenest(N0-sp.sign(beta)*W),0)
        line("E",0 if sp.sign(N0)==1 else "pole")


def spectrum():
    group(8, "28-30 G1-G31")
    for n in orders:
        line("n =",n)
        factorial_products(n)
        M,T,K = kernel_data(n)
        h = [[E.one/(i+j+1) for j in range(n)] for i in range(n)]
        kappa = [factorial(n+j)//(factorial(n-j-1)*factorial(j)**2) for j in range(n)]
        C = [(-1)**j*kappa[j] for j in range(n)]
        R0 = [[C[i]*h[i][j]*(-eta)**j for j in range(n)] for i in range(n)]
        Hinv = [[C[i]*h[i][j]*C[j] for j in range(n)] for i in range(n)]
        Id = matrix_product(h,Hinv)
        square = matrix_product(R0,R0)
        B = matrix_product(Hinv,[[(-eta)**(i+j)*h[i][j] for j in range(n)] for i in range(n)])
        z = sp.Symbol("z")
        for i in range(n):
            num = (-1)**(n-1-i)*kappa[i]*prod(z-k-1 for k in range(n) if k!=i)
            parts = [Q(C[i]*C[j],i+j+1)*prod(z+k for k in range(n) if j!=k) for j in range(n)]
            poly(f"G11-G13 i={i}",num,*parts)
            for j in range(n):
                compare(f"G10 [{i},{j}]",(-1)**(i+j)*M[i][j],eta*(-eta)**(i+j)*h[i][j],-lam*h[i][j])
                compare(f"G14 [{i},{j}]",Id[i][j],int(i==j))
                compare(f"G15 [{i},{j}]",square[i][j],B[i][j])
                compare(f"G16 L^-1 R L [{i},{j}]",(-1)**(i+j)*R0[i][j]*kappa[j]*eta**i,
                        kappa[i]*kappa[j]*eta**(i+j)*h[i][j])
        S = det([[eta*square[i][j]-int(i==j)*lam for j in range(n)] for i in range(n)])
        normalized = T.quo_ground(det(h)[(0,0,0)])
        compare("G17",normalized,S)
        e,b,t,l,U,V,Qb,elim = spectral_pair(n)
        direct = normalized.as_expr().subs({eta.as_expr():e,lam.as_expr():l})
        poly("G20 ODE vs moments",elim.as_expr(),(-1)**n*elim.LC()*direct.subs(l,elim.gens[0]-1))
        chi = sp.Symbol("chi")
        poly("G20 chi",direct.subs(l,chi-1),S.as_expr().subs({eta.as_expr():e,lam.as_expr():chi-1}))
        r = sp.Symbol("r")
        w = (1-I*r,1+I*r,-1+I*r,-1-I*r)
        poly("G19-G20",(w[0]-w[2])*(w[1]-w[3]),(1+r**2)*(w[0]-w[3])*(w[1]-w[2]))
        if n==2:
            conic_two(e,b,t,l,U,V,Qb)


def farfield(n):
    m = n-1
    t,s,p,q,mu = sp.symbols("t s p q mu")
    rod = sp.cancel(Q(factorial(m+1),factorial(2*m+1))*sp.diff(t**(m+1)*(t-1)**m,t,m)/t)
    equal("E26 monic",sp.expand(rod).coeff(t,m),1)
    for k in range(m):
        equal(f"E27 t^{k}",sp.integrate(t**(k+1)*rod,(t,0,1)),0)
    equal("E28",sp.integrate(rod.subs(t,t**2),(t,0,1)),rod.subs(t,0)/n)
    for j in range(m):
        for k in range(n):
            h = j+k+2
            compare("E29",moment(h-1)*h,eta**h,-lam*(-1)**(h-1))
    X,Y,W = bordered(n,1)
    var = x.as_expr()
    degree = X.degree(x)
    def lead(f,k):
        return f.coeff_wrt(x,degree-k).as_expr().subs({y.as_expr():mu,L.as_expr():q**2/p**2})
    den = [p*lead(X,k)-I*q*lead(Y,k) for k in range(4)]
    c = []
    for k in range(4):
        c.append(sp.cancel((lead(W,k)-sum(den[k-j]*c[j] for j in range(k)))/den[0]))
    line("H9 F(1/x)",*c)
    a = p/n
    M0 = sp.Symbol("M_g",positive=True)
    Lf = M0*p/n
    rational("2f U_E 1/R",-2*Lf*c[1],-2*M0)
    rational("2f Psi 1/R^2",sp.cancel(-2*Lf**2*(c[2]-c[2].xreplace({I:-I}))/(2*I)),-2*q*M0**2*mu)
    equal("E30 1/x",a*c[1],1)
    equal("E31 1/x^2",a**2*c[2],I*q*mu)
    poly("27d E31",sp.cancel(2*a*a*(c[1]**2-c[2])),2*(1-I*q*mu))
    coeff = sp.expand(sp.cancel(a**3*(c[3]-(1-mu**2)*c[1]/2)))
    B = sp.rem(coeff,p*p+q*q-1,p)
    bp,bt = B.subs(mu,1),B.subs(mu,0)
    line("H9 B",B)
    poly("H12 angular",sp.diff((1-mu**2)*sp.diff(B,mu),mu)+6*B,-2)
    poly("H12 shape",B,bt*(1-mu**2),bp*mu**2)
    poly("H12 trace",4*bt+2*bp,-2)
    quad = sp.expand((2*bp-1-(4*bt+2*bp-1)/3)/2)
    poly("H18",quad,bp)
    poly("33b from Q",quad,-q*q-Q(n*n-1,3*n*n)*(1-q*q))
    if n>1:
        independent = {2:Q(3,4),3:Q(19,27),4:Q(11,16)}
        poly("H18 TS quadrupole",quad,independent[n]*(1-q*q)-1)
    ax = sp.Symbol("x")
    up,down = (ax+1)**n,(ax-1)**n
    rational("E32",(ax**2-1)*sp.diff(down/up,ax)/(down/up),2*n)
    ts = [ax,(ax**2+1)/(2*ax),ax*(ax**2+3)/(3*ax**2+1),(ax**4+6*ax**2+1)/(4*ax*(ax**2+1))]
    rational("E36",(up+down)/(up-down),ts[m])
    poly("E37",(up+down)**2-(up-down)**2,4*up*down)
    poly("E38",sp.diff((2*t-t*t)*sp.diff(t**n,t),t),2*n*n*t**(n-1),-n*(n+1)*t**n)


def metric_derivatives():
    r,z,f,m,a,b,c,g,ar,az,bz,cr,cz,gz = sp.symbols("rho z f M fr fz Pr Pz frr frz fzz Prr Prz Pzz")
    def derivative(w,values):
        return sum(w.diff(i)*v for i,v in zip((r,f,a,b,c,g),values))
    def dr(w):
        return derivative(w,(1,a,ar,az,cr,cz))
    def dz(w):
        return derivative(w,(0,b,az,bz,cz,gz))
    real = f*(ar+bz+a/r)-a*a-b*b+c*c+g*g
    imag = f*(cr+gz+c/r)-2*a*c-2*b*g
    rational("H6 curl omega",dr(r*c/f**2)-dz(-r*g/f**2),r*imag/f**3)
    rr = r*(a*a-b*b+c*c-g*g)/(2*f*f)
    zz = r*(a*b+c*g)/(f*f)
    rational("H6 curl 2gamma",dr(zz)-dz(rr),r*(b*real+g*imag)/f**3)
    R2 = r*r+z*z
    ir,iz = r/R2,z/R2
    rational("H13 rho",ir.diff(r)**2+iz.diff(r)**2,1/R2**2)
    rational("H13 Z",ir.diff(z)**2+iz.diff(z)**2,1/R2**2)
    rational("H13 mixed",ir.diff(r)*ir.diff(z)+iz.diff(r)*iz.diff(z),0)
    gamma = -m*m*r*r/(2*R2**2)
    rational("H16 rho",gamma.diff(r),m*m*r*(r*r-z*z)/R2**3)
    rational("H16 Z",gamma.diff(z),2*m*m*r*r*z/R2**3)
    phi = sp.Symbol("phi")
    coords = [r,z,phi]
    gamma = sp.Function("G")(r,z)
    metric = [sp.exp(2*gamma),sp.exp(2*gamma),r**2]
    def conn(i,j,k):
        return ((metric[i].diff(coords[j]) if i==k else 0)
                +(metric[i].diff(coords[k]) if i==j else 0)
                -(metric[j].diff(coords[i]) if j==k else 0))/(2*metric[i])
    lap = gamma.diff(r,2)+gamma.diff(z,2)
    for i,want in enumerate((-lap+gamma.diff(r)/r,-lap-gamma.diff(r)/r,0)):
        val = sum(conn(j,i,i).diff(coords[j])-conn(j,i,j).diff(coords[i])+
                  sum(conn(j,j,k)*conn(k,i,i)-conn(j,i,k)*conn(k,j,i) for k in range(3)) for j in range(3))
        equal(f"H17 R{i}{i}",sp.simplify(val),want)
    s,mu,Bt,Bp,j = sp.symbols("s mu Bt Bp J")
    B = Bt*(1-mu**2)+Bp*mu**2
    F0 = m*s+I*j*mu*s**2+B*s**3
    Fc = F0.xreplace({I:-I})
    lapF = s**4*F0.diff(s,2)+s**2*sp.diff((1-mu**2)*F0.diff(mu),mu)
    field = sp.expand((F0*Fc-1)*lapF-2*Fc*(s**4*F0.diff(s)**2+s**2*(1-mu**2)*F0.diff(mu)**2))
    poly("H11-H12",field.coeff(s,5),-4*Bt,-2*Bp,-2*m**3)
    mass = sp.series((F0+Fc)/(2*s*(1-F0*Fc)),s,0,3).removeO()
    poly("H14",mass,m,(B+m**3)*s**2)
    trace = 4*Bt+2*Bp-m**3
    poly("H15-H18",(2*Bp-m**3-trace/3).subs(Bt,-(m**3+Bp)/2),2*Bp)


def radius_coefficients(n):
    z,k = sp.symbols("delta k")
    factor = Q(n*n-1,2*n*n)
    v = []
    for i in range(n):
        wk = Q(factorial(n+i),n*factorial(n-i-1)*factorial(i)**2)*(z/(n*n*factor))**i
        alt = prod((1-Q(j*j,n*n))*z/factor for j in range(1,i+1))/sp.Integer(factorial(i)**2)
        poly(f"34c i={i}",wk,alt)
        v.append(wk)
    theta = sp.Symbol("theta")
    poly("36a",sp.det(sp.Matrix([[theta-1,-sp.sqrt(v[1])/2],[-sp.sqrt(v[1])/2,theta-v[1]/3]])),
         (theta-1)*(theta-2*z/3),-z/2)
    poly("36b",1+v[1]/2+v[1]**2/9,1+z+(2*z/3)**2)
    trace = sp.expand(sum(v[i]*v[j]/(i+j+1)**2 for i in range(n) for j in range(n)))
    for i in range(2*n-1):
        ck = Q(2**i*comb(2*i,i),factorial(i+1)**2)
        equal("36c binomial",sum(comb(i,j)**2 for j in range(i+1)),comb(2*i,i))
        diff = ck-trace.coeff(z,i)
        sign(f"36c k={i}",diff,0 if diff==0 else 1)
        sign("36c 1-ck",1-ck,0 if ck==1 else 1)
    poly("36c ratio",(k+1)*(k+2)**2-4*(2*k+1),k**2*(k+5))
    poly("36d",(1-z)*sum(z**i for i in range(2*n-1)),1-z**(2*n-1))
    sign("37",(3+sp.sqrt(33))/6-Q(36,25),1)


def identities():
    t = sp.Symbol("t")
    phi = sp.symbols("a0:4")
    f = sum(a*t**j for j,a in enumerate(phi))
    quot,rem = sp.div(f,t,t)
    poly("B2",f,rem,t*quot)
    poly("B2 row",rem,phi[0])
    for i in range(4):
        for j in range(4):
            for w in (sp.S.One,t):
                poly(f"2a {i},{j} phi={w}",sp.diff(w*t**(i+j),t),
                     w*sp.diff(t**i,t)*t**j,w*t**i*sp.diff(t**j,t),w.diff(t)*t**(i+j))
    xb,yb,p2 = sp.symbols("x y p2")
    for j in range(1,8):
        raw = (p2*xb**(2*j)+(1-p2)*yb**(2*j)-1)/j
        rational(f"H10 k={j}",raw/xb**(2*j),(p2+((1-p2)*yb**(2*j)-1)*xb**(-2*j))/j)
    L0 = sp.Symbol("L")
    for sg in (1,-1):
        poly(f"H10 distance {sg}",L0**2*((xb**2-1)*(1-yb**2)+(xb*yb+sg)**2),L0**2*(xb+sg*yb)**2)
    a,b,g,h,u,v = sp.symbols("f1 f2 D1 D2 G11 G22")
    poly("E39 difference",2*a*(g-h)+2*(a-b)*h-2*(u-v),2*(a*g-u),-2*(b*h-v))
    r0,r1 = sp.symbols("u v",positive=True)
    equal("D10 change of variable",sp.diff(sp.sqrt(1+r0*r1),r1),r0/(2*sp.sqrt(1+r0*r1)))
    for h in range(5):
        rational(f"D2 derivative {h}",(-1)**h*sp.diff(1/(r0+r1),r0,h),factorial(h)/(r0+r1)**(h+1))


def signed_curve(n,T,c,J,A,Z,B):
    for j in range(n):
        L0 = sum(c[k]*comb(k,j)*(-1)**(k-j)*d**(n-1-k) for k in range(j,n))
        value = sum(c[k]*comb(k,j)*(-1)**(k-j)*d**(n-1-k)/(2*j+1) for k in range(j,n))
        compare(f"D7 I' z^{2*j}",(2*j+1)*value,L0)
    yid = E.zero
    for k in range(n):
        yid += c[k]*(-1)**k
    compare("D13 I_y at y=0",B.compose([(d,E.one)]),yid)
    r = sp.Symbol("r")
    for k in range(n):
        rational(f"D9 antiderivative {k}",sp.diff(2*r**(2*k+1)/(2*k+1),r),2*r**(2*k))


def metric():
    group(9, "H2-H18 E32 E37-E39 33a")
    metric_derivatives()
    weyl_from_metric()
    axis_jets()
    f,r,a,b,u,v,U,V,C,D0,w = sp.symbols("f rho fr fz u v U1 V1 U2 V2 wr")
    A0,B0,P0,Z0,df,dpsi = sp.symbols("fr fz Pr Pz Df Dpsi",real=True)
    F0 = sp.Symbol("f",real=True)
    re,im = sp.expand((F0*(df+I*dpsi)-(A0+I*P0)**2-(B0+I*Z0)**2)).as_real_imag()
    poly("H2 real",re,F0*df,-A0**2-B0**2,P0**2+Z0**2)
    poly("H2 imag",im,F0*dpsi,-2*(A0*P0+B0*Z0))
    pr,pz = v-b,a-u
    poly("H4 real",a**2+b**2-pr**2-pz**2,2*(a*u+b*v),-u**2-v**2)
    poly("H4 imag",2*(a*pr+b*pz),2*(a*v-b*u))
    poly("H5 row 1",2*r*(a*U+b*V)-r*(a*U+b*V)-a,a*(r*U-1)+b*r*V)
    poly("H5 row 2",2*r*(a*V-b*U)-r*(a*V-b*U)+b,-b*(r*U-1)+a*r*V)
    poly("H5 determinant",sp.det(sp.Matrix([[a,b],[-b,a]])),a**2+b**2)
    U,V = 1/r+f*C,f*D0
    pr,pz = f*V-b,a-f*U
    def laurent(tag, terms, target):
        parts = [sp.expand(z) for z in terms]
        rhs = sp.expand(target)
        powers = {int(term.as_powers_dict().get(f,0)) for h in parts+[rhs] for term in sp.Add.make_args(h)}
        for k in range(min(-2,min(powers)),max(0,max(powers))+1):
            items = [v.coeff(f,k) for v in parts]
            line(tag,"f^"+str(k),*items,"->",rhs.coeff(f,k))
            equal("sum",sum(items),rhs.coeff(f,k))
    for eps in (1,-1):
        line("epsilon =",eps)
        laurent("H7 omega_r",[-eps*r*pz/f**2,-eps/f,eps*r*a/f**2],eps*r*C)
        laurent("H7 omega_z",[eps*r*pr/f**2,eps*r*b/f**2],eps*r*D0)
        laurent("H7 gamma_r",[r*a**2/(2*f**2),-r*b**2/(2*f**2),r*pr**2/(2*f**2),
                              -r*pz**2/(2*f**2),-a/f],r*(a*C-b*D0)+r*(V**2-U**2)/2)
        laurent("H7 gamma_z",[r*a*b/f**2,r*pr*pz/f**2,-b/f],r*(a*D0+b*C-U*V))
        omega = eps*r/f+w
        laurent("H8 gTP",[f*omega],eps*r+f*w)
        laurent("H8 gPP",[r**2/f,-f*omega**2],-2*eps*r*w-f*w**2)
        poly("H8 det",-f*(-2*eps*r*w-f*w**2)-(eps*r+f*w)**2,-r**2)


def axis(n):
    s,p,q = sp.symbols("s p q")
    a,b = (n+p*s)**n,(n-p*s)**n
    den = sp.expand(p*(a+b)-I*q*(a-b))
    num = sp.expand(a-b)
    coefficients = []
    for k in range(4):
        rhs = num.coeff(s,k)-sum(den.coeff(s,k-j)*coefficients[j] for j in range(k))
        coefficients.append(sp.cancel(rhs/den.coeff(s,0)))
    moment2 = -q**2-Q(n**2-1,3*n*n)*p**2
    for k,want in enumerate([0,1,I*q,moment2]):
        poly(f"31b M/Z^{k}",coefficients[k],want)
    poly("33b delta",3*(-q**2-coefficients[3])/2,Q(n*n-1,2*n*n)*p**2)
    if n==2:
        equal("33b TS",moment2.subs({q:Q(3,5),p:Q(4,5)}),-Q(13,25))


def minor_at(n,q,k,t):
    p2 = 1-q*q
    e = n*n*t*t/p2
    l = q*q/p2
    return det([[(e**(i+j+1)-(-1)**(i+j)*l)/(i+j+1) for j in range(k)] for i in range(k)])


def isolate(n,q):
    scale = 10**6
    lo,hi = 0,scale
    def positive(h):
        values = [minor_at(n,q,j,Q(h,scale)) for j in range(1,n+1)]
        line("H19",h,*values)
        return all(v>0 for v in values)
    while not positive(hi):
        hi *= 2
    while hi-lo>1:
        mid = (hi+lo)//2
        if positive(mid):
            hi = mid
        else:
            lo = mid
    a,b = Q(lo,scale),Q(hi,scale)
    sign("H20 lower",minor_at(n,q,n,a),-1)
    for k in range(1,n+1):
        sign(f"H20 upper {k}",minor_at(n,q,k,b),1)
    line("R/M",a,b)
    return lo,a,b


def physical_border(n,p,q,X,z):
    B = [[(p**2*(X**2-1)**(i+j+1)+q**2*(-1)**(i+j+1))/(i+j+1) for j in range(n)] for i in range(n)]
    F = [sum(Q(comb(i,j)*(-1)**(i-j),2*j+1)*z**(2*j+1) for j in range(i+1)) for i in range(n)]
    return det([[F[i]]+B[i][1:] for i in range(n)])


def observables():
    group(10, "2f 31b 32-36 38-40 H19-H23 | M_g=1 except 2f")
    block_comparison()
    table = [(429706,739830,872850),(483566,766833,886534),(503160,776356,891336)]
    spins = (Q(1,5),Q(3,5),Q(4,5))
    prev = dict(zip(spins,spins))
    radii = {}
    for n in (1,2,3,4):
        line("n =",n)
        farfield(n)
        axis(n)
        if n==1:
            continue
        radius_coefficients(n)
        independent_bounds(n)
        for col,q in enumerate(spins):
            line("q =",q)
            lo,a,b = isolate(n,q)
            equal("H20 d",lo,table[n-2][col])
            sign("32a",a-prev[q],1)
            prev[q] = b
            delta = Q(n*n-1,2*n*n)*(1-q*q)
            sign("36e lower",a**4-q**2*a**2-q**2*delta,1)
            sign("36e upper",q**2+delta-b*b,1)
            radii[n,q] = a,b
    p,q = Q(4,5),Q(3,5)
    ra,rb = Q(18,25),Q(3,4)
    X,z,P = sp.symbols("x z p")
    q2 = 1-P**2
    e = X**2-1
    A = physical_border(2,P,sp.sqrt(q2),X,z)
    poly("H22 Q(z)",A,z*(P**2*e**3-q2)/3-(z**3/3-z)*(P**2*e**2+q2)/2)
    poly("H22 Q(1)",A.subs(z,1),P**2*e**2*X**2/3)
    poly("H22 Q(x)",A.subs(z,X),X*e*(P**2*X**4-1)/6)
    rational("H23 xi",P*A.subs(z,X)/A.subs(z,1),(P**2*X**4-1)/(2*P*X*e))
    for n in (2,3):
        delta = Q(n*n-1,2*n*n)*p*p
        bound = rb**2-q**2
        sign("39a lower",delta-bound,1)
        sign("39a upper",rb**2*bound/q**2-delta,1)
        weight = 2*delta/rb**2
        det2 = (rb/q-1)*(rb/q-weight/3)-weight/4
        equal("39b",det2,Q(101,3600) if n==2 else -Q(2393,97200))
    clocks = []
    for r in (ra,rb):
        sign("38a",2*r**2-1,1)
        for n in (1,2,3,4):
            line("r =",r,"n =",n)
            xn = sp.sqrt(1+(n*r/p)**2)
            W = physical_border(n,p,q,xn,sp.S.One)
            N0 = physical_border(n,p,q,xn,xn)*p
            line("x Q1(1) p*Q1(x)",xn,W,N0)
            potential = sp.radsimp((N0-W)/(N0+W))
            expected = 1 if n==1 or (r==rb and n==2) else -1
            sign("39c f",potential,expected)
            a,b = radii.get((n,q),(q,q))
            sign("39c r-upper" if expected==1 else "39c r-lower",r-(b if expected==1 else a),expected)
            if r==rb and n<=2:
                equal("H21 x",xn,sp.sqrt(481)/16 if n==1 else Q(17,8))
                clocks.append(potential)
    equal("40a T1^2",clocks[0],(sp.sqrt(481)-20)/(sp.sqrt(481)+20))
    equal("H23 T2^2",clocks[1],Q(69,17069))
    ratio = (sp.sqrt(481)+20)*sp.sqrt(Q(69,17069))/9
    equal("40b (T2/T1)^2",ratio**2,clocks[1]/clocks[0])
    gap = sp.expand(sp.radsimp(Q(1,9)-clocks[1]/clocks[0]))
    radical = sp.sqrt(481)
    u = gap.coeff(radical)
    v = sp.expand(gap-u*radical)
    equal("40b gap",gap,v+u*radical)
    sign("40b rational",v,1)
    sign("40b radical",u,-1)
    sign("40b squared gap",v**2-481*u**2,1)
    sign("40b 1/9-(T2/T1)^2",gap,1)


def positivity_and_rank():
    u,e = sp.symbols("u eta")
    u0,h,R0,l = sp.S.One,Q(2,5),Q(5,2),14
    base = 1-(u-u0)**2/R0**2
    line("B1 eta lambda T0 u0 h R l",2,3,-1,u0,h,R0,l)
    inner,outer = base.subs(u,u0+h),base.subs(u,u0+2*h)
    sign("B1 ratio",1-outer/inner,1)
    f = sp.Poly(base**(2*l),u).integrate()
    value = 3*(f.eval(0)-f.eval(-1))-(f.eval(2)-f.eval(0))
    upper = -2*h*inner**(2*l)+5*outer**(2*l)
    sign("B1 bound",upper-value,1)
    sign("B1 negative",upper,-1)
    for n in orders:
        m = n-1
        line("1b B2 C10 n",n)
        nodes = [Q((-1)**j*(j+1),n+1) for j in range(m)]
        weights = [Q((-1)**j,j+2) for j in range(m)]
        V = sp.Matrix(n,m,lambda i,j:nodes[j]**i)
        M = sp.Matrix(n,n,lambda i,j:sum(v*r**(i+j) for v,r in zip(weights,nodes)))
        for i,row in enumerate((V*sp.diag(*weights)*V.T).tolist()):
            for j,r in enumerate(row):
                equal(f"1b {i},{j}",M[i,j],r)
        equal("1b rank",M.rank(),m)
        row = sp.symbols(f"r0:{n}")
        constraints = [row[0]-1]+[row[j+1] for j in range(m)]
        sol = sp.solve(constraints,row,dict=True)[0]
        f0 = sp.symbols(f"c0:{n}")
        poly("3a B2 functional",sum(a*b for a,b in zip(row,f0)).subs(sol),f0[0])
        gram = sp.Matrix(n,n,lambda i,j:sp.integrate(u*(1+u)**2*u**(i+j),(u,0,2))-3*sp.integrate(u*(1+u)**2*u**(i+j),(u,-1,0)))
        H = sp.Matrix(n,n,lambda i,j:Q(1,i+j+1))
        J = sp.diag(*[(-1)**i for i in range(n)])
        low,high = H.det()/H.trace()**(n-1),H.trace()
        for k in range(1,n+1):
            sign("B2 Gram "+str(k),gram[:k,:k].det(),1)
            for name,A in (("lower",H-low*sp.eye(n)),("upper",high*sp.eye(n)-J*H*J)):
                sign("C10 "+name+" "+str(k),A[:k,:k].det(),1)
        for i in range(n):
            poly(f"C10 norm {i}",(1+e)**(2*i)-1,sum(comb(2*i,j)*e**j for j in range(1,2*i+1)))
            for j in range(n):
                equal("C10 zero",sp.limit(sp.integrate(u**(i+j),(u,0,e)),e,0,dir="+"),0)


def factorial_products(n):
    m = n-1
    for i in range(n):
        for j in range(n):
            products = [prod(i-k for k in range(n) if k!=i),prod(i+1+k for k in range(n)),prod(-j-k-1 for k in range(n) if k!=i),prod(k-j for k in range(n) if k!=j)]
            rhs = [(-1)**(m-i)*factorial(i)*factorial(m-i),Q(factorial(n+i),factorial(i)),(-1)**m*Q(factorial(n+j),factorial(j)*(i+j+1)),(-1)**j*factorial(j)*factorial(m-j)]
            for k,(v,r) in enumerate(zip(products,rhs)):
                equal(f"G12 {i} {j} {k+1}",v,r)


def block_comparison():
    z = sp.Symbol("delta")
    x0 = sp.Symbol("theta")
    char = (x0-1)*(x0-2*z/3)-z/2
    poly("36b at 0",char.subs(x0,0),z/6)
    poly("36b at 2delta/3",char.subs(x0,2*z/3),-z/2)
    for v in (Q(1,10),Q(1),Q(7,3)):
        f0 = sp.Poly(char.subs(z,v),x0)
        equal("36b smaller",f0.count_roots(0,2*v/3),1)
        equal("36b larger",f0.count_roots(2*v/3,sp.oo),1)


def axis_jets():
    x0,v,k = sp.symbols("x v k",positive=True)
    A,B,Ax,Ab,C,D = sp.symbols("a b ax abar c d")
    G,Gb = sp.symbols("E0 E0bar")
    gen = sp.diff((2*v-v*v)*sp.diff(v**k,v),v)
    poly("E38 generic k",sp.simplify(gen*v/v**k),2*k**2,-k*(k+1)*v)
    for j in range(1,9):
        delta = (A+Ax*x0)*v**j+B*v**(j+1)
        base = G+C*x0+D*v
        def oper(f):
            return sp.diff((x0*x0-1)*f.diff(x0),x0)+sp.diff((2*v-v*v)*f.diff(v),v)
        def grad(f,g):
            return (x0*x0-1)*f.diff(x0)*g.diff(x0)+(2*v-v*v)*f.diff(v)*g.diff(v)
        mirror = Gb+C*x0+D*v
        dbar = (Ab+Ax*x0)*v**j+B*v**(j+1)
        source = (base+mirror+delta+dbar)*oper(base+delta)-2*grad(base+delta,base+delta)-(base+mirror)*oper(base)+2*grad(base,base)
        for i in range(j):
            poly(f"E38 gradient {j} {i}",sp.expand(grad(delta,2*base+delta)).coeff(v,i),0)
            poly(f"E39 first {j} {i}",sp.expand(source).coeff(v,i),2*j*j*(G+Gb+2*C*x0)*(A+Ax*x0) if i==j-1 else 0)
    u,v0,w = sp.symbols("u v0 w",positive=True)
    q,p = sp.symbols("q p",real=True)
    poly("E37 numerator",p**2*(u+v0)**2+(q*q-1)*(u-v0)**2,4*p**2*u*v0,(q*q+p**2-1)*(u-v0)**2)
    for n in (1,2,3,4):
        F = ((x0-1)/(x0+1))**n
        equal("E32 infinity",sp.limit(F,x0,sp.oo),1)
        const = sp.limit(x0*(1-F),x0,sp.oo)
        equal("E32 mass",const,2*n)
        equal("E32 integration",sp.integrate(sp.apart(const/(x0**2-1),x0),x0).diff(x0),F.diff(x0)/F)
        sign("E37 positive",sp.expand((w+2)**n-w**n),1)
        for k in range(n+1):
            poly(f"33a sum {n} {k}",sp.expand((1+v)**n+(1-v)**n).coeff(v,k),comb(n,k)*(1+(-1)**k))
            poly(f"33a difference {n} {k}",sp.expand((1+v)**n-(1-v)**n).coeff(v,k),comb(n,k)*(1-(-1)**k))
        up,down = (1+v)**n,(1-v)**n
        out0 = sp.series(n*v*(up+down)/(up-down),v,0,4).removeO()
        poly("33a quotient",out0,1,Q(n*n-1,3)*v*v)


def mixed_jets():
    v,k,t = sp.symbols("v k t",positive=True)
    a = sp.symbols("c0:5")
    for m in range(1,4):
        for l in range(m+1):
            h = m-l
            b = sp.symbols("b0:"+str(l),positive=True)
            g = sum((-v)**j*a[j]/factorial(j) for j in range(h+1))
            f = g/prod(v+s for s in b)
            target = sum(a[j]*sum(prod((1/s)**(e+1) for s,e in zip(b,ex)) for ex in product(range(h-j+1),repeat=l) if sum(ex)==h-j)*Q(factorial(h),factorial(j)) for j in range(h+1))
            actual = (-1)**h*sp.diff(f,v,h).subs(v,0)
            rational(f"D2 Leibniz m={m} l={l}",actual,target)
            if l:
                sign("D2 strict coefficient",sp.expand(actual).coeff(a[0]).subs({s:j+1 for j,s in enumerate(b)}),1)
    f = (1+t*v)**(-k-Q(1,2))
    poly("D11 induction",sp.simplify(-f.diff(v)*(1+t*v)/f),t*(k+Q(1,2)))


def test_integrals(n):
    s,r,w,z,v = sp.symbols("s r w z v")
    p,q = Q(4,5),Q(3,5)
    X = Q(3,2)
    for Y in (sp.S.Zero,Q(1,2),-Q(1,2)):
        d0 = 1-Y**2
        e = (X**2-1)/d0
        line("12a 12c 13 n x y",n,X,Y)
        def moment0(i):
            return (e**(i+1)-(-1)**i*q**2/p**2)/(i+1)
        M = sp.Matrix(n,n,lambda i,j:moment0(i+j))
        c = [M.cofactor(k,0) for k in range(n)]
        P = sp.expand(sum(c[k]*v**k for k in range(n))/c[-1])
        T = sp.expand(P.subs(v,(s-1)/d0))
        D0 = p**2*d0*M.det()/c[-1]
        def L0(a):
            g = sp.Poly(a,s).integrate().as_expr()
            return sp.expand(p*p*(g.subs(s,X*X)-g.subs(s,1))-q*q*(g.subs(s,1)-g.subs(s,Y*Y)))
        for k in range(n):
            equal(f"12a s^{k}",L0(T*s**k),D0)
        U = (s-1)*T
        Ur = U.subs(s,-r)
        g,rem = sp.div(Ur-U,s+r,s)
        poly("D8 remainders",rem,0)
        poly("D8 integral",L0(T*g)*(1+r),D0*Ur)
        top,bot = sp.symbols("log_top log_bottom")
        line("D8 log_top log_bottom",sp.log((X**2+r)/(1+r)),sp.log((1+r)/(Y**2+r)))
        def stieltjes(a):
            f,k = sp.div(a,s+r,s)
            val = L0(f)+k*(p**2*top-q**2*bot)
            line("D8 integral parts",L0(f),k)
            poly("D8 primitive",(s+r)*sp.diff(sp.integrate(f,s),s)+k,a)
            return val
        left,right = stieltjes(T),stieltjes(T*U)
        poly("12c Stieltjes",Ur*((1+r)*left-D0),(1+r)*right)
        I0 = sp.Poly(T.subs(s,w*w),w).integrate().as_expr()
        def Iat(y0):
            return I0.subs(w,y0)
        val = sum(T.coeff(s,k)*(p**2*(X**(2*k+1)-1)-q**2*(1-abs(Y)**(2*k+1)))*Q(2,2*k+1) for k in range(n))
        equal("D9 integrated",val,2*(p**2*Iat(X)-Iat(1)+q**2*Iat(abs(Y))))
        for k in range(n):
            equal(f"D9 endpoint {k}",sp.limit(2*s**(k+Q(1,2))/(2*k+1),s,0,dir="+"),0)
        sign("13 signed",(-1)**n*(val-D0),1)
        equal("D10 W",Iat(1)*d0**(n-1),sum(P.coeff(v,k)*d0**(n-1-k)*sp.integrate((w*w-1)**k,(w,0,1)) for k in range(n)))
        integ = 0
        for k in range(n):
            antiderivative = sum((-1)**(k-j)*comb(k,j)*(1+d0*v)**(j+Q(1,2))*Q(1,2*j+1) for j in range(k+1))/d0**k
            poly(f"D10 kernel {k}",sp.simplify(antiderivative.diff(v)*sp.sqrt(1+d0*v)),d0*v**k/2)
            integ += P.coeff(v,k)*(antiderivative.subs(v,e)-antiderivative.subs(v,0))
        equal("D10 interval",Iat(X)-Iat(1),integ)
        for k in range(n):
            b = sp.binomial(Q(-1,2),k)*(-1)**k
            equal(f"D11 coefficient {k}",b*factorial(k),sp.rf(Q(1,2),k))
            sign(f"D11 positive {k}",b,1)


def direct_slopes(n):
    e,Y,w = sp.symbols("eta y w")
    p,q = Q(4,5),Q(3,5)
    l = q*q/(p*p)
    M = sp.Matrix(n,n,lambda i,j:(e**(i+j+1)-l*(-1)**(i+j))*Q(1,i+j+1))
    tau = M.det(method="berkowitz")
    c = [M.cofactor(k,0) for k in range(n)]
    C = c[-1]
    P = sum(u*w**k for k,u in enumerate(c))
    def mod(tag,difference):
        a,b = sp.fraction(sp.cancel(difference))
        equal(tag+" denominator",sp.degree(sp.gcd(b,tau,e),e),0)
        quotient,rem = sp.div(a,tau,e)
        poly(tag+" remainder",rem,0)
        poly(tag+" division",a,quotient*tau)
    for y0 in (sp.S.Zero,Q(3,5)):
        d0 = 1-y0*y0
        x2 = 1+e*d0
        A = sp.Matrix(n,n,lambda i,j:(p*p*(e*d0)**(i+j+1)+q*q*(-d0)**(i+j+1))*Q(1,i+j+1))
        def border(z2):
            F = sp.Matrix([sum(comb(k,h)*(-1)**(k-h)*z2**h*Q(1,2*h+1) for h in range(k+1)) for k in range(n)])
            return sp.Matrix.hstack(F,A[:,1:]).det(method="berkowitz")
        scale = p**(2*n-2)*d0**(n*n-1)
        X,B,W = [sp.expand(border(z2)/scale) for z2 in (x2,y0*y0,sp.S.One)]
        line("15 n y",n,y0)
        norm = sp.expand(p*p*x2*X**2+q*q*y0*y0*B**2-W**2)
        mod("15 norm",norm)
        slope = p*p*d0*P.subs(w,e)**2/P.subs(w,0)
        mod("15b derivative",norm.diff(e)-slope*W)
        if y0==0:
            dlog = X.diff(e)/X+d0/(2*x2)-W.diff(e)/W
            mod("15c both signs",2*W*dlog-p*p*d0*tau.diff(e))
            poly("D13 transverse",-q*B,-q*P.subs(w,-1))
            for tag,f0 in [("W",W),("P(-1)",B),("tau'",tau.diff(e))]:
                equal("D13 nonzero "+tag,sp.degree(sp.gcd(f0,tau,e),e),0)
        else:
            equal("15b ImN nonzero",sp.degree(sp.gcd(B,tau,e),e),0)


def branch_signs(n,T,c,A,Z,B):
    e,l,h = eta.as_expr(),lam.as_expr(),d.as_expr()
    u,t = sp.symbols("u t")
    m = n-1
    for spin in (sp.S.One,Q(9,16)):
        def raw(f):
            return f.as_expr().subs(l,spin)
        tau = sp.Poly(raw(T),e)
        P = sum(raw(v)*u**k for k,v in enumerate(c))
        tests = []
        for k in range(n+1):
            f = sp.Poly(P*(e-u)**k,u).integrate().as_expr()
            tests.append((f"9 (eta-u)^{k}",sp.expand(f.subs(u,e)-f.subs(u,0))))
        tests.append(("9 sqrt",sum(raw(v)*e**i*Q(2,2*i+1) for i,v in enumerate(c))))
        neg = sp.cancel((1+t)**m*raw(B).subs(h,t/(1+t)))
        right = sp.Poly(neg,t)
        line("F20 (1+t)^m C*S-(t/(1+t))",right.as_expr())
        for j,((a,b),mult) in enumerate(tau.intervals(eps=Q(1,10**10),inf=0),1):
            line("G18 n lambda j",n,spin,j)
            def at(name,v,expected):
                f = sp.Poly(v,e)
                if a!=b:
                    equal(name+" roots",f.count_roots(a,b),0)
                sign(name,f.eval(a),expected)
            for name,val in tests:
                at(name,val,(-1)**(m+j-1))
            for k in range(n):
                at("F20 t^"+str(k),right.nth(k),1)
            at("21 sign at d=1",raw(Z).subs(h,1),1)
            F = sp.Poly(T.as_expr().subs(e,a),l)
            if a==b:
                F = F.exquo(sp.Poly(l-spin,l))
            k = n-F.count_roots(spin,sp.oo)
            equal("G18 j+k",k+j,n+1)
            if j==n:
                equal("34a outer branch",k,1)
                at("34a C*S+(1)",raw(A).subs(h,1),1)


def arc_product(n):
    v,u,d0 = sp.symbols("v u d")
    nodes = sp.symbols(f"r1:{n}")
    P = sp.Poly(prod(u-r for r in nodes),u)
    original = sum(P.nth(k)*d0**(n-1-k)*((1-d0)*v*v-1)**k for k in range(n))
    expanded = prod((1-d0)*(1-v*v)+d0*(1+r) for r in nodes)
    poly("F20 factors",(-1)**(n-1)*original,expanded)
    value = sp.integrate(original,(v,0,1))
    poly("F20 integral",(-1)**(n-1)*value,sp.integrate(expanded,(v,0,1)))
    poly("F20 endpoint",value.subs(d0,1),P.eval(-1))
    b = sp.Symbol("t")
    power = sp.cancel((-1)**(n-1)*(1+b)**(n-1)*value.subs(d0,b/(1+b)))
    poly("F20 coefficients",power,sp.integrate(prod(1-v*v+b*(1+r) for r in nodes),(v,0,1)))


def exact_conic(n,e):
    a,s,b = sp.symbols("a s b")
    m = n-1
    R0 = sp.Matrix(n,n,lambda i,j:(e**(i+j+1)-s*(-1)**(i+j))*Q(1,i+j+1))
    pencil = sp.Poly(R0.det(method="berkowitz"),s,domain=sp.QQ)
    equal("G18 positive spectrum",pencil.count_roots(0,sp.oo),n)
    equal("G18 simple spectrum",sp.gcd(pencil,pencil.diff()).degree(),0)
    factors = sp.factor_list(sp.Poly(pencil.as_expr().subs(s,-a*a),a))[1]
    equal("F10 branches",sum(g.degree() for g,h in factors),2*n)
    accessories = sp.S.One
    for g,h in factors:
        equal("F10 multiplicity",h,1)
        line("F10 n eta a=iq/p",n,e,g.as_expr())
        K = sp.QQ.alg_field_from_poly(g,alias="a")
        z = K.unit
        T,t = ring("t",K)
        A = t*(t-1)*(t+e)
        H = t*t+e
        lam0 = -z*z
        def lift(v):
            return sum(sp.sympify(x)*a**j for j,x in enumerate(reversed(v.to_list())))
        def expr(f):
            return sum(lift(c)*sp.Symbol("t")**i for (i,),c in f.items())
        def check(label,left,right):
            poly(label,expr(T(left)),expr(T(right)))
        M = [[(K(e**(i+j+1))-lam0*K((-1)**(i+j)))/K(i+j+1) for j in range(n)] for i in range(n)]
        cof = adj(M)[0]
        require(bool(cof[-1]),"C7 leading")
        c = [v/cof[-1] for v in cof]
        for k,u in enumerate(matvec(M,c)):
            equal("C7 row "+str(k),lift(u),0)
        require(bool(c[0]),"C7 constant")
        line("C7 P",sum(lift(v)*sp.Symbol("u")**k for k,v in enumerate(c)))
        J = sum(v*K(e**(k+1))/K(k+1) for k,v in enumerate(c))
        require(bool(J),"9 integral")
        def S(theta):
            u = H**2+4*theta*A
            return sum((4*A)**(m-k)*sum(u**j*(-H**2)**(k-j)*K(comb(k,j))/K(2*j+1) for j in range(k+1))*c[k] for k in range(n))
        X,Y = -t*t-2*e*t+e,t*t-2*t-e
        plus,zero,minus = S(e),S(0),S(-1)
        raw = X*plus-Y*minus*z
        mirror = X*plus+Y*minus*z
        den = H*zero
        check("F10 P Psharp",raw*mirror,den**2*(K.one+lam0))
        common = raw.gcd(den)
        U,V = raw.exquo(common),den.exquo(common)
        line("F10 gcd",expr(common))
        line("F10 Xi/p U V",expr(U),expr(V))
        equal("F10 reduced",U.gcd(V).degree(),0)
        check("F10 mirror",U*mirror,V*den*(K.one+lam0))
        quotient,remainder = den.div(U*V)
        check("F11 division",remainder,0)
        line("F11 quotient",expr(quotient))
        equal("F11 deg Q",den.degree(),4*m+2)
        W = U.diff(t)*V-U*V.diff(t)
        images = []
        for i,j in enumerate((-e,0,1)):
            w = U.evaluate(t,j)/V.evaluate(t,j)
            images.append(w)
            f = U-V*w
            for k in range(n):
                equal(f"F12 contact {j} {k}",lift(f.evaluate(t,j)),0)
                f = f.diff(t)
            require(bool(f.evaluate(t,j)),"F12 jet")
            line("F12 first",j,n,lift(f.evaluate(t,j)))
        equal("F12 infinity degrees",U.degree(),V.degree())
        w = U.LC/V.LC
        images.append(w)
        D = U-V*w
        equal("F12 infinity contact",U.degree()-D.degree(),n)
        equal("F12 leading",lift(W.LC),lift(-K(n)*D.LC*V.LC))
        equal("F12 degree",W.degree(),D.degree()+V.degree()-1)
        wc,wr = W.div(A**m)
        check("F12 W remainder",wr,0)
        equal("19b F13 degree",U.degree(),2*n-1)
        equal("F13 product quotient degree",quotient.degree(),0)
        equal("F13 W quotient degree",wc.degree(),0)
        check("19c F13 W",W,A**m*W.LC)
        check("F13 UV",U*V*quotient.LC,den)
        equal("F14 squarefree",den.gcd(den.diff(t)).degree(),0)
        equal("F14 W coprime",den.gcd(W).degree(),0)
        equal("F14 simple plus",plus.gcd(plus.diff(t)).degree(),0)
        equal("F14 simple minus",minus.gcd(minus.diff(t)).degree(),0)
        equal("F14 distinct",plus.gcd(minus).degree(),0)
        equal("F14 marked",den.gcd(A).degree(),0)
        for i,j in enumerate(images):
            check("G19 w/p "+str(i+1),j,(K.one if i<2 else -K.one)+z*(-1 if i in (0,3) else 1))
        w1,w2,w3,w4 = images
        cross = (w1-w3)*(w2-w4)/((w1-w4)*(w2-w3))
        check("G19 cross",cross,K.one+lam0)
        lc = wc.LC*quotient.LC
        check("F17 W Q",W*den,A**m*U*V*lc)
        check("F18 ratio",lc*z,-K(2*n*4**m)*J)
        check("20 logarithmic derivative",W*den*z,-2*n*4**m*A**m*U*V*J)
        re = X*plus
        dd = 4*(A.diff(t)*H-2*A*H.diff(t))
        check("21 d(Re xi/p)/dd",2*X*(re.diff(t)*den-re*den.diff(t)),n*dd*(4*A)**m*minus*J)
        check("G2 change of basis",U.diff(t)*D-U*D.diff(t),-W*w)
        B = U.diff(t).diff(t)*D.diff(t)-U.diff(t)*D.diff(t).diff(t)
        W1 = U.diff(t)*D-U*D.diff(t)
        check("G2 B remainder",B.rem(A**(m-1)),0)
        equal("G2 B degree",B.degree(),3*m-2)
        aux = (A*B).exquo(W1)
        line("G2 accessory",expr(aux))
        equal("G2 affine degree",aux.degree(),1)
        check("G2 leading",aux.LC,K((2*n-1)*m))
        for f in (U,D):
            check("G8 solution",A*f.diff(t).diff(t)-m*A.diff(t)*f.diff(t)+aux*f,0)
        b0 = lift(aux.evaluate(t,0))
        accessories *= sp.resultant(g.as_expr(),b-b0,a)
    char = sp.Poly(accessories,b).sqf_part().monic()
    line("G8 spectrum",char.as_expr())
    equal("G8 distinct b2",char.degree(),n)
    x0 = sp.Symbol("x")
    A0 = x0*(x0-1)*(x0+e)
    columns = [sp.Poly(A0*sp.diff(x0**i,x0,2)-m*A0.diff(x0)*sp.diff(x0**i,x0)+(2*n-1)*m*x0**(i+1),x0) for i in range(n)]
    B0 = sp.Matrix(n,n,lambda i,j:columns[j].nth(i))
    poly("28e G8 pencil",char.as_expr(),(B0+b*sp.eye(n)).det())
    z0 = sp.Symbol("z0")
    for k in range(2,2*n):
        f = (x0-z0)**k*(1+x0-z0)
        ode = A0*f.diff(x0,2)-m*A0.diff(x0)*f.diff(x0)+((2*n-1)*m*x0+b)*f
        v = sp.Symbol("v")
        poly("G7 lowest "+str(k),sp.expand(ode.subs(x0,z0+v)).coeff(v,k-2),k*(k-1)*A0.subs(x0,z0))


def weyl_from_metric():
    r,f,b = sp.symbols("rho f b",positive=True)
    w = sp.Symbol("w",real=True)
    fr,fz,wr,wz,gr,gz,pr,pz = sp.symbols("fr fz wr wz gr gz Pr Pz")
    frr,frz,fzz,wrr,wrz,wzz,grr,grz,gzz,prr,prz,pzz = sp.symbols("frr frz fzz wrr wrz wzz grr grz gzz Prr Prz Pzz")
    var = (r,f,w,b,fr,fz,wr,wz,gr,gz,pr,pz)
    slopes = {1:(1,fr,wr,2*b*gr,frr,frz,wrr,wrz,grr,grz,prr,prz),3:(0,fz,wz,2*b*gz,frz,fzz,wrz,wzz,grz,gzz,prz,pzz)}
    def deriv(x,j):
        return sum(x.diff(a)*v for a,v in zip(var,slopes[j])) if j in slopes else sp.S.Zero
    def check(name,L,R):
        num,den = sp.fraction(sp.cancel(L))
        u,v = sp.fraction(sp.cancel(R))
        poly(name,num*v,u*den)
    M = sp.Matrix([[-f,0,f*w,0],[0,b/f,0,0],[f*w,0,r*r/f-f*w*w,0],[0,0,0,b/f]])
    inv = M.inv()
    check("H6 det g",M.det(),-(r*b/f)**2)
    ids = range(4)
    C = {(i,j,k):sp.cancel(sum(inv[i,h]*(deriv(M[h,k],j)+deriv(M[h,j],k)-deriv(M[j,k],h)) for h in ids)/2) for i in ids for j in ids for k in ids}
    twist = [sp.cancel(r*b/f*sum(sp.LeviCivita(j,0,k,l)*inv[k,h]*C[l,h,0] for k in ids for l in ids for h in ids)) for j in (1,3)]
    line("H6 twist",*twist)
    dw = sp.solve([twist[0]-pr,twist[1]-pz],(wr,wz),dict=True)[0]
    check("H6 wr",dw[wr],-r*pz/f**2)
    check("H6 wz",dw[wz],r*pr/f**2)
    def ric(i,j):
        return sp.cancel(sum(deriv(C[k,i,j],k)-deriv(C[k,i,k],j)+sum(C[k,i,j]*C[l,k,l]-C[k,i,l]*C[l,j,k] for l in ids) for k in ids))
    Ric = {(i,j):ric(i,j) for i in ids for j in ids if i<=j}
    diff = sp.cancel(Ric[1,1]-Ric[3,3])
    mix = Ric[1,3]
    line("H6 Rrr-Rzz",diff)
    line("H6 Rrz",mix)
    check("H6 difference",diff,2*gr/r-(fr**2-fz**2)/(2*f*f)+f*f*(wr**2-wz**2)/(2*r*r))
    check("H6 mixed",mix,gz/r-fr*fz/(2*f*f)+f*f*wr*wz/(2*r*r))
    dg = sp.solve([diff.subs(dw),mix.subs(dw)],(gr,gz),dict=True)[0]
    check("H6 2gr",2*dg[gr],r*(fr**2-fz**2+pr**2-pz**2)/(2*f*f))
    check("H6 2gz",2*dg[gz],r*(fr*fz+pr*pz)/f**2)
    second = {wrr:deriv(dw[wr],1),wzz:deriv(dw[wz],3),wrz:deriv(dw[wr],3),
              grr:deriv(dg[gr],1),gzz:deriv(dg[gz],3),grz:deriv(dg[gr],3)}
    field = sp.solve([f*(frr+fzz+fr/r)-fr**2-fz**2+pr**2+pz**2,f*(prr+pzz+pr/r)-2*(fr*pr+fz*pz)],(frr,prr),dict=True)[0]
    first = {**dw,**dg}
    for key,raw in Ric.items():
        red = sp.together(raw.xreplace(second).xreplace(first).xreplace(field))
        poly("H6 Ric "+str(key),sp.fraction(red)[0],0)
    h,z = sp.symbols("h z")
    for k in range(1,6):
        for j in range(4):
            u = h**k*z**j
            poly(f"H3 divide {k} {j}",h*sp.integrate(sp.diff(u,h).subs(h,h*r),(r,0,1)),u)
    v,j = sp.symbols("mu j")
    a0,a1,a2 = sp.symbols("B B1 B2")
    s = sp.Symbol("s",positive=True)
    def radial(x):
        return -s**2*x.diff(s)
    def polar(x):
        return x.diff(v)+x.diff(a0)*a1+x.diff(a1)*a2
    C0 = s**j*a0
    lap = s**2*(radial(radial(C0)/s**2)+polar((1-v**2)*polar(C0)))
    poly("H11 j B",sp.simplify(lap/s**(j+2)),j*(j-1)*a0,-2*v*a1,(1-v**2)*a2)
    u,v0,L0,G0 = sp.symbols("F Fb LF GF")
    E0 = (1-u)/(1+u)
    Eb = (1-v0)/(1+v0)
    check("H11 Cayley",(E0+Eb)*(E0.diff(u)*L0+E0.diff(u,2)*G0)-2*E0.diff(u)**2*G0,
          4*((u*v0-1)*L0-2*v0*G0)/((1+u)**3*(1+v0)))

if __name__ == "__main__":
    path = Path(__file__).resolve().with_name("1.txt")
    temp = path.with_suffix(".txt.part")
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        line("n = 2,3,4 | lambda=q^2/p^2 | exponents | L R1 ... Rk | L-sum(R)")
        hankel_entries()
        positive_system()
        cosgrove_dale()
        borders()
        ernst()
        curve()
        wronskians()
        spectrum()
        metric()
        observables()
        line("\nPASS", total)
    temp.replace(path)
    print(path.name, total)
