"""Finite-sample estimators. Rolling operators require a full finite window."""
import math
from decimal import Decimal, ROUND_HALF_UP

NA=math.nan

def mean(x):
    return math.fsum(x)/len(x) if x else NA

def variance(x,ddof=1):
    m=mean(x)
    return math.fsum((v-m)**2 for v in x)/(len(x)-ddof) if len(x)>ddof else NA

def std(x,ddof=1):
    return math.sqrt(variance(x,ddof))

def skew_unbiased(x):
    n=len(x)
    m,s=mean(x),std(x)
    return n*sum(((v-m)/s)**3 for v in x)/((n-1)*(n-2)) if n>2 and s else NA

def kurtosis_raw_unbiased(x):
    n=len(x)
    m,s=mean(x),std(x)
    if n<4 or not s:
        return NA
    return 3+(n*(n+1)*sum(((v-m)/s)**4 for v in x)/(n-1)-3*(n-1)**2)/((n-2)*(n-3))

def quantile(x,q):
    if not 0<=q<=1:
        raise ValueError(q)
    if not x:
        return NA
    a=sorted(x)
    z=(len(x)-1)*q
    i=int(z)
    return a[i]+(z-i)*(a[math.ceil(z)]-a[i])

def median(x):
    return quantile(x,.5)

def mad(x):
    m=median(x)
    return median([abs(v-m) for v in x])

def winsorize_mad(x,k=3):
    m=median(x)
    d=k*1.4826*mad(x)
    return [max(m-d,min(m+d,v)) for v in x] if d else list(x)

def zscore(x):
    m,s=mean(x),std(x,0)
    return [(v-m)/s if s else 0. for v in x]

def norm_cdf(z):
    return .5*math.erfc(-z/math.sqrt(2)) if z<-4 else .5*(1+math.erf(z/math.sqrt(2)))

def norm_ppf(p):
    if not 0<p<1:
        raise ValueError(p)
    if p>.5:
        return -norm_ppf(1-p)
    def poly(a,x):
        y=0.
        for v in a:
            y=y*x+v
        return y
    if p<.02425:
        t=math.sqrt(-2*math.log(p))
        z=poly([-7.784894002430293e-3,-.3223964580411365,-2.400758277161838,-2.549732539343734,4.374664141464968,2.938163982698783],t)/poly([.007784695709041462,.3224671290700398,2.445134137142996,3.754408661907416,1],t)
    else:
        t=(p-.5)**2
        z=(p-.5)*poly([-39.69683028665376,220.9460984245205,-275.9285104469687,138.357751867269,-30.66479806614716,2.506628277459239],t)/poly([-54.47609879822406,161.5858368580409,-155.6989798598866,66.80131188771972,-13.28068155288572,1],t)
    for _ in range(2):
        z-=(.5*math.erfc(-z/math.sqrt(2))-p)/(math.exp(-.5*z*z)/math.sqrt(2*math.pi))
    return z

def average_ranks(x):
    order=sorted(range(len(x)),key=x.__getitem__)
    out=[0.]*len(x)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and x[order[j]]==x[order[i]]:
            j+=1
        r=(i+1+j)*.5
        for k in range(i,j):
            out[order[k]]=r
        i=j
    return out

def pearson_corr(x,y):
    if len(x)!=len(y) or not x:
        return NA
    mx,my=mean(x),mean(y)
    a=[v-mx for v in x]
    b=[v-my for v in y]
    return safe_div(math.sumprod(a,b),math.sqrt(math.sumprod(a,a)*math.sumprod(b,b)))

def spearman_corr(x,y):
    return pearson_corr(average_ranks(x),average_ranks(y))

def corr_matrix(columns,fn=pearson_corr):
    return [[fn(x,y) for y in columns] for x in columns]

def solve_linear_system(a,b):
    n=len(b)
    m=[list(row)+[v] for row,v in zip(a,b,strict=True)]
    if any(len(r)!=n+1 for r in m):
        raise ValueError('shape')
    for i in range(n):
        j=max(range(i,n),key=lambda k:abs(m[k][i]))
        m[i],m[j]=m[j],m[i]
        if not m[i][i]:
            raise ValueError('singular')
        for j in range(i+1,n):
            q=m[j][i]/m[i][i]
            for k in range(i,n+1):
                m[j][k]-=q*m[i][k]
    x=[0.]*n
    for i in reversed(range(n)):
        x[i]=(m[i][-1]-math.sumprod(m[i][i+1:n],x[i+1:]))/m[i][i]
    return x

def ridge_moments(xx,xy,sx,sy,n,alpha):
    a=[[v-sx[i]*sx[j]/n+(alpha if i==j else 0.) for j,v in enumerate(row)] for i,row in enumerate(xx)]
    w=solve_linear_system(a,[v-s*sy/n for v,s in zip(xy,sx)])
    return w,(sy-math.sumprod(sx,w))/n

def ridge_fit_predict(x,y,new,alpha=1.):
    cols=list(zip(*x,strict=True))
    xx=[[math.sumprod(a,b) for b in cols] for a in cols]
    w,b=ridge_moments(xx,[math.sumprod(a,y) for a in cols],list(map(sum,cols)),sum(y),len(y),alpha)
    return [b+math.sumprod(r,w) for r in new]

def safe_div(a,b):
    return a/b if b else NA

def safe_log(a):
    return math.log(a) if a>0 else NA

def round_half_up_2(x):
    return float(Decimal(str(x)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))

def windows(x,w,fn):
    return [fn(x[i-w:i]) if i>=w and all(map(math.isfinite,x[i-w:i])) else NA for i in range(1,len(x)+1)]

def ts_mean(x,w):
    return windows(x,w,mean)

def ts_std(x,w):
    return windows(x,w,std)

def ts_zscore(x,w):
    return windows(x,w,lambda a:safe_div(a[-1]-mean(a),std(a)))

def ts_delta(x,w):
    return [v-x[i-w] if i>=w else NA for i,v in enumerate(x)]

def ts_max(x,w):
    return windows(x,w,max)

def ts_min(x,w):
    return windows(x,w,min)

def ts_skew(x,w):
    return windows(x,w,skew_unbiased)

def ts_rank(x,w):
    return windows(x,w,lambda a:average_ranks(a)[-1]/w)

def ts_corr(x,y,w):
    return [pearson_corr(x[i-w:i],y[i-w:i]) if i>=w else NA for i in range(1,len(x)+1)]