import math


def paired_ttest(a, b, alpha=0.05, tail="two"):
    n = len(a)
    diffs = [a[i] - b[i] for i in range(n)]
    
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d)**2 for d in diffs) / (n - 1)
    se = math.sqrt(var_d / n)
    
    if se == 0:
        t = float('inf') if mean_d > 0 else float('-inf')
    else:
        t = mean_d / se
    
    df = n - 1
    p = compute_pvalue(t, df, tail)
    
    return {
        "n": n,
        "mean_a": sum(a)/n,
        "mean_b": sum(b)/n,
        "mean_diff": mean_d,
        "t": t,
        "df": df,
        "p_value": p,
        "significant": p < alpha,
        "tail": tail
    }


def compute_pvalue(t, df, tail="two"):
    x = df / (df + t * t)
    p_upper = incomplete_beta(x, df / 2.0, 0.5) / 2.0
    
    if tail == "two":
        p = 2.0 * (1.0 - (1.0 - p_upper))
        p = 2.0 * p_upper
    elif tail == "greater":
        cdf = 1.0 - p_upper if t >= 0 else p_upper
        p = 1.0 - cdf
    else:
        cdf = 1.0 - p_upper if t >= 0 else p_upper
        p = cdf
    
    return max(0.0, min(1.0, p))


def incomplete_beta(x, a, b):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - incomplete_beta(1 - x, b, a)
    
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    
    TINY = 1e-30
    f = TINY
    C = f
    D = 0.0
    
    for m in range(200):
        for s in (0, 1):
            if m == 0 and s == 0:
                num = 1.0
            elif s == 0:
                num = m * (b - m) * x / ((a + 2*m - 1) * (a + 2*m))
            else:
                num = -(a + m) * (a + b + m) * x / ((a + 2*m) * (a + 2*m + 1))
            D = 1.0 + num * D
            if abs(D) < TINY:
                D = TINY
            D = 1.0 / D
            C = 1.0 + num / C
            if abs(C) < TINY:
                C = TINY
            delta = C * D
            f *= delta
            if abs(delta - 1.0) < 1e-10:
                return front * f
    
    return front * f
