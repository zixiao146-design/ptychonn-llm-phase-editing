"""Bounded typed update expressions. Interpreted data, no candidate Python execution."""
import hashlib
import copy
import json
import math
from collections import defaultdict
from fractions import Fraction

import numpy as np
from scipy import fft
if __package__:
    from . import physics
else:
    import physics


GRID = dict(precond=["energy", "sqrt", "global"], history=["none", "momentum", "secant"],
            gate=["none", "alignment", "residual"], lr=[.25, .6, 1., 1.5],
            beta=[.3, .65, .9], floor=[.01, .08, .25])
SCALARS = {"h", "M", "overlap", "align", "ratio"}
VECTORS = {"g", "global", "local", "prev", "base"}
CONSTANTS = [-2., -1., -.5, 0., .05, .1, .2, .25, .5, .75, .8, .9, 1., 1.25, 1.5, 1.75, 2.]
MAX_NODES, MAX_DEPTH = 27, 7
BINARY = {"add", "sub", "mul", "div", "min", "max"}
UNARY = {"neg", "mag", "sqrtabs", "clip"}


def encoded(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False, sort_keys=True)


def raw_identity(spec):
    return hashlib.sha256(encoded(spec).encode()).hexdigest()


def inspect_tree(node, depth=1, count=None):
    if count is None:
        count = [0]
    count[0] += 1
    if depth > MAX_DEPTH or count[0] > MAX_NODES:
        raise ValueError("Expression exceeds node/depth allowance")
    if type(node) in (int, float):
        if node not in CONSTANTS:
            raise ValueError("Off-grid scalar")
        return "s"
    if isinstance(node, str):
        if node in VECTORS:
            return "v"
        if node in SCALARS:
            return "s"
        raise ValueError("Unknown terminal")
    if not isinstance(node, list) or not node or not isinstance(node[0], str):
        raise ValueError("Expected prefix operation array")
    op = node[0]
    if op not in BINARY | UNARY or len(node) != (3 if op in BINARY else 2):
        raise ValueError("Unknown operation or wrong arity")
    types = [inspect_tree(n, depth + 1, count) for n in node[1:]]
    if op in {"add", "sub"} and types[0] == types[1]:
        return types[0]
    if op == "mul" and "s" in types:
        return "v" if "v" in types else "s"
    if op == "div" and types[1] == "s":
        return types[0]
    if op == "neg":
        return types[0]
    if op == "mag" or (op in {"sqrtabs", "clip", "min", "max"} and all(t == "s" for t in types)):
        return "s"
    raise ValueError("Incompatible scalar/vector types")


def validate(spec):
    if not isinstance(spec, dict):
        raise ValueError("Expected an algorithm record")
    if spec.get("kind") != "expr":
        physics.validate(spec)
        return
    if set(spec) != {"kind", "base", "tree"} or not isinstance(spec["base"], dict) or spec["base"].get("kind") not in ("accelerated","rpie"):
        raise ValueError("Invalid structural specification")
    physics.validate(spec["base"])
    if inspect_tree(spec["tree"]) != "v":
        raise ValueError("Root must be a complex update field")


def grammar_description(mode, base):
    if mode == "A":
        return dict(kind="rule", fields=GRID,
            semantics="d=g/[M*(floor+(1-floor)*h)^p] where M=max H,h=H/M,p=1,.5,0 for energy,sqrt,global. "
            "At first iteration use lr*d. Later update gate*(lr*d+beta*prev_dx) for momentum; "
            "secant blends clipped positive BB2 times d with unit gain; none uses lr*d. "
            "gate may multiply by 1, 1+.5*cos(previous d, d), or clip(sqrt(current/previous SSE),.5,1.5).")
    if mode != "B":
        raise ValueError("Unknown branch")
    physics.validate(base)
    if base["kind"] not in ("accelerated","rpie"):
        raise ValueError("Structural grammar requires a frozen numerical anchor")
    sequential=base["kind"]=="rpie"
    schedule=("Sequential rPIE schedule: for each frame, compute its gradient, apply the tree immediately to "
              "its object patch and use the updated object for subsequent frames. Scan order fixed identically "
              "across algorithms. H=abs(probe)^2 (local patch), M=max(H). prev is the previous sweep's "
              "actual computed increment at exactly this same scan position (zero first sweep), "
              "ratio compares current vs previous sweep amplitude squared residual sums at this same position."
              if sequential else "One batch gradient and one full-field update per complete scan; "
              "H is full accumulated illumination; prev and ratio refer to previous complete scan.")
    return dict(kind="expr", base=base, syntax="Submit exactly {kind:'expr',base:<exact common base>,tree:T}. "
        "T is a JSON prefix AST with counts including leaves; root must be a vector. "
        "A scalar is a real scalar/image; a vector is a complex patch/field. All arithmetic is pixelwise, "
        "except M and ratio. No state beyond the supplied leaves. Propose genuine operational relations.",
        schedule=schedule,max_nodes=MAX_NODES, max_depth=MAX_DEPTH, scalar_constants=CONSTANTS,
        vector_leaves={"g":"unscaled adjoint descent correction", "global":"g/M",
            "local":"g/((1-alpha)*H+alpha*M)" if sequential else "g/(.02*M+.98*H)",
            "prev":"previous actual complex increment at the corresponding position (initial zero)",
            "base":"original sequential rPIE correction: lr*g/((1-alpha)*H+alpha*M)" if sequential
                   else "lr*local+momentum*prev, with the frozen base coefficients"},
        scalar_leaves=dict(h="H/M (pixel illumination)", M="max(H), global",
            overlap="global accumulated object-plane illumination divided by its global maximum, sampled at this update patch",
            align="clipped real cosine(local,prev); 0 if either vanishes",
            ratio="clip(sqrt(current/previous detector amplitude SSE),0.5,1.5); first one"),
        operations=dict(add="(v,v)->v or (s,s)->s",sub="(v,v)->v or (s,s)->s",
            mul="(v,s),(s,v)->v or (s,s)->s",div="(v,s)->v or (s,s)->s: a/max(abs(b),.25)",
            neg="v->v or s->s",mag="absolute magnitude v->s or s->s",sqrtabs="s->sqrt(abs(s))",
            clip="s->clip(s,-1,1)",min="(s,s)->s",max="(s,s)->s"))


def _const(x):
    return {(): Fraction(str(x))} if x else {}


def _add(a, b):
    result = defaultdict(Fraction, a)
    for k,v in b.items():
        result[k] += v
    return {k:v for k,v in result.items() if v}


def _mul(a, b):
    out = defaultdict(Fraction)
    for i,x in a.items():
        for j,y in b.items():
            out[tuple(sorted(i+j))] += x*y
    return {k:v for k,v in out.items() if v}


def _key(a):
    return encoded([[list(k), str(v)] for k,v in sorted(a.items())])


def _atom(name):
    return {(name,): Fraction(1)}


def _positive_key(a):
    # Fixed sign represents a polynomial modulo sign inside |·| operations.
    neg = _mul(_const(-1), a)
    return min(_key(a), _key(neg))


def _polynomial(n, base):
    """Exact rational polynomials in leaves and opaque nonlinear subexpressions."""
    if type(n) in (int, float):
        return _const(n)
    if isinstance(n, str):
        if n == "base":
            return _add(_mul(_const(base["lr"]), _atom("local")),
                        _mul(_const(base.get("momentum",0)), _atom("prev")))
        if n == "g":
            return _mul(_atom("global"), _atom("M"))
        return _atom(n)
    op = n[0]
    a = _polynomial(n[1], base)
    b = _polynomial(n[2], base) if op in BINARY else None
    if op == "add":
        return _add(a,b)
    if op == "neg":
        return _mul(_const(-1),a)
    if op == "sub":
        return _add(a,_mul(_const(-1),b))
    if op == "mul":
        return _mul(a,b)
    if op == "div":
        if not a:
            return {}
        if not b or list(b) == [()]:
            return _mul(a, {(): 1/max(abs(b.get((),0)), Fraction(1,4))})
        return _mul(a, _atom(encoded(["inv_abs_floor",_positive_key(b)])))
    if op in ("min","max"):
        if a == b:
            return a
        if set(a) <= {()} and set(b) <= {()}:
            fn = min if op == "min" else max
            return _const(fn(a.get((),0), b.get((),0)))
        return _atom(encoded([op,*sorted([_key(a),_key(b)])]))
    if set(a) <= {()}:
        x = a.get((), Fraction(0))
        if op == "mag":
            return _const(abs(x))
        if op == "clip":
            return _const(max(-1,min(1,x)))
        if op == "sqrtabs":
            p,q=math.isqrt(abs(x.numerator)),math.isqrt(x.denominator)
            if p*p == abs(x.numerator) and q*q == x.denominator:
                return _const(Fraction(p,q))
    return _atom(encoded([op,_positive_key(a) if op in ("mag","sqrtabs") else _key(a)]))


def identity(spec):
    """Sound algebraic reductions for diagnostics/caching; full symbolic equivalence is undecidable here."""
    validate(spec)
    kind=spec["kind"]
    if kind in ("expr","accelerated","rpie"):
        base=spec.get("base",spec)
        poly = _polynomial(spec.get("tree","base"),base)
        # A sequential patch update and a simultaneous full-object update with
        # identical syntax have different operators and illumination definitions.
        return raw_identity(["expr-polynomial",base["kind"],base.get("alpha"),_key(poly)])
    canonical=dict(spec)
    if kind=="rule":
        if canonical["precond"]=="global":
            canonical.pop("floor")
        if canonical["history"]=="none":
            canonical.pop("beta")
    for k,v in canonical.items():
        if type(v) in (int,float):
            canonical[k]=float(v)
    return raw_identity(canonical)


def compile_update(spec):
    validate(spec)
    if spec["kind"] != "expr":
        raise ValueError("compile_update is for expression rules")
    tree, base = spec["tree"], spec["base"]
    def compile_node(n):
        if type(n) in (int,float):
            val = np.float32(n)
            return lambda env:val
        if isinstance(n,str):
            return lambda env:env[n]
        op=n[0]
        first=compile_node(n[1])
        if len(n)==2:
            fn={"neg":np.negative,"mag":np.abs,"sqrtabs":lambda x:np.sqrt(abs(x)),
                "clip":lambda x:np.clip(x,-1,1)}[op]
            return lambda env:fn(first(env))
        second=compile_node(n[2])
        fn={"add":np.add,"sub":np.subtract,"mul":np.multiply,"div":lambda x,y:x/np.maximum(np.abs(y),.25),
            "min":np.minimum,"max":np.maximum}[op]
        return lambda env:fn(first(env),second(env))
    fn=compile_node(tree)
    def leaves(n):
        if isinstance(n,str):
            return {n}
        if not isinstance(n,list):
            return set()
        return set().union(*(leaves(c) for c in n[1:]))
    used=leaves(tree)
    def kernel(g,h,maximum,prev_dx,sse,prev_sse,*,illumination=None,overlap=None,denominator=None):
        env={"g":g,"h":h,"M":np.float32(maximum),"prev":prev_dx,"overlap":h if overlap is None else overlap}
        if "global" in used:
            env["global"]=g/maximum
        sequential=base["kind"]=="rpie"
        if used & {"local","base","align"} and denominator is None:
            H=h*maximum if illumination is None else illumination
            denominator=(1-base["alpha"])*H+base["alpha"]*maximum if sequential else .02*maximum+.98*H
        if used & {"local","align"} or ("base" in used and not sequential):
            env["local"]=g/denominator
        if "base" in used:
            env["base"]=(base["lr"]*g/denominator if sequential
                         else base["lr"]*env["local"]+base["momentum"]*prev_dx)
        if "align" in used:
            loc=env["local"]
            den=abs(loc)*abs(prev_dx)
            env["align"]=np.clip(np.real(np.conj(loc)*prev_dx)/np.maximum(den,1e-12),-1,1)
        if "ratio" in used:
            val=1. if prev_sse is None else np.clip(np.sqrt(sse/max(prev_sse,1e-18)),.5,1.5)
            env["ratio"]=np.float32(val)
        return np.asarray(fn(env),dtype=np.complex64)
    return kernel


def reconstruct(m, initial, spec, epochs):
    if spec.get("kind")!="expr":
        return physics.reconstruct(m,initial,spec,epochs)
    kernel=compile_update(spec)
    if type(epochs) is not int or epochs<1:
        raise ValueError("Positive number of scans required")
    x=np.array(initial,dtype=np.complex64,copy=True)
    if x.shape!=m.shape:
        raise ValueError("Incorrect initialization shape")
    if spec["base"]["kind"]=="rpie":
        return _sequential(m,x,spec["base"],epochs,kernel)
    idx=physics._pixel_indices(m)
    target=fft.ifftshift(np.sqrt(m.intensity),axes=physics.AXES)
    energy=max(float(np.sum(m.intensity,dtype=np.float64)),1e-12)
    maximum=float(m.illumination.max())
    h=m.illumination/maximum
    previous=np.zeros_like(x)
    prior_sse=None
    trace=[]
    for t in range(1,epochs+1):
        g,sse=physics._batch(m,x,idx,target)
        with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
            dx=kernel(g,h,maximum,previous,sse,prior_sse,illumination=m.illumination)
            x+=dx
        if not np.isfinite(x).all() or not np.isfinite(sse) or np.max(abs(x))>1e5:
            raise FloatingPointError(f"Nonfinite or unstable reconstruction at scan {t}")
        previous,prior_sse=dx,sse
        trace.append(dict(epoch=t,amplitude_residual_rel=float(np.sqrt(sse/energy)),
                          forward_frames=len(m.positions),adjoint_frames=len(m.positions)))
    return x,trace


def _sequential(m,x,base,epochs,kernel):
    """Fixed rPIE frame order. Updates at other positions immediately affect the current patch."""
    target=fft.ifftshift(np.sqrt(m.intensity),axes=physics.AXES)
    energy=max(float(np.sum(m.intensity,dtype=np.float64)),1e-12)
    illumination=abs(m.probe)**2
    maximum=float(illumination.max())
    h=illumination/maximum
    denominator=(1-base["alpha"])*illumination+base["alpha"]*maximum
    overlap=m.illumination/float(m.illumination.max())
    ny,nx=m.probe.shape
    windows=[(slice(j,j+ny),slice(i,i+nx)) for j,i in m.positions]
    overlap_windows=[overlap[w] for w in windows]
    prior_dx=np.zeros((len(windows),ny,nx),dtype=np.complex64)
    prior_sse=[None]*len(windows)
    conj_probe=np.conj(m.probe)
    trace=[]
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        for t in range(1,epochs+1):
            sse=0.
            order=np.random.default_rng(41900+t).permutation(len(windows))
            for frame in order:
                win=x[windows[frame]]
                w=fft.fft2(win*m.probe,norm="ortho",workers=1)
                res,frame_sse=physics._residual(w,target[frame])
                sse+=frame_sse
                correction=conj_probe*fft.ifft2(res,norm="ortho",workers=1)
                dx=kernel(correction,h,maximum,prior_dx[frame],frame_sse,prior_sse[frame],
                          illumination=illumination,overlap=overlap_windows[frame],denominator=denominator)
                win+=dx
                prior_dx[frame]=dx
                prior_sse[frame]=frame_sse
            if not np.isfinite(x).all() or not np.isfinite(sse) or np.max(abs(x))>1e5:
                raise FloatingPointError(f"Nonfinite or unstable reconstruction at scan {t}")
            trace.append(dict(epoch=t,amplitude_residual_rel=float(np.sqrt(sse/energy)),
                              forward_frames=len(windows),adjoint_frames=len(windows)))
    return x,trace


def ablated(spec):
    """Remove the largest eligible nonroot operation; deterministic ties by node count, then preorder."""
    validate(spec)
    out=copy.deepcopy(spec)
    if spec["kind"]=="rule":
        if out["history"]!="none":
            out["history"]="none"
        elif out["gate"]!="none":
            out["gate"]="none"
        else:
            out["precond"]="global"
        return out
    if spec["kind"]!="expr":
        return out
    choices=[]
    def scan(n,path):
        if not isinstance(n,list):
            return 1,1
        children=[scan(c,path+(i,)) for i,c in enumerate(n[1:],start=1)]
        depth=1+max(d for d,_ in children)
        count=1+sum(c for _,c in children)
        compatible=[i for i,c in enumerate(n[1:],start=1) if inspect_tree(c)==inspect_tree(n)]
        if path and compatible:
            choices.append((-depth,-count,path,compatible[0]))
        return depth,count
    scan(out["tree"],())
    if choices:
        _,_,path,child=min(choices)
        parent=out["tree"]
        for idx in path[:-1]:
            parent=parent[idx]
        parent[path[-1]]=parent[path[-1]][child]
    return out
