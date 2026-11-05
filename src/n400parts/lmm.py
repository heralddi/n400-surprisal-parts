"""Linear mixed models with independent scalar random-effect terms, fitted by maximum likelihood.

Model
-----
    y = X beta + Z b + e,   e ~ N(0, sigma2 I),   b ~ N(0, sigma2 Lambda Lambda')

Each random-effect term t is a pair (grouping codes g_t, covariate v_t). It
contributes one column of Z per level of its grouping factor,
Z_t[i, g_t(i)] = v_t(i), and Lambda is diagonal, holding theta_t >= 0 on every
column of term t. This covers formulas such as
(1|subj) + (0+x|subj) + (1|item): random intercepts and slopes without
correlation parameters.

Profiled deviance
-----------------
For a given theta (the same quantities as in lme4 and MixedModels.jl):

    A   = Lambda Z'Z Lambda + I                L = chol(A)
    c_u = L^-1 Lambda Z'y                      C_X = L^-1 Lambda Z'X
    M   = X'X - C_X'C_X                        R = chol(M)
    c_b = R^-1 (X'y - C_X'c_u)
    r2  = y'y - c_u'c_u - c_b'c_b
    deviance = log det A + n (1 + log(2 pi r2 / n))

and at the optimum beta = M^-1 (X'y - C_X'c_u), sigma2 = r2 / n,
Cov(beta) = sigma2 M^-1 and the conditional modes (BLUPs)
b = Lambda L^-T (c_u - C_X beta).

Two ways to evaluate it
-----------------------
"dense" follows the steps above literally with a q x q Cholesky factor.

"schur" applies when some term is the only term of its grouping factor, such
as (1|item). That term's block of A is diagonal, so it can be eliminated
exactly: only the Schur complement of the remaining block (the subject terms)
is factorised. All cross-products are computed once per model, and the
levels of the diagonal term are pooled by their diagonal entry of Z'Z, so
one deviance evaluation costs a few small matrix products and one Cholesky
factorisation of size (number of subject columns).

Both give the same deviance up to rounding (see tests/test_lmm.py).

Optimiser
---------
L-BFGS-B on theta with bounds [0, inf) and central-difference gradients, then
a Nelder-Mead polish (xatol 1e-7, fatol 1e-9) on |theta|; the lower deviance
is kept. Neither step can be trusted to stop at the minimum on its own:

- L-BFGS-B stops when one iteration lowers f by less than ftol * max(|f|, 1).
  At a deviance near 1.7e5 and ftol 1e-12 that is any gain below about 2e-7,
  which can happen well away from the optimum. It is therefore given the
  deviance minus its value at the start of the round, so that each gain is
  compared with the drop in deviance so far (or 1, if that is larger) rather
  than with the deviance itself.
- Because the deviance is even in each theta_k, theta_k = 0 is always a
  stationary point, and Nelder-Mead can report success at points that are
  not stationary at all.

So every fit ends with two checks at the best point found: a central-difference
gradient, and a move of each component on its own (see LinearMixedModel.fit).
The fit restarts from that point until both checks pass, and it is only
reported as converged if they do.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, sparse
from scipy.linalg import cho_solve, cholesky, solve_triangular

LOG_2PI = float(np.log(2 * np.pi))
# Above this many distinct diagonal values, pooling the diagonal block's
# levels would cost more memory than it saves time.
MAX_POOLED_GROUPS = 64


# ---------------------------------------------------------------------------
# Model description
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RandomTerm:
    """A scalar random effect: an intercept or one slope for a grouping factor."""

    group: str
    covariate: str  # "1" for a random intercept
    codes: np.ndarray  # level index of every row, 0..nlevels-1
    values: np.ndarray  # covariate value of every row (ones for an intercept)
    levels: np.ndarray  # label of every level

    @property
    def name(self) -> str:
        if self.covariate == "1":
            return f"(1|{self.group})"
        return f"(0+{self.covariate}|{self.group})"

    @property
    def nlevels(self) -> int:
        return len(self.levels)


@dataclass
class Design:
    y: np.ndarray
    X: np.ndarray
    xnames: list[str]
    terms: list[RandomTerm]

    @property
    def term_names(self) -> list[str]:
        return [t.name for t in self.terms]


def expand_interaction(names: Sequence[str]) -> list[tuple[str, ...]]:
    """All main effects and interactions of a*b*c..., in the order a, b, c, a:b, a:c, b:c, a:b:c."""
    return [combo for size in range(1, len(names) + 1) for combo in itertools.combinations(names, size)]


def build_design(frame: pd.DataFrame, response: str, fixed: Sequence[str | tuple[str, ...]],
                 random: Sequence[tuple[str, str]], intercept: bool = True) -> Design:
    """Assemble y, X and the random-effect terms from a data frame.

    fixed lists column names, or tuples of names whose product is one column.
    random lists (covariate, group) pairs, with covariate "1" for an intercept.
    """
    columns, names = [], []
    if intercept:
        columns.append(np.ones(len(frame)))
        names.append("(Intercept)")
    for spec in fixed:
        parts = (spec,) if isinstance(spec, str) else tuple(spec)
        values = np.ones(len(frame))
        for part in parts:
            values = values * frame[part].to_numpy(dtype=float)
        columns.append(values)
        names.append(":".join(parts))
    terms = []
    for covariate, group in random:
        codes, levels = pd.factorize(frame[group], sort=True)
        values = np.ones(len(frame)) if covariate == "1" else frame[covariate].to_numpy(dtype=float)
        terms.append(RandomTerm(group, covariate, codes.astype(np.int64), values, np.asarray(levels)))
    X = np.column_stack(columns)
    y = frame[response].to_numpy(dtype=float)
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("missing or infinite values in the model frame")
    return Design(y=y, X=X, xnames=names, terms=terms)


AF_INTERACTION = ("log_freq", "nr_char", "word_pos")
AF_SUBJECT_SLOPES = ("baseline", "log_freq", "nr_char", "word_pos")


def af_design(frame: pd.DataFrame, surprisal: bool = True, predictor: str = "surp",
              surprisal_slope: bool = True) -> Design:
    """The N400 model of do_lmm.jl (Aurnhammer & Frank, 2019):

        N400 ~ surp + baseline + log_freq*nr_char*word_pos
               + (1|subj_nr) + (0+surp|subj_nr) + (0+baseline|subj_nr) + (0+log_freq|subj_nr)
               + (0+nr_char|subj_nr) + (0+word_pos|subj_nr) + (1|item)

    With surprisal=False this is the baseline model without the two surp terms.
    With surprisal_slope=False only (0+surp|subj_nr) is left out, which is the
    same as holding its variance at zero.
    """
    fixed: list[str | tuple[str, ...]] = [predictor] if surprisal else []
    fixed += ["baseline", *expand_interaction(AF_INTERACTION)]
    random = [("1", "subj_nr")]
    if surprisal and surprisal_slope:
        random.append((predictor, "subj_nr"))
    random += [(v, "subj_nr") for v in AF_SUBJECT_SLOPES] + [("1", "item")]
    return build_design(frame, "N400", fixed, random)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class LMMFit:
    deviance: float
    theta: np.ndarray
    beta: np.ndarray
    cov_beta: np.ndarray
    sigma2: float
    ranef: dict[str, np.ndarray]  # BLUPs b by term name, one value per level
    xnames: list[str]
    term_names: list[str]
    nobs: int
    converged: bool
    optimizer: str  # which step produced the kept optimum
    messages: dict[str, str] = field(default_factory=dict)
    nfev: int = 0
    seconds: float = 0.0
    method: str = ""
    gradient: np.ndarray | None = None  # central-difference gradient of the deviance at theta
    rounds: int = 0

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov_beta))

    @property
    def z(self) -> np.ndarray:
        return self.beta / self.se

    def coef(self, name: str) -> float:
        return float(self.beta[self.xnames.index(name)])

    def zvalue(self, name: str) -> float:
        return float(self.z[self.xnames.index(name)])

    def stderr(self, name: str) -> float:
        return float(self.se[self.xnames.index(name)])

    @property
    def sd(self) -> dict[str, float]:
        """Standard deviation of every random-effect term, sqrt(sigma2) * theta."""
        return {name: float(t * np.sqrt(self.sigma2)) for name, t in zip(self.term_names, self.theta, strict=True)}


def warm_start(term_names: Sequence[str], previous: LMMFit | Mapping[str, float] | None,
               default: float = 0.5) -> np.ndarray:
    """Starting theta: the previous fit's value for shared terms, default for new ones.

    previous is an earlier fit or a mapping from term name to theta.
    """
    if previous is None:
        known: Mapping[str, float] = {}
    elif isinstance(previous, LMMFit):
        known = dict(zip(previous.term_names, previous.theta, strict=True))
    else:
        known = previous
    return np.array([known.get(name, default) for name in term_names], dtype=float)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

def _term_matrix(terms: Sequence[RandomTerm], n: int) -> sparse.csc_matrix:
    blocks = [sparse.csr_matrix((t.values, (np.arange(n), t.codes)), shape=(n, t.nlevels)) for t in terms]
    return sparse.hstack(blocks, format="csc")


class _Tracker:
    """The deviance as seen by the optimisers: counts calls and keeps the lowest point evaluated."""

    def __init__(self, deviance):
        self._deviance = deviance
        self.calls = 0
        self.non_finite = 0
        self.best_dev = np.inf
        self.best_theta: np.ndarray | None = None
        self.best_step = "start"
        self.step = "start"  # label of the step currently evaluating

    def __call__(self, theta) -> float:
        self.calls += 1
        value = self._deviance(theta)
        if not np.isfinite(value):
            self.non_finite += 1
        elif value < self.best_dev:
            self.best_dev = value
            self.best_theta = np.abs(np.asarray(theta, dtype=float))
            self.best_step = self.step
        return value


class LinearMixedModel:
    """Profiled maximum-likelihood fits for independent scalar random-effect terms."""

    def __init__(self, y, X, terms: Sequence[RandomTerm], xnames: Sequence[str] | None = None,
                 method: str = "auto", diagonal_term: str | None = None):
        self.y = np.asarray(y, dtype=float)
        self.X = np.asarray(X, dtype=float)
        self.terms = list(terms)
        self.n, self.p = self.X.shape
        if self.y.shape != (self.n,):
            raise ValueError("y and X have different numbers of rows")
        for t in self.terms:
            if t.codes.shape != (self.n,) or t.values.shape != (self.n,):
                raise ValueError(f"term {t.name} does not have one entry per row")
        if np.linalg.matrix_rank(self.X) < self.p:
            raise ValueError("the fixed-effects matrix is rank deficient")
        self.xnames = list(xnames) if xnames is not None else [f"x{j}" for j in range(self.p)]
        self.term_names = [t.name for t in self.terms]
        if len(set(self.term_names)) != len(self.term_names):
            raise ValueError("random-effect term names must be unique")

        W = np.column_stack([self.X, self.y])
        self._WtW = W.T @ W

        diag = self._pick_diagonal_term(diagonal_term) if method in ("auto", "schur") else None
        if method == "schur" and diag is None:
            raise ValueError("no term is alone in its grouping factor, so the Schur path does not apply")
        if method not in ("auto", "schur", "dense"):
            raise ValueError(f"unknown method {method!r}")
        self.method = "dense" if diag is None else "schur"
        if self.method == "dense":
            self._setup_dense(W)
        else:
            self._setup_schur(W, diag)

    @classmethod
    def from_design(cls, design: Design, **kwargs) -> LinearMixedModel:
        return cls(design.y, design.X, design.terms, design.xnames, **kwargs)

    # -- setup ---------------------------------------------------------------

    def _pick_diagonal_term(self, wanted: str | None) -> int | None:
        """The term to eliminate: alone in its grouping factor, with the most levels."""
        groups = [t.group for t in self.terms]
        alone = [i for i, t in enumerate(self.terms) if groups.count(t.group) == 1]
        if len(self.terms) < 2:
            alone = []  # nothing would be left for the Schur complement
        if wanted is not None:
            index = self.term_names.index(wanted)
            if index not in alone:
                raise ValueError(f"{wanted} cannot be eliminated: it shares its grouping factor or is the only term")
            return index
        if not alone:
            return None
        return max(alone, key=lambda i: self.terms[i].nlevels)

    def _setup_dense(self, W: np.ndarray) -> None:
        Z = _term_matrix(self.terms, self.n)
        self._ZtZ = (Z.T @ Z).toarray()
        self._ZtW = np.asarray(Z.T @ W)
        self._col_term = np.concatenate([np.full(t.nlevels, k) for k, t in enumerate(self.terms)])
        self._q = Z.shape[1]

    def _setup_schur(self, W: np.ndarray, diag: int) -> None:
        self._diag = diag
        self._dense_terms = [k for k in range(len(self.terms)) if k != diag]
        dense = [self.terms[k] for k in self._dense_terms]
        d = self.terms[diag]
        Zs = _term_matrix(dense, self.n)
        Zd = _term_matrix([d], self.n)
        self._col_term = np.concatenate([np.full(t.nlevels, k) for k, t in zip(self._dense_terms, dense, strict=True)])
        self._qs = Zs.shape[1]
        self._ZsZs = (Zs.T @ Zs).toarray()
        G = (Zs.T @ Zd).toarray()  # q_s x q_d
        ZsW = np.asarray(Zs.T @ W)
        ZdW = np.asarray(Zd.T @ W)
        dd = np.bincount(d.codes, weights=d.values ** 2, minlength=d.nlevels)  # diagonal of Zd'Zd
        self._G, self._ZsW, self._ZdW, self._dd = G, ZsW, ZdW, dd
        values, inverse = np.unique(dd, return_inverse=True)
        self._pooled = len(values) <= MAX_POOLED_GROUPS
        if self._pooled:
            # Pool levels with equal diagonal entries: G D^-1 G' = sum_m w_m G_m G_m'.
            self._pool_values = values
            self._pool_counts = np.bincount(inverse, minlength=len(values)).astype(float)
            self._P = np.stack([G[:, inverse == m] @ G[:, inverse == m].T for m in range(len(values))])
            self._Q = np.stack([G[:, inverse == m] @ ZdW[inverse == m] for m in range(len(values))])
            self._R = np.stack([ZdW[inverse == m].T @ ZdW[inverse == m] for m in range(len(values))])

    # -- evaluation ----------------------------------------------------------

    def _check_theta(self, theta) -> np.ndarray:
        theta = np.abs(np.asarray(theta, dtype=float))
        if theta.shape != (len(self.terms),):
            raise ValueError(f"theta must have {len(self.terms)} entries")
        return theta

    def _schur_parts(self, theta: np.ndarray):
        lam = theta[self._col_term]
        t2 = theta[self._diag] ** 2
        if self._pooled:
            w = 1.0 / (t2 * self._pool_values + 1.0)
            GDG = np.tensordot(w, self._P, axes=1)
            GDH = np.tensordot(w, self._Q, axes=1)
            HDH = np.tensordot(w, self._R, axes=1)
            logdet_d = -float(self._pool_counts @ np.log(w))
        else:
            w = 1.0 / (t2 * self._dd + 1.0)
            Gw = self._G * w
            GDG = Gw @ self._G.T
            GDH = Gw @ self._ZdW
            HDH = self._ZdW.T @ (w[:, None] * self._ZdW)
            logdet_d = -float(np.log(w).sum())
        S = lam[:, None] * (self._ZsZs - t2 * GDG) * lam[None, :]
        S[np.diag_indices_from(S)] += 1.0
        Ls = cholesky(S, lower=True, check_finite=False)
        Ws = lam[:, None] * (self._ZsW - t2 * GDH)
        V = solve_triangular(Ls, Ws, lower=True, check_finite=False)
        K = t2 * HDH + V.T @ V
        logdet = logdet_d + 2.0 * float(np.log(np.diag(Ls)).sum())
        return K, logdet, (lam, Ls, Ws, w)

    def _dense_parts(self, theta: np.ndarray):
        lam = theta[self._col_term]
        A = lam[:, None] * self._ZtZ * lam[None, :]
        A[np.diag_indices_from(A)] += 1.0
        L = cholesky(A, lower=True, check_finite=False)
        C = solve_triangular(L, lam[:, None] * self._ZtW, lower=True, check_finite=False)
        K = C.T @ C
        logdet = 2.0 * float(np.log(np.diag(L)).sum())
        return K, logdet, (lam, L, C)

    def _profile(self, theta: np.ndarray):
        K, logdet, extra = self._schur_parts(theta) if self.method == "schur" else self._dense_parts(theta)
        p = self.p
        M = self._WtW[:p, :p] - K[:p, :p]
        rhs = self._WtW[:p, p] - K[:p, p]
        R = cholesky(M, lower=True, check_finite=False)
        cb = solve_triangular(R, rhs, lower=True, check_finite=False)
        r2 = float(self._WtW[p, p] - K[p, p] - cb @ cb)
        return logdet, r2, R, rhs, extra

    def deviance(self, theta) -> float:
        """Profiled ML deviance (-2 log-likelihood at the best beta and sigma2) for theta.

        Returns inf where the computation breaks down numerically, which only
        happens for absurdly large theta (tried, for example, by a line search).
        """
        try:
            logdet, r2, *_ = self._profile(self._check_theta(theta))
        except np.linalg.LinAlgError:
            return np.inf
        if not r2 > 0:
            return np.inf
        return logdet + self.n * (1.0 + LOG_2PI + np.log(r2 / self.n))

    def _blups(self, theta: np.ndarray, beta: np.ndarray, extra) -> dict[str, np.ndarray]:
        c = np.append(-beta, 1.0)
        if self.method == "dense":
            lam, L, C = extra
            u = solve_triangular(L, C @ c, lower=True, trans="T", check_finite=False)
            b = lam * u
            out, start = {}, 0
            for t in self.terms:
                out[t.name] = b[start:start + t.nlevels]
                start += t.nlevels
            return out
        lam, Ls, Ws, _ = extra
        td = theta[self._diag]
        u_s = cho_solve((Ls, True), Ws @ c, check_finite=False)
        e = td ** 2 * self._dd + 1.0
        u_d = (td * (self._ZdW @ c) - td * (self._G.T @ (lam * u_s))) / e
        b_s = lam * u_s
        out, start = {}, 0
        for k in self._dense_terms:
            t = self.terms[k]
            out[t.name] = b_s[start:start + t.nlevels]
            start += t.nlevels
        out[self.terms[self._diag].name] = td * u_d
        return {name: out[name] for name in self.term_names}

    def estimates(self, theta, deviance: float | None = None, **info) -> LMMFit:
        """Fixed effects, their covariance, sigma2 and BLUPs at a given theta."""
        theta = self._check_theta(theta)
        logdet, r2, R, rhs, extra = self._profile(theta)
        beta = cho_solve((R, True), rhs, check_finite=False)
        sigma2 = r2 / self.n
        cov = sigma2 * cho_solve((R, True), np.eye(self.p), check_finite=False)
        dev = logdet + self.n * (1.0 + LOG_2PI + np.log(r2 / self.n)) if deviance is None else deviance
        info.setdefault("converged", True)
        info.setdefault("optimizer", "none")
        return LMMFit(deviance=float(dev), theta=theta, beta=beta, cov_beta=cov, sigma2=sigma2,
                      ranef=self._blups(theta, beta, extra), xnames=self.xnames,
                      term_names=self.term_names, nobs=self.n, method=self.method, **info)

    # -- fitting -------------------------------------------------------------

    def gradient(self, theta, step: float = 1e-5, objective=None) -> np.ndarray:
        """Central-difference gradient of the deviance at theta.

        The step in component k is step * max(1, theta_k). The deviance is even
        in every component, so the backward point may cross zero; the result
        is then the derivative of that even function (exactly zero at
        theta_k = 0).
        """
        theta = self._check_theta(theta)
        objective = self.deviance if objective is None else objective
        grad = np.empty(len(theta))
        for k in range(len(theta)):
            h = step * max(1.0, theta[k])
            up, down = theta.copy(), theta.copy()
            up[k] += h
            down[k] -= h
            grad[k] = (objective(up) - objective(down)) / (2.0 * h)
        return grad

    def fit(self, theta0=None, polish: bool = True, maxfev: int = 20_000, max_rounds: int = 10,
            gtol: float = 1e-2, min_gain: float = 1e-7) -> LMMFit:
        """Minimise the profiled deviance over theta, from theta0 (default 0.5 for every term).

        One round is L-BFGS-B (with central-difference gradients) followed by
        a Nelder-Mead polish. Two checks follow at the lowest point evaluated
        so far:

        - the gradient check: every component of the central-difference
          gradient must be at most gtol in absolute value;
        - the boundary check: every component of theta is moved on its own (a
          component at zero to a few small positive values, any other one up
          and down by 5%, at least 1e-3). The deviance is even in each
          component, so theta_k = 0 is a stationary point that the gradient
          check cannot tell from a minimum.

        If a move lowers the deviance, or the gradient is too large and the
        round still made progress (more than min_gain), the next round starts
        from the best point. The fit is reported as converged only when both
        checks pass within max_rounds rounds; the gradient at the returned
        theta is stored with the fit. The returned theta is always the lowest
        point evaluated, whichever step found it.
        """
        start = time.perf_counter()
        k = len(self.terms)
        x = np.full(k, 0.5) if theta0 is None else self._check_theta(theta0)
        track = _Tracker(self.deviance)
        messages: dict[str, str] = {}
        rounds, stop = 0, "limit"
        while rounds < max_rounds:
            rounds += 1
            track.step = "start"
            ref = track(x)
            shift = ref if np.isfinite(ref) else 0.0
            track.step = "L-BFGS-B"
            # Line searches can try absurd theta, where the deviance is inf; the
            # finite-difference code then warns about inf - inf, which is harmless.
            with np.errstate(invalid="ignore", over="ignore"):
                first = optimize.minimize(lambda t: track(t) - shift, x, method="L-BFGS-B", jac="3-point",
                                          bounds=[(0.0, None)] * k,
                                          options={"maxiter": 2_000, "maxfun": maxfev, "ftol": 1e-12, "gtol": 1e-7})
            messages["L-BFGS-B"] = str(first.message)
            if polish:
                track.step = "Nelder-Mead"
                second = optimize.minimize(track, np.abs(first.x), method="Nelder-Mead",
                                           options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": maxfev,
                                                    "maxfev": maxfev})
                messages["Nelder-Mead"] = str(second.message)
            if track.best_theta is None:
                raise FloatingPointError("the deviance was not finite at any point the optimisers tried")
            theta, dev = track.best_theta.copy(), track.best_dev
            track.step = "gradient check"
            grad = self.gradient(theta, objective=track)
            track.step = "boundary check"
            moved = self._probe(theta, dev, track)
            if moved is not None:
                x = moved
                continue
            if np.max(np.abs(grad), initial=0.0) <= gtol:
                stop = "checks passed"
                break
            if ref - track.best_dev <= min_gain:
                stop = "stalled"  # the gradient is too large, but this round got nowhere
                break
            x = track.best_theta.copy()

        theta = track.best_theta
        grad = self.gradient(theta)  # at the point returned, which a check may have moved
        largest = float(np.max(np.abs(grad), initial=0.0))
        converged = stop == "checks passed" and largest <= gtol
        messages["rounds"] = str(rounds)
        messages["max |gradient|"] = f"{largest:.2e}"
        if stop == "limit":
            messages["rounds"] += " (limit reached; the last point could still be improved)"
        if largest > gtol:
            messages["gradient check"] = f"failed: max |gradient| {largest:.2e} > {gtol:g}"
        if track.non_finite:
            messages["non-finite evaluations"] = str(track.non_finite)
        return self.estimates(theta, deviance=track.best_dev, converged=converged, optimizer=track.best_step,
                              messages=messages, nfev=track.calls, seconds=time.perf_counter() - start,
                              gradient=grad, rounds=rounds)

    @staticmethod
    def _probe(theta: np.ndarray, dev: float, objective, near_zero: float = 1e-4,
               zero_steps=(1e-3, 1e-2, 1e-1), rel_step: float = 0.05, min_step: float = 1e-3,
               min_gain: float = 1e-6) -> np.ndarray | None:
        """Move each component of theta on its own; return the best point that lowers
        the deviance by more than min_gain, or None if there is none."""
        best, best_dev = None, dev - min_gain
        for k in range(len(theta)):
            if theta[k] < near_zero:
                candidates = zero_steps
            else:
                step = max(min_step, rel_step * theta[k])
                candidates = (theta[k] + step, max(theta[k] - step, 0.0))
            for value in candidates:
                trial = theta.copy()
                trial[k] = value
                result = objective(trial)
                if result < best_dev:
                    best, best_dev = trial, result
        return best
