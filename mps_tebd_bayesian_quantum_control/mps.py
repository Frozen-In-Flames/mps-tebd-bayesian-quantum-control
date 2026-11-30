"""Matrix Product State (MPS) core.

A state of N spin-1/2 sites is stored as a chain of tensors A[i] with
shape (chi_left, 2, chi_right). Two-site gates are applied with an SVD
that truncates to a maximum bond dimension. Expectation values use
cached left/right environments so a full energy evaluation costs O(N)
tensor contractions instead of one global contraction.

This is a classical simulation of a quantum system. Nothing here runs
on quantum hardware.
"""

import numpy as np

# Counts how many times the SVD fallback path was used. Diagnostics only.
svd_fallback_count = 0


def robust_svd(matrix):
    """SVD with a retry path for near-singular tensors.

    First tries numpy's SVD (LAPACK gesdd). If that fails or returns
    non-finite values, retries with an eigendecomposition of M M^H,
    which is the alternative route for the same decomposition. Returns
    (U, S, Vh) with S sorted in descending order.
    """
    global svd_fallback_count
    try:
        u, s, vh = np.linalg.svd(matrix, full_matrices=False)
        if np.all(np.isfinite(s)) and np.all(np.isfinite(u)) and np.all(np.isfinite(vh)):
            return u, s, vh
    except np.linalg.LinAlgError:
        pass
    svd_fallback_count += 1
    gram = matrix @ matrix.conj().T
    gram = 0.5 * (gram + gram.conj().T)
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    u = evecs[:, order]
    s = np.sqrt(evals)
    safe = np.where(s > 1e-14, s, 1.0)
    vh = (u.conj().T @ matrix) / safe[:, None]
    zero_rows = s <= 1e-14
    if np.any(zero_rows):
        vh[zero_rows] = 0.0
    return u, s, vh


def force_svd_fallback(matrix):
    """Run only the eigendecomposition fallback path (used by tests)."""
    global svd_fallback_count
    svd_fallback_count += 1
    gram = matrix @ matrix.conj().T
    gram = 0.5 * (gram + gram.conj().T)
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    u = evecs[:, order]
    s = np.sqrt(evals)
    safe = np.where(s > 1e-14, s, 1.0)
    vh = (u.conj().T @ matrix) / safe[:, None]
    zero_rows = s <= 1e-14
    if np.any(zero_rows):
        vh[zero_rows] = 0.0
    return u, s, vh


class MPS:
    """An MPS for N spin-1/2 sites with bond dimension capped at chi_max."""

    def __init__(self, tensors, chi_max):
        self.tensors = [np.array(t, dtype=complex) for t in tensors]
        self.n = len(tensors)
        self.chi_max = chi_max

    def copy(self):
        return MPS([t.copy() for t in self.tensors], self.chi_max)

    # -- construction -------------------------------------------------

    @classmethod
    def ghz(cls, n, chi_max):
        """GHZ state (|00..0> + |11..1>) / sqrt(2) as an exact MPS."""
        tensors = []
        for i in range(n):
            if n == 1:
                t = np.zeros((1, 2, 1), dtype=complex)
                t[0, 0, 0] = 1.0 / np.sqrt(2.0)
                t[0, 1, 0] = 1.0 / np.sqrt(2.0)
            elif i == 0:
                t = np.zeros((1, 2, 2), dtype=complex)
                t[0, 0, 0] = 1.0
                t[0, 1, 1] = 1.0
            elif i == n - 1:
                t = np.zeros((2, 2, 1), dtype=complex)
                t[0, 0, 0] = 1.0 / np.sqrt(2.0)
                t[1, 1, 0] = 1.0 / np.sqrt(2.0)
            else:
                t = np.zeros((2, 2, 2), dtype=complex)
                t[0, 0, 0] = 1.0
                t[1, 1, 1] = 1.0
            tensors.append(t)
        return cls(tensors, chi_max)

    @classmethod
    def product(cls, n, chi_max, up=True):
        """Product state, all spins up (or down) along z."""
        tensors = []
        for _ in range(n):
            t = np.zeros((1, 2, 1), dtype=complex)
            t[0, 0 if up else 1, 0] = 1.0
            tensors.append(t)
        return cls(tensors, chi_max)

    # -- gates ---------------------------------------------------------

    def apply_single_site_gate(self, site, gate):
        """Apply a 2x2 single-site gate at the given site."""
        a = self.tensors[site]
        self.tensors[site] = np.einsum("st,atc->asc", gate, a)

    def apply_two_site_gate(self, site, gate, cutoff=1e-12):
        """Apply a 4x4 two-site gate to sites (site, site+1).

        gate is indexed (s_out, s_out_next, s_in, s_in_next) after
        reshaping from a (4, 4) matrix with row (s_out, s_out_next)
        and column (s_in, s_in_next). The SVD truncates to chi_max
        and drops singular values below cutoff relative to the largest.
        """
        left = self.tensors[site]
        right = self.tensors[site + 1]
        chi_l, _, chi_m = left.shape
        _, _, chi_r = right.shape
        theta = np.tensordot(left, right, axes=([2], [0]))
        # theta: (chi_l, s_in, s_in_next, chi_r)
        theta = np.einsum("pqrs,arsb->apqb", gate.reshape(2, 2, 2, 2), theta)
        # theta: (chi_l, s_out, s_out_next, chi_r)
        matrix = theta.reshape(chi_l * 2, 2 * chi_r)
        u, s, vh = robust_svd(matrix)
        keep = int(np.sum(s > cutoff * s[0])) if s.size and s[0] > 0 else 0
        keep = max(1, min(keep, self.chi_max, s.size))
        u = u[:, :keep]
        s = s[:keep]
        vh = vh[:keep, :]
        # Do NOT rescale s: the singular values of theta carry the
        # state norm through the unitary gate. Rescaling by ||s||
        # would be wrong whenever the environments on either side of
        # the bond are not the identity (the usual case), because
        # ||theta|| is then not the state norm. Truncation is the
        # only norm change, and it is the measured truncation error.
        self.tensors[site] = u.reshape(chi_l, 2, keep)
        self.tensors[site + 1] = (s[:, None] * vh).reshape(keep, 2, chi_r)

    def left_canonicalize(self):
        """Re-orthogonalize the chain left to right with QR sweeps."""
        for i in range(self.n - 1):
            a = self.tensors[i]
            chi_l, _, chi_r = a.shape
            q, r = np.linalg.qr(a.reshape(chi_l * 2, chi_r))
            self.tensors[i] = q.reshape(chi_l, 2, q.shape[1])
            self.tensors[i + 1] = np.tensordot(r, self.tensors[i + 1], axes=([1], [0]))

    # -- environments and expectation values ---------------------------

    def left_environments(self):
        """L[k] contracts sites 0..k-1 of <psi|psi>; L[0] is [[1]]."""
        envs = [np.ones((1, 1), dtype=complex)]
        for k in range(self.n):
            a = self.tensors[k]
            envs.append(np.einsum("ij,ikl,jkm->lm", envs[k], a.conj(), a))
        return envs

    def right_environments(self):
        """R[k] contracts sites k..N-1 of <psi|psi>; R[N] is [[1]]."""
        envs = [None] * (self.n + 1)
        envs[self.n] = np.ones((1, 1), dtype=complex)
        for k in range(self.n - 1, -1, -1):
            a = self.tensors[k]
            envs[k] = np.einsum("ij,lki,mkj->lm", envs[k + 1], a.conj(), a)
        return envs

    def norm(self):
        """Norm of the state from the left environments."""
        return float(np.real(np.trace(self.left_environments()[self.n])))

    def expect_single_site(self, site, op, left_envs=None, right_envs=None):
        """Expectation value of a 2x2 operator at one site."""
        if left_envs is None:
            left_envs = self.left_environments()
        if right_envs is None:
            right_envs = self.right_environments()
        a = self.tensors[site]
        val = np.einsum(
            "ab,axc,byd,yx,cd->",
            left_envs[site],
            a.conj(),
            a,
            op,
            right_envs[site + 1],
            optimize=True,
        )
        return complex(val)

    def expect_two_site(self, site, op, left_envs=None, right_envs=None):
        """Expectation value of a 4x4 operator on sites (site, site+1).

        op is indexed (s_out, s_out_next, s_in, s_in_next).
        """
        if left_envs is None:
            left_envs = self.left_environments()
        if right_envs is None:
            right_envs = self.right_environments()
        a = self.tensors[site]
        b = self.tensors[site + 1]
        # Contract pairwise in an explicit order, left to right.
        # The single 7-operand einsum (even with optimize=True)
        # costs ~0.5 s per call at chi=32: numpy's path optimizer
        # picks a contraction with a huge intermediate. The pairwise
        # order below is the optimal path (largest intermediate is
        # 2x2xchi x chi) and costs ~0.006 s for the identical value
        # (checked: agreement to 3e-15 on an evolved N=20 state).
        # Same math, same contraction, only the order is explicit.
        t1 = np.einsum("ab,axc->xbc", left_envs[site], a.conj())
        t2 = np.einsum("xbc,byd->xycd", t1, a)
        t3 = np.einsum("xycd,ywxz->wzcd", t2, op.reshape(2, 2, 2, 2))
        t4 = np.einsum("wzcd,czg->wzdg", t3, b.conj())
        t5 = np.einsum("wzdg,dwh->wzgh", t4, b)
        val = np.einsum("wzgh,gh->", t5, right_envs[site + 2])
        return complex(val)

    def schmidt_values(self, cut):
        """Schmidt coefficients across the bond between cut-1 and cut.

        Split the state as |psi> = sum_b |phi_b> |chi_b> with the left
        block open on bond b and the right block open on bond b. The
        overlap matrices are the cached environments: G_L = L[cut] and
        G_R = R[cut]. The nonzero eigenvalues of the left reduced
        density matrix equal the eigenvalues of G_L G_R, so the
        Schmidt values are the square roots of those eigenvalues.
        This is gauge-invariant: it holds whatever canonical form the
        MPS is in, unlike reading singular values off a one-sided
        sweep, which is only correct when the other side is canonical.
        """
        left_envs = self.left_environments()
        right_envs = self.right_environments()
        g_left = left_envs[cut]
        g_right = right_envs[cut]
        product = g_left @ g_right
        product = 0.5 * (product + product.conj().T)
        evals = np.linalg.eigvalsh(product)
        evals = np.maximum(np.real(evals), 0.0)
        total = np.sum(evals)
        if total <= 0:
            return np.zeros_like(evals)
        return np.sqrt(evals / total)

    def entanglement_entropy(self, cut=None):
        """Von Neumann entropy across the central bipartition (nats)."""
        if cut is None:
            cut = self.n // 2
        s = self.schmidt_values(cut)
        p = np.real(s) ** 2
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))
