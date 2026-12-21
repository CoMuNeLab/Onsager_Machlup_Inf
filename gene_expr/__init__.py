import os
import sys
import numpy as np

import graph_tool.all as gt
from graph_tool.inference.reconstruction import DynamicsBlockStateBase

_dir = os.path.dirname(os.path.abspath(__file__))
if _dir not in sys.path:
    sys.path.insert(0, _dir)
import libgene_expr_ext

class GeneExprBlockState(DynamicsBlockStateBase):
    r"""Network reconstruction block state for continuous-time Gene Regulatory
    Network (GRN) gene expression dynamics modeled by Euler-Maruyama SDE:
        dx_i(t)/dt = -\gamma_i x_i(t) + V_i \sigma(\sum_j W_{i,j} x_j(t)) + \sqrt{2 D_i} \xi_i(t)
    with Gaussian Onsager-Machlup likelihood (model.md & inference_article__method_breakdown.md).
    """
    def __init__(self, s, g=None, self_loops=True, dt=1.0, **kwargs):
        q = 3
        theta = kwargs.pop("theta", [np.log(0.5), np.log(2.0), np.log(0.05)])
        theta_range = kwargs.pop("theta_range", [(-5.0, 3.0), (-3.0, 4.0), (-8.0, 1.0)])
        tdelta = kwargs.pop("tdelta", [1e-8] * q)
        tdelta_min = kwargs.pop("tdelta_min", [1e-8] * q)
        disable_tdist = kwargs.pop("disable_tdist", True)

        if isinstance(s, (list, tuple)) and len(s) > 0 and isinstance(s[0], np.ndarray):
            N = s[0].shape[0]
            if g is None:
                g = gt.Graph(N, directed=True)
            s = [g.new_vp("vector<double>", vals=arr) for arr in s]

        use_em_likelihood = kwargs.pop("use_em_likelihood", False)

        DynamicsBlockStateBase.__init__(
            self, s, g=g, self_loops=self_loops, q_t=q,
            theta=theta, theta_range=theta_range,
            tdelta=tdelta, tdelta_min=tdelta_min,
            disable_tdist=disable_tdist,
            **dict(dict(directed=True, dt=dt, use_em_likelihood=use_em_likelihood), **kwargs)
        )
        self.theta_first = False

    def _make_state(self):
        return libgene_expr_ext.make_gene_expr_state(
            self._state, self.ot, self.os, self.oactive, self.params
        )


class SteadyStateBlockState(DynamicsBlockStateBase):
    r"""Multi-context node-local steady-state residual block state (Engine I / Path 1b):
        x_hat_v^(c,p) = sigma(logit(b_v^(c)) + sum_{u != v} W[v,u] * dx_u^(c,p))
    with exact target-gene masking via active[c][k, p] = 0, per-context basal activities
    b_ctx, and heteroscedastic precision weights tau_ctx.
    """
    def __init__(self, s, b_ctx, tau_ctx=None, active=None, g=None,
                 self_loops=False, use_theta_scale=False, **kwargs):
        import libsteady_state_ext
        self._lib_ss = libsteady_state_ext

        q = 1
        theta = kwargs.pop("theta", [0.0])
        theta_range = kwargs.pop("theta_range", [(-6.0, 4.0)])
        tdelta = kwargs.pop("tdelta", [1e-6])
        tdelta_min = kwargs.pop("tdelta_min", [1e-6])
        disable_tdist = kwargs.pop("disable_tdist", True)

        if isinstance(s, (list, tuple)) and len(s) > 0 and isinstance(s[0], np.ndarray):
            N = s[0].shape[0]
            if g is None:
                g = gt.Graph(N, directed=True)
            s = [g.new_vp("vector<double>", vals=arr) for arr in s]
        elif isinstance(s, np.ndarray):
            N = s.shape[0]
            if g is None:
                g = gt.Graph(N, directed=True)
            s = [g.new_vp("vector<double>", vals=s)]

        if active is not None and isinstance(active, (list, tuple)) and len(active) > 0 and isinstance(active[0], np.ndarray):
            active = [g.new_vp("vector<int32_t>", vals=arr.astype(np.int32)) for arr in active]

        b_list = [[float(v) for v in row] for row in b_ctx]
        extra = {"b_ctx": b_list, "use_theta_scale": bool(use_theta_scale)}
        if tau_ctx is not None:
            extra["tau_ctx"] = [
                [[float(val) for val in row] for row in mat]
                for mat in tau_ctx
            ]

        DynamicsBlockStateBase.__init__(
            self, s, g=g, active=active, self_loops=self_loops, q_t=q,
            theta=theta, theta_range=theta_range,
            tdelta=tdelta, tdelta_min=tdelta_min,
            disable_tdist=disable_tdist,
            **dict(dict(directed=True), **extra, **kwargs)
        )
        self.theta_first = False

    def _make_state(self):
        return self._lib_ss.make_steady_state(
            self._state, self.ot, self.os, self.oactive, self.params
        )
