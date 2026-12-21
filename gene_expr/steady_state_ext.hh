#ifndef STEADY_STATE_EXT_HH
#define STEADY_STATE_EXT_HH

#include <inference/uncertain/dynamics.hh>
#include <inference/uncertain/dynamics_base.hh>
#include <inference/uncertain/dynamics_util.hh>
#include <boost/python.hpp>
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <iostream>

namespace graph_tool
{

/**
 * Multi-context node-local steady-state residual likelihood (Engine I / Path 1b).
 *
 * Subclasses DStateBase directly so log_P has access to (context c, sample p, target v):
 *   x_hat_{v}^{(c,p)}(m) = sigma(logit(b_v^(c)) + m),   m = sum_{u != v} W[v, u] * dx_u^(c,p)
 *   -log P_{c,v,p}(m)    = 0.5 * tau_eff * ((b_v^(c) + dx_v^(c,p)) - x_hat)^2
 *                          - 0.5 * log(tau_eff / (2 * pi))
 * weighted by active[c][v][p] (0 for knocked-down target v == k, 1 otherwise).
 *
 * Global kinetic parameter: theta[0] = log(sigma_scale), modulating tau_eff = tau / sigma_scale^2.
 * Thread-safety: get_edge_dS / get_edges_dS / get_node_dS / get_node_prob are strictly
 * read-only on _m, so OpenMP parallel=True (with per-target locks in MCMCDynamicsState)
 * is completely race-free.
 */
class SteadyStateMultiContextState
    : public DStateBase
{
public:
    typedef vprop_map_t<std::vector<double>> smap_t;
    typedef vprop_map_t<std::vector<int32_t>> amap_t;

    template <class State>
    SteadyStateMultiContextState(State& s,
                                 boost::python::object ot,
                                 boost::python::object os,
                                 boost::python::object oa,
                                 boost::python::dict params)
        : _s(from_list<smap_t>(os)),
          _active(from_list<amap_t>(oa)),
          _theta(s._theta),
          _self_loops(s._self_loops)
    {
        (void)ot;
        _N = num_vertices(s._u);
        _C = _s.size();

        set_params(params);

        // Allocate and populate cached incoming fields _m[c][v][p] = sum_u W[v,u] * _s[c][u][p]
        _m.resize(_C);
        _all_active.clear();
        for (size_t c = 0; c < _C; ++c)
        {
            _m[c].resize(_N);
            size_t P = (_N > 0) ? _s[c][0].size() : 0;
            if (P > _all_active.size())
                _all_active.resize(P, 1);
            for (size_t v = 0; v < _N; ++v)
            {
                _m[c][v].assign(P, 0.0);
                for (auto e : in_or_out_edges_range(v, s._u))
                {
                    auto u = source(e, s._u);
                    if (u == v && !_self_loops)
                        continue;
                    double w = s._x[e];
                    if (w == 0.0)
                        continue;
                    auto& su = _s[c][u];
                    for (size_t p = 0; p < P; ++p)
                        _m[c][v][p] += w * su[p];
                }
            }
        }

        // Default b_ctx = 0.5, logit_b = 0.0 if not provided
        if (_b.size() != _C)
        {
            _b.assign(_C, std::vector<double>(_N, 0.5));
            _logit_b.assign(_C, std::vector<double>(_N, 0.0));
        }
        // Default tau_ctx = 1.0 everywhere if not provided
        if (_tau.size() != _C)
        {
            _tau.resize(_C);
            for (size_t c = 0; c < _C; ++c)
            {
                size_t P = (_N > 0) ? _s[c][0].size() : 0;
                _tau[c].assign(_N, std::vector<double>(P, 1.0));
            }
        }
    }

    void set_params(boost::python::dict p) override
    {
        namespace py = boost::python;
        if (p.has_key("b_ctx"))
        {
            py::list blist = py::extract<py::list>(p["b_ctx"]);
            size_t C = py::len(blist);
            _b.assign(C, std::vector<double>(_N, 0.5));
            _logit_b.assign(C, std::vector<double>(_N, 0.0));
            for (size_t c = 0; c < C; ++c)
            {
                py::object row = blist[c];
                size_t nr = py::len(row);
                for (size_t v = 0; v < std::min(nr, _N); ++v)
                {
                    double bv = py::extract<double>(row[v]);
                    bv = std::max(1e-4, std::min(1.0 - 1e-4, bv));
                    _b[c][v] = bv;
                    _logit_b[c][v] = std::log(bv / (1.0 - bv));
                }
            }
        }
        if (p.has_key("tau_ctx"))
        {
            py::list tlist = py::extract<py::list>(p["tau_ctx"]);
            size_t C = py::len(tlist);
            _tau.resize(C);
            for (size_t c = 0; c < C; ++c)
            {
                py::object mat = tlist[c];
                _tau[c].resize(_N);
                for (size_t v = 0; v < _N; ++v)
                {
                    py::object row = mat[v];
                    size_t P = py::len(row);
                    _tau[c][v].resize(P);
                    for (size_t pp = 0; pp < P; ++pp)
                    {
                        double tv = py::extract<double>(row[pp]);
                        _tau[c][v][pp] = std::max(0.0, tv);
                    }
                }
            }
        }
        if (p.has_key("use_theta_scale"))
            _use_theta_scale = py::extract<bool>(p["use_theta_scale"]);
        if (p.has_key("sigma_floor"))
            _sigma_floor = py::extract<double>(p["sigma_floor"]);
    }

    inline double log_P_elem(double sig_scale2, size_t c, size_t v, size_t p, double m) const
    {
        double tau_base = _tau[c][v][p];
        if (tau_base <= 0.0)
            return 0.0;
        double tau_eff = tau_base / sig_scale2;
        if (tau_eff < 1e-12)
            tau_eff = 1e-12;
        if (!std::isfinite(m))
            m = 0.0;
        double arg = _logit_b[c][v] + m;
        if (arg > 40.0) arg = 40.0;
        else if (arg < -40.0) arg = -40.0;
        double x_hat = 1.0 / (1.0 + std::exp(-arg));
        double x_obs = _b[c][v] + _s[c][v][p];
        double diff = x_obs - x_hat;
        // Exact Gaussian log-density: 0.5*log(tau_eff/(2*pi)) - 0.5*tau_eff*diff^2
        constexpr double half_log_2pi = 0.9189385332046727;
        return 0.5 * std::log(tau_eff) - half_log_2pi - 0.5 * tau_eff * diff * diff;
    }

    inline double get_sig_scale2(size_t v) const
    {
        if (!_use_theta_scale)
            return 1.0;
        auto& th = _theta[v];
        double lsig = (!th.empty()) ? std::max(-10.0, std::min(10.0, th[0])) : 0.0;
        double s = std::max(_sigma_floor, std::exp(lsig));
        return s * s;
    }

    inline int32_t is_active(size_t c, size_t v, size_t p) const
    {
        if (_active.empty())
            return 1;
        return _active[c][v][p];
    }

    double get_edge_dS(size_t u, size_t v, double x, double nx) override
    {
        double dx = nx - x;
        if (dx == 0.0)
            return 0.0;
        if (u == v && !_self_loops)
            return 0.0;
        double ss2 = get_sig_scale2(v);
        double dL = 0.0;
        for (size_t c = 0; c < _C; ++c)
        {
            auto& su = _s[c][u];
            auto& mv = _m[c][v];
            size_t P = mv.size();
            for (size_t p = 0; p < P; ++p)
            {
                int32_t w = is_active(c, v, p);
                if (w == 0)
                    continue;
                double m_old = mv[p];
                double m_new = m_old + dx * su[p];
                dL += w * (log_P_elem(ss2, c, v, p, m_new) - log_P_elem(ss2, c, v, p, m_old));
            }
        }
        return -dL;
    }

    template <class US, class XS>
    double get_edges_dS_impl(const US& us, size_t v, const XS& x, const XS& nx) const
    {
        double ss2 = get_sig_scale2(v);
        size_t nu = us.size();
        if (nu == 0)
            return 0.0;
        double dL = 0.0;
        for (size_t c = 0; c < _C; ++c)
        {
            auto& sc = _s[c];
            auto& mv = _m[c][v];
            size_t P = mv.size();
            for (size_t p = 0; p < P; ++p)
            {
                int32_t w = is_active(c, v, p);
                if (w == 0)
                    continue;
                double dm = 0.0;
                for (size_t i = 0; i < nu; ++i)
                {
                    if (us[i] == v && !_self_loops)
                        continue;
                    double dx = nx[i] - x[i];
                    if (dx != 0.0)
                        dm += dx * sc[us[i]][p];
                }
                if (dm == 0.0)
                    continue;
                double m_old = mv[p];
                dL += w * (log_P_elem(ss2, c, v, p, m_old + dm) - log_P_elem(ss2, c, v, p, m_old));
            }
        }
        return -dL;
    }

    double get_edges_dS(const std::vector<size_t>& us, size_t v,
                        const std::vector<double>& x,
                        const std::vector<double>& nx) override
    {
        return get_edges_dS_impl(us, v, x, nx);
    }

    double get_edges_dS(const std::array<size_t, 2>& us, size_t v,
                        const std::array<double, 2>& x,
                        const std::array<double, 2>& nx) override
    {
        return get_edges_dS_impl(us, v, x, nx);
    }

    double get_node_dS(size_t v, size_t l, double t, double nt) override
    {
        if (!_use_theta_scale || l != 0)
            return 0.0;
        double s_old = std::max(_sigma_floor, std::exp(std::max(-10.0, std::min(10.0, t))));
        double s_new = std::max(_sigma_floor, std::exp(std::max(-10.0, std::min(10.0, nt))));
        double ss2_old = s_old * s_old;
        double ss2_new = s_new * s_new;
        double dL = 0.0;
        for (size_t c = 0; c < _C; ++c)
        {
            auto& mv = _m[c][v];
            size_t P = mv.size();
            for (size_t p = 0; p < P; ++p)
            {
                int32_t w = is_active(c, v, p);
                if (w == 0)
                    continue;
                dL += w * (log_P_elem(ss2_new, c, v, p, mv[p]) - log_P_elem(ss2_old, c, v, p, mv[p]));
            }
        }
        return -dL;
    }

    double get_node_prob(size_t v) override
    {
        double ss2 = get_sig_scale2(v);
        double L = 0.0;
        for (size_t c = 0; c < _C; ++c)
        {
            auto& mv = _m[c][v];
            size_t P = mv.size();
            for (size_t p = 0; p < P; ++p)
            {
                int32_t w = is_active(c, v, p);
                if (w == 0)
                    continue;
                L += w * log_P_elem(ss2, c, v, p, mv[p]);
            }
        }
        return L;
    }

    double get_active_prob(size_t /*v*/) override
    {
        return 0.0;
    }

    void update_edge(size_t u, size_t v, double x, double nx) override
    {
        double dx = nx - x;
        if (dx == 0.0)
            return;
        if (u == v && !_self_loops)
            return;
        for (size_t c = 0; c < _C; ++c)
        {
            auto& su = _s[c][u];
            auto& mv = _m[c][v];
            size_t P = mv.size();
            for (size_t p = 0; p < P; ++p)
                mv[p] += dx * su[p];
        }
    }

    void update_edges(const std::vector<size_t>& us, size_t v,
                      const std::vector<double>& x,
                      const std::vector<double>& nx) override
    {
        size_t nu = us.size();
        for (size_t i = 0; i < nu; ++i)
            update_edge(us[i], v, x[i], nx[i]);
    }

    double node_TE(size_t u, size_t v) override
    {
        return std::abs(node_cov(u, v, true, false));
    }

    double node_MI(size_t u, size_t v) override
    {
        double r = node_cov(u, v, true, false);
        r = std::max(-0.9999, std::min(0.9999, r));
        return -0.5 * std::log(1.0 - r * r);
    }

    double node_cov(size_t u, size_t v, bool pearson, bool /*c_temp*/) override
    {
        double mu_u = 0.0, mu_v = 0.0;
        size_t cnt = 0;
        for (size_t c = 0; c < _C; ++c)
        {
            auto& su = _s[c][u];
            auto& sv = _s[c][v];
            size_t P = su.size();
            for (size_t p = 0; p < P; ++p)
            {
                if (is_active(c, v, p) == 0)
                    continue;
                mu_u += su[p];
                mu_v += sv[p];
                ++cnt;
            }
        }
        if (cnt < 2)
            return 0.0;
        mu_u /= cnt;
        mu_v /= cnt;
        double cuv = 0.0, suu = 0.0, svv = 0.0;
        for (size_t c = 0; c < _C; ++c)
        {
            auto& su = _s[c][u];
            auto& sv = _s[c][v];
            size_t P = su.size();
            for (size_t p = 0; p < P; ++p)
            {
                if (is_active(c, v, p) == 0)
                    continue;
                double du = su[p] - mu_u;
                double dv = sv[p] - mu_v;
                cuv += du * dv;
                suu += du * du;
                svv += dv * dv;
            }
        }
        if (!pearson)
            return cuv / cnt;
        double den = std::sqrt(suu * svv);
        return (den > 1e-12) ? (cuv / den) : 0.0;
    }

private:
    std::vector<smap_t::unchecked_t> _s;
    std::vector<amap_t::unchecked_t> _active;
    std::vector<int32_t> _all_active;
    vprop_map_t<std::vector<double>>::unchecked_t& _theta;
    bool _self_loops;
    size_t _N = 0;
    size_t _C = 0;
    bool _use_theta_scale = false;
    double _sigma_floor = 1e-4;

    std::vector<std::vector<std::vector<double>>> _m;
    std::vector<std::vector<double>> _b;
    std::vector<std::vector<double>> _logit_b;
    std::vector<std::vector<std::vector<double>>> _tau;
};

} // namespace graph_tool

#endif // STEADY_STATE_EXT_HH
