// C++17 market-model abnormal returns, exposed to Python via pybind11.
//
// Semantics are identical to pead.abnormal.market_model_numpy / _loop:
//   per event: OLS of r on m over [d0+est_lo, d0+est_hi] (finite pairs only),
//   then AR_t = r_t - alpha - beta*m_t over [d0+win_lo, d0+win_hi].
// R is a row-major (T x N) matrix (dates x stocks), so a single stock's series
// is strided by N; we copy each event's estimation window into a small
// contiguous buffer once, then run a two-pass mean/covariance.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace py = pybind11;
using arr_d = py::array_t<double, py::array::c_style | py::array::forcecast>;
using arr_i = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

namespace {

struct Ctx {
    const double* R;
    const double* M;
    const int64_t* sidx;
    const int64_t* d0;
    int64_t T, N;
    int est_lo, est_hi, win_lo, win_hi, min_obs;
    double* alpha;
    double* beta;
    int64_t* nobs;
    double* AR;
};

void run_range(const Ctx& c, int64_t e_begin, int64_t e_end) {
    const double NaN = std::numeric_limits<double>::quiet_NaN();
    const int W = c.win_hi - c.win_lo + 1;
    std::vector<double> xs, ys;
    xs.reserve(c.est_hi - c.est_lo + 1);
    ys.reserve(c.est_hi - c.est_lo + 1);
    for (int64_t e = e_begin; e < e_end; ++e) {
        const int64_t n_col = c.sidx[e];
        const int64_t t0 = c.d0[e];
        double* ar = c.AR + e * W;
        std::fill(ar, ar + W, NaN);
        c.alpha[e] = NaN;
        c.beta[e] = NaN;

        const int64_t lo = std::max<int64_t>(t0 + c.est_lo, 0);
        const int64_t hi = std::min<int64_t>(t0 + c.est_hi, c.T - 1);
        xs.clear();
        ys.clear();
        double sx = 0.0, sy = 0.0;
        for (int64_t t = lo; t <= hi; ++t) {
            const double x = c.M[t];
            const double y = c.R[t * c.N + n_col];
            if (std::isfinite(x) && std::isfinite(y)) {
                xs.push_back(x);
                ys.push_back(y);
                sx += x;
                sy += y;
            }
        }
        const int64_t n = static_cast<int64_t>(xs.size());
        c.nobs[e] = n;
        if (n < c.min_obs) continue;
        const double mx = sx / n, my = sy / n;
        double sxx = 0.0, sxy = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double dx = xs[i] - mx;
            sxx += dx * dx;
            sxy += dx * (ys[i] - my);
        }
        if (!(sxx > 0.0)) continue;
        const double b = sxy / sxx;
        const double a = my - b * mx;
        c.alpha[e] = a;
        c.beta[e] = b;
        for (int k = 0; k < W; ++k) {
            const int64_t t = t0 + c.win_lo + k;
            if (t >= 0 && t < c.T) ar[k] = c.R[t * c.N + n_col] - a - b * c.M[t];
        }
    }
}

py::tuple market_model(arr_d R, arr_d M, arr_i sidx, arr_i d0, int est_lo, int est_hi,
                       int win_lo, int win_hi, int min_obs, int threads) {
    if (R.ndim() != 2) throw std::invalid_argument("R must be 2-D (T x N)");
    const int64_t T = R.shape(0), N = R.shape(1);
    if (M.ndim() != 1 || M.shape(0) != T) throw std::invalid_argument("M must have length T");
    const int64_t E = sidx.shape(0);
    if (d0.shape(0) != E) throw std::invalid_argument("sidx/d0 length mismatch");
    const int W = win_hi - win_lo + 1;

    arr_d alpha(E), beta(E);
    arr_i nobs(E);
    arr_d AR({E, static_cast<int64_t>(W)});
    Ctx c{R.data(), M.data(), sidx.data(), d0.data(), T, N, est_lo, est_hi, win_lo, win_hi,
          min_obs, alpha.mutable_data(), beta.mutable_data(), nobs.mutable_data(),
          AR.mutable_data()};
    for (int64_t e = 0; e < E; ++e)
        if (c.sidx[e] < 0 || c.sidx[e] >= N) throw std::out_of_range("stock index out of range");

    {
        py::gil_scoped_release release;
        threads = std::max(1, threads);
        if (threads == 1 || E < 1024) {
            run_range(c, 0, E);
        } else {
            std::vector<std::thread> pool;
            const int64_t step = (E + threads - 1) / threads;
            for (int k = 0; k < threads; ++k) {
                const int64_t b = k * step, en = std::min<int64_t>(E, b + step);
                if (b < en) pool.emplace_back(run_range, std::cref(c), b, en);
            }
            for (auto& th : pool) th.join();
        }
    }
    return py::make_tuple(alpha, beta, nobs, AR);
}

}  // namespace

PYBIND11_MODULE(_fastar, m) {
    m.doc() = "Market-model abnormal returns for event studies (C++17)";
    m.def("market_model", &market_model, py::arg("R"), py::arg("M"), py::arg("sidx"),
          py::arg("d0"), py::arg("est_lo"), py::arg("est_hi"), py::arg("win_lo"),
          py::arg("win_hi"), py::arg("min_obs"), py::arg("threads") = 1);
}
