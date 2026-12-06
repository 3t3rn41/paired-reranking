// Exact finite-population moments for two rankings on a shared stratified draw.
#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <vector>

namespace {
using Counts = std::array<int, 4>;  // neither, new only, old only, both;
constexpr int LIMIT = 512;

struct Binomial {
    double values[LIMIT + 1][LIMIT + 1]{};
    Binomial() {
        for (int n = 0; n <= LIMIT; ++n) {
            values[n][0] = values[n][n] = 1;
            for (int k = 1; k < n; ++k) {
                values[n][k] = values[n - 1][k - 1] + values[n - 1][k];
            }
        }
    }
    double operator()(int n, int k) const {
        return k < 0 || k > n ? 0 : values[n][k];
    }
};
const Binomial choose;

int total(const Counts& c) { return std::accumulate(c.begin(), c.end(), 0); }

template<class Visit>
void compositions(const Counts& c, int draws, Visit visit) {
    const double denominator = choose(total(c), draws);
    for (int a = std::max(0, draws - c[1] - c[2] - c[3]); a <= std::min(c[0], draws); ++a) {
        const double pa = choose(c[0], a) / denominator;
        for (int b = std::max(0, draws - a - c[2] - c[3]); b <= std::min(c[1], draws - a); ++b) {
            const double pab = pa * choose(c[1], b);
            for (int t = std::max(0, draws - a - b - c[3]); t <= std::min(c[2], draws - a - b); ++t) {
                const int u = draws - a - b - t;
                visit(Counts{a, b, t, u}, pab * choose(c[2], t) * choose(c[3], u));
            }
        }
    }
}

struct Cell {
    int old, newer;
    double p;
};
struct Margin {
    int old, newer;  // Number of states on each axis, including count zero.
    std::vector<double> p;
    Margin(int o, int n) : old(o), newer(n), p(o * n) {}
    std::vector<Cell> nonzero() const {
        std::vector<Cell> out;
        for (int o = 0; o < old; ++o) {
            for (int n = 0; n < newer; ++n) {
                const double v = p[o * newer + n];
                if (v != 0) out.push_back({o, n, v});
            }
        }
        return out;
    }
};

Margin probability(const Counts& c, int d) {
    Margin m(1 + std::min(d, c[2] + c[3]), 1 + std::min(d, c[1] + c[3]));
    compositions(c, d, [&](const Counts& x, double p) {
        m.p[(x[2] + x[3]) * m.newer + x[1] + x[3]] += p;
    });
    return m;
}

void add_convolution(Margin& out, const Margin& a, const Margin& b, double weight) {
    const auto left = a.nonzero();
    const auto right = b.nonzero();
    for (const auto& x : left) {
        const double value = x.p * weight;
        for (const auto& y : right) {
            out.p[(x.old + y.old) * out.newer + x.newer + y.newer] += value * y.p;
        }
    }
}

Margin multiply(const Margin& a, const Margin& b) {
    Margin out(a.old + b.old - 1, a.newer + b.newer - 1);
    add_convolution(out, a, b, 1);
    return out;
}

struct PairCell {
    int old1, new1, old2, new2;
    double p;
};
struct PairMargin {
    int old, newer;
    std::vector<double> p;
    PairMargin(int o, int n) : old(o), newer(n), p(std::size_t(o) * n * o * n) {}
    std::size_t index(int a, int b, int c, int d) const {
        return ((std::size_t(a) * newer + b) * old + c) * newer + d;
    }
    std::vector<PairCell> nonzero() const {
        std::vector<PairCell> out;
        for (int a = 0; a < old; ++a) for (int b = 0; b < newer; ++b) {
            for (int c = 0; c < old; ++c) for (int d = 0; d < newer; ++d) {
                const double value = p[index(a, b, c, d)];
                if (value != 0) out.push_back({a, b, c, d, value});
            }
        }
        return out;
    }
    void cumulative() {
        const std::array<int, 4> dim{old, newer, old, newer};
        std::size_t step = 1;
        for (int axis = 3; axis >= 0; --axis) {
            const int width = dim[axis];
            const std::size_t block_size = step * width;
            for (std::size_t block = 0; block < p.size(); block += block_size) {
                for (int t = 1; t < width; ++t) {
                    const int into = axis % 2 ? width - 1 - t : t;
                    const int from = axis % 2 ? into + 1 : into - 1;
                    for (std::size_t j = 0; j < step; ++j) {
                        p[block + into * step + j] += p[block + from * step + j];
                    }
                }
            }
            step = block_size;
        }
    }
    double tail(int a, int b, int c, int d) const {
        if (a < 0 || c < 0 || b >= newer || d >= newer) return 0;
        return p[index(std::min(a, old - 1), std::max(b, 0),
                       std::min(c, old - 1), std::max(d, 0))];
    }
};

PairMargin paired(const Counts& c, int d, int ref) {
    PairMargin out(1 + std::min(d, c[2] + c[3]), 1 + std::min(d, c[1] + c[3]));
    const int low = ref < 0 ? 0 : std::max(0, 2 * d - ref);
    const int high = ref < 0 ? 0 : d;
    std::vector<double> weights(d + 1);
    for (int j = low; j <= high; ++j) {
        weights[j] = ref < 0 ? 1 : choose(d, j) / choose(ref, d) * choose(ref - d, d - j);
    }
    compositions(c, d, [&](const Counts& first, double p1) {
        Counts outside;
        for (int i = 0; i < 4; ++i) outside[i] = c[i] - first[i];
        const std::size_t base = out.index(first[2] + first[3], first[1] + first[3], 0, 0);
        for (int j = low; j <= high; ++j) {
            const auto same = probability(first, j).nonzero();
            const auto different = probability(outside, d - j).nonzero();
            for (const auto& x : same) {
                const double p = p1 * weights[j] * x.p;
                const std::size_t shift = base + x.old * out.newer + x.newer;
                for (const auto& y : different) out.p[shift + y.old * out.newer + y.newer] += p * y.p;
            }
        }
    });
    return out;
}

PairMargin multiply(const PairMargin& a, const PairMargin& b) {
    PairMargin out(a.old + b.old - 1, a.newer + b.newer - 1);
    const auto left = a.nonzero();
    const auto right = b.nonzero();
    for (const auto& x : left) for (const auto& y : right) {
        out.p[out.index(x.old1 + y.old1, x.new1 + y.new1, x.old2 + y.old2, x.new2 + y.new2)] += x.p * y.p;
    }
    return out;
}

bool point_margins(const Margin& m, int nk, const int* ks, double* point, double* independent) {
    bool active = false;
    const auto states = m.nonzero();
    for (int i = 0; i < nk; ++i) {
        const int k = ks[i];
        double left = 0, right = 0, joint = 0;
        bool has_risk = false, has_other = false;
        for (const auto& x : states) {
            const bool old = x.old < k, newer = x.newer >= k;
            if (old) left += x.p;
            if (newer) right += x.p;
            if (old && newer) {
                joint += x.p;
                has_risk = true;
            } else {
                has_other = true;
            }
        }
        point[i] = has_other ? joint : 1;
        if (independent) independent[i] = left * right;
        active |= has_risk && has_other;
    }
    return active;
}

double both_contained(int n, int draws, int ref, int small, int large) {
    if (draws == 0) return 1;
    if (small < draws) return 0;
    double res = 0;
    const int low = ref < 0 ? 0 : std::max(0, 2 * draws - ref);
    const int high = ref < 0 ? 0 : draws;
    for (int j = low; j <= high; ++j) {
        const double weight = ref < 0 ? 1 : choose(draws, j) / choose(ref, draws) * choose(ref - draws, draws - j);
        res += weight * choose(large - draws, draws - j) / choose(n - draws, draws - j);
    }
    return res * choose(small, draws) / choose(n, draws);
}

void top_one(int layers, const Counts* counts, const int* deploy, const int* refs,
             double* point, double* independent, double* joint) {
    long double old = 1, newer = 1, hit = 1, aa = 1, ab = 1, bb = 1;
    for (int h = 0; h < layers; ++h) {
        const auto& c = counts[h];
        const int n = total(c), d = deploy[h], a = c[0] + c[1], b = c[0];
        old *= choose(a, d) / choose(n, d);
        newer *= choose(c[0] + c[2], d) / choose(n, d);
        hit *= choose(b, d) / choose(n, d);
        if (refs) {
            aa *= both_contained(n, d, refs[h], a, a);
            ab *= both_contained(n, d, refs[h], b, a);
            bb *= both_contained(n, d, refs[h], b, b);
        }
    }
    *point = static_cast<double>(old - hit);
    if (independent) *independent = static_cast<double>(old * (1 - newer));
    if (refs) *joint = static_cast<double>(std::max(0.L, aa - 2 * ab + bb));
}

void evaluate(int layers, const Counts* counts, const int* deploy, const int* refs,
              int nk, const int* ks, double* point, double* independent, double* joint) {
    if (nk == 1 && ks[0] == 1) {
        top_one(layers, counts, deploy, refs, point, independent, joint);
        return;
    }
    auto m = probability(counts[0], deploy[0]);
    for (int h = 1; h < layers; ++h) m = multiply(m, probability(counts[h], deploy[h]));
    const bool active = point_margins(m, nk, ks, point, independent);
    if (!refs) return;
    if (!active) {
        std::copy(point, point + nk, joint);
        return;
    }
    bool iid = true;
    for (int h = 0; h < layers; ++h) iid &= refs[h] == total(counts[h]);
    if (iid) {
        for (int i = 0; i < nk; ++i) joint[i] = point[i] * point[i];
        return;
    }
    auto a = paired(counts[0], deploy[0], refs[0]);
    for (int h = 1; h < layers - 1; ++h) a = multiply(a, paired(counts[h], deploy[h], refs[h]));
    if (layers == 1) {
        a.cumulative();
        for (int i = 0; i < nk; ++i) joint[i] = a.tail(ks[i] - 1, ks[i], ks[i] - 1, ks[i]);
        return;
    }
    auto b = paired(counts[layers - 1], deploy[layers - 1], refs[layers - 1]);
    if (a.p.size() > b.p.size()) std::swap(a, b);
    const auto left = a.nonzero();
    b.cumulative();
    for (int i = 0; i < nk; ++i) {
        const int k = ks[i];
        if (point[i] == 0 || point[i] == 1) {
            joint[i] = point[i];
            continue;
        }
        long double result = 0;
        for (const auto& x : left) {
            result += x.p * b.tail(k - 1 - x.old1, k - x.new1, k - 1 - x.old2, k - x.new2);
        }
        joint[i] = static_cast<double>(result);
    }
}

Margin conditional_layer(const Counts& pilot, const Counts& fresh, int population, int d) {
    // In a deployment, the number of candidates belonging to the observed pilot is hypergeometric.
    const int p = total(pilot);
    const int r = population - p;
    Margin out(1 + std::min(d, pilot[2] + pilot[3] + fresh[2] + fresh[3]),
               1 + std::min(d, pilot[1] + pilot[3] + fresh[1] + fresh[3]));
    for (int t = std::max(0, d - r); t <= std::min(d, p); ++t) {
        const double weight = choose(p, t) / choose(population, d) * choose(r, d - t);
        add_convolution(out, probability(pilot, t), probability(fresh, d - t), weight);
    }
    return out;
}

std::array<double, 2> conditional_top_one(const Counts& pilot, const Counts& fresh, int population, int d) {
    const int p = total(pilot), f = total(fresh), remainder = population - p;
    std::array<double, 2> out{};
    for (int t = std::max(0, d - remainder); t <= std::min(d, p); ++t) {
        const int other = d - t;
        const double weight = choose(p, t) / choose(population, d) * choose(remainder, other);
        out[0] += weight * (choose(pilot[0] + pilot[1], t) / choose(p, t))
                         * (choose(fresh[0] + fresh[1], other) / choose(f, other));
        out[1] += weight * (choose(pilot[0], t) / choose(p, t)) * (choose(fresh[0], other) / choose(f, other));
    }
    return out;
}
}

extern "C" void paired_moments(int rows, int layers, const int* raw, const int* deploy, const int* refs,
                            int nk, const int* ks, double* point, double* independent, double* joint, int threads) {
    #pragma omp parallel for schedule(dynamic, 16) num_threads(threads) if(rows > 31 && threads > 1)
    for (int i = 0; i < rows; ++i) {
        std::vector<Counts> counts(layers);
        for (int h = 0; h < layers; ++h) std::copy_n(raw + (i * layers + h) * 4, 4, counts[h].begin());
        evaluate(layers, counts.data(), deploy, refs, nk, ks, point + i * nk,
                 independent ? independent + i * nk : nullptr, joint ? joint + i * nk : nullptr);
    }
}

extern "C" void paired_conditional(int rows, int layers, const int* raw_pilot, const int* raw_fresh,
                                const int* population, const int* deploy, int nk, const int* ks,
                                double* point, int threads) {
    #pragma omp parallel for schedule(dynamic, 16) num_threads(threads) if(rows > 31 && threads > 1)
    for (int i = 0; i < rows; ++i) {
        if (nk == 1 && ks[0] == 1) {
            long double old = 1, both = 1;
            for (int h = 0; h < layers; ++h) {
                Counts pilot, fresh;
                std::copy_n(raw_pilot + (i * layers + h) * 4, 4, pilot.begin());
                std::copy_n(raw_fresh + (i * layers + h) * 4, 4, fresh.begin());
                const auto factors = conditional_top_one(pilot, fresh, population[h], deploy[h]);
                old *= factors[0];
                both *= factors[1];
            }
            point[i] = static_cast<double>(old-both);
            continue;
        }
        Margin m(1, 1);
        m.p[0] = 1;
        for (int h = 0; h < layers; ++h) {
            Counts pilot, fresh;
            std::copy_n(raw_pilot + (i * layers + h) * 4, 4, pilot.begin());
            std::copy_n(raw_fresh + (i * layers + h) * 4, 4, fresh.begin());
            m = multiply(m, conditional_layer(pilot, fresh, population[h], deploy[h]));
        }
        point_margins(m, nk, ks, point + i * nk, nullptr);
    }
}
