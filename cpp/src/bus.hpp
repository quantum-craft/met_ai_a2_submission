#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace bus {
using Time = std::chrono::steady_clock;
using Row = std::vector<double>;
using Order = std::vector<int>;
constexpr double inf = std::numeric_limits<double>::infinity();

struct Edge { int to; double cost; };
using Graph = std::vector<std::vector<Edge>>;
struct Site { int arc, foot; double fee; };
struct Passenger { int home; double access, weight; };

struct Problem {
    Graph drive, foot;
    int source = -1, target = -1, terminal = -1, k = 0;
    bool exact = true, direct = true;
    double beta = 0, gamma = 0, trips = 1, limit = inf;
    std::vector<Site> sites;
    std::vector<Passenger> passengers;
    int grid_cols = 0;  // v1 only
};
struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };
struct Infeasible : std::runtime_error { using std::runtime_error::runtime_error; };
Problem read_problem(const std::filesystem::path& path);

struct Cost { double setup = 0, drive = 0, walk = 0, total = inf; };
struct Answer {
    Order sites, assignment, route;
    Cost cost;
    int iterations = 0;
    bool enumerated = false;
};

// The search uses dense local indices. Only the I/O boundary uses file IDs.
class Metrics {
    Graph reverse;
    std::map<int, Row> cache;
    const Row& field(int site, bool backward);
public:
    const Problem& p;
    Order ids, group;
    Row fee, weight, first, last, to_b;
    std::vector<Row> walk;
    double direct;
    explicit Metrics(const Problem& problem);
    int size() const { return static_cast<int>(ids.size()); }
    const Row& from(int s) { return s < 0 ? first : field(s, false); }
    const Row& to(int s) { return s < 0 ? last : field(s, true); }
    double leg(int a, int b) {
        if (b < 0) return a < 0 ? direct : last[a];
        return from(a)[b];
    }
    void trim();
    double drive_cost(const Order& order);
    double score(const Order& order);
    double objective(double setup, double drive, double walking) const;
    double nearest(int g, const Order& order) const;
    Answer evaluate(const Order& file_ids) const;
    Order external(const Order& local) const;
};

struct Limits {
    Time::time_point deadline = Time::time_point::max();
    int iterations = -1;
    unsigned seed = 0;
    bool expired() const { return Time::now() >= deadline; }
};
Answer solve(Metrics& m, const Limits& limits);
} // namespace bus
