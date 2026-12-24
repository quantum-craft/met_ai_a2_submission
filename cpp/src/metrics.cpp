#include "bus.hpp"
#include <queue>

namespace bus {
namespace {
Row distances(const Graph& g, int start, Order* parent=nullptr, int target=-1) {
    using Pair = std::pair<double,int>;
    std::priority_queue<Pair,std::vector<Pair>,std::greater<Pair>> heap;
    Row d(g.size(),inf);
    if (parent) parent->assign(g.size(),-1);
    d[start]=0;
    heap.push({0,start});
    while (!heap.empty()) {
        auto [cost,u]=heap.top();
        heap.pop();
        if (cost!=d[u]) continue;
        if (u==target) break;
        for (const Edge& e:g[u]) {
            double next=cost+e.cost;
            if (next<d[e.to]) {
                d[e.to]=next;
                if (parent) (*parent)[e.to]=u;
                heap.push({next,e.to});
            }
        }
    }
    return d;
}
} // namespace

Metrics::Metrics(const Problem& problem):reverse(problem.drive.size()),p(problem) {
    for (int u=0;u<int(p.drive.size());++u)
        for (Edge e:p.drive[u]) reverse[e.to].push_back({u,e.cost});
    auto start=distances(p.drive,p.source), finish=distances(reverse,p.target);
    direct=start[p.target];
    if (!std::isfinite(direct)) throw Infeasible("B is unreachable");
    for (int i=0;i<int(p.sites.size());++i) {
        auto site=p.sites[i];
        if (!std::isfinite(start[site.arc]) || !std::isfinite(finish[site.arc])) continue;
        ids.push_back(i);
        first.push_back(start[site.arc]);
        last.push_back(finish[site.arc]);
        fee.push_back(site.fee);
    }
    if (p.exact && size()<p.k) throw Infeasible("too few legal sites");

    // Co-located passengers share one row, including zero-weight passengers.
    std::map<std::pair<int,double>,int> groups;
    for (auto person:p.passengers) {
        auto [it,fresh]=groups.emplace(std::make_pair(person.home,person.access),int(weight.size()));
        int g=it->second;
        if (fresh) {
            auto d=distances(p.foot,person.home);
            auto cost=[&](int node) {
                double c=d[node]+person.access;
                return c<=p.limit ? c : inf;
            };
            to_b.push_back(p.direct ? cost(p.terminal) : inf);
            weight.push_back(0);
            walk.emplace_back();
            bool covered=std::isfinite(to_b.back());
            for (int id:ids) {
                double c=cost(p.sites[id].foot);
                walk.back().push_back(c);
                covered |= std::isfinite(c);
            }
            if (!covered) throw Infeasible("passenger cannot reach any legal destination");
        }
        group.push_back(g);
        weight[g]+=person.weight;
    }
}

const Row& Metrics::field(int s,bool backward) {
    auto [it,fresh]=cache.try_emplace(2*s+int(backward));
    if (fresh) {
        auto d=distances(backward ? reverse : p.drive, p.sites[ids[s]].arc);
        it->second.reserve(size());
        for (int id:ids) it->second.push_back(d[p.sites[id].arc]);
    }
    return it->second;
}

void Metrics::trim() {
    // Evict only between moves, never while a scan holds row references.
    if (cache.size()*ids.size()*sizeof(double) > 192u*1024*1024) cache.clear();
}

double Metrics::drive_cost(const Order& order) {
    double cost=0;
    int prev=-1;
    for (int s:order) { cost+=leg(prev,s); prev=s; }
    return cost+leg(prev,-1);
}

double Metrics::nearest(int g,const Order& order) const {
    double best=to_b[g];
    for (int s:order) best=std::min(best,walk[g][s]);
    return best;
}

double Metrics::objective(double setup,double drive,double walking) const {
    if (!std::isfinite(drive) || !std::isfinite(walking)) return inf;
    return setup+p.trips*p.beta*drive+p.trips*p.gamma*walking;
}

double Metrics::score(const Order& order) {
    double setup=0, walking=0;
    for (int s:order) setup+=fee[s];
    for (int g=0;g<int(weight.size());++g) {
        double d=nearest(g,order);
        if (!std::isfinite(d)) return inf;
        walking+=weight[g]*d;
    }
    return objective(setup,drive_cost(order),walking);
}

Order Metrics::external(const Order& local) const {
    Order out;
    for (int i:local) out.push_back(ids.at(i));
    return out;
}

Answer Metrics::evaluate(const Order& file_ids) const {
    if (int(file_ids.size())>p.k || (p.exact && int(file_ids.size())!=p.k))
        throw std::runtime_error("wrong stop count");
    Answer a;
    a.sites=file_ids;
    Order order;
    for (int id:file_ids) {
        auto it=std::lower_bound(ids.begin(),ids.end(),id);
        if (it==ids.end() || *it!=id) throw std::runtime_error("invalid or unreachable site");
        int s=int(it-ids.begin());
        if (std::find(order.begin(),order.end(),s)!=order.end()) throw std::runtime_error("duplicate stop");
        order.push_back(s);
        a.cost.setup+=fee[s];
    }
    int prev=p.source;
    for (size_t i=0;i<=order.size();++i) {
        int next=i<order.size() ? p.sites[file_ids[i]].arc : p.target;
        Order parent;
        double leg_cost=distances(p.drive,prev,&parent,next)[next];
        if (!std::isfinite(leg_cost)) throw std::runtime_error("disconnected stop order");
        a.cost.drive+=leg_cost;
        size_t begin=a.route.size();
        for (int u=next;u!=prev;u=parent[u]) if (u!=p.target) a.route.push_back(u);
        std::reverse(a.route.begin()+begin,a.route.end());
        prev=next;
    }
    for (size_t i=0;i<group.size();++i) {
        int g=group[i], chosen=-1;
        double best=to_b[g];
        for (int s:order) if (walk[g][s]<best) { best=walk[g][s]; chosen=ids[s]; }
        if (!std::isfinite(best)) throw std::runtime_error("unserved passenger");
        a.assignment.push_back(chosen);
        a.cost.walk+=p.passengers[i].weight*best;
    }
    a.cost.total=objective(a.cost.setup,a.cost.drive,a.cost.walk);
    if (!std::isfinite(a.cost.total)) throw std::runtime_error("nonfinite total");
    return a;
}
} // namespace bus
