#include "bus.hpp"
#include <numeric>
#include <random>

namespace bus {
namespace {
struct Plan {
    Order order;
    double cost=inf;
    bool feasible() const { return std::isfinite(cost); }
};
bool improves(double x,double y) {
    return std::isfinite(x) && (!std::isfinite(y) || x < y-1e-11*std::max(1.,std::abs(y)));
}

class Search {
    Metrics& m;
    const Limits& limits;
    std::mt19937 rng;
    const int k, n;
    Plan best;
    int iterations=0;
    std::vector<Order> near;
    int pick(int count) { return int(rng()%unsigned(count)); }

    // Optimize the order of a given stop set. Above 15 stops, preserve the
    // insertion order and let local moves handle ordering in polynomial time.
    Plan reorder(Order sites) {
        int r=int(sites.size());
        if (r>1 && r<=15) {
            int full=(1<<r)-1;
            Row dp((full+1)*r,inf);
            Order pred(dp.size(),-1);
            std::vector<const Row*> legs;
            for (int i=0;i<r;++i) {
                dp[(1<<i)*r+i]=m.first[sites[i]];
                legs.push_back(&m.from(sites[i]));
            }
            for (int mask=1;mask<full;++mask) {
                for (int i=0;i<r;++i) {
                    double d=dp[mask*r+i];
                    if (!std::isfinite(d)) continue;
                    for (int j=0;j<r;++j) if (!(mask&(1<<j))) {
                        int at=(mask|(1<<j))*r+j;
                        double v=d+(*legs[i])[sites[j]];
                        if (v<dp[at]) { dp[at]=v; pred[at]=i; }
                    }
                }
            }
            int end=-1;
            double d=inf;
            for (int i=0;i<r;++i) {
                double v=dp[full*r+i]+m.last[sites[i]];
                if (v<d) { d=v; end=i; }
            }
            if (end<0) return {};
            Order sorted(r);
            for (int i=r-1;i>=0;--i) {
                sorted[i]=sites[end];
                int prev=pred[full*r+end];
                full^=1<<end;
                end=prev;
            }
            sites=std::move(sorted);
        }
        double cost=m.score(sites);
        return {std::move(sites),cost};
    }

    // For each unused site x, choose its cheapest insertion position in rest.
    // One passenger row per shared origin. Missing coverage takes precedence
    // over price during construction, even for a zero-weight passenger.
    Plan insert(const Order& rest,bool constructing=false) {
        double base=m.drive_cost(rest);
        if (!std::isfinite(base)) return {};
        Row drive(n,inf),walk(n,0.);
        Order pos(n),missing(n,0);
        double setup=0;
        for (int s:rest) setup+=m.fee[s];
        for (int i=0;i<=int(rest.size());++i) {
            int a=i ? rest[i-1] : -1;
            int b=i<int(rest.size()) ? rest[i] : -1;
            const auto& head=m.from(a);
            const auto& tail=m.to(b);
            double unchanged=base-m.leg(a,b);
            for (int x=0;x<n;++x) {
                double candidate=unchanged+head[x]+tail[x];
                if (candidate<drive[x]) { drive[x]=candidate; pos[x]=i; }
            }
        }
        for (int s:rest) drive[s]=inf;
        for (int g=0;g<int(m.walk.size());++g) {
            double d=m.nearest(g,rest), weight=m.weight[g];
            const auto& row=m.walk[g];
            if (std::isfinite(d)) {
                for (int x=0;x<n;++x) walk[x]+=weight*std::min(d,row[x]);
            } else {
                for (int x=0;x<n;++x) {
                    if (std::isfinite(row[x])) walk[x]+=weight*row[x];
                    else ++missing[x];
                }
            }
        }
        int chosen=-1,uncovered=int(m.group.size())+1;
        double cost=inf;
        for (int x=0;x<n;++x) {
            if (!std::isfinite(drive[x]) || (!constructing && missing[x])) continue;
            double v=m.objective(setup+m.fee[x],drive[x],walk[x]);
            if (missing[x]<uncovered || (missing[x]==uncovered && v<cost)) {
                cost=v; uncovered=missing[x]; chosen=x;
            }
        }
        if (chosen<0) return {};
        Order o=rest;
        o.insert(o.begin()+pos[chosen],chosen);
        return {std::move(o),uncovered ? inf : cost};
    }

    Plan greedy() {
        Plan cur{{},m.score({})};
        while (int(cur.order.size())<k) {
            Plan next=insert(cur.order,true);
            if (next.order.empty()) break;
            if (!m.p.exact && cur.feasible() && next.cost>=cur.cost) break;
            cur=reorder(std::move(next.order));
            if (cur.order.empty() || limits.expired()) break;
        }
        return cur;
    }

    void consider(Plan cur) {
        if (!cur.feasible() || (m.p.exact && int(cur.order.size())!=k)) return;
        if (improves(cur.cost,best.cost)) best=cur;
        bool changed=true;
        while (changed && !limits.expired()) {
            changed=false;
            int r=int(cur.order.size());
            // Removing a stop also allows replacing it at any other slot.
            for (int i=0;i<r+int(!m.p.exact && r<k);++i) {
                if (limits.expired()) return;
                m.trim();
                Order rest=cur.order;
                if (i<r) rest.erase(rest.begin()+i);
                Plan next=insert(rest);
                if (!m.p.exact && i<r) {
                    double dropped=m.score(rest);
                    if (dropped<=next.cost) next={rest,dropped};
                }
                if (!improves(next.cost,cur.cost)) continue;
                next=reorder(std::move(next.order));
                if (!improves(next.cost,cur.cost)) continue;
                cur=std::move(next);
                if (improves(cur.cost,best.cost)) best=cur;
                changed=true;
                break;
            }
        }
    }

    void shortlist() {
        for (const Row& d:m.walk) {
            Order sites(n);
            std::iota(sites.begin(),sites.end(),0);
            int count=std::min(40,n);
            std::partial_sort(sites.begin(),sites.begin()+count,sites.end(),[&](int i,int j){
                return d[i]!=d[j] ? d[i]<d[j] : i<j;
            });
            sites.resize(count);
            near.push_back(std::move(sites));
        }
    }

    Plan perturb() {
        // Restart occasionally. Otherwise replace 1..3 sites, biased towards
        // actual homes half the time, and reoptimize the order.
        if (!best.feasible() || best.order.empty() || iterations%13==0) {
            Order s(n);
            std::iota(s.begin(),s.end(),0);
            for (int i=0;i<k;++i) std::swap(s[i],s[i+pick(n-i)]);
            s.resize(k);
            return reorder(std::move(s));
        }
        Order s=best.order;
        int count=int(s.size());
        int q=1+pick(std::min({3,count,n-count}));
        for (int i=0;i<q;++i) {
            std::swap(s[i],s[i+pick(count-i)]);
            int x=-1;
            for (int retry=0;retry<80;++retry) {
                if (!near.empty() && pick(2)) {
                    const Order& list=near[m.group[pick(int(m.group.size()))]];
                    x=list[pick(int(list.size()))];
                } else x=pick(n);
                if (std::find(s.begin(),s.end(),x)==s.end()) break;
                x=-1;
            }
            if (x>=0) s[i]=x;
        }
        return reorder(std::move(s));
    }

    // Small cases: enumerate ordered sequences, pruning using nonnegative
    // setup and walking, and the direct shortest return from the last stop.
    bool small() const {
        if (k>8 || (k>=2 && n>1800)) return false;
        double work=1;
        for (int i=0;i<k;++i) work*=n-i;
        return work<=2000000. || (k<=3 && work<=180000000.);
    }
    bool enumerate() {
        Order sites;
        std::vector<bool> used(n);
        unsigned long long count=0;
        auto visit=[&](auto&& self,int prev,double setup,double drive)->bool {
            if ((++count & 2047)==0 && limits.expired()) return false;
            double back=m.leg(prev,-1);
            if (m.objective(setup,drive+back,0)>=best.cost) return true;
            if (!m.p.exact || int(sites.size())==k) {
                double walk=0;
                for (int g=0;g<int(m.walk.size());++g) {
                    double v=m.nearest(g,sites);
                    if (!std::isfinite(v)) { walk=inf; break; }
                    walk+=m.weight[g]*v;
                }
                double v=m.objective(setup,drive+back,walk);
                if (v<best.cost) best={sites,v};
            }
            if (int(sites.size())==k) return true;
            const Row& leg=m.from(prev);
            for (int x=0;x<n;++x) if (!used[x] && std::isfinite(leg[x])) {
                used[x]=true;
                sites.push_back(x);
                if (!self(self,x,setup+m.fee[x],drive+leg[x])) return false;
                sites.pop_back();
                used[x]=false;
            }
            return true;
        };
        return visit(visit,-1,0.,0.);
    }
public:
    Search(Metrics& model,const Limits& budget):
        m(model),limits(budget),rng(budget.seed),k(std::min(m.size(),m.p.k)),n(m.size()) {}

    Answer run() {
        bool complete=false;
        if (small()) {
            // Keep a useful incumbent even when a short budget interrupts enumeration.
            if (n>100) consider(greedy());
            complete=enumerate();
            if (!best.feasible() && complete) throw Infeasible("all orders exhausted");
        } else {
            consider(greedy());
            if (!limits.expired()) shortlist();
            while (!limits.expired() && (limits.iterations<0 || iterations<limits.iterations)) {
                if (best.feasible() && int(best.order.size())==n) break;
                m.trim();
                ++iterations;
                consider(perturb());
            }
        }
        if (!best.feasible()) return {};
        Answer out=m.evaluate(m.external(best.order));
        out.iterations=iterations;
        out.enumerated=complete;
        return out;
    }
};
} // namespace

Answer solve(Metrics& m,const Limits& limits) { return Search(m,limits).run(); }
} // namespace bus
