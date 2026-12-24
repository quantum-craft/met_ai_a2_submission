#include "files.hpp"

namespace bus {
using namespace files;
namespace {
void index(int x, int n, const char* key) {
    require(x >= 0 && x < n, std::string("invalid index: ") + key);
}
void costs(const Row& x, bool positive=false) {
    for (double v : x) require(std::isfinite(v) && (positive ? v>0 : v>=0), "invalid cost or weight");
}
void setup(Problem& p, const Json& doc) {
    p.k = doc.at("K").integer();
    const auto& mode = doc.at("k_mode").str();
    require(mode=="exact" || mode=="at_most", "unknown k_mode");
    p.exact = mode=="exact";
    require(p.k>0 || (p.k==0 && !p.exact), "invalid K");
    p.beta = doc.at("weights").at("beta_bus").number();
    p.gamma = doc.at("weights").at("gamma_walk").number();
    const auto& o = doc.at("options");
    p.trips = o.at("trips_per_period").integer();
    require(p.trips > 0 && p.gamma >= 0 && p.beta >= 0, "invalid weights or trips");
    const bool board = o.fields.count("board_at_A") && o.at("board_at_A").flag();
    const bool bypass = o.at("walk_to_B_allowed").flag();
    require(!(board && bypass), "ambiguous free walking destination");
    p.direct = board || bypass;  // -1 uses walk_end_node, the boarding bay A in the planning scenario
    if (o.at("walk_limit").type!='n') {
        p.limit = o.at("walk_limit").number();
        require(p.limit>=0, "negative walking limit");
    }
    if (o.at("fixed_point_scale").type!='n')
        throw Unsupported("fixed-point input");
}

void network(Problem& p, const Json& doc, const fs::path& dir) {
    require(doc.at("kind").str()=="network", "expected v2 network");
    const auto& o = doc.at("options");
    if (o.at("walk_metric").str()!="network") throw Unsupported("v2 non-network walking");
    const bool absorbing = o.at("end_is_absorbing").flag();
    Arrays a{dir,doc.at("arrays")};
    const auto bus_xyz = a.get<double>("bus_node_xyz","<f8",3);
    const int nodes = int(bus_xyz.size()/3);
    int start = doc.at("start_node").integer(), end = doc.at("end_node").integer();
    index(start,nodes,"start"); index(end,nodes,"end");
    require(start!=end, "A and B coincide");
    auto tail = a.get<int>("arc_tail","<i4");
    int n = int(tail.size());
    const auto head = a.get<int>("arc_head","<i4",0,n);
    const auto arc = a.get<double>("arc_cost","<f8",0,n);
    costs(arc,true);
    costs(a.get<double>("arc_length_m","<f8",0,n));
    costs(a.get<double>("arc_time_s","<f8",0,n));
    const auto ptr = a.get<int64_t>("turn_ptr","<i8",0,n+1);
    const auto next = a.get<int>("turn_arc","<i4");
    const auto turn = a.get<double>("turn_cost","<f8",0,int(next.size()));
    costs(turn);
    require(ptr.front()==0 && ptr.back()==int64_t(next.size()) && std::is_sorted(ptr.begin(),ptr.end()),
            "invalid turn_ptr");
    // A vertex represents the last traversed arc, not just its head junction.
    p.source=n; p.target=n+1; p.drive.resize(n+2);
    for (int u=0;u<n;++u) {
        index(tail[u],nodes,"arc_tail"); index(head[u],nodes,"arc_head");
        require(tail[u]!=head[u],"self-loop arc");
        if (tail[u]==start) p.drive[n].push_back({u,arc[u]});
        if (head[u]==end) p.drive[u].push_back({p.target,0});
        int prev=-1;
        for (auto t=ptr[u]; t<ptr[u+1]; ++t) {
            int v=next[t];
            index(v,n,"turn_arc");
            require(v>prev && tail[v]==head[u],"inconsistent turn table");
            prev=v;
            if (!absorbing || head[u]!=end) p.drive[u].push_back({v,turn[t]+arc[v]});
        }
    }
    const auto walk_xyz = a.get<double>("walk_node_xyz","<f8",3);
    int nw=int(walk_xyz.size()/3);
    p.foot.resize(nw);
    p.terminal=doc.at("walk_end_node").integer();
    index(p.terminal,nw,"walk_end_node");
    const bool board = o.at("board_at_A").flag();
    if (board) {
        for (int j=0; j<3; ++j)
            require(walk_xyz[3*p.terminal+j]==bus_xyz[3*start+j], "boarding bay must be A");
    }
    auto wt=a.get<int>("walk_tail","<i4");
    auto wh=a.get<int>("walk_head","<i4",0,int(wt.size()));
    auto wc=a.get<double>("walk_cost","<f8",0,int(wt.size()));
    costs(wc);
    for (size_t i=0;i<wt.size();++i) {
        index(wt[i],nw,"walk_tail"); index(wh[i],nw,"walk_head");
        p.foot[wt[i]].push_back({wh[i],wc[i]});
    }
    auto site=a.get<int>("site_arc","<i4");
    auto sn=a.get<int>("site_walk_node","<i4",0,int(site.size()));
    auto fee=a.get<double>("site_cost","<f8",0,int(site.size()));
    a.get<double>("site_xyz","<f8",3,int(site.size()));
    costs(fee);
    std::vector<bool> seen(n);
    for (size_t i=0;i<site.size();++i) {
        index(site[i],n,"site_arc"); index(sn[i],nw,"site_walk_node");
        if (board) require(tail[site[i]]!=start && head[site[i]]!=end, "paid site at terminal bay");
        require(!seen[site[i]],"duplicate site arc"); seen[site[i]]=true;
        p.sites.push_back({site[i],sn[i],fee[i]});
    }
    auto home=a.get<int>("pax_walk_node","<i4");
    auto access=a.get<double>("pax_access_cost","<f8",0,int(home.size()));
    auto weight=a.get<double>("pax_weight","<f8",0,int(home.size()));
    a.get<double>("pax_xyz","<f8",3,int(home.size()));
    costs(access); costs(weight);
    if (std::isfinite(p.limit)) {
        // Exact sums for integral inputs. Never silently approximate a hard boundary.
        for (double v:wc)
            if (v!=std::floor(v) || v>0x1p52/nw) throw Unsupported("walk_limit needs bounded integer edges");
        for (double v:access)
            if (v!=std::floor(v) || v>0x1p52) throw Unsupported("walk_limit needs bounded integer access");
    }
    for (size_t i=0;i<home.size();++i) {
        index(home[i],nw,"pax_walk_node");
        p.passengers.push_back({home[i],access[i],weight[i]});
    }
}

// V1 compatibility adapter. A cell is a service state; a connector encodes
// each allowed directed move. IDs are row-major, then moves clockwise from N.
void grid(Problem& p, const Json& doc, const fs::path& dir) {
    const auto& o=doc.at("options");
    const auto& g=doc.at("grid");
    if (g.at("connectivity").integer()!=8 || o.at("walk_metric").str()!="euclidean" ||
        o.at("A_is_stop").flag() || !o.at("end_is_absorbing").flag() || std::isfinite(p.limit))
        throw Unsupported("v1 requires eight neighbours, absorbing B, Euclidean walking without limit, no free A");
    int h=g.at("rows").integer(), w=g.at("cols").integer();
    require(h>0 && w>0 && int64_t(h)*w<=10000000, "invalid grid dimensions");
    int n=h*w; p.grid_cols=w;
    double scale=g.at("cell_size").number();
    require(scale>0, "invalid cell size");
    auto endpoint=[&](const char* key){
        const auto& xy=doc.at(key).items;
        require(xy.size()==2,"invalid endpoint");
        int r=xy[0].integer(), c=xy[1].integer();
        index(r,h,"row"); index(c,w,"column");
        return r*w+c;
    };
    int A=endpoint("A"), B=endpoint("B");
    require(A!=B,"A and B coincide");
    Arrays a{dir,doc.at("layers")};
    auto drive=a.get<double>("drive_cost","<f8",w,h);
    auto fee=a.get<double>("stop_cost","<f8",w,h);
    auto blocked=a.get<unsigned char>("bus_forbidden","|b1",w,h);
    auto banned=a.get<unsigned char>("stop_forbidden","|b1",w,h);
    std::vector<unsigned char> mask(n,255);
    if (a.names.at("drive_exit_mask").type!='n') mask=a.get<unsigned char>("drive_exit_mask","|u1",w,h);
    auto ok=[&](int v){ return !blocked[v] && std::isfinite(drive[v]); };
    require(ok(A) && ok(B),"blocked endpoint");
    const bool endpoints=o.at("stops_on_endpoints").flag();
    p.drive.resize(n);
    const int dr[]={-1,-1,0,1,1,1,0,-1}, dc[]={0,1,1,1,0,-1,-1,-1};
    for (int u=0;u<n;++u) if (ok(u)) {
        require(drive[u]>0,"invalid terrain");
        if (!banned[u] && std::isfinite(fee[u]) && (endpoints || (u!=A && u!=B))) {
            require(fee[u]>=0,"invalid grid site fee");
            p.sites.push_back({u,u,fee[u]});
        }
        if (u==B) continue;
        for (int d=0;d<8;++d) {
            int r=u/w+dr[d], c=u%w+dc[d];
            if (r<0 || r>=h || c<0 || c>=w || !(mask[u] & (1<<d))) continue;
            int v=r*w+c;
            if (!ok(v) || !ok(r*w+u%w) || !ok((u/w)*w+c)) continue;
            double length=scale*((d%2) ? std::sqrt(2.) : 1.);
            int link=int(p.drive.size());
            p.drive[u].push_back({link,length*.5*(drive[u]+drive[v])});
            p.drive.push_back({{v,0.}});
        }
    }
    p.source=int(p.drive.size()); p.target=p.source+1;
    p.drive.resize(p.target+1); p.drive[p.source].push_back({A,0.}); p.drive[B].push_back({p.target,0.});
    auto pax=Arrays{dir,doc}.get<double>("passengers","<f8",3);
    p.terminal=B; p.foot.resize(n+pax.size()/3);
    for (size_t i=0;i<pax.size();i+=3) {
        int home=n+int(i/3);
        require(std::isfinite(pax[i]) && std::isfinite(pax[i+1]) && std::isfinite(pax[i+2]) &&
                pax[i+2]>=0,"invalid grid passenger");
        p.passengers.push_back({home,0,pax[i+2]});
        for (int v=0;v<n;++v)
            p.foot[home].push_back({v,scale*std::hypot(pax[i]-v/w,pax[i+1]-v%w)});
    }
}
} // namespace

Problem read_problem(const fs::path& dir) {
    static_assert(sizeof(double)==8 && sizeof(int)==4);
    uint16_t one=1;
    if (*reinterpret_cast<unsigned char*>(&one)!=1) throw Unsupported("requires little endian");
    auto doc=Parser().read(dir/"instance.json");
    int version=doc.at("version").integer();
    if (version!=1 && version!=2) throw Unsupported("unknown instance version");
    if (version==2) {
        // NetOptions permits omitted keys. Do not ignore a new rule silently.
        auto defaults=Parser().read_string(R"({"walk_metric":"network","walk_limit":null,
            "euclid_cost_per_metre":0.72,"trips_per_period":1,"fixed_point_scale":null,
            "walk_to_B_allowed":true,"board_at_A":false,"end_is_absorbing":true})");
        require(doc.at("options").type=='{',"expected an options object");
        auto& opts=doc.fields.at("options").fields;
        for (const auto& pair:opts)
            if (!defaults.fields.count(pair.first)) throw Unsupported("unknown network option "+pair.first);
        opts.insert(defaults.fields.begin(),defaults.fields.end());
    }
    Problem p;
    setup(p,doc);
    if (version==2) network(p,doc,dir); else grid(p,doc,dir);
    return p;
}
} // namespace bus
