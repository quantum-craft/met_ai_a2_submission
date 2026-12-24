#include "bus.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace bus;

int number(const std::string& s) {
    size_t used=0;
    int n=std::stoi(s,&used);
    if (used!=s.size() || n<0) throw std::runtime_error("expected a nonnegative integer");
    return n;
}

Order parse_order(const std::string& list) {
    Order o;
    if (list=="-") return o;
    if (list.empty() || list.back()==',') throw std::runtime_error("invalid site list");
    std::istringstream in(list);
    for (std::string token; std::getline(in,token,',');) o.push_back(number(token));
    return o;
}

std::string array(const Order& values) {
    std::ostringstream out;
    out << '[';
    for (size_t i=0;i<values.size();++i) out << (i ? "," : "") << values[i];
    out << ']';
    return out.str();
}

std::string solution(const Answer& a,const Problem& p) {
    if (!std::isfinite(a.cost.total)) return "{\"status\":\"UNKNOWN\"}\n";
    std::ostringstream out;
    out << std::setprecision(17) << "{\n  \"status\":\"FEASIBLE\",\n  \"sites\":" << array(a.sites)
        << ",\n  \"assignment\":" << array(a.assignment) << ",\n  \"route_arcs\":" << array(a.route)
        << ",\n  \"cost\":{\"setup\":" << a.cost.setup << ",\"drive\":" << a.cost.drive
        << ",\"walk\":" << a.cost.walk << ",\"total\":" << a.cost.total << "},\n  \"upper_bound\":" << a.cost.total
        << ",\n  \"iterations\":" << a.iterations << ",\"enumerated\":" << (a.enumerated?"true":"false");
    if (p.grid_cols) {
        out << ",\n  \"stop_cells\":[";
        for (size_t i=0;i<a.sites.size();++i) {
            int v=p.sites[a.sites[i]].arc;
            out << (i ? "," : "") << '[' << v/p.grid_cols << ',' << v%p.grid_cols << ']';
        }
        out << ']';
    }
    out << "\n}\n";
    return out.str();
}

void emit(const std::string& file,const std::string& data) {
    if (file.empty()) { std::cout << data; return; }
    std::ofstream out(std::filesystem::u8path(file),std::ios::binary);
    out << data;
    out.close();
    if (!out) throw std::runtime_error("cannot write output");
}
} // namespace

int main(int argc,char** argv) {
    using namespace bus;
    const auto start=Time::now();
    if (argc<3) {
        std::cerr << "busopt_cpp solve DIR [--seconds S] [--iterations N] [--seed N] [--output FILE]\n"
                     "busopt_cpp evaluate DIR --sites 4,1,7   (use - for no stops) [--output FILE]\n";
        return 2;
    }
    try {
        const std::string mode=argv[1];
        if (mode!="solve" && mode!="evaluate") throw std::runtime_error("unknown command");
        std::string file;
        Order order;
        bool supplied=false;
        Limits limits;
        double seconds=-1;
        for (int i=3;i<argc;i+=2) {
            std::string key=argv[i];
            if (i+1>=argc) throw std::runtime_error("missing argument for "+key);
            std::string val=argv[i+1];
            if (key=="--output") file=val;
            else if (mode=="evaluate" && key=="--sites") { supplied=true; order=parse_order(val); }
            else if (mode=="solve" && key=="--seed") limits.seed=number(val);
            else if (mode=="solve" && key=="--iterations") limits.iterations=number(val);
            else if (mode=="solve" && key=="--seconds") {
                size_t used=0;
                seconds=std::stod(val,&used);
                if (used!=val.size() || !(seconds>0 && seconds<=1e8)) throw std::runtime_error("bad time budget");
            } else throw std::runtime_error("invalid flag: "+key);
        }
        if (mode=="evaluate" && !supplied) throw std::runtime_error("missing --sites");
        if (seconds<0 && limits.iterations<0) seconds=5;
        if (seconds>0) {
            // Leave some time to reconstruct the final route and serialize it.
            double reserve=std::min(.3,.05*seconds);
            limits.deadline=start+std::chrono::duration_cast<Time::duration>(std::chrono::duration<double>(seconds-reserve));
        }
        try {
            auto p=read_problem(std::filesystem::u8path(argv[2]));
            Metrics m(p);
            auto answer=supplied ? m.evaluate(order) : solve(m,limits);
            emit(file,solution(answer,p));
            return std::isfinite(answer.cost.total) ? 0 : 3;
        } catch (const Infeasible& e) {
            emit(file,"{\"status\":\"INFEASIBLE\"}\n");
            std::cerr << e.what() << '\n';
            return 3;
        }
    } catch (const Unsupported& e) {
        std::cerr << "UNSUPPORTED: " << e.what() << '\n';
        return 4;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 2;
    }
}
