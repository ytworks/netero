#include "model.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <map>

namespace netero {
namespace {
void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("Invalid UMA model: "+why);
}
class Reader {
    std::ifstream in;
    size_t remaining;
public:
    explicit Reader(const std::string& path): in(path, std::ios::binary|std::ios::ate) {
        check(in.good(), "cannot open "+path);
        remaining = size_t(in.tellg());
        in.seekg(0);
    }
    void bytes(void* to, size_t n) {
        check(n<=remaining && (n==0 || in.read(static_cast<char*>(to), n)), "truncated file");
        remaining -= n;
    }
    template<class T> T read() { T x; bytes(&x,sizeof x); return x; }
    std::string string(size_t n) { std::string x(n,0); bytes(x.data(),n); return x; }
    size_t left() const { return remaining; }
};
}

Model::Model(const std::string& file, const std::vector<int>& z, const std::string& task,
             int charge, int spin) {
    Reader r(file);
    check(r.string(8)=="NETUMA01", "unknown format");
    n=r.read<int32_t>(); l=r.read<int32_t>(); c=r.read<int32_t>();
    maxNeighbors=r.read<int32_t>();
    auto total=r.read<uint32_t>();
    cutoff=r.read<float>(); scale=r.read<double>(); offset=r.read<double>();
    check(n>0 && n<=10000000 && size_t(n)==z.size(), "atom count");
    check((l==2 || l==4) && c>0 && c<=1024 && total>0 && total<=65536, "architecture");
    check(maxNeighbors>0 && maxNeighbors<=65536 && cutoff>0 && std::isfinite(cutoff)
          && std::isfinite(scale) && std::isfinite(offset), "scales");
    for (int atom:z) check(atom>0 && r.read<int32_t>()==atom, "composition or order");
    check(r.read<uint32_t>()==task.size() && r.string(task.size())==task, "task mismatch");
    check(r.read<int32_t>()==charge && r.read<int32_t>()==spin, "charge or spin mismatch");
    const unsigned full=c*(l+1)*(l+1), reduced=c*(5*l-1);
    for (unsigned i=0;i<total;++i) {
        Instruction op;
        static_assert(sizeof(Op)==36);
        r.bytes(static_cast<Op*>(&op),sizeof(Op));
        auto w=op.width;
        const std::string why="op "+std::to_string(i)+" shape, domain or opcode";
        check(w && w<=1048576 && op.edge<=1 && std::isfinite(op.coeff), why);
        if (op.code>EdgeFeatures) check(op.a<i, why);
        const bool binary=op.code==Add || op.code==Multiply || op.code==Concat || op.code==Gate;
        if (binary) check(op.b<i && ops[op.b].edge==op.edge, why);
        unsigned x=op.a<i?ops[op.a].width:0, y=binary?ops[op.b].width:0;
        if (op.code>EdgeFeatures)
            check(ops[op.a].edge==(op.code==Gather || op.code==Scatter ? 1-op.edge : op.edge),why);
        size_t count=0;
        switch(op.code) {
        case Constant: check(!op.edge,why); count=size_t(n)*w; break;
        case EdgeFeatures: check(op.edge && op.p && size_t(op.p)+2ull*op.q==w,why);
            count=op.p+2ull*n*op.q; break;
        case Linear: {
            auto repeat=std::max(1u,op.p);
            check(x%repeat==0 && w%repeat==0,why);
            count=(size_t(x/repeat)+1)*(w/repeat); break;
        }
        case Add: case Multiply: check(x==w && y==w,why); break;
        case Silu: case Sigmoid: check(x==w,why); break;
        case Slice: check(size_t(op.p)+w<=x,why); break;
        case Concat: check(x+y==w,why); break;
        case LayerNorm: check(x==w && op.coeff>0,why); count=2*w; break;
        case RmsNorm: check(x==w && w==full && op.coeff>0,why); count=(l+2)*c; break;
        case Gather: check(op.edge && x==full && w==2*reduced,why); break;
        case Scatter: check(!op.edge && w==full && (x==reduced || x==unsigned(c*(l+1))),why); break;
        case Balance: check(!op.edge && x==w && op.p<op.q && op.q<=w,why); break;
        case Gate: check(x==w && w%c==0 && y%c==0,why); count=w/c-1; break;
        default: check(false,why);
        }
        check(count==op.count && count<=r.left()/4, why+" weight count");
        op.weights.resize(count);
        r.bytes(op.weights.data(),count*4);
        for (float v:op.weights) {
            check(std::isfinite(v),"nonfinite coefficient");
            if (op.code==Gate) check(v>=0 && v<y/c && v==floorf(v),why);
        }
        ops.push_back(std::move(op));
    }
    check(r.left()==0 && !ops.back().edge && ops.back().width==1, "trailing data or missing energy");
}

// Compute live intervals across the forward and reverse sweeps. Keep inputs
// needed by Jacobians, not every rotated edge and every linear intermediate.
Layout::Layout(const Model& m, size_t capacity, bool forces):size(0) {
    int n=int(m.ops.size());
    value.resize(n); grad.resize(n);
    std::vector<int> last(n),first(n);
    for (int i=0;i<n;i++) {
        last[i]=i; first[i]=2*n-1-i;
        const auto& o=m.ops[i];
        if (o.code<=EdgeFeatures) continue;
        bool save=o.code==Multiply || o.code==Gate || o.code==Silu || o.code==Sigmoid ||
            o.code==LayerNorm || o.code==RmsNorm || o.code==Gather || o.code==Scatter;
        auto input=[&](int j) {
            last[j]=std::max(last[j],(forces && save)?2*n-1-i:i);
            first[j]=std::min(first[j],2*n-1-i);
        };
        input(o.a);
        if (o.code==Add || o.code==Multiply || o.code==Concat || o.code==Gate) input(o.b);
    }
    last.back()=n;
    clear.resize(n);
    std::vector<std::vector<int>> start(2*n);
    for (int i=0;i<n;i++) if (forces) {start[first[i]].push_back(i); clear[2*n-1-first[i]].push_back(i);}
    std::multimap<size_t,size_t> available;
    std::vector<std::vector<std::pair<size_t,size_t>>> release(2*n+1);
    for (int time=0;time<(forces?2*n:n);++time) {
        for (auto item:release[time]) available.insert(item);
        auto allocate=[&](int i,int end) {
            auto& op=m.ops[i];
            size_t count=(op.edge?capacity:m.n)*op.width;
            count=(count+63)/64*64;
            auto reuse=available.lower_bound(count);
            size_t offset=size;
            if (reuse==available.end()) size+=count;
            else {offset=reuse->second; count=reuse->first; available.erase(reuse);}
            release[end+1].emplace_back(count,offset);
            return offset;
        };
        if (time<n) value[time]=allocate(time,last[time]);
        for (int i:start[time]) grad[i]=allocate(i,2*n-1-i);
    }
}
}
