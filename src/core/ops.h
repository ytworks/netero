#pragma once
#include "chunk.h"
#include "model.h"
#include <algorithm>
#include <stdexcept>

namespace netero {
UMA_HD float sigmoid(float a) {return 1/(1+expf(-a));}
UMA_HD float silu(float a) {return a*sigmoid(a);}
UMA_HD float siluGrad(float x) {float s=sigmoid(x); return s*(1+x*(1-s));}
UMA_HD int degree(int j) {return j>=16?4:j>=9?3:j>=4?2:j>=1?1:0;}

// Matrices use (output, input) storage. A repeated degree shares one matrix.
struct Matrix {
    const float *w,*bias;
    int k,n;
    UMA_HD float element(int r,int j,bool transposed) const {
        return transposed?w[r*k+j]:w[j*k+r];
    }
};
struct Norm {
    const float *gamma,*bias;
};
struct Radial {
    Matrix first,second,last;
    Norm norm[2];
};
struct Convolution {
    Matrix m0, positive[2], fused[2]; // positive: R then I; fused: optional 2N x 2K [R,-I;I,R]
};
struct Layer {
    Norm preEdge,preAtom;
    Radial radial;
    Convolution conv[2];
    Matrix scalar, spectral[2];
};
struct Parameters {
    int N,L,C,B,H,M,Q;
    float scale;
    const float *csd,*sphere,*source,*target;
    const int *z;
    Radial initial;
    std::vector<Layer> layers;
    Norm norm;
    Matrix head[3];

    // Addresses below can refer to either CPU arrays or one resident GPU allocation.
    template<class Lookup>
    Parameters(const Model& m,Lookup get,const float* condition,const int* atoms)
        :N(m.n),L(m.l),C(m.c),B(m.basis),H((L+1)*(L+1)),M(5*L-1),Q(m.charge),
         scale(float(m.scale)),csd(condition),z(atoms),layers(m.layers) {
        using std::string;
        auto matrix=[&](string name,int k,int n,bool plural=false,int repeat=1) {
            return Matrix{get(name+(plural?".weights":".weight"),repeat*n*k),
                          get(name+".bias",n),k,n};
        };
        auto rms=[&](string name) {
            return Norm{get(name+".affine_weight",(L+1)*C),get(name+".affine_bias",C)};
        };
        auto radial=[&](string name,int width) {
            name+=".rad_func.net.";
            return Radial{matrix(name+"0",B+2*C,C),matrix(name+"3",C,C),matrix(name+"6",C,width),
                {{get(name+"1.weight",C),get(name+"1.bias",C)},
                 {get(name+"4.weight",C),get(name+"4.bias",C)}}};
        };
        sphere=get("backbone.sphere_embedding.weight",100*C);
        source=get("backbone.source_embedding.weight",100*C);
        target=get("backbone.target_embedding.weight",100*C);
        initial=radial("backbone.edge_degree_embedding",(L+1)*C);
        for (int i=0;i<m.layers;i++) {
            string prefix="backbone.blocks."+std::to_string(i);
            auto& layer=layers[i];
            layer.preEdge=rms(prefix+".norm_1");
            layer.preAtom=rms(prefix+".norm_2");
            for (int j=0;j<2;j++) {
                string name=prefix+".edge_wise.so2_conv_"+std::to_string(j+1);
                if (!j) layer.radial=radial(name,6*L*C);
                int cin=j?C:2*C;
                auto& conv=layer.conv[j];
                conv.m0=matrix(name+".fc_m0",(L+1)*cin,(L+1+(j?0:L))*C,true);
                for (int h=0;h<2;h++) {
                    int k=(L-h)*cin,n=(L-h)*C;
                    conv.positive[h]={get(name+".so2_m_conv."+std::to_string(h)+".fc.weights",2*n*k),
                                      nullptr,k,n};
                }
            }
            prefix+=".atom_wise.";
            layer.scalar=matrix(prefix+"scalar_mlp.0",C,L*C);
            for (int j=0;j<2;j++) layer.spectral[j]=matrix(prefix+"so3_linear_"+std::to_string(j+1),
                                                              C,C,false,L+1);
        }
        norm=rms("backbone.norm");
        for (int j=0;j<3;j++)
            head[j]=matrix("output_heads.energyandforcehead.head.energy_block."+std::to_string(j*2),
                           C,j==2?1:C,L==2);
    }
};

// Reduction adapter: on CPU one lane, on CUDA one thread block per row.
struct Normalize {
    int c,L;
    Norm weights;
    const float *x,*dy,*csd;
    float *y;
    bool add;
    template<class Team> UMA_HD void operator()(int row,Team t) const {
        int w=(L+1)*(L+1)*c;
        size_t base=size_t(row)*w;
        float mean=0;
        for (int i=t.rank;i<c;i+=t.size) mean+=x[base+i];
        mean=t.sum(mean)/c;
        float square=0;
        for (int i=t.rank;i<w;i+=t.size) {
            float u=x[base+i]-(i<c?mean:0);
            square+=u*u/(2*degree(i/c)+1);
        }
        float inv=1/sqrtf(1.e-5f+t.sum(square)/((L+1)*c));
        float projection=0,average=0;
        if (dy) {
            for (int i=t.rank;i<w;i+=t.size) {
                float u=x[base+i]-(i<c?mean:0);
                float g=dy[base+i]*weights.gamma[degree(i/c)*c+i%c];
                if (!L) g*=siluGrad(u*inv*weights.gamma[i]+weights.bias[i]);
                projection+=g*u;
                if (i<c) average+=g;
            }
            projection=t.sum(projection)*inv*inv/((L+1)*c);
            average=t.sum(average)/c;
        }
        for (int i=t.rank;i<w;i+=t.size) {
            int l=degree(i/c);
            float u=x[base+i]-(i<c?mean:0);
            float g=weights.gamma[l*c+i%c];
            float v=inv*u*g+(i<c?weights.bias[i]:0);
            if (dy) {
                float a=dy[base+i]*g;
                if (!L) a*=siluGrad(v);
                v=inv*(a-(i<c?average:0)-u*projection/(2*l+1));
            } else if (!L) v=silu(v);
            else if (i<c && csd) v+=csd[i];
            if (add) y[base+i]+=v;
            else y[base+i]=v;
        }
    }
};

struct Balance {
    int n,w;
    float *x;
    float target;
    template<class Team> UMA_HD void operator()(int ch,Team t) const {
        float mean=0;
        for(int i=t.rank;i<n;i+=t.size) mean+=x[size_t(i)*w+ch];
        mean=(t.sum(mean)-target)/n;
        for(int i=t.rank;i<n;i+=t.size) x[size_t(i)*w+ch]-=mean;
    }
};
struct Embed {
    const int* z;
    const float *atoms,*csd;
    float* x;
    int w,c;
    UMA_HD void operator()(int r,int j) const {
        x[size_t(r)*w+j]=j<c?atoms[z[r]*c+j]+csd[j]:0;
    }
};
struct Residual {
    const float *a,*b;
    float* y;
    int w;
    UMA_HD void operator()(int r,int j) const {
        size_t i=size_t(r)*w+j;
        y[i]=a[i]+b[i];
    }
};
struct Scalar {
    int c,w;
    const float* x;
    float* y;
    bool reverse;
    UMA_HD void operator()(int r,int j) const {
        if (reverse) y[size_t(r)*w+j]+=x[size_t(r)*c+j];
        else y[size_t(r)*c+j]=x[size_t(r)*w+j];
    }
};
struct Activate {
    int c;
    const float *x;
    float *y;
    bool reverse;
    UMA_HD void operator()(int r,int j) const {
        size_t i=size_t(r)*c+j;
        if (reverse) y[i]*=siluGrad(x[i]);
        else y[i]=silu(x[i]);
    }
};
struct Seed {
    float* y;
    float value;
    UMA_HD void operator()(int r,int) const {y[r]=value;}
};

// SO(2) planes: m=0 is [rows, (L+1+gates)*c]; for h in {1,2}, +h and -h sit
// side by side per row [rows, 2*(L+1-h)*c] so one GEMM evaluates the complex product.
struct Planes {
    float* x;
    int L,c,rows,gates;
    UMA_HD float* pair(int h) const {
        if (!h) return x;
        int start=h==1?L+1:3*L+1;
        return x+size_t(start+gates)*c*rows;
    }
    UMA_HD float& at(int row,int l,int m,int ch) const {
        if (!m) return x[(size_t(row)*(L+1+gates)+l+gates)*c+ch];
        int h=m<0?-m:m, span=L+1-h;
        return pair(h)[(size_t(row)*2*span+(m<0?span:0)+l-h)*c+ch];
    }
    UMA_HD float& gate(int row,int l,int ch) const {
        return x[(size_t(row)*(2*L+1)+l-1)*c+ch];
    }
};
struct Gate {
    Planes in,out;
    float *scalar,*dscalar;
    bool reverse;
    UMA_HD void operator()(int r,int ch) const {
        int L=in.L,c=in.c;
        size_t i=size_t(r)*(L+1)*(L+1)*c+ch;
        for (int l=0;l<=L;l++) {
            size_t gi=(size_t(r)*L+l)*c+ch;
            float pre=l?(scalar?scalar[gi-c]:in.gate(r,l,ch)):0;
            float s=l?sigmoid(scalar?silu(pre):pre):0;
            float sum=0;
            int limit=scalar?l:(l>2?2:l);
            for (int m=-limit;m<=limit;m++) {
                size_t j=i+(l*l+l+m)*c;
                float& a=scalar?in.x[j]:in.at(r,l,m,ch);
                float& b=scalar?out.x[j]:out.at(r,l,m,ch);
                if (reverse) {
                    sum+=b*a;
                    a=b*(l?s:siluGrad(a));
                } else b=l?a*s:silu(a);
            }
            if (l && reverse) {
                float g=sum*s*(1-s);
                if (scalar) dscalar[gi-c]=g*siluGrad(pre);
                else in.gate(r,l,ch)=g;
            }
        }
    }
};
struct Batch {
    int L,c,rows;
    const Window* window;
    const Edge* edges;
    Vec* derivative;
    UMA_HD const Edge& edge(int r) const {return edges[window->start+r];}
    UMA_HD const Jet* rot(int r,int l,int m) const {
        return window->geometry.rotations+size_t(r)*rotationSize(L)+blocks(l)+(m+(l<2?l:2))*(2*l+1);
    }
    UMA_HD int radial(int r,int l,int m,int ch) const {
        int j=!m?l:(m==1 || m==-1)?L+l:2*L+l-1;
        return (r*3*L+j)*2*c+ch;
    }
};
struct Features {
    Batch b;
    int basis;
    const int* z;
    const float *src,*dst;
    float *x;
    UMA_HD void operator()(int r,int j) const {
        float value=0;
        if (r<b.window->count) {
            const auto& edge=b.edge(r);
            if (j<basis) {
                float step=6.f/(basis-1);
                float dr=edge.d-(j<basis/2?j*step:6.f-(basis-1-j)*step);
                value=expf(-.125f/(step*step)*dr*dr);
            } else value=j<basis+b.c?src[z[edge.src]*b.c+j-basis]:
                                        dst[z[edge.dst]*b.c+j-basis-b.c];
        }
        x[size_t(r)*(basis+2*b.c)+j]=value;
    }
};
struct FeatureGrad {
    Batch b;
    int basis;
    const float *x,*dx;
    template<class Team> UMA_HD void operator()(int r,Team t) const {
        if (r>=b.window->count) return;
        float s=0,step=6.f/(basis-1),inv2=-.125f/(step*step);
        float d=b.edge(r).d;
        for (int j=t.rank;j<basis;j+=t.size) {
            int i=r*(basis+2*b.c)+j;
            float dr=d-(j<basis/2?j*step:6.f-(basis-1-j)*step);
            float fx=x?x[i]:expf(inv2*dr*dr);
            s+=dx[i]*fx*dr;
        }
        s=-.25f*t.sum(s)/(step*step);
        if (!t.rank) b.derivative[r]=b.derivative[r]+s*b.edge(r).u;
    }
};
UMA_HD void harmonics(int L,int j,int& l,int& m) {
    l=j; m=0;
    if (j>L && j<=3*L) {m=j<=2*L?1:-1; l=1+(j-L-1)%L;}
    else if (j>3*L) {m=j<4*L?2:-2; l=2+(j-3*L-1)%(L-1);}
}
UMA_HD float envelope(float t) {
    float s=t*t;
    return t<1?1+s*s*t*(-21+t*(35-15*t)):0;
}
struct GatherRadial {
    Batch b;
    const float *nodes,*radial;
    Planes out;
    const float* radBias=nullptr;
    UMA_HD void operator()(int r,int j) const {
        int l,m,c=b.c, ch=j%(2*c);
        harmonics(b.L,j/(2*c),l,m);
        float v=0;
        if (r<b.window->count) {
            int atom=ch<c?b.edge(r).src:b.edge(r).dst;
            size_t base=(size_t(atom)*(b.L+1)*(b.L+1)+l*l)*c+ch%c;
            auto d=b.rot(r,l,m);
            for (int k=0;k<=2*l;k++) v+=d[k].v*nodes[base+k*c];
            float rad=radial[b.radial(r,l,m,ch)];
            if (radBias) rad+=radBias[b.radial(0,l,m,ch)];
            v*=rad;
        }
        out.at(r,l,m,ch)=v;
    }
};
// One team owns one edge. Reduce all direction and distance terms before
// the two CSR passes. Each radial coefficient is shared by +m and -m.
struct GatherGrad {
    Batch b;
    const float *nodes,*radial;
    float *dr;
    Planes grad;
    const float* radBias=nullptr;
    template<class Team> UMA_HD void operator()(int r,Team t) const {
        int c=b.c,L=b.L;
        if (r>=b.window->count) {
            for (int i=t.rank;i<6*L*c;i+=t.size) dr[r*6*L*c+i]=0;
            return;
        }
        Vec sum{};
        for (int i=t.rank;i<6*L*c;i+=t.size) {
            int j=i/(2*c),ch=i%(2*c);
            int h=j<=L?0:j<=2*L?1:2,l=h==0?j:h==1?j-L:j-2*L+1;
            int atom=ch<c?b.edge(r).src:b.edge(r).dst;
            size_t base=(size_t(atom)*(L+1)*(L+1)+l*l)*c+ch%c;
            int ri=b.radial(r,l,h,ch);
            float rad=radial[ri]+(radBias?radBias[b.radial(0,l,h,ch)]:0.f);
            float dv=0;
            for (int m=-h;m<=h;m+=(h?2*h:1)) {
                auto d=b.rot(r,l,m);
                float g=grad.at(r,l,m,ch),u=0;
                Vec v{};
                for (int k=0;k<=2*l;k++) {
                    float a=nodes[base+k*c];
                    u+=a*d[k].v;
                    v=v+a*d[k].g;
                }
                dv+=u*g;
                sum=sum+(g*rad)*v;
            }
            dr[ri]=dv;
        }
        sum=t.vectorSum(sum);
        if (!t.rank) b.derivative[r]=b.derivative[r]+sum;
    }
};
struct ScatterGrad {
    Batch b;
    Planes x,grad;
    const float* nodes;
    float cutoff;
    bool initial;
    bool addDeriv=false;
    template<class Team> UMA_HD void operator()(int r,Team t) const {
        int c=b.c,L=b.L;
        bool valid=r<b.window->count;
        Vec sum{};
        for (int i=t.rank;i<(initial?L+1:5*L-1)*c;i+=t.size) {
            int l,m,ch=i%c;
            harmonics(L,i/c,l,m);
            float v=0;
            if (valid) {
                const auto& e=b.edge(r);
                auto d=b.rot(r,l,m);
                size_t base=(size_t(e.dst)*(L+1)*(L+1)+l*l)*c+ch;
                Vec dg{};
                for (int k=0;k<=2*l;k++) {
                    float g=nodes[base+k*c];
                    v+=g*d[k].v;
                    dg=dg+g*d[k].g;
                }
                float a=e.d/cutoff,a2=a*a;
                float slope=a<1?-105*a2*a2*(1-a)*(1-a)/cutoff:0;
                float coeff=initial?.2f:1.f;
                sum=sum+(coeff*x.at(r,l,m,ch))*(envelope(a)*dg+(v*slope)*e.u);
                v*=coeff*envelope(a);
            }
            grad.at(r,l,m,ch)=v;
        }
        sum=t.vectorSum(sum);
        if (!t.rank) b.derivative[r]=addDeriv?(b.derivative[r]+sum):sum;
    }
};
// A single writer for each (atom, harmonic, channel). Chunks run in stream
// order, including when a destination row spans two successive chunks.
struct Segments {
    Batch b;
    Planes x;
    const float* radial;
    float* out;
    float cutoff;
    bool initial;
    const float* radBias=nullptr;
    bool overwrite=false;
    const float* baseIn=nullptr;
    UMA_HD void operator()(int atom,int j) const {
        size_t pos=size_t(atom)*(b.L+1)*(b.L+1)*b.c+j;
        float base=overwrite?(baseIn?baseIn[pos]:0.f):out[pos];
        if (!b.window->count) {if (overwrite) out[pos]=base; return;}
        const auto& g=b.window->geometry;
        if (g.empty(atom,radial!=nullptr)) {if (overwrite) out[pos]=base; return;}
        int c=b.c,l=degree(j/c),k=j/c-l*l,lim=initial?0:l<2?l:2;
        float value=0;
        for (int side=0;side<=(radial!=nullptr);side++) {
            auto offsets=side?g.srcOffsets:g.dstOffsets;
            for (int p=offsets[atom];p<offsets[atom+1];p++) {
                int r=side?g.bySrc[p]:p;
                float v=0;
                for (int m=-lim;m<=lim;m++) {
                    int ch=radial?(side?0:c)+j%c:j%c;
                    float a=x.at(r,l,m,ch);
                    if (radial) {
                        float rad=radial[b.radial(r,l,m,ch)];
                        if (radBias) rad+=radBias[b.radial(0,l,m,ch)];
                        a*=rad;
                    }
                    v+=a*b.rot(r,l,m)[k].v;
                }
                value+=radial?v:v*envelope(b.edge(r).d/cutoff)*(initial?.2f:1.f);
            }
        }
        out[pos]=base+value;
    }
};
struct PairForce {
    Batch b;
    Vec* force;
    UMA_HD void operator()(int atom,int) const {
        if (!b.window->count) return;
        const auto& g=b.window->geometry;
        if (g.empty(atom,true)) return;
        Vec v=force[atom];
        for(int p=g.dstOffsets[atom];p<g.dstOffsets[atom+1];p++) v=v+b.derivative[p];
        for(int p=g.srcOffsets[atom];p<g.srcOffsets[atom+1];p++) v=v-b.derivative[g.bySrc[p]];
        force[atom]=v;
    }
};
}
