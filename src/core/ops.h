#pragma once
#include "geometry.h"
#include "model.h"

namespace netero {
UMA_HD void accumulate(float* addr,float v) {
#ifdef __CUDA_ARCH__
    atomicAdd(addr,v);
#else
    *addr+=v;
#endif
}
UMA_HD float sigmoid(float a) {return 1/(1+expf(-a));}
UMA_HD int degree(int j) {return j>=16?4:j>=9?3:j>=4?2:j>=1?1:0;}
struct Step {
    Op op;
    Spec spec;
    const float *weights,*a,*b;
    float *out,*da,*db,*grad;
    int aw,bw;
    Edge* edges;
    Jet* rotation;
    Vec* dpos;
    UMA_HD void pairForce(const Edge& e,Vec g) const {
        // r = src - dst + shift, force = -dE / dr
        accumulate(&dpos[e.src].x,-g.x); accumulate(&dpos[e.dst].x,g.x);
        accumulate(&dpos[e.src].y,-g.y); accumulate(&dpos[e.dst].y,g.y);
        accumulate(&dpos[e.src].z,-g.z); accumulate(&dpos[e.dst].z,g.z);
    }
    template<bool Back> UMA_HD void norm(size_t row) const {
        int w=op.width, c=spec.c;
        size_t base=row*w;
        const bool rms=op.code==RmsNorm;
        int centered=rms?c:w;
        float mean=0,square=0,project=0,avg=0;
        for (int i=0;i<centered;i++) mean+=a[base+i];
        mean/=centered;
        for (int i=0;i<w;i++) {
            float u=a[base+i]-(i<centered?mean:0);
            int l=degree(i/c);
            square+=u*u/(rms?float(2*l+1):1);
            if (Back) {
                float g=grad[base+i]*weights[rms?l*c+i%c:i];
                project+=g*u;
                if (i<centered) avg+=g;
            }
        }
        avg/=centered;
        int denom=rms?(spec.l+1)*c:w;
        float inv=1/sqrtf(op.coeff+square/denom);
        for (int i=0;i<w;i++) {
            float u=a[base+i]-(i<centered?mean:0);
            int l=degree(i/c);
            float gamma=weights[rms?l*c+i%c:i];
            if (Back) {
                float factor=inv*inv/(denom*(rms?2*l+1:1));
                da[base+i]+=inv*(grad[base+i]*gamma-(i<centered?avg:0)-u*project*factor);
            } else out[base+i]=inv*u*gamma+(i<centered?weights[denom+i]:0);
        }
    }
    template<bool Back> UMA_HD void rotate(size_t id) const {
        const int w=op.width,C=spec.c,L=spec.l;
        const size_t row=id/w;
        const Edge& e=edges[row];
        const Jet* D=rotation+row*rotationSize(L);
        Vec dg{};
        float sum=0;
        if (op.code==Gather) {
            int ch=id%C, j=(id%w)/(2*C), m=0,l=j;
            if (j>L && j<=3*L) {
                m=j<=2*L?1:-1; l=1+(j-L-1)%L;
            } else if (j>3*L) {
                m=j<4*L?2:-2; l=2+(j-3*L-1)%(L-1);
            }
            int node=(id/C)%2?e.dst:e.src;
            const Jet* block=D+blocks(l)+(m+(l<2?l:2))*(2*l+1);
            for (int k=0;k<=2*l;k++) {
                size_t jx=size_t(node)*aw+(l*l+k)*C+ch;
                if (Back) {
                    accumulate(da+jx,grad[id]*block[k].v);
                    dg=dg+(grad[id]*a[jx])*block[k].g;
                } else sum+=block[k].v*a[jx];
            }
            if (!Back) out[id]=sum;
        } else {
            int j=(id%w)/C, l=degree(j), k=j-l*l;
            int mmax=aw==(L+1)*C?0:(l<2?l:2);
            size_t dst=size_t(e.dst)*w+(id%w);
            float t=e.d/spec.cutoff, t2=t*t, t4=t2*t2;
            float env=t<1 ? 1+t4*t*(-21+t*(35-15*t)):0;
            float slope=t<1 ? -105*t4*(1-t)*(1-t)/spec.cutoff:0;
            for (int m=-mmax;m<=mmax;m++) {
                size_t jx=row*aw+packed(L,l,m)*C+id%C;
                const auto& d=D[blocks(l)+(m+(l<2?l:2))*(2*l+1)+k];
                sum+=d.v*a[jx];
                if (Back) {
                    accumulate(da+jx,grad[dst]*op.coeff*env*d.v);
                    dg=dg+a[jx]*d.g;
                }
            }
            if (Back) dg=(grad[dst]*op.coeff)*(env*dg+(sum*slope)*e.u);
            else accumulate(out+dst,sum*op.coeff*env);
        }
        if (Back) pairForce(e,dg);
    }
    template<bool Back> UMA_HD void linear(size_t id) const {
        int r=op.p?op.p:1, k=aw/r, n=op.width/r;
        if (Back) {
            int col=id%k;
            size_t row=id/k;
            float sum=0;
            for(int j=0;j<n;j++) sum+=grad[row*n+j]*weights[j*k+col];
            da[id]+=sum;
        } else {
            int col=id%n;
            size_t row=id/n;
            float sum=weights[n*k+col];
            for (int i=0;i<k;i++) sum+=a[row*k+i]*weights[col*k+i];
            out[id]=sum;
        }
    }
    template<bool Back> UMA_HD void run(size_t id) const {
        int w=op.width, c=spec.c;
        size_t row=id/w;
        unsigned j=id%w;
        if (op.code==LayerNorm || op.code==RmsNorm) {norm<Back>(id); return;}
        if (op.code==Gather || op.code==Scatter) {rotate<Back>(id); return;}
        if (op.code==Linear) {linear<Back>(id); return;}
        float g=Back?grad[id]:0;
        switch (op.code) {
        case Constant:
            if (!Back) out[id]=weights[id];
            break;
        case EdgeFeatures: {
            const Edge& e=edges[row];
            if (j<op.p) {
                float dr=e.d-weights[j], v=expf(op.coeff*dr*dr);
                if (Back) pairForce(e,(2*g*op.coeff*dr*v)*e.u);
                else out[id]=v;
            } else if (!Back) {
                int node=j<op.p+op.q?e.src:spec.n+e.dst;
                out[id]=weights[op.p+size_t(node)*op.q+(j-op.p)%op.q];
            }
            break;
        }
        case Add:
            if (Back) {da[id]+=g; db[id]+=g;} else out[id]=a[id]+b[id];
            break;
        case Multiply:
            if (Back) {da[id]+=g*b[id]; db[id]+=g*a[id];} else out[id]=a[id]*b[id];
            break;
        case Silu: case Sigmoid: case Gate: {
            bool gated=op.code==Gate && j>=unsigned(c);
            size_t k=gated?row*bw+int(weights[j/c-1])*c+j%c:0;
            float s=sigmoid(gated?b[k]:a[id]);
            float v=op.code==Sigmoid?1:a[id];
            if (!Back) out[id]=v*s;
            else if (gated) {
                da[id]+=g*s;
                accumulate(db+k,g*v*s*(1-s));
            } else da[id]+=g*s*((op.code==Silu || op.code==Gate?1:0)+v*(1-s));
            break;
        }
        case Slice:
            if (Back) da[row*aw+op.p+j]+=g; else out[id]=a[row*aw+op.p+j];
            break;
        case Concat:
            if (j<unsigned(aw)) {
                if (Back) accumulate(da+row*aw+j,g); else out[id]=a[row*aw+j];
            } else {
                if (Back) accumulate(db+row*bw+j-aw,g); else out[id]=b[row*bw+j-aw];
            }
            break;
        case Balance: {
            float delta=0;
            if (j>=op.p && j<op.q) {
                for (int i=0;i<spec.n;i++) delta+=(Back?grad:a)[size_t(i)*w+j];
                delta=(delta-(Back?0:op.coeff))/spec.n;
            }
            if (Back) da[id]+=g-delta; else out[id]=a[id]-delta;
            break;
        }
        }
    }
    UMA_HD size_t threads(int E,bool reverse) const {
        size_t rows=(op.edge || op.code==Scatter)?E:spec.n;
        if (op.code==LayerNorm || op.code==RmsNorm) return rows;
        return rows*(reverse && op.code==Linear?aw:op.width);
    }
};
inline Step makeStep(const Model& model,const Layout& layout,int i,float* pool,
                     const float* weights,Edge* edges,Jet* rot,Vec* forces) {
    const Op& op=model.ops[i];
    auto a=op.a<unsigned(i)?op.a:0, b=op.b<unsigned(i)?op.b:0;
    return {op,model,weights,pool+layout.value[a],pool+layout.value[b],pool+layout.value[i],
            pool+layout.grad[a],pool+layout.grad[b],pool+layout.grad[i],
            int(model.ops[a].width),int(model.ops[b].width),edges,rot,forces};
}
}
