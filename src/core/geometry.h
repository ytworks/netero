#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define UMA_HD __host__ __device__ inline
#else
#define UMA_HD inline
#endif
namespace netero {
struct Vec { float x,y,z; };
UMA_HD Vec operator+(Vec a,Vec b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
UMA_HD Vec operator-(Vec a,Vec b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
UMA_HD Vec operator*(float k,Vec a){return {k*a.x,k*a.y,k*a.z};}
UMA_HD float dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
UMA_HD Vec cross(Vec a,Vec b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
UMA_HD Vec unit(Vec a){return (1.0f/sqrtf(dot(a,a)))*a;}
UMA_HD Vec load(const float* a) {return {a[0],a[1],a[2]};}
// This is the last FP32 integer below 2^31. Leave room for the adjacent
// bin on either side, and reject NaNs before any floating-to-int conversion.
constexpr float indexLimit=2147483520.f;
UMA_HD bool validPosition(Vec p) {
    return fabsf(p.x)<=indexLimit && fabsf(p.y)<=indexLimit && fabsf(p.z)<=indexLimit;
}
// Coalescing very distant bins is safe: candidates still pass a distance
// check. Image translations, in contrast, must be representable exactly.
UMA_HD int binIndex(float x) {
    return int(floorf(fmaxf(-indexLimit,fminf(indexLimit,x))));
}
struct Image {int src,dst; Vec shift;};
struct Edge {int src,dst; Vec u; float d;};
struct Cell {
    Vec a,b,c,ra,rb,rc;
    bool periodic;
    UMA_HD bool init(const float* box) {
        periodic=box!=nullptr;
        if (!periodic) {a=b=c=ra=rb=rc=Vec{}; return true;}
        a=load(box); b=load(box+3); c=load(box+6);
        float v=dot(a,cross(b,c));
        if (!(v>1e-10f && v<=3.402823466e38f)) return false;
        ra=(1/v)*cross(b,c); rb=(1/v)*cross(c,a); rc=(1/v)*cross(a,b);
        return validPosition(a) && validPosition(b) && validPosition(c)
            && validPosition(ra) && validPosition(rb) && validPosition(rc);
    }
    UMA_HD bool validImage(Vec p) const {
        return !periodic || validPosition({dot(ra,p),dot(rb,p),dot(rc,p)});
    }
    UMA_HD Vec shift(int x,int y,int z) const {return float(x)*a+float(y)*b+float(z)*c;}
};
// A value and its derivative wrt the source-minus-target Cartesian vector.
struct Jet {float v; Vec g;};
UMA_HD Jet operator+(Jet a,Jet b){return {a.v+b.v,a.g+b.g};}
UMA_HD Jet operator*(Jet a,Jet b){return {a.v*b.v,a.v*b.g+b.v*a.g};}
UMA_HD Jet operator*(float k,Jet a){return {k*a.v,k*a.g};}

// e3nn real harmonics, polar axis +Y, ordered -l,...,l. P_l^(m) here
// is the ordinary m-th derivative, with the azimuth carried by (z+i*x)^m.
UMA_HD Jet harmonic(int l,int m,Jet x,Jet y,Jet z) {
    int k=m<0?-m:m;
    Jet re{1,{}},im{},p{1,{}},prev{};
    float norm=1;
    for (int j=1;j<=k;j++) {
        Jet next=re*z+(-1.f)*(im*x);
        im=im*z+re*x; re=next;
        norm*=float(2*j-1)/sqrtf(float((l+j)*(l-j+1)));
    }
    for (int j=k+1;j<=l;j++) {
        Jet next=(1.f/(j-k))*(float(2*j-1)*(y*p)+float(-(j+k-1))*prev);
        prev=p; p=next;
    }
    return ((k?1.414213562373095f:1)*norm)*(p*(m<0?im:re));
}
struct Basis {
    Vec samples[25];
    float inverse[25][9];
    // Exact quadrature for fixed degree: at constant latitude, the
    // harmonics are orthogonal Fourier modes at 2*l+1 sample points.
    Basis() {
        for (int l=0;l<=4;l++) {
            int d=2*l+1;
            for (int j=0;j<d;j++) {
                double t=6.283185307179586*j/d, y=0.31, r=sqrt(1-y*y);
                samples[l*l+j]={float(r*sin(t)),float(y),float(r*cos(t))};
            }
            for (int k=0;k<d;k++) {
                float n=0;
                for (int j=0;j<d;j++) {
                    Vec a=samples[l*l+j];
                    float y=harmonic(l,k-l,{a.x,{}},{a.y,{}},{a.z,{}}).v;
                    inverse[l*l+j][k]=y; n+=y*y;
                }
                for (int j=0;j<d;j++) inverse[l*l+j][k]/=n;
            }
        }
    }
};
UMA_HD int blocks(int l){return l==0?0:l==1?1:l==2?10:l==3?35:70;}
UMA_HD int rotationSize(int l){return l==2?35:115;}
UMA_HD int packed(int L,int l,int m) {
    if (!m) return l;
    if (m==1 || m==-1) return L+1+(m<0?L:0)+l-1;
    return 3*L+1+(m<0?L-1:0)+l-2;
}
// Use a nonparallel auxiliary axis. A change of roll is a gauge change
// for the SO(2)-equivariant blocks. Differentiate the *whole* moving frame.
UMA_HD void rotateRow(const Edge& e,int l,int m,const Basis& basis,Jet* out) {
    int row=blocks(l)+(m+(l<2?l:2))*(2*l+1);
    Vec y=e.u, ref=fabsf(y.z)<0.8f ? Vec{0,0,1}:Vec{1,0,0};
    Vec a=cross(y,ref), x=unit(a), z=cross(x,y);
    Jet tmp[9];
    for (int j=0;j<=2*l;j++) {
        Vec v=basis.samples[l*l+j];
        Vec gy=v, gx=(1/sqrtf(dot(a,a)))*cross(ref,v-dot(x,v)*x);
        Vec t=cross(y,v);
        Vec gz=cross(v,x)+(1/sqrtf(dot(a,a)))*cross(ref,t-dot(x,t)*x);
        tmp[j]=harmonic(l,m,{dot(v,x),gx},{dot(v,y),gy},{dot(v,z),gz});
    }
    for (int k=0;k<=2*l;k++) {
        Jet sum{};
        for (int j=0;j<=2*l;j++) sum=sum+basis.inverse[l*l+j][k]*tmp[j];
        sum.g=(1/e.d)*(sum.g-dot(y,sum.g)*y);
        out[row+k]=sum;
    }
}
}
