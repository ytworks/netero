// Exercise actual production functors, including the case where an inactive
// atom's residual is signed zero. An unnecessary += 0 changes its sign.
#include "ops.h"
#include <stdexcept>
using namespace netero;
int main() {
    Window window{0,1};
    Edge edge{1,0,{1,0,0},1};
    Jet rotation[35]{};
    rotation[0].v=1;
    int index=0,src[]={0,0,1,1},dst[]={0,1,1,1};
    Vec d{3,2,1};
    window.geometry={rotation,&index,src,dst};
    Batch b{2,1,1,&window,&edge,&d};
    float x[18]={5,7},radial[12]={2,3},out[27]{};
    out[9]=out[18]=-0.f;
    Segments forward{b,{x,2,1,1,0},nullptr,out,6,false};
    for(int i=0;i<3;i++) forward(i,0);
    if (out[0]!=5*envelope(1.f/6) || !std::signbit(out[9]) || !std::signbit(out[18]))
        throw std::runtime_error("forward touched an inactive destination");
    out[0]=0;
    Segments reverse{b,{x,2,2,1,0},radial,out,6,false};
    for(int i=0;i<3;i++) reverse(i,0);
    if (out[0]!=21 || out[9]!=10 || !std::signbit(out[18]))
        throw std::runtime_error("reverse lost one direction or wrote an empty row");
    Vec f[3]{};
    f[2].x=-0.f;
    PairForce pair{b,f};
    for(int i=0;i<3;i++) pair(i,0);
    if(f[0].x!=3 || f[1].x!=-3 || !std::signbit(f[2].x))
        throw std::runtime_error("wrong pair accumulation");
}
