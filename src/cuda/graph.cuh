#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace netero::cuda_native {
inline void check(cudaError_t error) {
    if (error!=cudaSuccess) throw std::runtime_error(std::string("UMA CUDA: ")+cudaGetErrorString(error));
}
struct Stream {
    cudaStream_t stream{};
    Stream() {check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));}
    ~Stream() {cudaStreamDestroy(stream);}
};
struct GraphEvent {
    cudaEvent_t event{};
    GraphEvent() {check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));}
    ~GraphEvent() {cudaEventDestroy(event);}
};
struct Capture {
    cudaGraphExec_t instance{};
    const float *xyz=nullptr,*box=nullptr;
    float *f=nullptr;
    bool recorded=false;
    void reset() {if (instance) cudaGraphExecDestroy(instance); instance=nullptr;}
    ~Capture(){reset();}
    template<class F> void record(cudaStream_t stream,F run) {
        cudaGraph_t graph=nullptr;
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try {run();}
        catch (...) {
            cudaStreamEndCapture(stream,&graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(stream,&graph));
        auto status=cudaGraphInstantiate(&instance,graph,0);
        cudaGraphDestroy(graph);
        check(status);
        recorded=true;
    }
};

// Insert a condition at the current stream frontier. CUDA owns the returned
// body graph. Capture its kernels on a separate stream and resume the parent
// after the conditional node, including when the body ran zero times.
template<class Set,class Body>
void conditional(cudaStream_t parent,cudaStream_t body,cudaGraphConditionalNodeType type,
                 Set set,Body run) {
    cudaStreamCaptureStatus state;
    cudaGraph_t graph=nullptr;
    check(cudaStreamGetCaptureInfo(parent,&state,nullptr,&graph));
    cudaGraphConditionalHandle handle;
    check(cudaGraphConditionalHandleCreate(&handle,graph,0,0));
    set(handle);
    const cudaGraphNode_t* deps=nullptr;
    const cudaGraphEdgeData* edges=nullptr;
    size_t count=0;
    check(cudaStreamGetCaptureInfo(parent,&state,nullptr,&graph,&deps,&edges,&count));
    cudaGraphNodeParams p{};
    p.type=cudaGraphNodeTypeConditional;
    p.conditional.type=type;
    p.conditional.handle=handle;
    p.conditional.size=1;
    cudaGraphNode_t node;
    check(cudaGraphAddNode(&node,graph,deps,edges,count,&p));
    check(cudaStreamUpdateCaptureDependencies(parent,&node,nullptr,1,cudaStreamSetCaptureDependencies));
    cudaGraph_t sub=p.conditional.phGraph_out[0];
    check(cudaStreamBeginCaptureToGraph(body,sub,nullptr,nullptr,0,cudaStreamCaptureModeThreadLocal));
    try {run(handle);}
    catch (...) {cudaStreamEndCapture(body,&sub); throw;}
    check(cudaStreamEndCapture(body,&sub));
}
template<class Set,class Body>
void conditionalSwitch(cudaStream_t parent,cudaStream_t body,unsigned count,Set set,Body run) {
    cudaStreamCaptureStatus state;
    cudaGraph_t graph=nullptr;
    check(cudaStreamGetCaptureInfo(parent,&state,nullptr,&graph));
    cudaGraphConditionalHandle handle;
    check(cudaGraphConditionalHandleCreate(&handle,graph,0,0));
    set(handle);
    const cudaGraphNode_t* deps=nullptr;
    const cudaGraphEdgeData* edges=nullptr;
    size_t depCount=0;
    check(cudaStreamGetCaptureInfo(parent,&state,nullptr,&graph,&deps,&edges,&depCount));
    cudaGraphNodeParams p{};
    p.type=cudaGraphNodeTypeConditional;
    p.conditional.type=cudaGraphCondTypeSwitch;
    p.conditional.handle=handle;
    p.conditional.size=count;
    cudaGraphNode_t node;
    check(cudaGraphAddNode(&node,graph,deps,edges,depCount,&p));
    check(cudaStreamUpdateCaptureDependencies(parent,&node,nullptr,1,cudaStreamSetCaptureDependencies));
    for (unsigned i=0;i<count;++i) {
        cudaGraph_t sub=p.conditional.phGraph_out[i];
        check(cudaStreamBeginCaptureToGraph(body,sub,nullptr,nullptr,0,cudaStreamCaptureModeThreadLocal));
        try {run(i);}
        catch (...) {cudaStreamEndCapture(body,&sub); throw;}
        check(cudaStreamEndCapture(body,&sub));
    }
}
}
