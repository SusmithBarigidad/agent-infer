#include <cuda_runtime.h>
#include <stddef.h>

extern "C" {

int agent_infer_cuda_stream_begin_capture(void* stream) {
    cudaError_t err = cudaStreamBeginCapture(
        (cudaStream_t)stream,
        cudaStreamCaptureModeThreadLocal
    );
    return (int)err;
}

int agent_infer_cuda_stream_end_capture_instantiate(
    void* stream,
    void** out_graph_exec
) {
    if (!out_graph_exec) return (int)cudaErrorInvalidValue;
    *out_graph_exec = nullptr;
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t)stream, &graph);
    if (err != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        return (err != cudaSuccess) ? (int)err : (int)cudaErrorUnknown;
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        if (exec != nullptr) cudaGraphExecDestroy(exec);
        return (int)err;
    }
    *out_graph_exec = (void*)exec;
    return 0;
}

int agent_infer_cuda_graph_launch(void* graph_exec, void* stream) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)graph_exec, (cudaStream_t)stream);
}

int agent_infer_cuda_graph_destroy(void* graph_exec) {
    if (!graph_exec) return 0;
    return (int)cudaGraphExecDestroy((cudaGraphExec_t)graph_exec);
}

int agent_infer_cuda_memcpy_htod_async(
    void* dst_dev,
    const void* src_host,
    size_t bytes,
    void* stream
) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpyAsync(
        dst_dev,
        src_host,
        bytes,
        cudaMemcpyHostToDevice,
        (cudaStream_t)stream
    );
}

int agent_infer_cuda_memcpy_dtoh_async(
    void* dst_host,
    const void* src_dev,
    size_t bytes,
    void* stream
) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpyAsync(
        dst_host,
        src_dev,
        bytes,
        cudaMemcpyDeviceToHost,
        (cudaStream_t)stream
    );
}

int agent_infer_cuda_stream_synchronize(void* stream) {
    return (int)cudaStreamSynchronize((cudaStream_t)stream);
}

} // extern "C"
