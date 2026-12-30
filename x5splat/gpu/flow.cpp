// Optical flow by the flow unit of an NVIDIA card, picture pair by picture pair. Symbols of the driver are resolved when Python loads it first.
// Header: github.com/NVIDIA/NVIDIAOpticalFlowSDK. No header of the CUDA toolkit is needed beyond cuda.h.
#include <cuda.h>
#include <nvOpticalFlowCuda.h>
#include <cstdio>
#include <vector>
#define CHECK(e) do{auto rc=(e);if(rc!=0){std::snprintf(message,sizeof message,"%s: error %d",#e,int(rc));return 1;}}while(0)
static char message[512];
extern "C" const char*flow_error(){return message;}
extern "C" int flow_pairs(unsigned w,unsigned h,unsigned count,const unsigned char*a,const unsigned char*b,short*out,unsigned step,unsigned x0,unsigned x1){
    static CUcontext context=nullptr;static NV_OF_CUDA_API_FUNCTION_LIST api{};static NvOFHandle handle{};static NvOFGPUBufferHandle gpu[3]{};
    if(!context){
        CUdevice device;CHECK(cuInit(0));CHECK(cuDeviceGet(&device,0));CHECK(cuCtxCreate(&context,CU_CTX_SCHED_BLOCKING_SYNC,device));
        CHECK(NvOFAPICreateInstanceCuda(NV_OF_API_VERSION,&api));CHECK(api.nvCreateOpticalFlowCuda(context,&handle));
        NV_OF_INIT_PARAMS p{};p.width=w;p.height=h;p.outGridSize=static_cast<NV_OF_OUTPUT_VECTOR_GRID_SIZE>(1);p.mode=NV_OF_MODE_OPTICALFLOW;p.perfLevel=NV_OF_PERF_LEVEL_SLOW;CHECK(api.nvOFInit(handle,&p));
        NV_OF_BUFFER_DESCRIPTOR src{w,h,NV_OF_BUFFER_USAGE_INPUT,NV_OF_BUFFER_FORMAT_GRAYSCALE8},dst{w,h,NV_OF_BUFFER_USAGE_OUTPUT,NV_OF_BUFFER_FORMAT_SHORT2};
        for(int i=0;i<3;i++)CHECK(api.nvOFCreateGPUBufferCuda(handle,i==2?&dst:&src,NV_OF_CUDA_BUFFER_TYPE_CUARRAY,&gpu[i]));
    }
    std::vector<NV_OF_FLOW_VECTOR> v(size_t(w)*h);
    NV_OF_EXECUTE_INPUT_PARAMS in{};NV_OF_EXECUTE_OUTPUT_PARAMS o{};in.inputFrame=gpu[0];in.referenceFrame=gpu[1];in.disableTemporalHints=NV_OF_TRUE;o.outputBuffer=gpu[2];
    for(unsigned i=0;i<count;i++){
        for(int j=0;j<2;j++){CUDA_MEMCPY2D c{};c.srcMemoryType=CU_MEMORYTYPE_HOST;c.dstMemoryType=CU_MEMORYTYPE_ARRAY;c.srcPitch=c.WidthInBytes=w;c.Height=h;c.srcHost=(j?b:a)+size_t(i)*w*h;c.dstArray=api.nvOFGPUBufferGetCUarray(gpu[j]);CHECK(cuMemcpy2D(&c));}
        CHECK(api.nvOFExecute(handle,&in,&o));
        CUDA_MEMCPY2D c{};c.srcMemoryType=CU_MEMORYTYPE_ARRAY;c.dstMemoryType=CU_MEMORYTYPE_HOST;c.dstPitch=c.WidthInBytes=w*4;c.Height=h;c.dstHost=v.data();c.srcArray=api.nvOFGPUBufferGetCUarray(gpu[2]);CHECK(cuMemcpy2D(&c));CHECK(cuCtxSynchronize());
        for(unsigned y=step/2;y<h;y+=step)for(unsigned x=x0+step/2;x<x1;x+=step){*out++=v[y*w+x].flowx;*out++=v[y*w+x].flowy;}
    }
    return 0;
}
