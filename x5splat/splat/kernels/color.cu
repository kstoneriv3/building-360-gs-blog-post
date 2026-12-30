// One lane per (Gaussian, channel). Keep 16 coefficients in registers across views.
// Evaluate the degree-three real SH basis and its spatial derivative as polynomials.
#include <cuda_runtime.h>
#include <cmath>
namespace {
struct Jet {
    float v,x,y,z;
    __device__ Jet(float v=0,float x=0,float y=0,float z=0):v(v),x(x),y(y),z(z){}
};
__device__ __forceinline__ Jet operator+(Jet a,Jet b){
    return {a.v+b.v,a.x+b.x,a.y+b.y,a.z+b.z};
}
__device__ __forceinline__ Jet operator-(Jet a,Jet b){
    return {a.v-b.v,a.x-b.x,a.y-b.y,a.z-b.z};
}
__device__ __forceinline__ Jet operator*(Jet a,Jet b){
    return {a.v*b.v,a.v*b.x+a.x*b.v,a.v*b.y+a.y*b.v,a.v*b.z+a.z*b.v};
}
template<bool backward>
__global__ void run(int n,int b,const float *xyz,const float *camera,
                      const float *dc,const float *rest,float *out,
                      const float *g,float *gx,float *gd,float *gr) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=3*n) return;
    int i=k/3, c=k%3;
    float sh[16], accum[16]={};
    sh[0]=dc[k];
    #pragma unroll
    for(int l=1;l<16;l++) sh[l]=rest[45*i+(l-1)*3+c];
    float dx=0,dy=0,dz=0;
    for(int j=0;j<b;j++){
        int offset=j*n*3+k;
        float weight=backward?g[offset]:1.f;
        if(backward && weight==0.f) continue;
        float u=xyz[3*i]-camera[3*j], v=xyz[3*i+1]-camera[3*j+1], w=xyz[3*i+2]-camera[3*j+2];
        float inv=rsqrtf(fmaxf(1e-20f,u*u+v*v+w*w));
        Jet x(u*inv,1,0,0),y(v*inv,0,1,0),z(w*inv,0,0,1);
        Jet d=x*x-y*y, s=2.f*x*y, t=z*z;
        Jet basis[16]={
            0.2820947918f,-0.4886025119f*y,0.4886025119f*z,-0.4886025119f*x,
            0.5462742153f*s,-1.092548431f*y*z,0.9461746958f*t-0.3153915653f,
            -1.092548431f*x*z,0.5462742153f*d,-0.5900435899f*(y*d+x*s),
            1.445305721f*s*z,y*(0.4570457995f-2.285228997f*t),
            z*(1.865881663f*t-1.119528998f),x*(0.4570457995f-2.285228997f*t),
            1.445305721f*d*z,-0.5900435899f*(x*d-y*s)
        };
        Jet sum;
        #pragma unroll
        for(int l=0;l<16;l++){
            sum=sum+sh[l]*basis[l];
            if(backward) accum[l]+=basis[l].v*weight;
        }
        if(backward){
            float dot=sum.x*x.v+sum.y*y.v+sum.z*z.v;
            dx+=weight*inv*(sum.x-dot*x.v);
            dy+=weight*inv*(sum.y-dot*y.v);
            dz+=weight*inv*(sum.z-dot*z.v);
        } else out[offset]=sum.v;
    }
    if(backward){
        gd[k]=accum[0];
        #pragma unroll
        for(int l=1;l<16;l++) gr[45*i+(l-1)*3+c]=accum[l];
        atomicAdd(gx+3*i,dx);
        atomicAdd(gx+3*i+1,dy);
        atomicAdd(gx+3*i+2,dz);
    }
}
}
extern "C" int batch_color(int n,int b,const float *x,const float *cam,const float *dc,
    const float *rest,float *out,const float *g,float *gx,float *gd,float *gr,cudaStream_t stream){
    int blocks=(3*n+127)/128;
    if(g) run<true><<<blocks,128,0,stream>>>(n,b,x,cam,dc,rest,out,g,gx,gd,gr);
    else run<false><<<blocks,128,0,stream>>>(n,b,x,cam,dc,rest,out,g,gx,gd,gr);
    return cudaGetLastError();
}
