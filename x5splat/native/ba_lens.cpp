// Spherical bundle adjustment kernel: angular residuals, points eliminated, dense camera system. Camera: R (world from camera), C (centre).
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
typedef double D;
static inline void basis(const D*b,D*e){ // 2x3 tangent basis
  D a[3]={0,0,0}; int k=std::fabs(b[0])<.6?0:(std::fabs(b[1])<.6?1:2); a[k]=1; D d=a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  D x=a[0]-d*b[0],y=a[1]-d*b[1],z=a[2]-d*b[2],n=1/std::sqrt(x*x+y*y+z*z); e[0]=x*n;e[1]=y*n;e[2]=z*n;
  e[3]=b[1]*e[2]-b[2]*e[1];e[4]=b[2]*e[0]-b[0]*e[2];e[5]=b[0]*e[1]-b[1]*e[0];}
// Optional: position of the lens that saw each ray, in camera axes (two lens centres of a 360 camera). Same layout as b.
static const D*OFF=nullptr,*BASE=nullptr;
extern "C" void set_offsets(const D*o,const D*b){OFF=o;BASE=b;}
struct Ob{D r[2],Jc[12],Jp[6],w,rho;bool ok;};
static inline Ob eval(const D*R,const D*C,const D*X,const D*b,D sig,D c,bool jac){
  Ob o; D t[3]={X[0]-C[0],X[1]-C[1],X[2]-C[2]},v[3];
  for(int i=0;i<3;i++)v[i]=R[i]*t[0]+R[3+i]*t[1]+R[6+i]*t[2]; // R^T t
  D v0[3]={v[0],v[1],v[2]}; if(OFF){const D*o_=OFF+(b-BASE);for(int i=0;i<3;i++)v[i]-=o_[i];}
  D d=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])+1e-12,u[3]={v[0]/d,v[1]/d,v[2]/d},e[6]; basis(b,e);
  D cs=u[0]*b[0]+u[1]*b[1]+u[2]*b[2]; o.ok=cs>0;
  D a0=e[0]*u[0]+e[1]*u[1]+e[2]*u[2],a1=e[3]*u[0]+e[4]*u[1]+e[5]*u[2];
  if(!o.ok){D n=std::sqrt(a0*a0+a1*a1)+1e-9;D f=(2-n)/n;a0*=f;a1*=f;} // behind: large residual
  o.r[0]=a0/sig;o.r[1]=a1/sig; D s=(o.r[0]*o.r[0]+o.r[1]*o.r[1])/(c*c); o.rho=c*c*std::log1p(s); o.w=1/(1+s); if(!o.ok)o.w=0;
  if(jac){ D P[6]; for(int k=0;k<2;k++){D q=e[3*k]*u[0]+e[3*k+1]*u[1]+e[3*k+2]*u[2];for(int j=0;j<3;j++)P[3*k+j]=(e[3*k+j]-q*u[j])/d/sig;}
    for(int k=0;k<2;k++){const D*p=P+3*k;
      // dv = v x delta
      o.Jc[6*k]=p[1]*v0[2]-p[2]*v0[1];o.Jc[6*k+1]=p[2]*v0[0]-p[0]*v0[2];o.Jc[6*k+2]=p[0]*v0[1]-p[1]*v0[0];
      for(int j=0;j<3;j++){D g=R[3*j]*p[0]+R[3*j+1]*p[1]+R[3*j+2]*p[2];o.Jp[3*k+j]=g;o.Jc[6*k+3+j]=-g;}}}
  return o;}
static bool inv3(const D*A,D*B){D a=A[0],b=A[1],c=A[2],d=A[4],e=A[5],f=A[8];D k=d*f-e*e,l=c*e-b*f,m=b*e-c*d,det=a*k+b*l+c*m;if(!(det>1e-300))return false;D i=1/det;
  B[0]=k*i;B[1]=B[3]=l*i;B[2]=B[6]=m*i;B[4]=(a*f-c*c)*i;B[5]=B[7]=(b*c-a*e)*i;B[8]=(a*d-b*b)*i;return true;}
extern "C" {
double cost(int np,const long*off,const int*cam,const D*b,const D*sg,const D*R,const D*C,const D*X,D c,D*per){D s=0;
#pragma omp parallel for reduction(+:s) schedule(static,256)
  for(int p=0;p<np;p++)for(long k=off[p];k<off[p+1];k++){Ob o=eval(R+9*cam[k],C+3*cam[k],X+3*p,b+3*k,sg[k],c,false);s+=o.rho;if(per)per[k]=std::sqrt(o.r[0]*o.r[0]+o.r[1]*o.r[1]);}
  return s;}
// S (6n x 6n, upper blocks filled), g (6n). lam: LM damping on points.
void build(int n,int np,const long*off,const int*cam,const D*b,const D*sg,const D*R,const D*C,const D*X,D c,D lam,D*S,D*g){
  long N=6L*n; int T=omp_get_max_threads(); std::vector<std::vector<D>> SS(T),GG(T);
#pragma omp parallel
 {int t=omp_get_thread_num(); D*s=S,*h=g; if(t){SS[t].assign(N*N,0);GG[t].assign(N,0);s=SS[t].data();h=GG[t].data();}
  std::vector<Ob> o;std::vector<D> W,Y;
#pragma omp for schedule(dynamic,512)
  for(int p=0;p<np;p++){int m=off[p+1]-off[p];o.resize(m);W.resize(18*m);Y.resize(18*m);D V[9]={0},gp[3]={0};
    for(int a=0;a<m;a++){long k=off[p]+a;o[a]=eval(R+9*cam[k],C+3*cam[k],X+3*p,b+3*k,sg[k],c,true);Ob&q=o[a];
      for(int i=0;i<3;i++){for(int j=0;j<3;j++)V[3*i+j]+=q.w*(q.Jp[i]*q.Jp[j]+q.Jp[3+i]*q.Jp[3+j]);gp[i]+=q.w*(q.Jp[i]*q.r[0]+q.Jp[3+i]*q.r[1]);}
      for(int i=0;i<6;i++)for(int j=0;j<3;j++)W[18*a+3*i+j]=q.w*(q.Jc[i]*q.Jp[j]+q.Jc[6+i]*q.Jp[3+j]);}
    D tr=(V[0]+V[4]+V[8])/3; for(int i=0;i<3;i++)V[4*i]+=lam*V[4*i]+1e-9*tr+1e-18; D Vi[9]; if(!inv3(V,Vi))continue;
    for(int a=0;a<m;a++){Ob&q=o[a];long ci=6L*cam[off[p]+a];
      for(int i=0;i<6;i++){h[ci+i]+=q.w*(q.Jc[i]*q.r[0]+q.Jc[6+i]*q.r[1]);for(int j=0;j<6;j++)s[(ci+i)*N+ci+j]+=q.w*(q.Jc[i]*q.Jc[j]+q.Jc[6+i]*q.Jc[6+j]);}
      for(int i=0;i<6;i++)for(int j=0;j<3;j++){D z=0;for(int l=0;l<3;l++)z+=W[18*a+3*i+l]*Vi[3*l+j];Y[18*a+3*i+j]=z;}
      for(int i=0;i<6;i++)for(int l=0;l<3;l++)h[ci+i]-=Y[18*a+3*i+l]*gp[l];}
    for(int a=0;a<m;a++){long ci=6L*cam[off[p]+a];for(int e=0;e<m;e++){long cj=6L*cam[off[p]+e];if(cj<ci)continue;
      for(int i=0;i<6;i++)for(int j=0;j<6;j++){D z=0;for(int l=0;l<3;l++)z+=Y[18*a+3*i+l]*W[18*e+3*j+l];s[(ci+i)*N+cj+j]-=z;}}}
  }
#pragma omp critical
  if(t){for(long i=0;i<N*N;i++)S[i]+=s[i];for(long i=0;i<N;i++)g[i]+=h[i];}
 }}
void back(int np,const long*off,const int*cam,const D*b,const D*sg,const D*R,const D*C,const D*X,D c,D lam,const D*dc,D*dX){
#pragma omp parallel for schedule(static,256)
  for(int p=0;p<np;p++){D V[9]={0},g[3]={0};for(long k=off[p];k<off[p+1];k++){Ob q=eval(R+9*cam[k],C+3*cam[k],X+3*p,b+3*k,sg[k],c,true);const D*d=dc+6*cam[k];D r[2]={q.r[0],q.r[1]};
      for(int i=0;i<6;i++){r[0]+=q.Jc[i]*d[i];r[1]+=q.Jc[6+i]*d[i];}
      for(int i=0;i<3;i++){for(int j=0;j<3;j++)V[3*i+j]+=q.w*(q.Jp[i]*q.Jp[j]+q.Jp[3+i]*q.Jp[3+j]);g[i]+=q.w*(q.Jp[i]*r[0]+q.Jp[3+i]*r[1]);}}
    D tr=(V[0]+V[4]+V[8])/3;for(int i=0;i<3;i++)V[4*i]+=lam*V[4*i]+1e-9*tr+1e-18;D Vi[9];D*x=dX+3*p;x[0]=x[1]=x[2]=0;if(!inv3(V,Vi))continue;
    for(int i=0;i<3;i++)x[i]=-(Vi[3*i]*g[0]+Vi[3*i+1]*g[1]+Vi[3*i+2]*g[2]);}}
// robust ray intersection; ang: largest angle between rays (deg); err: median residual (rad)
void triangulate(int np,const long*off,const int*cam,const D*b,const D*R,const D*C,D*X,D*ang,D*err){
#pragma omp parallel for schedule(static,256)
  for(int p=0;p<np;p++){int m=off[p+1]-off[p];std::vector<D> d(3*m),w(m,1),e(m);for(int a=0;a<m;a++){long k=off[p]+a;const D*r=R+9*cam[k],*q=b+3*k;for(int i=0;i<3;i++)d[3*a+i]=r[3*i]*q[0]+r[3*i+1]*q[1]+r[3*i+2]*q[2];}
    std::vector<D> cc(3*m);for(int a=0;a<m;a++){long k=off[p]+a;const D*r=R+9*cam[k];for(int i=0;i<3;i++){cc[3*a+i]=C[3*cam[k]+i];if(OFF){const D*o_=OFF+(b+3*k-BASE);cc[3*a+i]+=r[3*i]*o_[0]+r[3*i+1]*o_[1]+r[3*i+2]*o_[2];}}}
    D mx=1;for(int a=0;a<m;a++)for(int z=a+1;z<m;z++){D cs=d[3*a]*d[3*z]+d[3*a+1]*d[3*z+1]+d[3*a+2]*d[3*z+2];mx=std::min(mx,cs);}ang[p]=std::acos(std::max(-1.,std::min(1.,mx)))*57.29577951;
    D*x=X+3*p;err[p]=9;
    for(int it=0;it<6;it++){D A[9]={0},h[3]={0};for(int a=0;a<m;a++){const D*u=&d[3*a],*c=&cc[3*a];for(int i=0;i<3;i++)for(int j=0;j<3;j++){D q=w[a]*((i==j)-u[i]*u[j]);A[3*i+j]+=q;h[i]+=q*c[j];}}
      D tr=1e-12*(A[0]+A[4]+A[8]);for(int i=0;i<3;i++)A[4*i]+=tr;D I[9];if(!inv3(A,I)){err[p]=9;break;}for(int i=0;i<3;i++)x[i]=I[3*i]*h[0]+I[3*i+1]*h[1]+I[3*i+2]*h[2];
      for(int a=0;a<m;a++){const D*u=&d[3*a],*c=&cc[3*a];D v[3]={x[0]-c[0],x[1]-c[1],x[2]-c[2]},n=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])+1e-12,cs=(v[0]*u[0]+v[1]*u[1]+v[2]*u[2])/n;e[a]=std::acos(std::max(-1.,std::min(1.,cs)));w[a]=1/(n*n)/(1+std::pow(e[a]/.006,2));}
      std::vector<D> f(e);std::nth_element(f.begin(),f.begin()+m/2,f.end());err[p]=f[m/2];}
  }}
}
