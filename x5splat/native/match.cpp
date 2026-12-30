// Scan of a similarity matrix: geometric gate (optional), best and second best per row, best per column.
#include <cmath>
extern "C" void scan(float*__restrict S,int n,int m,const float*p,const float*q,const float*t,float cosmin,float band,float ps,int gate,int*bj,float*b1,float*b2,int*bi){
  // q: rotated rays, stored as x[m], y[m], z[m]. gate 0: none, 1: parallax only, 2: parallax and epipolar band (band + ps*parallax)
  const float*qx=q,*qy=q+m,*qz=q+2*m; float cb[8192]; for(int j=0;j<m;j++){cb[j]=-2;bi[j]=-1;}
  static thread_local float lq[8192]; if(gate==2)for(int j=0;j<m;j++){float x=t[1]*qz[j]-t[2]*qy[j],y=t[2]*qx[j]-t[0]*qz[j],z=t[0]*qy[j]-t[1]*qx[j];lq[j]=x*x+y*y+z*z;}
  for(int i=0;i<n;i++){float*s=S+(long)i*m;const float*a=p+3*i;
    if(gate){float x=t[1]*a[2]-t[2]*a[1],y=t[2]*a[0]-t[0]*a[2],z=t[0]*a[1]-t[1]*a[0],l=x*x+y*y+z*z;
      if(gate==1){for(int j=0;j<m;j++){float c=a[0]*qx[j]+a[1]*qy[j]+a[2]*qz[j];s[j]=c>cosmin?s[j]:-1.f;}}
      else for(int j=0;j<m;j++){float c=a[0]*qx[j]+a[1]*qy[j]+a[2]*qz[j],e=std::fabs(x*qx[j]+y*qy[j]+z*qz[j]),d=std::sqrt(l+lq[j])+1e-6f,pr=std::sqrt(std::fmax(1-c*c,0.f));s[j]=(c>cosmin)&(e<d*(band+ps*pr))?s[j]:-1.f;}}
    float mx=-2;for(int j=0;j<m;j++)mx=std::fmax(mx,s[j]); int k=0;while(k<m-1&&s[k]!=mx)k++; float keep=s[k];s[k]=-2;float m2=-2;for(int j=0;j<m;j++)m2=std::fmax(m2,s[j]);s[k]=keep;bj[i]=k;b1[i]=mx;b2[i]=m2;
    for(int j=0;j<m;j++){int g=s[j]>cb[j];cb[j]=g?s[j]:cb[j];bi[j]=g?i:bi[j];}}
}
