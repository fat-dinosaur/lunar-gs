// R322 原生水平插值、每灯独立正增益与常偏置。单线程，输入按 [灯,行,列]。
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int n=81;
constexpr double floor2=n/(255.*255.);
struct Vec { double a[3]; };
struct Trial { double loss, h[3][3], rhs[3], power, edge, rho; };
struct Lamp {
    double l[n], energy, edge;
    const double *right;
    int stride;
    double anchor;
};

// 左右完整检测，不对空洞补点；anchor 为连续的右眼中心列
bool setup(Lamp &p, int w, int h, int x, int y, double d,
           const double *left, const double *right, const uint8_t *vl, const uint8_t *vr) {
    if (!(d>=0 && d<=w) || x<5 || x+5>=w || y<4 || y+4>=h) return false;
    p.anchor=x-d;
    const int a=static_cast<int>(std::floor(p.anchor));
    if (a-6<0 || a+7>=w) return false;
    p.stride=w;
    p.right=right+y*w;
    double mean=0;
    p.edge=0;
    int k=0;
    for (int v=-4;v<=4;++v) {
        int r=(y+v)*w;
        for (int j=x-5;j<=x+5;++j) if (!vl[r+j]) return false;
        for (int j=a-6;j<=a+7;++j) if (!vr[r+j]) return false;
        for (int i=-4;i<=4;++i) {
            const double *s=left+r+x+i;
            p.l[k++]=*s;
            mean+=*s;
            const double g=.5*(s[1]-s[-1]);
            p.edge+=g*g;
        }
    }
    mean/=n;
    p.energy=0.;
    for (double &u:p.l) {u-=mean; p.energy+=u*u;}
    return p.energy>=floor2;
}

inline double interp(const double* a,double f,double& dx) {
    const double b=.5*(a[1]-a[-1]);
    const double c=a[-1]-2.5*a[0]+2.*a[1]-.5*a[2];
    const double d=.5*(3.*(a[0]-a[1])+a[2]-a[-1]);
    dx=b+f*(2*c+3*d*f);
    return a[0]+f*(b+f*(c+f*d));
}

// G = R' phi，实际对参数的导数是 -G。先去常数，后对单位右向量和左方向投影。
template<bool initial>
bool measure(const Lamp &p, const Vec &z, Trial &out) {
    double rr[n], gradients[n][3], sum[3]={}, mean=0., edge=p.edge;
    int k=0;
    for (int v=-4;v<=4;++v) {
        const double center=p.anchor-z.a[0]-z.a[2]*(v*.25);
        const double *row=p.right+p.stride*v;
        for (int u=-4;u<=4;++u,++k) {
            const double s=center+u-z.a[1]*(u*.25);
            const int j=static_cast<int>(s); // s>=1, setup 已检查极端偏移
            const double f=s-j;
            double g;
            rr[k]=interp(row+j,f,g);
            mean+=rr[k];
            if constexpr(initial) {
                double dummy1, dummy2;
                double b=.5*(interp(row+j+1,f,dummy1)-interp(row+j-1,f,dummy2));
                edge+=b*b;
            }
            gradients[k][0]=g;
            gradients[k][1]=g*(u*.25);
            gradients[k][2]=g*(v*.25);
            for(int i=0;i<3;i++) sum[i]+=gradients[k][i];
        }
    }
    mean/=n;
    double r2=0., lr=0., lg[3]={}, rg[3]={}, gram[3][3]={};
    for (k=0;k<n;++k) {
        const double r=rr[k]-mean;
        r2+=r*r;
        lr+=p.l[k]*r;
        for (int i=0;i<3;++i) {
            const double t=gradients[k][i];
            lg[i]+=p.l[k]*t;
            rg[i]+=r*t;
            for(int j=0;j<=i;++j) gram[i][j]+=t*gradients[k][j];
        }
    }
    const double l2=p.energy;
    if (!(r2>=floor2 && lr>=.5*std::sqrt(l2*r2))) return false;
    out.rho=lr/std::sqrt(l2*r2);
    const double a=lr/l2;
    out.loss=std::max(0.,1.-out.rho*out.rho);
    out.power=r2/(1.+a*a);
    out.edge=edge;
    for(int i=0;i<3;i++) {
        const double b=lg[i]-rg[i]*(lr/r2);
        out.rhs[i]=-a*b/r2; // -J^T e
        for(int j=0;j<=i;j++) {
            double c=lg[j]-rg[j]*(lr/r2);
            out.h[i][j]=out.h[j][i]=(gram[i][j]-sum[i]*sum[j]/n-rg[i]*rg[j]/r2-b*c/l2)/r2;
        }
    }
    return true;
}

bool step(const Trial a[2],const double w[2],Vec &z) {
    double h[3][3],b[3],l[3][3]={},y[3],d[3],trace=0.;
    for(int i=0;i<3;++i) {
        b[i]=w[0]*a[0].rhs[i]+w[1]*a[1].rhs[i];
        for (int j=0;j<3;++j) h[i][j]=w[0]*a[0].h[i][j]+w[1]*a[1].h[i][j];
        trace+=h[i][i];
    }
    for(int i=0;i<3;i++) {
        h[i][i]+=.025*trace+1.e-10;
        for(int j=0;j<=i;j++) {
            double t=h[i][j];
            for(int k=0;k<j;k++) t-=l[i][k]*l[j][k];
            if (i==j) {
                if (!(t>0.)) return false;
                l[i][i]=std::sqrt(t);
            } else l[i][j]=t/l[j][j];
        }
        for(int j=0;j<i;j++) b[i]-=l[i][j]*y[j];
        y[i]=b[i]/l[i][i];
    }
    for(int i=2;i>=0;i--) {
        for(int j=i+1;j<3;j++) y[i]-=l[j][i]*d[j];
        d[i]=y[i]/l[i][i];
        if(!std::isfinite(d[i])) return false;
        z.a[i]+=d[i];
    }
    return true;
}

double solve(const Lamp p[2],int mask,const Trial first[2],int mode,uint8_t &code) {
    Trial a[2]={first[0],first[1]};
    double w[2]={};
    for(int i=0;i<2;i++) if(mask&(1<<i))
        w[i]=mode==0 ? a[i].power : (mode==1 ? 1. : a[i].edge);
    if (w[0]+w[1]==0.) {w[0]=double(mask&1); w[1]=double((mask>>1)&1);}
    const double mass=w[0]+w[1];
    w[0]/=mass; w[1]/=mass;
    Vec z={};
    code=0;
    for(int k=0;k<3;k++) {
        Vec b=z;
        if(!step(a,w,b)) {code|=32; break;}
        const double length=std::abs(b.a[0])+std::abs(b.a[1])+std::abs(b.a[2]);
        if (length>.8) for(double &t:b.a) t*=.8/length;
        Trial other[2]={};
        bool ok=true;
        for(int i=0;i<2;i++) if(mask&(1<<i)) ok &= measure<false>(p[i],b,other[i]);
        if (!ok) {code|=8; break;}
        if (!(w[0]*other[0].loss+w[1]*other[1].loss < w[0]*a[0].loss+w[1]*a[1].loss)) {
            code|=16;
            break;
        }
        z=b; a[0]=other[0]; a[1]=other[1];
        code=uint8_t((k+1)+(length>=.8 ? 4 : 0)); // 末次接受的参数是否在边界
    }
    return z.a[0];
}
}

#define API extern "C" __declspec(dllexport)
API void fit(int w,int h,int y0,int rows,const double *left,const double *right,
             const uint8_t *vl,const uint8_t *vr,const double *d,double *pred,uint8_t *diag) {
    const int nout=w*rows;
    for (int k=0;k<nout;k++) {
        Lamp p[2];
        Trial a[2]={};
        int mask=0;
        if(std::isfinite(d[k])) for(int i=0;i<2;i++) {
            const int b=i*w*h;
            if(setup(p[i],w,h,k%w,k/w+y0,d[k],left+b,right+b,vl+b,vr+b)
               && measure<true>(p[i],Vec{},a[i])) mask|=1<<i;
        }
        diag[k]=uint8_t(mask);
        for(int m=0;m<3;m++) {
            double &out=pred[m*nout+k];
            uint8_t &code=diag[(m+1)*nout+k];
            if(!mask) {out=d[k]; code=0;}
            else if(m>0 && mask!=3) {out=pred[k]; code=diag[nout+k];}
            else out=d[k]+solve(p,mask,a,m,code);
        }
    }
}

// 人工窗差分检查接口。返回初始损失、权、右端和正规矩阵。
API int probe(int w,int h,int x,int y,double d,const double *left,const double *right,
              const uint8_t *ok,const double *z,double *out) {
    Lamp p;
    Trial a={};
    if(std::abs(z[0])+std::abs(z[1])+std::abs(z[2])>.8 ||
       !setup(p,w,h,x,y,d,left,right,ok,ok) ||
       !measure<false>(p,Vec{z[0],z[1],z[2]},a)) return 0;
    out[0]=a.loss; out[1]=a.power; out[2]=a.rho;
    for(int i=0;i<3;i++) {
        out[3+i]=a.rhs[i];
        for(int j=0;j<3;j++) out[6+3*i+j]=a.h[i][j];
    }
    return 1;
}
