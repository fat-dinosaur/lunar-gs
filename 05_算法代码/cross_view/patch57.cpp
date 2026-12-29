// E057. Perspective plane samples, finite Gaussian quadrature and paired scores.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
namespace {
constexpr double nan0=std::numeric_limits<double>::quiet_NaN();
struct Image {
    const float *p;
    const uint8_t *ok;
    int w,h;
    inline double interp(double x,double y) const {
        if (!(x>=0 && x<w-1. && y>=0 && y<h-1.)) return nan0;
        const int i=int(x),j=int(y),a=i+j*w;
        if (!(ok[a]&ok[a+1]&ok[a+w]&ok[a+w+1])) return nan0;
        double u=x-i,v=y-j;
        return (1-v)*((1-u)*p[a]+u*p[a+1])+v*((1-u)*p[a+w]+u*p[a+w+1]);
    }
};
struct Metric {
    double a,b,d,m;
    explicit Metric(const double* t) {
        a=t[2]*t[2]+t[3]*t[3];
        b=t[2]*t[4]+t[3]*t[5];
        d=t[4]*t[4]+t[5]*t[5];
        const double det=t[2]*t[5]-t[3]*t[4];
        m=0.49*(0.5*(a+d+std::hypot(a-d,2*b)))/(det*det);
    }
};
struct Filter {
    double ix=0,iy=0,jy=0;
    bool good=true;
    explicit Filter(const Metric& x,double c){
        if (c==0.) return;
        if (c<0.) {ix=jy=std::sqrt(3.);return;}
        if (!std::isfinite(c)){good=false;return;}
        // Symmetric PSD square root of c JJ^T - .49 I. Scale by sqrt(3) for GH.
        const double a=x.a*c-.49,b=x.b*c,d=x.d*c-.49;
        double delta=std::hypot(a-d,2*b);
        double hi=.5*(a+d+delta),lo=.5*(a+d-delta);
        if (!(hi<=16. && lo>=-1.e-10)){good=false;return;}
        if (hi<1.e-14) return;
        const double sh=std::sqrt(3.*std::max(0.,hi));
        const double sl=std::sqrt(3.*std::max(0.,lo));
        const double k=delta>1.e-14?(sh-sl)/delta:0.;
        ix=sl+k*(a-lo);iy=k*b;jy=sl+k*(d-lo);
        if (delta<=1.e-14) ix=jy=sh;
    }
    inline double sample(const Image& im,double x,double y) const {
        double v=im.interp(x,y);
        if (ix==0. && iy==0. && jy==0.) return v;
        double p=4*(im.interp(x+ix,y+iy)+im.interp(x-ix,y-iy)+
                    im.interp(x+iy,y+jy)+im.interp(x-iy,y-jy));
        double q=im.interp(x+ix+iy,y+iy+jy)+im.interp(x+ix-iy,y+iy-jy)+
                 im.interp(x-ix+iy,y-iy+jy)+im.interp(x-ix-iy,y-iy-jy);
        return (16*v+p+q)/36.;
    }
};
using Patch=std::array<double,49>;
struct Grid {
    Patch u,v;
    bool project(const double* a) {
        int k=0;
        for(int j=-3;j<=3;++j) for(int i=-3;i<=3;++i,++k) {
            double x=.004*i,y=.004*j;
            const double w=1.+x*a[6]+y*a[7];
            if (!(w>0.)) return false;
            u[k]=a[0]+(x*a[2]+y*a[3])/w;
            v[k]=a[1]+(x*a[4]+y*a[5])/w;
        }
        return true;
    }
    bool read(const Image& im,const Filter& f,Patch& out,double shift) const {
        if (!f.good) return false;
        double s=0.,sq=0.;
        for(int i=0;i<49;++i) {
            double x=f.sample(im,u[i],v[i]+shift);
            if (!std::isfinite(x)) return false;
            out[i]=x;s+=x;sq+=x*x;
        }
        double norm=sq-s*s/49.;
        if (!(norm>=49.*.005*.005)) return false;
        const double a=s/49.,b=1./std::sqrt(norm);
        for(auto& x:out) x=(x-a)*b;
        return true;
    }
};
double corr(const Grid& a,const Grid& b,const Image& src,const Image& dst,
            const Metric& s,const Metric& t,double variance,double shift=0.) {
    Patch p,q;
    if (!(a.read(src,Filter(s,variance),p,0.) && b.read(dst,Filter(t,variance),q,shift)))
        return nan0;
    double z=0.;
    for(int j=0;j<49;++j)z+=p[j]*q[j];
    return z;
}
}
// Each ray has two hypotheses, each with both cameras' plane homographies.
// Output contains D, F, V, I, X, and the single-candidate variance in square meters.
extern "C" API int patch57(int h,int w,int n,const float* src,const float* dst,
        const uint8_t* ms,const uint8_t* md,const double* t,double* out) {
    if (h<=1 || w<=1 || h>20000 || w>20000 || n<0 || !src || !dst || !ms || !md || !t || !out)
        return 1;
    const Image a={src,ms,w,h},b={dst,md,w,h};
    for(int i=0;i<n;++i,t+=32,out+=12) {
        Metric s[2]={Metric(t),Metric(t+16)},d[2]={Metric(t+8),Metric(t+24)};
        double c[2]={std::max(s[0].m,d[0].m),std::max(s[1].m,d[1].m)};
        double joint=std::max(c[0],c[1]);
        for(int j=0;j<2;++j){
            Grid g,k;
            double* p=out+j*6;
            std::fill(p,p+6,nan0);
            if (!g.project(t+j*16) || !k.project(t+j*16+8)) continue;
            p[0]=corr(g,k,a,b,s[j],d[j],0.);
            p[1]=corr(g,k,a,b,s[j],d[j],joint);
            p[2]=joint==c[j]?p[1]:corr(g,k,a,b,s[j],d[j],c[j]);
            p[3]=corr(g,k,a,b,s[j],d[j],-1.);
            p[4]=corr(g,k,a,b,s[j],d[j],0.,24.);
            p[5]=c[j];
        }
    }
    return 0;
}
