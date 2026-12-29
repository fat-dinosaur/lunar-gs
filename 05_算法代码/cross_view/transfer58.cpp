// E058. Source O is a rectified stereo pair. S is the camera asking for an estimate.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
namespace {
constexpr double NaN=std::numeric_limits<double>::quiet_NaN();
constexpr double limitLow=64., limitHigh=367.;
inline bool usable(double x){return x>=limitLow && x<=limitHigh;}
struct Moment {
    double a=0,b=0,p=0,q=0,r=0;
    void add(double x,double y){a+=x;b+=y;p+=x*x;q+=y*y;r+=x*y;}
    double result() const {
        double x=p-a*a/49.,y=q-b*b/49.;
        if (!(x>=49*.005*.005 && y>=49*.005*.005)) return NaN;
        return (r-a*b/49.)/std::sqrt(x*y);
    }
};
struct Frame {
    int w,h;
    const float* left;
    const uint8_t* mask;
    double gray(double u,double v) const {
        if (!(u>=0 && u<w-1 && v>=0 && v<h-1)) return NaN;
        int x=int(u),y=int(v);
        int k=y*w+x;
        if (!(mask[k]&mask[k+1]&mask[k+w]&mask[k+w+1])) return NaN;
        double fx=u-x,fy=v-y;
        return (1-fy)*((1-fx)*left[k]+fx*left[k+1])+fy*((1-fx)*left[k+w]+fx*left[k+w+1]);
    }
    double stereo(int x,int y,double d) const {
        const int n=w*h;
        if (!(d>0 && x-d>=3. && x-d<w-4. && x<w-3 && y>=3 && y<h-3)) return NaN;
        int xr=int(x-d);
        double f=x-d-xr;
        Moment m;
        for(int j=-3;j<=3;++j){
            int k=(y+j)*w;
            for(int i=-3;i<=3;++i){
                int l=k+x+i,r=k+xr+i+n;
                if (!(mask[l]&mask[r]&mask[r+1])) return NaN;
                m.add(left[l],left[r]*(1-f)+left[r+1]*f);
            }
        }
        return m.result();
    }
};
struct Face{
    // Donor pixel (x,y) plus tangent coordinates u,v. Destination homogeneous
    // projection A(u,v) = K R K^-1 [x+u,y+v,1] + (K t/fb) d(u,v).
    double p[3],a[3],b[3],d,g,h;
    Face(const double* t,int x,int y,double di,double gu,double gv):d(di),g(gu),h(gv){
        for(int k=0;k<3;++k,t+=4){
            p[k]=t[0]*x+t[1]*y+t[2]+t[3]*d;
            a[k]=t[0]+t[3]*g;
            b[k]=t[1]+t[3]*h;
        }
    }
    template<class Emit> void splat(int w,int height,Emit emit,int64_t* stats) const {
        double minx=1.e20,maxx=-1.e20,miny=1.e20,maxy=-1.e20;
        for(int u : {-1,1}) for(int v : {-1,1}){
            double z=p[2]+a[2]*u+b[2]*v;
            if (!(z>0)) {if(stats) ++stats[0];return;}
            double x=(p[0]+a[0]*u+b[0]*v)/z,y=(p[1]+a[1]*u+b[1]*v)/z;
            minx=std::min(minx,x);maxx=std::max(maxx,x);
            miny=std::min(miny,y);maxy=std::max(maxy,y);
        }
        if(maxx-minx>12. || maxy-miny>12.){if(stats) ++stats[1];return;}
        if(maxx<0. || maxy<0. || minx>w-1. || miny>height-1.)return;
        int x0=std::max(0,int(std::ceil(minx-1.e-9)));
        int x1=std::min(w-1,int(std::floor(maxx+1.e-9)));
        int y0=std::max(0,int(std::ceil(miny-1.e-9)));
        int y1=std::min(height-1,int(std::floor(maxy+1.e-9)));
        for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x){
            const double A=a[0]-x*a[2],B=b[0]-x*b[2],C=a[1]-y*a[2],D=b[1]-y*b[2];
            double det=A*D-B*C;
            if (std::abs(det)<1.e-14) continue;
            double px=x*p[2]-p[0],py=y*p[2]-p[1];
            double u=(D*px-B*py)/det,v=(A*py-C*px)/det;
            double rr=u*u+v*v;
            if(rr>1.+1.e-12) continue;
            double value=(d+g*u+h*v)/(p[2]+a[2]*u+b[2]*v);
            if(usable(value))emit(y*w+x,value,rr);
        }
    }
};
struct Agg {
    double w=0,sum=0,total=0;
    int count=0;
};
}
// W raw, N filtered, P point, Z frontoparallel, G truncated Gaussian, U uniform.
extern "C" API int move58(int h,int w,const double* d,const double* t,const float* photo,
        const uint8_t* valid,double* out,int64_t* stats) {
    if (h<=6 || w<=6 || w>10000 || h>10000 || !d || !t || !photo ||
        !valid || !out || !stats) return 1;
    int n=h*w;
    Frame f={w,h,photo,valid};
    std::fill(stats,stats+7,0);
    std::fill(out,out+6*n,-1.);
    std::vector<uint8_t> kept(n,0);
    std::vector<Agg> blend(n);
    for(int pass=0;pass<2;++pass) for(int y=1;y<h-1;++y)for(int x=1;x<w-1;++x){
        const int i=y*w+x;
        if(!(d[i]>0) || (pass && !kept[i])) continue;
        if(!pass){
            double lo=d[i],hi=d[i];
            bool all=true;
            for(int v=-1;v<=1;++v)for(int u=-1;u<=1;++u){
                double val=d[i+u+v*w];
                if(!(val>0 && std::isfinite(val))) all=false;
                lo=std::min(lo,val);hi=std::max(hi,val);
            }
            if(!all || hi-lo>2.) continue;
            ++stats[0];
            if(f.stereo(x,y,d[i])>=.8){kept[i]=1;++stats[1];}
        }
        double gu=0.,gv=0.;
        for(int r=-1;r<=1;++r){
            gu+=d[i+r*w+1]-d[i+r*w-1];
            gv+=d[i+w+r]-d[i-w+r];
        }
        Face face(t,x,y,d[i],gu/12.,gv/12.);
        if(pass){
            face.splat(w,h,[&](int k,double q,double rho){
                if (q<out[n+k]-1.) return;
                double weight=std::exp(-2.*rho);
                Agg& blendk=blend[k];
                blendk.w+=weight;
                blendk.sum+=q*weight;
                blendk.total+=q;
                ++blendk.count;
            },nullptr);
            continue;
        }
        face.splat(w,h,[&](int k,double value,double){
            out[k]=std::max(out[k],value);
            if(kept[i])out[n+k]=std::max(out[n+k],value);
        },stats+2);
        if(!kept[i])continue;
        if(face.p[2]>0.) {
            double xs=face.p[0]/face.p[2],ys=face.p[1]/face.p[2],q=d[i]/face.p[2];
            if(xs>=-.5 && xs<w-.5 && ys>=-.5 && ys<h-.5 && usable(q)){
                int k=int(ys+.5)*w+int(xs+.5);
                out[2*n+k]=std::max(out[2*n+k],q);
            }
        }
        Face z(t,x,y,d[i],0,0);
        z.splat(w,h,[&](int k,double value,double){
            out[3*n+k]=std::max(out[3*n+k],value);
        },stats+4);
    }
    for(int k=0;k<n;++k) if(blend[k].count){
        const Agg& b=blend[k];
        out[4*n+k]=b.sum/b.w;
        out[5*n+k]=b.total/b.count;
        stats[6]+=b.count;
    }
    return 0;
}
// Inputs are rectified with equal fx = fy, no skew. t maps asking S into donor O.
extern "C" API int score58(int h,int w,int n,const int32_t* addr,const double* disp,
       const double* t,double baseline,const float* a,const float* b,
       const uint8_t* ma,const uint8_t* mb,double* out) {
    if (h<=6 || w<=6 || w>10000 || h>10000 || n<0 || !addr || !disp || !t ||
        !a || !b || !ma || !mb || !out || !(baseline>0.)) return 1;
    Frame l={w,h,a,ma},r={w,h,b,mb};
    for(int i=0;i<n;++i,out+=3) {
        if (addr[i]<0 || addr[i]>=w*h) return 2;
        int x=addr[i]%w,y=addr[i]/w;
        double d=disp[i];
        out[0]=l.stereo(x,y,d);out[1]=out[2]=NaN;
        if (!(d>0))continue;
        Face face(t,x,y,d,0.,0.);
        double step=.004*d/baseline;
        Moment u,v;
        for(int j=-3;j<=3;++j)for(int k=-3;k<=3;++k){
            double dx=k*step,dy=j*step;
            double z=face.p[2]+face.a[2]*dx+face.b[2]*dy;
            double xq=(face.p[0]+face.a[0]*dx+face.b[0]*dy)/z;
            double yq=(face.p[1]+face.a[1]*dx+face.b[1]*dy)/z;
            double pixel=l.gray(x+dx,y+dy);
            u.add(pixel,z>0?r.gray(xq,yq):NaN);
            v.add(pixel,z>0?r.gray(xq,yq+24.):NaN);
        }
        out[1]=u.result();
        out[2]=v.result();
    }
    return 0;
}
