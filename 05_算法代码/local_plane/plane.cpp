// Local disparity fitting. All equations use double. C interface is for plane.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
namespace {
constexpr int MaxRad=9;
constexpr int Count=(2*MaxRad+1)*(2*MaxRad+1);
constexpr int Nout=14;
struct Sample {
    double w, l, base, x, y;
    const double *right;
};
struct State {
    double loss=0, gain=1, offset=0;
    double h[3][3]={},grad[3]={};
};
using Vec=std::array<double,3>;
inline double norm(const Vec &a) {
    return std::abs(a[0])+std::abs(a[1])+std::abs(a[2]);
}
inline void sample(const double *r,double x,int cubic,double &v,double &gx) {
    const int k=int(std::floor(x));
    const double t=x-k;
    r+=k;
    if(!cubic) {
        gx=r[1]-r[0]; v=r[0]+t*gx;
    } else {
        // Keys a=-0.5 (Catmull-Rom) interpolation and its analytic derivative.
        const double b=.5*(r[1]-r[-1]);
        const double c=r[-1]-2.5*r[0]+2*r[1]-.5*r[2];
        const double d=.5*(r[2]-r[-1])+1.5*(r[0]-r[1]);
        v=r[0]+t*(b+t*(c+t*d)); gx=b+t*(2*c+t*3*d);
    }
}
struct Patch {
    Sample s[Count];
    double mean=0,vl=0;
    int n=0,dof=3,light=0,cubic=1;
    void prepare() {
        double z=0;
        for(int i=0;i<n;++i) z+=s[i].w;
        for(int i=0;i<n;++i) {
            s[i].w/=z; mean+=s[i].w*s[i].l;
        }
        for(int i=0;i<n;++i) {
            const double d=s[i].l-mean;
            vl+=s[i].w*d*d;
        }
    }
    bool eval(const Vec &p,State &st) const {
        double y[Count],j[Count][3];
        double m=0,wj[3]={};
        for(int i=0;i<n;++i) {
            const auto &a=s[i];
            double deriv;
            sample(a.right,a.base-(p[0]+a.x*p[1]+a.y*p[2]),cubic,y[i],deriv);
            j[i][0]=-deriv; j[i][1]=-deriv*a.x; j[i][2]=-deriv*a.y;
            m+=a.w*y[i];
            for(int k=0;k<dof;++k) wj[k]+=a.w*j[i][k];
        }
        double vr=0,cross=0,cj[3]={};
        for(int i=0;i<n;++i) {
            const auto &a=s[i];
            const double r=y[i]-m,l=a.l-mean;
            vr+=a.w*r*r; cross+=a.w*r*l;
            for(int k=0;k<dof;++k) cj[k]+=a.w*(light==1?l:r)*(j[i][k]-wj[k]);
        }
        if(vr<1.e-8||vl<1.e-8) return false;
        const double g=cross/vl;
        const double sr=std::sqrt(vr),sl=std::sqrt(vl);
        if(light==1) {
            st.gain=std::clamp(g,.5,2.);
            st.offset=m-st.gain*mean;
        }
        for(int i=0;i<n;++i) {
            const auto &a=s[i];
            double err=y[i]-a.l;
            if(light==1) {
                err=y[i]-st.offset-st.gain*a.l;
                for(int k=0;k<dof;++k) {
                    j[i][k]-=wj[k];
                    if(.5<g&&g<2.) j[i][k]-=(a.l-mean)*cj[k]/vl;
                }
            } else if(light==2) {
                err=(y[i]-m)/sr-(a.l-mean)/sl;
                for(int k=0;k<dof;++k)
                    j[i][k]=(j[i][k]-wj[k]-(y[i]-m)*cj[k]/vr)/sr;
            }
            st.loss+=a.w*err*err;
            for(int k=0;k<dof;++k) {
                st.grad[k]+=a.w*j[i][k]*err;
                for(int l=0;l<=k;++l) st.h[k][l]+=a.w*j[i][k]*j[i][l];
            }
        }
        return std::isfinite(st.loss);
    }
    Vec update(const State &st,double damping) const {
        Vec step={};
        const double mu=1.e-12+damping*(st.h[0][0]+st.h[1][1]+st.h[2][2])/dof;
        double a[3][3]={},y[3]={};
        for(int i=0;i<dof;++i) {
            for(int j=0;j<=i;++j) {
                double sum=st.h[i][j]+(i==j?mu:0.);
                for(int k=0;k<j;++k) sum-=a[i][k]*a[j][k];
                a[i][j]=(i==j?std::sqrt(sum):sum/a[j][j]);
            }
            double v=-st.grad[i];
            for(int k=0;k<i;++k) v-=a[i][k]*y[k];
            y[i]=v/a[i][i];
        }
        for(int i=dof-1;i>=0;--i) {
            double v=y[i];
            for(int k=i+1;k<dof;++k) v-=a[k][i]*step[k];
            step[i]=v/a[i][i];
        }
        return step;
    }
};
} // namespace

API int match_plane(int h,int w,const double *left,const double *right,const double *init,
                    const uint8_t *lm,const uint8_t *rm,const int32_t *pix,int size,
                    int radius,int geom,int light,int cubic,double budget,int steps,double *out) {
    if(radius<1||radius>MaxRad||geom<0||geom>2||light<0||light>2||h<1||w<4||
       budget<=0||budget>10||steps<0||steps>100||size<0) return 1;
    Patch win;
    win.dof=geom==2?1:3;
    win.light=light;win.cubic=cubic;
    const double sd=.6*radius;
    for(int pt=0;pt<size;++pt) {
        const int idx=pix[pt],vv=idx/w,uu=idx%w;
        if(idx<0||idx>=w*h||!std::isfinite(init[idx])||init[idx]<=budget||!lm[idx]) return 2;
        double *z=out+pt*Nout;
        std::fill(z,z+Nout,0.);
        z[0]=init[idx];z[9]=1.;
        win.n=0;win.mean=0;win.vl=0;
        for(int dy=-radius;dy<=radius;++dy) {
            const int v=vv+dy;
            if(v<0||v>=h) continue;
            for(int dx=-radius;dx<=radius;++dx) {
                const int u=uu+dx;
                if(u<0||u>=w) continue;
                const int id=v*w+u;
                if(!lm[id]) continue;
                const double d=geom==0?init[idx]:init[id];
                if(!std::isfinite(d)||d<=budget) continue;
                const double base=u-d;
                if(base-budget<1||base+budget>=w-2) continue;
                // The entire +/- search interval, including cubic halo even for linear.
                const int lo=int(std::floor(base-budget))-1;
                const int hi=int(std::floor(base+budget))+2;
                bool valid=true;
                for(int x=lo;x<=hi;++x) if(!rm[v*w+x]) {valid=false;break;}
                if(!valid) continue;
                win.s[win.n++]={std::exp(-.5*(dx*dx+dy*dy)/(sd*sd)),left[id],base,
                                double(dx)/radius,double(dy)/radius,right+v*w};
            }
        }
        z[3]=win.n;
        if(win.n<6) {z[8]=1.;continue;}
        win.prepare();
        Vec p={};
        State st;
        if(!win.eval(p,st)) {z[8]=2.;continue;}
        z[4]=st.loss;
        double damp=.02;
        for(int it=0;it<steps;++it) {
            const Vec step=win.update(st,damp);
            if(!std::isfinite(norm(step))) return 3;
            if(norm(step)<1e-8) break;
            Vec prop=p;
            const double rate=std::min(1.,.6/norm(step));
            for(int j=0;j<win.dof;++j) prop[j]+=rate*step[j];
            const double move=norm(prop);
            if(move>budget) {
                z[7]+=1;
                for(double &x:prop) x*=budget/move;
            }
            State trial;
            z[11]+=1;
            if(win.eval(prop,trial)&&trial.loss<st.loss) {
                st=trial; p=prop; damp=std::max(1.e-6,.4*damp);z[6]+=1;
            } else {
                damp=std::min(1.e8,10.*damp);
            }
        }
        z[0]+=p[0]; z[1]=p[1]/radius; z[2]=p[2]/radius;
        z[5]=st.loss; z[9]=st.gain; z[10]=st.offset;
        z[12]=norm(p);z[13]=st.h[0][0];
        if(z[12]>budget+1.e-10||!std::isfinite(z[0])||z[5]>z[4]) return 4;
    }
    return 0;
}
