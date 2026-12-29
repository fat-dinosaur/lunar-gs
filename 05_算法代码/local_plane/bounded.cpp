// Reuse the published fixed-support evaluator. Build this translation unit alone.
#include "plane.cpp"
namespace {
void trim_slopes(Vec &p,double cap) {
    double sh=std::abs(p[1])+std::abs(p[2]);
    if(sh>cap) {
        p[1]*=cap/sh;
        p[2]*=cap/sh;
    }
}
void constrain(Vec &p,int rule) {
    if(rule==0) {
        double a=norm(p);
        if(a>.8) for(double &k:p) k*=.8/a;
    } else {
        p[0]=std::clamp(p[0],-.8,.8);
        trim_slopes(p,rule==1?.6:(rule==2?1.4:.8)-std::abs(p[0]));
    }
}
double allow(const Vec &p,int rule) {
    if(rule==0||rule==3) return .8-norm(p);
    if(rule==1) return std::min(.8-std::abs(p[0]),.6-std::abs(p[1])-std::abs(p[2]));
    return std::min(.8-std::abs(p[0]),1.4-norm(p));
}
bool solve52(const Patch &win,const State &init,double neff,int rule,double *z) {
    Vec p={};
    State st=init;
    double damp=.02;
    for(int it=0;it<10;++it) {
        const Vec step=win.update(st,damp);
        if(!std::isfinite(norm(step))) return false;
        if(norm(step)<1.e-8) break;
        Vec prop=p;
        const double rate=std::min(1.,.6/norm(step));
        for(int j=0;j<3;++j) prop[j]+=rate*step[j];
        constrain(prop,rule);
        State trial;
        if(win.eval(prop,trial)&&trial.loss<st.loss) {
            st=trial; p=prop; damp=std::max(1.e-6,.4*damp);
        } else {
            damp=std::min(1.e8,10.*damp);
        }
    }
    if(allow(p,rule)<-1e-10||st.loss>init.loss) return false;
    z[0]=p[0]; z[1]=p[1]; z[2]=p[2]; z[3]=st.loss;
    z[4]=allow(p,rule)<=1e-7; z[5]=0.;
    // Eliminate the two nuisance columns from the unpenalized GN matrix.
    const auto &a=st.h;
    const double det=a[1][1]*a[2][2]-a[2][1]*a[2][1];
    const double tr=a[1][1]+a[2][2];
    if(det>1e-12*tr*tr) {
        const double k=a[0][0]-(a[1][0]*a[1][0]*a[2][2]+a[2][0]*a[2][0]*a[1][1]
                             -2*a[1][0]*a[2][0]*a[2][1])/det;
        z[5]=std::max(0.,k);
        if(k>1.e-10) {
            z[6]=std::sqrt(st.loss/(std::max(1.,neff-5)*k));
            z[7]=1.;
        }
    }
    return true;
}
}
API int fit52(int h,int w,const double *left,const double *right,const double *init,
              const uint8_t *lm,const uint8_t *rm,const int32_t *pix,int size,
              int radius,int which,double *out) {
    if(radius<1||radius>MaxRad||h<1||w<4||size<0||which<0||which>3) return 1;
    const double sd=.6*radius;
    Patch win;
    win.dof=3; win.light=2; win.cubic=1;
    for(int k=0;k<size;++k) {
        const int idx=pix[k],v0=idx/w,u0=idx%w;
        if(idx<0||idx>=h*w||!std::isfinite(init[idx])||init[idx]<=1.4||!lm[idx]) return 2;
        double *z=out+10*k;
        std::fill(z,z+10,0.);
        win.n=0; win.mean=0; win.vl=0;
        for(int y=-radius;y<=radius;++y) {
            const int v=v0+y;
            if(v<0||v>=h) continue;
            for(int x=-radius;x<=radius;++x) {
                const int u=u0+x;
                if(u<0||u>=w||!lm[v*w+u]) continue;
                const double base=u-init[idx];
                if(base-1.4<1||base+1.4>=w-2) continue;
                const int lo=int(std::floor(base-1.4))-1,hi=int(std::floor(base+1.4))+2;
                bool good=true;
                for(int i=lo;i<=hi;++i) if(!rm[v*w+i]) {good=false;break;}
                if(!good) continue;
                win.s[win.n++]={std::exp(-.5*(x*x+y*y)/(sd*sd)),left[v*w+u],base,
                                double(x)/radius,double(y)/radius,right+v*w};
            }
        }
        z[8]=win.n;
        if(win.n<6) continue;
        win.prepare();
        double sum=0.;
        for(int i=0;i<win.n;++i) sum+=win.s[i].w*win.s[i].w;
        const double neff=1./sum;
        State st;
        Vec zero={};
        if(!win.eval(zero,st)) continue;
        z[9]=neff;
        if(!solve52(win,st,neff,which,z)) return 3;
    }
    return 0;
}
