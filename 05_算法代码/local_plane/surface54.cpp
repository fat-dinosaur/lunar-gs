// E054. Include the frozen PC residual and optimizer conventions in one TU.
#include "plane.cpp"
namespace {
constexpr int NF=20;
constexpr int pixels=49;
struct Fit54 {
    Vec p={};
    State state;
    int code=0;
};
Fit54 fit54(const Patch &win) {
    Fit54 out;
    if(win.n<6) {out.code=1;return out;}
    State &st=out.state;
    Vec &p=out.p;
    if(!win.eval(p,st)) {out.code=2;return out;}
    double damp=.02;
    for(int it=0;it<10;++it) {
        const Vec step=win.update(st,damp);
        if(norm(step)<1e-8) break;
        Vec prop=p;
        const double rate=std::min(1.,.6/norm(step));
        for(int j=0;j<3;++j) prop[j]+=rate*step[j];
        const double move=norm(prop);
        if(move>.8) for(double &x:prop) x*=.8/move;
        State trial;
        if(win.eval(prop,trial)&&trial.loss<st.loss) {
            st=trial; p=prop; damp=std::max(1.e-6,.4*damp);
        } else {
            damp=std::min(1.e8,10.*damp);
        }
    }
    return out;
}
void gram(double a[][3], const double v[]) {
    for(int i=0;i<3;++i)
        for(int j=0;j<=i;++j) a[i][j]+=v[i]*v[j];
}
void addvec(double a[], const double r[],double weight) {
    for(int j=0;j<3;++j) a[j]+=weight*r[j];
}
// Conditional differential of one frozen linearized update. Right interpolation
// taps from neighboring rays overlap. Sum their vectors BEFORE taking outer products.
bool influence54(const Patch &p, const Fit54 &fit, double *z) {
    const auto &H=fit.state.h;
    const auto &b=fit.p;
    const double tr=H[0][0]+H[1][1]+H[2][2];
    if(!(tr>1e-12)) return false;
    double r[pixels],left[pixels],j[pixels][3];
    int ix[pixels];
    double frac[pixels],mean=0,mj[3]={},corr[3]={},vr=0;
    const auto &origin=p.s[0];
    for(int i=0;i<p.n;++i) {
        const auto &a=p.s[i];
        const double x=a.base-(b[0]+a.x*b[1]+a.y*b[2]);
        double der;
        sample(a.right,x,1,r[i],der);
        j[i][0]=-der;j[i][1]=-der*a.x;j[i][2]=-der*a.y;
        addvec(mj,j[i],a.w);
        mean+=a.w*r[i];
        left[i]=(a.l-p.mean)/std::sqrt(p.vl);
        const int col=int(std::floor(x))-int(std::floor(origin.base))+7;
        const int row=int(std::lround(a.y*3))+3;
        if(col<0||col>16||row<0||row>6) return false;
        ix[i]=row*20+col;
        frac[i]=x-std::floor(x);
    }
    for(int i=0;i<p.n;++i) {
        r[i]-=mean;
        vr+=p.s[i].w*r[i]*r[i];
        for(int k=0;k<3;++k) corr[k]+=p.s[i].w*r[i]*(j[i][k]-mj[k]);
    }
    if(vr<1e-8) return false;
    // Invert regularized H using the existing three-column solver.
    double inv[3][3]={};
    for(int k=0;k<3;++k) {
        State tmp=fit.state;
        std::fill(tmp.grad,tmp.grad+3,0.);
        tmp.grad[k]=-1;
        Vec v=p.update(tmp,3.e-8);
        for(int i=0;i<3;++i) inv[i][k]=v[i];
    }
    if(tr*(inv[0][0]+inv[1][1]+inv[2][2])>1.e7) return false;
    // Form the influence columns first. Multiplying two inverse matrices
    // around an already formed Gram matrix can give negative variances.
    auto accumulate=[&](const double vec[],double dst[][3]) {
        double projected[3]={};
        for(int j=0;j<3;++j) for(int u=0;u<3;++u) projected[j]+=inv[j][u]*vec[u];
        gram(dst,projected);
    };
    double cov[3][3]={};
    double wj[3]={},wl[3]={},wr[3]={},M[3][3]={},kernel[140][3]={};
    for(int i=0;i<p.n;++i) {
        for(int k=0;k<3;++k)
            j[i][k]=(j[i][k]-mj[k]-r[i]*corr[k]/vr)/std::sqrt(vr);
        r[i]/=std::sqrt(vr);
        addvec(wj,j[i],p.s[i].w);
        addvec(wl,j[i],p.s[i].w*left[i]);
        addvec(wr,j[i],p.s[i].w*r[i]);
    }
    for(int i=0;i<p.n;++i) {
        double l[3],v[3];
        for(int k=0;k<3;++k) {
            l[k]=(j[i][k]-wj[k]-left[i]*wl[k])*p.s[i].w/std::sqrt(p.vl);
            v[k]=(j[i][k]-wj[k]-r[i]*wr[k])*p.s[i].w/std::sqrt(vr);
        }
        accumulate(l,M);
        const double a=frac[i],q=a*a,t=q*a;
        const double taps[]={-.5*a+q-.5*t,1-2.5*q+1.5*t,.5*a+2*q-1.5*t,-.5*q+.5*t};
        for(int k=0;k<4;++k) addvec(kernel[ix[i]+k],v,taps[k]);
    }
    for(auto &row:kernel) accumulate(row,M);
    const double scale=.003*.003+fit.state.loss*vr*p.vl/(vr+p.vl);
    int count=8;
    for(int i=0;i<3;++i) for(int k=i;k<3;++k) {
        cov[i][k]=M[k][i]*scale;
        if(!std::isfinite(cov[i][k])) return false;
        z[count++]=cov[i][k];
    }
    const double xx=cov[1][1]+1e-8,yy=cov[2][2]+1.e-8,xy=cov[1][2];
    const double den=xx*yy-xy*xy;
    if(!(den>0.)||!(H[0][0]>0.)) return false;
    const double T=std::max(0.,(yy*b[1]*b[1]+xx*b[2]*b[2]-2*xy*b[1]*b[2])/den);
    const double shrink=T>2.?1.-2./T:0.;
    const double room=std::max(0.,.8-shrink*(std::abs(b[1])+std::abs(b[2])));
    const double dt=(1.-shrink)*(H[1][0]*b[1]+H[2][0]*b[2])/H[0][0];
    z[6]=shrink;z[7]=std::clamp(b[0]+dt,-room,room);
    z[17]=T;z[18]=scale;z[19]=H[0][0];
    return true;
}

double ess54(const Patch &p) {
    double a=0,b=0;
    for(int i=0;i<p.n;++i) {a+=p.s[i].w;b+=p.s[i].w*p.s[i].w;}
    return a*a/b;
}
double bshape(Patch &p,double val,double neff) {
    double energy[pixels],mean=0,var=0;
    for(int i=0;i<p.n;++i) mean+=p.s[i].l/p.n;
    for(int i=0;i<p.n;++i) {
        const double l=p.s[i].l-mean;
        var+=l*l/p.n;
    }
    for(int i=0;i<p.n;++i) {
        const auto &s=p.s[i];
        const double v=s.l-val;
        energy[i]=.5*((s.x*s.x+s.y*s.y)/.36+v*v/std::max(1e-4,var));
    }
    double lo=0,hi=1;
    auto set=[&](double alpha) {
        for(int i=0;i<p.n;++i) p.s[i].w=std::exp(-alpha*energy[i]);
    };
    set(hi);
    while(ess54(p)>neff && hi<32.) {hi*=2.;set(hi);}
    for(int it=0;it<36;++it) {
        const double x=(lo+hi)*.5;
        set(x);
        if(ess54(p)>neff) lo=x;else hi=x;
    }
    set((lo+hi)*.5);
    return (lo+hi)*.5;
}
void store54(const Patch &p,const Fit54 &f,int k,double scl,double *out) {
    const Vec &b=f.p;
    for(int j=0;j<3;++j) out[j]=b[j];
    out[3]=f.code?4.:f.state.loss;
    out[4]=p.n?ess54(p):0.;
    out[5]=k;out[14]=f.code;out[15]=p.n;out[16]=scl;
    if(f.code||!influence54(p,f,out)) {
        if(!f.code) out[14]=3.;
        out[6]=0.;out[7]=b[0];
        std::fill(out+8,out+14,0.);
        out[8]=out[11]=out[13]=1.e4;
    }
}
} // namespace

// Bank is [5,49] in row-major order. Output [number of active rays, I/A/B, NF].
API int fit_surface54(int h,int w,const double *left,const double *right,const double *init,
                      const uint8_t *lm,const uint8_t *rm,const int32_t *pix,int count,
                      const double *bank,double *result) {
    if(w<4||h<1||count<0) return 1;
    Patch p;
    p.dof=3;p.light=2;p.cubic=1;
    for(int k=0;k<count;++k) {
        const int j=pix[k],uc=j%w,vc=j/w;
        if(j<0||j>=w*h||!lm[j]||!std::isfinite(init[j])||init[j]<=.8) return 2;
        p.n=0;
        for(int y=-3;y<=3;++y) for(int x=-3;x<=3;++x) {
            const int u=uc+x,v=vc+y;
            if(u<0||u>=w||v<0||v>=h||!lm[v*w+u]) continue;
            const double base=u-init[j];
            if(base-.8<1||base+.8>=w-2) continue;
            bool ok=true;
            for(int a=int(std::floor(base-.8))-1;a<=int(std::floor(base+.8))+2;++a)
                if(!rm[v*w+a]) {ok=false;break;}
            if(!ok) continue;
            const double sd=.6*3;
            const double g=std::exp(-.5*(x*x+y*y)/(sd*sd));
            p.s[p.n++]={g,left[v*w+u],base,x/3.,y/3.,right+v*w};
        }
        double *out=result+3*NF*k;
        std::fill(out,out+3*NF,0.);
        p.mean=p.vl=0;
        if(p.n) p.prepare();
        const auto first=fit54(p);
        store54(p,first,0,1.,out);
        std::copy(out,out+NF,out+NF);
        if(p.n!=pixels) {
            std::copy(out,out+NF,out+2*NF);
            continue;
        }
        for(int s=1;s<=4;++s) {
            p.mean=p.vl=0;
            for(int i=0;i<p.n;++i) p.s[i].w=bank[pixels*s+i];
            p.prepare();
            const auto f=fit54(p);
            if(!f.code && (out[NF+14]==1.||out[NF+14]==2.||f.state.loss<out[NF+3]))
                store54(p,f,s,1.,out+NF);
        }
        p.mean=p.vl=0;
        const double beta=bshape(p,left[j],out[4]);
        p.prepare();
        store54(p,fit54(p),5,beta,out+2*NF);
        if(std::abs(out[4]-out[NF+4])>1e-6||std::abs(out[4]-out[2*NF+4])>1e-6)
            return 3;
    }
    return 0;
}
