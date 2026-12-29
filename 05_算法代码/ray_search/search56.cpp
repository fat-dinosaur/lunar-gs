// E056. A deterministic exhaustive search; no access to depth or calibration labels.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _WIN32
#define LUNAR_EXPORT extern "C" __declspec(dllexport)
#else
#define LUNAR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
using u32=std::uint32_t;
using u8=std::uint8_t;
constexpr u32 UNIT=1u<<20, BAD=UNIT+1024u, NOP=std::numeric_limits<u32>::max();
// A complete 31x31 rectangle sums to at most 961*BAD. Integral-image
// wraparound elsewhere is intentional and exact modulo 2^32.
struct Feature {
    u32 center=0, gt=0, lt=0;
    double gx=0.,gy=0.;
    bool valid=false;
};
u32 counts(u32 x) {
    x -= (x>>1)&0x55555555u;
    x=(x&0x33333333u)+((x>>2)&0x33333333u);
    x=(x+(x>>4))&0x0f0f0f0fu;
    return (x*0x01010101u)>>24;
}
std::vector<Feature> features(int h,int w,const double* p,const u8* ok){
    // The input includes two extra rows above and below.
    std::vector<Feature> v(size_t(h)*w);
    for(int y=0;y<h;y++) for(int x=2;x<w-2;x++){
        auto& f=v[y*w+x];
        int i=(y+2)*w+x;
        if(!ok[i])continue;
        double diff[24],val[24];
        int k=0;
        bool full=true;
        for(int b=-2;b<=2;b++)for(int a=-2;a<=2;a++){
            if(a==0&&b==0)continue;
            int j=i+b*w+a;
            if(!ok[j])full=false;
            diff[k]=p[j]-p[i];
            val[k]=std::abs(diff[k]);
            k++;
        }
        if(!full)continue;
        std::sort(val,val+24);
        const double cut=(val[11]+val[12])*.125;
        for(int j=0;j<24;j++){
            if(diff[j]>0) f.center|=1u<<j;
            if(diff[j]>cut) f.gt|=1u<<j;
            if(diff[j]<-cut) f.lt|=1u<<j;
        }
        double a=.5*(p[i+1]-p[i-1]);
        double b=.5*(p[i+w]-p[i-w]);
        double z=std::sqrt(a*a+b*b+1./(255.*255.));
        f.gx=a/z;
        f.gy=b/z;
        f.valid=true;
    }
    return v;
}
u32 penalty(const Feature& lhs,const Feature& rhs,bool binary){
    if(!lhs.valid||!rhs.valid)return BAD;
    if(binary)return (counts(lhs.center^rhs.center)*1024u+12u)/24u;
    // 1024 * [3/4 * (H1+H2)/48 + 1/8 * (1-dot)].
    const double v=16.*(counts(lhs.gt^rhs.gt)+counts(lhs.lt^rhs.lt))+
        128.*(1.-(lhs.gx*rhs.gx+lhs.gy*rhs.gy));
    return u32(std::clamp(v+.5,0.,1024.));
}
int shift(int a,int y,int x){
    if(a==0)return 0;
    int t=((a<=2?x:y)+4)/8;
    return (a==1||a==3)?t:-t;
}
struct Arm {
    int radius;
    std::vector<u32> best;
    Arm(int side,size_t size) :radius(side),best(size,NOP){}
};
void sweep(int h,int w,int low,int n,int count,const int* ids,int model,
           const std::vector<u32>& volume,Arm& a,Arm& b){
    const int first=shift(model,h-1,w-1);
    const int maxshift=std::max(first,0);
    const int pitch=n+4+std::abs(first);
    const size_t row=size_t(w+1)*pitch;
    // A common index names a plane throughout the strip. An integer
    // disparity d at (x,y) has index d-low+2+maxshift-shift(y,x).
    std::vector<u32> sat(size_t(h+1)*row),running(pitch);
    for(int y=0;y<h;y++){
        std::fill(running.begin(),running.end(),0u);
        for(int x=0;x<w;x++){
            const u32* c=volume.data()+size_t(y*w+x)*(n+4);
            u32* dst=sat.data()+row*(y+1)+size_t(x+1)*pitch;
            const u32* src=dst-row;
            const int l=maxshift-shift(model,y,x);
            for(int i=0;i<l;i++)running[i]+=BAD;
            for(int i=0;i<n+4;i++)running[l+i]+=c[i];
            for(int i=l+n+4;i<pitch;i++)running[i]+=BAD;
            for(int i=0;i<pitch;i++)dst[i]=src[i]+running[i];
        }
    }
    (void)low;
    for(int k=0;k<count;k++){
        const int x=ids[k]%w,y=ids[k]/w;
        const u32* point=volume.data()+size_t(ids[k])*(n+4)+2;
        const int l=maxshift-shift(model,y,x)+2;
        for(Arm* arm : {&a,&b}){
            const int r=arm->radius;
            const int x0=std::max(0,x-r),x1=std::min(w,x+r+1);
            const int y0=std::max(0,y-r),y1=std::min(h,y+r+1);
            const int area=(2*r+1)*(2*r+1);
            const u32 extra=u32(area-(y1-y0)*(x1-x0))*BAD;
            auto vertex=[&](int v,int u){return sat.data()+row*v+size_t(u)*pitch+l;};
            auto s00=vertex(y0,x0),s01=vertex(y0,x1);
            auto s10=vertex(y1,x0),s11=vertex(y1,x1);
            u32* out=arm->best.data()+size_t(k)*n;
            for(int d=0;d<n;d++){
                const u32 value=s00[d]-s01[d]-s10[d]+s11[d]+extra;
                const u32 misses=value>>20;
                if(point[d]<UNIT&&4u*misses<=u32(area)){
                    const u32 packed=8u*(value&(UNIT-1))+u32(model);
                    out[d]=std::min(out[d],packed);
                }
            }
        }
    }
}
// d, slope-code, loss sum, number of tying d, number of eligible d.
int pick(const u32* v,int low,int n,int skip,int* dest){
    int index=-1,tie=0,cnt=0;
    u32 loss=NOP;
    for(int i=0;i<n;i++){
        if((skip>=0&&std::abs(i-skip)<3)||v[i]==NOP)continue;
        cnt++;
        u32 q=v[i]>>3;
        if(q<loss){
            index=i;
            loss=q;
            tie=1;
        }else if(q==loss)tie++;
    }
    dest[0]=(index<0?-1:low+index);
    dest[1]=(index<0?-1:int(v[index]&7u));
    dest[2]=(index<0?-1:int(loss));
    dest[3]=tie;
    dest[4]=cnt;
    return index;
}
void emit(const Arm& a,const Arm& b,int low,int n,int count,int* output){
    for(int k=0;k<count;k++){
        int* p=output+size_t(k)*20;
        auto x=a.best.data()+size_t(k)*n;
        auto y=b.best.data()+size_t(k)*n;
        int j=pick(x,low,n,-1,p);
        pick(y,low,n,j,p+5);
        pick(y,low,n,-1,p+10);
        pick(x,low,n,j,p+15);
    }
}
} // namespace

LUNAR_EXPORT int search56(int h,int w,int low,int high,int count,const int* ids,
                          const double* p,const u8* ok,int kind,int* flat,int* slopes){
    if(h<4||h>128||w<10||w>2560||low<3||high<low||high-low>=400||
       count<1||count>h*w||kind<0||kind>1||!ids||!p||!ok||!flat||!slopes)return 1;
    for(int j=0;j<count;j++)if(ids[j]<0||ids[j]>=h*w)return 2;
    try{
        const int n=high-low+1;
        const size_t step=size_t(h+4)*w;
        const auto left=features(h,w,p,ok);
        const auto right=features(h,w,p+step,ok+step);
        std::vector<u32> volume(size_t(h)*w*(n+4),BAD);
        for(int i=0;i<h*w;i++){
            if(!left[i].valid)continue;
            int x=i%w;
            u32* a=volume.data()+size_t(i)*(n+4);
            int upper=std::min(n+4,x-low+3);
            for(int t=0;t<upper;t++)a[t]=penalty(left[i],right[i-low+2-t],kind!=0);
        }
        Arm small(7,size_t(count)*n),large(15,size_t(count)*n);
        for(int m=0;m<(kind==1?1:5);m++){
            sweep(h,w,low,n,count,ids,m,volume,small,large);
            if(m==0)emit(small,large,low,n,count,flat);
        }
        if(kind==0)emit(small,large,low,n,count,slopes);
        return 0;
    }catch(...){return 9;}
}
