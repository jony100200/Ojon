#pragma once
#include <cstdint>
#include <cstddef>

// The Rust codec remains the reference. CUDA retains its FP64 reductions;
// Intel uses paired-FP32 reductions on GPUs without native FP64 and must be audited.
#if defined(OJON_CUDA)
#define PLE_DEVICE __device__
using Acc = double;
PLE_DEVICE inline uint32_t fbits(float f) { return __float_as_uint(f); }
PLE_DEVICE inline float ffrom(uint32_t u) { return __uint_as_float(u); }
PLE_DEVICE inline float round_positive(float f) { return roundf(f); }
#else
#define PLE_DEVICE
// Paired FP32 arithmetic provides near-FP64 precision on GPUs without
// native FP64. Explicit fma captures product rounding error; the ordinary
// projection matvec remains the exact ordered FP32 recurrence.
struct Wide {
    float hi, lo;
    Wide(float x=0.0f):hi(x),lo(0.0f){}
    Wide(float h,float l):hi(h),lo(l){}
    static Wide from_double(double x) {
        float h=static_cast<float>(x);
        return Wide(h,static_cast<float>(x-double(h)));
    }
    explicit operator float() const {return hi+lo;}
    static Wide normalize(float h,float l) {
        float s=h+l;
        return Wide(s,l-(s-h));
    }
    friend Wide operator+(Wide a,Wide b) {
        float s=a.hi+b.hi;
        float v=s-a.hi;
        float e=(a.hi-(s-v))+(b.hi-v);
        e+=a.lo+b.lo;
        return normalize(s,e);
    }
    friend Wide operator-(Wide a,Wide b){return a+Wide(-b.hi,-b.lo);}
    friend Wide operator*(Wide a,Wide b) {
        float p=a.hi*b.hi;
        float e=sycl::fma(a.hi,b.hi,-p);
        e+=a.hi*b.lo+a.lo*b.hi;
        return normalize(p,e);
    }
    friend Wide operator/(Wide a,Wide b) {
        float q=a.hi/b.hi;
        Wide r=a-b*Wide(q);
        return normalize(q,r.hi/b.hi);
    }
    Wide& operator+=(Wide b){*this=*this+b;return *this;}
    friend bool operator<(Wide a,Wide b){return a.hi<b.hi||(a.hi==b.hi&&a.lo<b.lo);}
    friend bool operator>(Wide a,Wide b){return b<a;}
};
#if defined(OJON_INTEL_FP32)
using Acc = float;
#else
using Acc = Wide;
#endif
inline uint32_t fbits(float f) { return sycl::bit_cast<uint32_t>(f); }
inline float ffrom(uint32_t u) { return sycl::bit_cast<float>(u); }
inline float round_positive(float f) { return sycl::round(f); }
#endif

template<class A> struct Tables {
    uint32_t bits[32];
    float centers[32][64][4];
    float metrics[32][16];
    float gram[128][128];
    float residual[4][16][32];
    A norms[4][16];
};
struct RowInput { float x[128]; uint32_t scale; };
struct RowOutput { uint8_t p[25]; };
static_assert(sizeof(RowInput)==516 && sizeof(RowOutput)==25);
static_assert(sizeof(Tables<double>)==109184);

PLE_DEVICE inline float half(uint32_t h) {
    const uint32_t e=(h>>10)&31, m=h&1023;
    if(e==0) return float(m)*0x1p-24f;
    return ffrom(((e+112)<<23)|(m<<13));
}
PLE_DEVICE inline uint32_t scale_bits(float x) {
    uint32_t b=fbits(x);
    int e=int((b>>23)&255)-127+15;
    uint32_t v;
    if(e<=0) {float r=round_positive(x*16777216.0f); v=uint32_t(r>1024?1024:(r<0?0:r));}
    else if(e>=31) v=0x7bff;
    else {v=(uint32_t(e)<<10)+(((b&0x7fffff)+0x1000)>>13); if(v>0x7bff)v=0x7bff;}
    return v?v:1;
}
PLE_DEVICE inline float quad4(const float* d,const float* m) {
    float e=0;
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)e+=d[i]*m[i*4+j]*d[j];
    return e;
}
PLE_DEVICE inline Acc dotg(const float* x,const float* y,const Tables<Acc>& t) {
    Acc a=0;
    for(int i=0;i<128;++i){float z=0;for(int j=0;j<128;++j)z+=t.gram[i][j]*y[j];a+=Acc(x[i])*Acc(z);}
    return a;
}
PLE_DEVICE inline Acc error(const float* x,const float* y,const Tables<Acc>& t) {
    float d[128];for(int i=0;i<128;++i)d[i]=x[i]-y[i];
    Acc e=dotg(d,d,t);return e<Acc(0)?Acc(0):e;
}
PLE_DEVICE inline int pick(const Tables<Acc>& t,int g,const Acc* target) {
    int id=0;Acc best=Acc(3.402823466e38f);
    for(int c=0;c<16;++c){
        Acc dot=0;for(int i=0;i<32;++i)dot+=Acc(t.residual[g][c][i])*target[i];
        Acc score=t.norms[g][c]-Acc(2)*dot;
        if(score<best){id=c;best=score;}
    }
    return id;
}
PLE_DEVICE inline void encode_row(const RowInput& in,const Tables<Acc>& t,RowOutput& out) {
    const float* x=in.x;
    uint32_t scale=in.scale;
    float sf=half(scale),y[128];
    int ids[32];
    for(int j=0;j<32;++j){
        float best=3.402823466e38f;ids[j]=0;
        for(int c=0;c<(1<<t.bits[j]);++c){
            float d[4];for(int k=0;k<4;++k)d[k]=x[j*4+k]/sf-t.centers[j][c][k];
            float e=quad4(d,t.metrics[j]);if(e<best){ids[j]=c;best=e;}
        }
        for(int k=0;k<4;++k)y[j*4+k]=sf*t.centers[j][ids[j]][k];
    }
    for(int pass=0;pass<2;++pass){
        Acc den=dotg(y,y,t);
        if(den>Acc(1e-30)){
            Acc f=dotg(x,y,t)/den;f=f<Acc(.5)?Acc(.5):(f>Acc(1.5)?Acc(1.5):f);
            uint32_t sn=scale_bits(float(Acc(sf)*f));float ns=half(sn),yn[128];
            for(int k=0;k<128;++k)yn[k]=ns*t.centers[k/4][ids[k/4]][k%4];
            if(error(x,yn,t)<error(x,y,t)){scale=sn;sf=ns;for(int k=0;k<128;++k)y[k]=yn[k];}
        }
        float d[128],z[128];
        for(int k=0;k<128;++k)d[k]=x[k]-y[k];
        for(int i=0;i<128;++i){z[i]=0;for(int k=0;k<128;++k)z[i]+=t.gram[i][k]*d[k];}
        for(int j=0;j<32;++j){
            float m[16];for(int a=0;a<4;++a)for(int b=0;b<4;++b)m[a*4+b]=t.gram[j*4+a][j*4+b];
            float best=0,step[4]={};int id=ids[j];
            for(int c=0;c<(1<<t.bits[j]);++c){
                float delta[4],sum=0;
                for(int k=0;k<4;++k){delta[k]=sf*t.centers[j][c][k]-y[j*4+k];sum+=delta[k]*z[j*4+k];}
                float e=quad4(delta,m)-2.0f*sum;
                if(e<best){best=e;id=c;for(int k=0;k<4;++k)step[k]=delta[k];}
            }
            if(id!=ids[j]){
                ids[j]=id;
                for(int k=0;k<4;++k)y[j*4+k]=sf*t.centers[j][id][k];
                for(int k=0;k<128;++k){float sum=0;for(int a=0;a<4;++a)sum+=t.gram[k][j*4+a]*step[a];z[k]-=sum;}
            }
        }
    }
    int rid[4]={};float d[128],v[128]={};
    for(int i=0;i<128;++i)d[i]=(x[i]-y[i])/sf;
    for(int j=0;j<4;++j){
        int off=j*32;Acc target[32];
        for(int i=0;i<32;++i){Acc sum=0;for(int k=0;k<32;++k)sum+=Acc(t.gram[off+i][off+k])*Acc(d[off+k]-v[off+k]);target[i]=sum;}
        rid[j]=pick(t,j,target);for(int i=0;i<32;++i)v[off+i]+=t.residual[j][rid[j]][i];
    }
    for(int pass=0;pass<2;++pass)for(int j=0;j<4;++j){
        int off=j*32;Acc target[32];
        for(int i=0;i<32;++i){
            Acc sum=0,anchor=0;
            for(int k=0;k<128;++k)sum+=Acc(t.gram[off+i][k])*Acc(d[k]-v[k]);
            for(int k=0;k<32;++k)anchor+=Acc(t.gram[off+i][off+k])*Acc(t.residual[j][rid[j]][k]);
            target[i]=sum+anchor;
        }
        int id=pick(t,j,target);
        for(int i=0;i<32;++i)v[off+i]+=t.residual[j][id][i]-t.residual[j][rid[j]][i];
        rid[j]=id;
    }
    float decoded[128];
    for(int i=0;i<128;++i)decoded[i]=y[i]+sf*t.residual[i/32][rid[i/32]][i%32];
    if(error(x,decoded,t)>error(x,y,t))for(int j=0;j<4;++j)rid[j]=0;
    for(int i=0;i<25;++i)out.p[i]=0;
    out.p[0]=uint8_t(scale);out.p[1]=uint8_t(scale>>8);
    int pos=0;
    for(int j=0;j<32;++j){for(uint32_t k=0;k<t.bits[j];++k)out.p[2+(pos+k)/8]|=uint8_t(((ids[j]>>k)&1)<<((pos+k)%8));pos+=t.bits[j];}
    out.p[23]=uint8_t(rid[0]|rid[1]<<4);out.p[24]=uint8_t(rid[2]|rid[3]<<4);
}
