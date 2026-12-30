// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// FP32 voice operations. No half accumulation in the diffusion loop.
// One subgroup produces 8 time steps x 64 output channels. Activations
// and weights are in rows of K and N, respectively. All lanes participate
// in every broadcast, including partial tiles.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mcpo_voice_matmul(
    global const float* a, global const float* b, global const float* bias,
    global float* out, int M, int N, int K, int act) {
    const int lane = get_sub_group_local_id();
    const int m = get_global_id(1)*8;
    const int n = get_group_id(0)*64 + 4*lane;
    float4 sum[8];
    #pragma unroll
    for (int j=0;j<8;++j) sum[j]=(float4)(0.0f);
    for (int k=0;k<K;k+=16) {
        float av[8];
        #pragma unroll
        for (int j=0;j<8;++j)
            av[j] = a[min(m+j,M-1)*K + k+lane];
        #pragma unroll
        for (int t=0;t<16;++t) {
            float4 w=vload4(0,b+(k+t)*N+min(n,N-4));
            #pragma unroll
            for (int j=0;j<8;++j) {
                float val=sub_group_broadcast(av[j],t);
                sum[j]=fma((float4)val,w,sum[j]);
            }
        }
    }
    if (n>=N) return;
    float4 off = bias ? vload4(0,bias+n) : (float4)(0.0f);
    #pragma unroll
    for (int j=0;j<8;++j) {
        float4 v=sum[j]+off;
        if (act==1) v=v/(1.0f+exp(-v));
        if (act==2) v=0.5f*v*(1.0f+tanh(0.7978845608028654f*v*(1.0f+0.044715f*v*v)));
        if (act==3) v=fmax(v,0.01f*v);
        if (act==4) v=fmax(v,0.1f*v);
        if (act==5) v=select(exp(v)-1.0f,v,v>=0.0f);
        if(m+j<M) vstore4(v,0,out+(m+j)*N+n);
    }
}

// Unaligned projections (source spectrum, pitch and ISTFT head).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mcpo_voice_dot(global const float* a, global const float* b,
        global const float* bias, global float* out, int M, int N, int K) {
    int m=get_group_id(0), n=get_group_id(1), i=get_local_id(0);
    float acc=0;
    for(int k=i;k<K;k+=16) acc=fma(a[m*K+k],b[k*N+n],acc);
    acc=sub_group_reduce_add(acc);
    if(i==0 && m<M) out[m*N+n]=acc+(bias?bias[n]:0.0f);
}

// Per row LayerNorm, optionally followed by time modulation, Mish or
// the sqrt(d_model) scaling used by ESPnet positional embeddings.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mcpo_voice_norm(global const float* x, global float* out,
        global const float* gamma, global const float* beta, global const float* modulation,
        int width, float epsilon, int mode) {
    const int row = get_group_id(0), tid = get_local_id(0);
    const int base = row * width;
    float acc=0;
    for (int j=tid;j<width;j+=64) acc+=x[base+j];
    float mean=work_group_reduce_add(acc)/(float)width;
    acc=0;
    for (int j=tid;j<width;j+=64) {
        float z=x[base+j]-mean;
        acc=fma(z,z,acc);
    }
    const float inv=1.0f/sqrt(work_group_reduce_add(acc)/(float)width+epsilon);
    for(int j=tid;j<width;j+=64) {
        float v=(x[base+j]-mean)*inv;
        if(gamma) v=fma(v,gamma[j],beta[j]);
        if(modulation) v=fma(v,1.0f+modulation[j+width],modulation[j]);
        if(mode==1 && v<=20.0f) v*=tanh(log(1.0f+exp(v)));
        if(mode==2) v*=22.62741699796952f;
        out[base+j]=v;
    }
}

kernel void mcpo_voice_residual(global float* x, global const float* branch,
        global const float* gate, int width, int count) {
    int i=get_global_id(0);
    if(i<count) x[i]=fma(branch[i],gate?gate[i%width]:1.0f,x[i]);
}

// Convert [batch, frames, channels] into rows of [tap, channel].
// Non-null history has exactly 'left' upsampled frames per batch.
kernel void mcpo_voice_unfold(global const float* x, global const float* history,
        global float* out, int input_frames, int frames, int channels, int taps,
        int stride, int dilation, int left, int up, int count) {
    int i=get_global_id(0);
    if(i>=count) return;
    int col=i%channels, t=i/channels, j=t%taps;
    int row=t/taps, batch=row/frames, frame=row%frames;
    int src=frame*stride+j*dilation-left;
    float v=0;
    if(src>=0 && src<input_frames*up) v=x[(batch*input_frames+src/up)*channels+col];
    else if(src<0 && history) v=history[((batch+1)*left+src)*channels+col];
    out[i]=v;
}

// Two distinct cache orders are intentional. The Conformer appends new
// frames. The DiT reference prepends its fresh K/V before trimming. Keep
// the first prefix and last 100 mel positions of that concatenation.
// For DiT that is positional, not chronological: some prompt rows drop
// out. This is the order in t2w_dit and _trim_estimator_cache.
kernel void mcpo_voice_kv_join(global const float* k, global const float* v,
        global const float* cache, global float* full, int frames, int old,
        int capacity, int prepend, int count) {
    int i=get_global_id(0);
    if(i>=count) return;
    int j=i%1024, r=i/1024, b=r/(frames+old);
    int index=r%(frames+old);
    int fresh=prepend?index:index-old;
    int prev=prepend?index-frames:index;
    if(fresh>=0 && fresh<frames) {
        full[i]=(j<512?k:v)[(b*frames+fresh)*512+j%512];
    } else full[i]=cache[(b*capacity+prev)*1024+j];
}

kernel void mcpo_voice_kv_keep(global const float* full, global float* cache,
        int total, int used, int prefix, int capacity, int count) {
    int i=get_global_id(0);
    if(i>=count) return;
    int j=i%1024, r=i/1024, b=r/used, t=r%used;
    int src=t+(t<prefix?0:total-used);
    cache[(b*capacity+t)*1024+j]=full[(b*total+src)*1024+j];
}

// Chunk attention has no intra-chunk causal mask. Relative-position rows
// cover [T + past - 1 ... 1 - T - past]. Espnet's relative shift at
// query i selects row T-1-i+j for key j, even with cached keys.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mcpo_voice_attention(global const float* q, global const float* kv,
        global const float* pos, global const float* u, global const float* v,
        global float* out, int frames, int total) {
    const int qi=get_group_id(0), head=get_group_id(1), b=get_group_id(2);
    const int lid=get_local_id(0), lane=get_sub_group_local_id(), sg=get_sub_group_id();
    const int h=head*64, row=(b*frames+qi)*512+h, off=h+lane*4;
    float4 query=vload4(0,q+row+4*lane);
    float4 qu=query, qv=query;
    if (pos) {
        qu+=vload4(0,u+off);
        qv+=vload4(0,v+off);
    }
    local float scores[512];
    float mx=-INFINITY;
    for (int j=sg;j<total;j+=8) {
        float z=dot(qu,vload4(0,kv+(b*total+j)*1024+off));
        if (pos) z+=dot(qv,vload4(0,pos+(frames-1-qi+j)*512+off));
        float score=sub_group_reduce_add(z)*0.125f;
        if (!lane) scores[j]=score;
        mx=fmax(mx,score);
    }
    mx=work_group_reduce_max(mx);
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum=0;
    for(int j=lid;j<total;j+=128) {
        float e=exp(scores[j]-mx);
        scores[j]=e;
        sum+=e;
    }
    float inv=1.0f/work_group_reduce_add(sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    float4 z=0;
    for (int j=sg;j<total;j+=8) {
        z=fma((float4)(scores[j]*inv),vload4(0,kv+(b*total+j)*1024+512+off),z);
    }
    local float4 partial[128];
    partial[lid]=z;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(sg==0) {
        for(int i=1;i<8;i++) z+=partial[16*i+lane];
        vstore4(z,0,out+row+lane*4);
    }
}

kernel void mcpo_voice_condition(global const float* noise, global const float* mu,
        global const float* spk, global const float* mel, global float* out, int frames) {
    int i=get_global_id(0);
    if(i>=frames*160) return;
    int j=i%80,r=i/80;
    int base=r*320+j;
    out[base]=noise[i%(frames*80)];
    out[base+80]=r<frames?mu[i]:0;
    out[base+160]=r<frames?spk[j]:0;
    out[base+240]=(r<frames && mel)?mel[i]:0;
}

kernel void mcpo_voice_euler(global float* x, global const float* y, float dt, int count) {
    int i=get_global_id(0);
    if(i<count) x[i]+=dt*(1.7f*y[i]-0.7f*y[i+count]);
}

kernel void mcpo_voice_snake(global const float* x, global const float* alpha,
        global float* out, int width, int count) {
    int i=get_global_id(0);
    if(i<count) {
        float a=alpha[i%width];
        float s=sin(a*x[i]);
        out[i]=x[i]+s*s/(a+1.0e-9f);
    }
}

kernel void mcpo_voice_average(global const float* a, global const float* b,
        global const float* c, global float* out, int count, float slope) {
    int i=get_global_id(0);
    if(i<count) {
        float x=(a[i]+b[i]+c[i])/3.0f;
        out[i]=fmax(x,x*slope);
    }
}

// bounded_vocoder._source uses repeat_interleave(hop) after the sine.
// Only the noise varies within each 480-sample frame.
// Same 300 s period as the causal CV3 uniform-noise table, generated
// directly from sample coordinates so splits and resets need no device RNG.
kernel void mcpo_voice_source(global const float* phase, global const float* w,
        global const float* bias, global float* out, int start, int count) {
    int i=get_global_id(0);
    if(i>=count) return;
    int row=(i/480)*10;
    float y=bias[0];
    for(uint h=0;h<9;h++) {
        uint a=((start+i)%7200000)*9+h+38821;
        a^=a>>16;
        a*=0x7feb352du;
        a^=a>>15;
        a*=0x846ca68bu;
        a^=a>>16;
        float noise=(float)(a>>8)*0x1p-24f;
        y=fma(phase[row+h]+phase[row+9]*noise,w[h],y);
    }
    out[i]=tanh(y);
}
