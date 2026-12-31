//! CUDA C for the Gated DeltaNet mixer, compiled once per process with NVRTC.
//!
//! The FP32 recurrence follows [`crate::gated_delta`]. Buffers are row-major
//! `[rows, width]`. The chunk kernels index blocks by sequence, head and chunk.
//!
//! Backward kernels write plain (unnegated) gradients; the ones that reduce
//! over rows (`grad_taps`, `grad_bias`, `grad_scale`, `grad_weight`) add into
//! their destination.

#![cfg_attr(not(test), allow(dead_code))]

use crate::cuda_flash::compile_for;
use crate::cuda_training::cuda_err;
use crate::network::NetworkError;
use cudarc::driver::{CudaContext, CudaFunction};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const KERNELS: &str = r#"
__device__ __forceinline__ float gdn_sigmoid(float x){return 1.f/(1.f+expf(-x));}
__device__ __forceinline__ float gdn_dsilu(float x){float s=gdn_sigmoid(x);return s*(1.f+x*(1.f-s));}

// conv[row,c] = sum_j taps[c,j] pre[row-j,c] inside the row's sequence;
// act = SiLU(conv). taps is [ch, ntaps], column j reads j rows back.
extern "C" __global__ void gdn_conv_silu(float*conv,float*act,const float*pre,const float*taps,
    int rows,int ch,int ntaps,int seq_len){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*ch)return;
  int row=i/ch,c=i%ch,pos=row%seq_len;float s=0.f;
  for(int j=0;j<ntaps&&j<=pos;j++)s+=taps[c*ntaps+j]*pre[(size_t)(row-j)*ch+c];
  conv[i]=s;act[i]=s*gdn_sigmoid(s);
}

// grad_pre[row,c] = sum_j taps[c,j] grad_conv[row+j,c], grad_conv = grad_act SiLU'(conv).
extern "C" __global__ void gdn_conv_silu_backward(float*grad_pre,const float*grad_act,const float*conv,
    const float*taps,int rows,int ch,int ntaps,int seq_len){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*ch)return;
  int row=i/ch,c=i%ch,left=seq_len-1-row%seq_len;float s=0.f;
  for(int j=0;j<ntaps&&j<=left;j++){size_t r=(size_t)(row+j)*ch+c;s+=taps[c*ntaps+j]*grad_act[r]*gdn_dsilu(conv[r]);}
  grad_pre[i]=s;
}

// grad_taps[c,j] += sum_row pre[row-j,c] grad_conv[row,c].
// A warp reads consecutive channels. Each of eight warps covers a disjoint
// row stripe, reusing one SiLU derivative for all four taps. One block owns
// each channel, including the final add into the existing gradient.
extern "C" __global__ void gdn_conv_taps4(float*grad_taps,const float*grad_act,const float*conv,
    const float*pre,int rows,int ch,int ntaps,int seq_len){
  __shared__ float part[8][4][32];
  int lane=threadIdx.x&31,warp=threadIdx.x>>5,c=blockIdx.x*32+lane;
  float s[4]={0.f,0.f,0.f,0.f};
  if(c<ch)for(int row=warp;row<rows;row+=8){
    size_t r=(size_t)row*ch+c;
    float g=grad_act[r],ds=gdn_dsilu(conv[r]);
    int pos=row%seq_len;
    #pragma unroll
    for(int j=0;j<4;j++)if(j<=pos)s[j]+=pre[r-(size_t)j*ch]*g*ds;
  }
  #pragma unroll
  for(int j=0;j<4;j++)part[warp][j][lane]=s[j];
  __syncthreads();
  if(warp<4&&c<ch){
    float x=0.f;
    #pragma unroll
    for(int i=0;i<8;i++)x+=part[i][warp][lane];
    grad_taps[c*ntaps+warp]+=x;
  }
}

// Generic tap count and short sequences.
extern "C" __global__ void gdn_conv_taps_backward(float*grad_taps,const float*grad_act,const float*conv,
    const float*pre,int rows,int ch,int ntaps,int seq_len){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ch*ntaps)return;
  int c=i/ntaps,j=i%ntaps;float s=0.f;
  for(int row=0;row<rows;row++)if(row%seq_len>=j){size_t r=(size_t)row*ch+c;
    s+=pre[r-(size_t)j*ch]*grad_act[r]*gdn_dsilu(conv[r]);}
  grad_taps[i]+=s;
}

// The convolution over each sequence's valid rows alone, for a batch whose
// invalid rows sit between valid ones (a depth-routed loop pass): src[row,j]
// is the row j valid rows back from `row` in its sequence, the row itself at
// j=0, or -1 past the start and for an invalid row. A sequence is `len` rows,
// the first `keep` of them a carried history that is always valid; `valid`
// covers the other rows.
extern "C" __global__ void gdn_conv_sources(int*src,const int*valid,int seqs,int len,int keep,int ntaps){
  int s=blockIdx.x*blockDim.x+threadIdx.x;if(s>=seqs)return;
  int prev[16];int count=0;
  for(int p=0;p<len;p++){int row=s*len+p;int*out=src+(size_t)row*ntaps;
    if(p>=keep&&!valid[s*(len-keep)+p-keep]){for(int j=0;j<ntaps;j++)out[j]=-1;continue;}
    for(int j=count<ntaps?count:ntaps-1;j>0;j--)prev[j]=prev[j-1];
    prev[0]=row;if(count<ntaps)count++;
    for(int j=0;j<ntaps;j++)out[j]=j<count?prev[j]:-1;}
}
extern "C" __global__ void gdn_conv_silu_indexed(float*conv,float*act,const float*pre,const float*taps,
    const int*src,int rows,int ch,int ntaps){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*ch)return;
  int row=i/ch,c=i%ch;const int*from=src+(size_t)row*ntaps;float s=0.f;
  for(int j=0;j<ntaps&&from[j]>=0;j++)s+=taps[c*ntaps+j]*pre[(size_t)from[j]*ch+c];
  conv[i]=s;act[i]=s*gdn_sigmoid(s);
}
// grad_pre must come in zeroed: each row adds into the rows it read. The adds
// are atomic, so grad_pre (and what flows from it) is not bitwise repeatable run to run.
extern "C" __global__ void gdn_conv_silu_backward_indexed(float*grad_pre,const float*grad_act,
    const float*conv,const float*taps,const int*src,int rows,int ch,int ntaps){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*ch)return;
  int row=i/ch,c=i%ch;const int*from=src+(size_t)row*ntaps;float g=grad_act[i]*gdn_dsilu(conv[i]);
  for(int j=0;j<ntaps&&from[j]>=0;j++)atomicAdd(&grad_pre[(size_t)from[j]*ch+c],taps[c*ntaps+j]*g);
}
extern "C" __global__ void gdn_conv_taps_backward_indexed(float*grad_taps,const float*grad_act,
    const float*conv,const float*pre,const int*src,int rows,int ch,int ntaps){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ch*ntaps)return;
  int c=i/ntaps,j=i%ntaps;float s=0.f;
  for(int row=0;row<rows;row++){int f=src[(size_t)row*ntaps+j];if(f<0)continue;size_t r=(size_t)row*ch+c;
    s+=pre[(size_t)f*ch+c]*grad_act[r]*gdn_dsilu(conv[r]);}
  grad_taps[i]+=s;
}

// Decode convolution over `positions` new rows of `seqs` sequences,
// position-major (row = p*seqs + s), one thread per (sequence, channel)
// walking its positions. tail is [seqs, ntaps-1, ch], oldest row first: the
// pre-conv rows before this call. A padding row outputs zero and leaves the
// tail alone, so a left-padded sequence convolves as if it began later.
extern "C" __global__ void gdn_decode_conv(float*act,float*tail,const float*pre,const float*taps,
    const int*valid,int positions,int seqs,int ch,int ntaps){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=seqs*ch)return;
  int s=i/ch,c=i%ch,keep=ntaps-1;float*t=tail+(size_t)s*keep*ch+c;
  for(int p=0;p<positions;p++){size_t r=((size_t)p*seqs+s)*ch+c;
    if(!valid[p*seqs+s]){act[r]=0.f;continue;}
    float x=pre[r],y=taps[c*ntaps]*x;
    for(int j=1;j<ntaps;j++)y+=taps[c*ntaps+j]*t[(size_t)(keep-j)*ch];
    for(int j=0;j+1<keep;j++)t[(size_t)j*ch]=t[(size_t)(j+1)*ch];
    if(keep>0)t[(size_t)(keep-1)*ch]=x;
    act[r]=y*gdn_sigmoid(y);}
}

// The recurrence one token at a time: block per (sequence, head), thread per
// state row j, walking the positions. S_j = alpha S_j, S_j += beta (v_j -
// S_j.k) k, o_j = S_j.q. state is [seqs, heads, dv, dk]; q, k packed
// [rows, heads*dk]; v at column v_offset of act rows act_stride wide.
extern "C" __global__ void gdn_decode_step(float*o,float*state,const float*q,const float*k,
    const float*act,const float*beta,const float*log_alpha,const int*valid,
    int positions,int seqs,int heads,int dk,int dv,int act_stride,int v_offset){
  int s=blockIdx.x/heads,h=blockIdx.x%heads;
  for(int j=threadIdx.x;j<dv;j+=blockDim.x){
    float*S=state+(((size_t)s*heads+h)*dv+j)*dk;
    for(int p=0;p<positions;p++){int row=p*seqs+s;float*out=o+((size_t)row*heads+h)*dv+j;
      if(!valid[row]){*out=0.f;continue;}
      const float*kk=k+((size_t)row*heads+h)*dk,*qq=q+((size_t)row*heads+h)*dk;
      float a=expf(log_alpha[row*heads+h]),b=beta[row*heads+h],recalled=0.f;
      for(int c=0;c<dk;c++){S[c]*=a;recalled+=S[c]*kk[c];}
      float delta=b*(act[(size_t)row*act_stride+v_offset+h*dv+j]-recalled),y=0.f;
      for(int c=0;c<dk;c++){S[c]+=delta*kk[c];y+=S[c]*qq[c];}
      *out=y;}
  }
}

__device__ float gdn_warp_sum(float x){
  for(int o=16;o>0;o>>=1)x+=__shfl_xor_sync(0xffffffffu,x,o);return x;}
// One warp per (row, head) in the kernels below: i the (row, head), lane its
// column offset. A warp leaves together, so the shuffles see every lane.
#define GDN_WARP int i=(int)(((size_t)blockIdx.x*blockDim.x+threadIdx.x)>>5),lane=threadIdx.x&31

// out[row, h d..] = x / max(|x|, 1e-6), x = in[row*in_stride + offset + h d ..].
extern "C" __global__ void gdn_l2norm(float*out,float*norms,const float*in,int rows,int heads,int d,
    int in_stride,int offset){
  GDN_WARP;if(i>=rows*heads)return;
  int row=i/heads,h=i%heads;const float*x=in+(size_t)row*in_stride+offset+h*d;float*y=out+(size_t)i*d;
  float s=0.f;for(int c=lane;c<d;c+=32)s+=x[c]*x[c];s=gdn_warp_sum(s);
  float n=fmaxf(sqrtf(s),1e-6f);if(lane==0)norms[i]=n;for(int c=lane;c<d;c+=32)y[c]=x[c]/n;
}

// grad_in (strided as gdn_l2norm's input) = (g - y (g.y)) / n, the projection
// dropped where the floor held.
extern "C" __global__ void gdn_l2norm_backward(float*grad_in,const float*out,const float*norms,
    const float*grad_out,int rows,int heads,int d,int in_stride,int offset){
  GDN_WARP;if(i>=rows*heads)return;
  int row=i/heads,h=i%heads;const float*y=out+(size_t)i*d,*g=grad_out+(size_t)i*d;
  float*gi=grad_in+(size_t)row*in_stride+offset+h*d;float n=norms[i],along=0.f;
  if(n>1e-6f){for(int c=lane;c<d;c+=32)along+=g[c]*y[c];along=gdn_warp_sum(along);}
  for(int c=lane;c<d;c+=32)gi[c]=(g[c]-y[c]*along)/n;
}

// beta = sigmoid(write_logit); decay_logit = decay_raw + bias;
// log_alpha = -exp(scale) softplus(decay_logit). Padding rows get beta = 0,
// log_alpha = 0, so the state passes through them. All [rows, heads].
extern "C" __global__ void gdn_gates(float*beta,float*log_alpha,float*decay_logit,const float*write_logit,
    const float*decay_raw,const float*bias,const float*scale,const int*valid,int rows,int heads){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*heads)return;
  int row=i/heads,h=i%heads;float z=decay_raw[i]+bias[h];decay_logit[i]=z;
  float sp=z>20.f?z:log1pf(expf(z));
  if(valid[row]){beta[i]=gdn_sigmoid(write_logit[i]);log_alpha[i]=-expf(scale[h])*sp;}
  else{beta[i]=0.f;log_alpha[i]=0.f;}
}

extern "C" __global__ void gdn_gates_backward(float*grad_write_logit,float*grad_decay_raw,float*grad_bias,
    float*grad_scale,const float*grad_beta,const float*grad_log_alpha,const float*beta,const float*log_alpha,
    const float*decay_logit,const float*scale,const int*valid,int rows,int heads){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*heads)return;
  int row=i/heads,h=i%heads;
  if(!valid[row]){grad_write_logit[i]=0.f;grad_decay_raw[i]=0.f;return;}
  float b=beta[i],g=grad_log_alpha[i];grad_write_logit[i]=grad_beta[i]*b*(1.f-b);
  float gd=-g*expf(scale[h])*gdn_sigmoid(decay_logit[i]);grad_decay_raw[i]=gd;
  atomicAdd(&grad_scale[h],g*log_alpha[i]);atomicAdd(&grad_bias[h],gd);
}

// Per (row, head) of d values: normed = RMSNorm(o; weight), gate = sigmoid(gate_logit),
// gated = normed gate. inv_rms is [rows, heads].
extern "C" __global__ void gdn_out_norm_gate(float*gated,float*normed,float*gate,float*inv_rms,const float*o,
    const float*weight,const float*gate_logit,int rows,int heads,int d,float eps){
  GDN_WARP;if(i>=rows*heads)return;
  size_t base=(size_t)i*d;float s=0.f;for(int c=lane;c<d;c+=32)s+=o[base+c]*o[base+c];s=gdn_warp_sum(s);
  float r=1.f/sqrtf(s/(float)d+eps);if(lane==0)inv_rms[i]=r;
  for(int c=lane;c<d;c+=32){float n=o[base+c]*r*weight[c],g=gdn_sigmoid(gate_logit[base+c]);
    normed[base+c]=n;gate[base+c]=g;gated[base+c]=n*g;}
}

// The warps stride over the (row, head)s; grad_weight is summed per block in
// shared memory (d floats), then added once per block.
extern "C" __global__ void gdn_out_norm_gate_backward(float*grad_o,float*grad_gate_logit,float*grad_weight,
    const float*grad_gated,const float*o,const float*weight,const float*gate,const float*normed,
    const float*inv_rms,int rows,int heads,int d){
  extern __shared__ float gw[];
  for(int c=threadIdx.x;c<d;c+=blockDim.x)gw[c]=0.f;
  __syncthreads();
  int lane=threadIdx.x&31,warps=(int)(((size_t)gridDim.x*blockDim.x)>>5);
  for(int i=(int)(((size_t)blockIdx.x*blockDim.x+threadIdx.x)>>5);i<rows*heads;i+=warps){
    size_t base=(size_t)i*d;float r=inv_rms[i],proj=0.f;
    for(int c=lane;c<d;c+=32){size_t x=base+c;float g=gate[x],gn=grad_gated[x]*g;
      grad_gate_logit[x]=grad_gated[x]*normed[x]*g*(1.f-g);proj+=gn*weight[c]*o[x];}
    float shared=gdn_warp_sum(proj)*r*r*r/(float)d;
    for(int c=lane;c<d;c+=32){size_t x=base+c;float gn=grad_gated[x]*gate[x];
      grad_o[x]=gn*weight[c]*r-o[x]*shared;atomicAdd(&gw[c],gn*o[x]*r);}
  }
  __syncthreads();
  for(int c=threadIdx.x;c<d;c+=blockDim.x)atomicAdd(&grad_weight[c],gw[c]);
}

// One block per (sequence, head, chunk), block b = (seq*heads + h)*chunks + chunk.
// q, k are [rows, heads*dk]; v has row stride ldv; beta, log_alpha [rows, heads].
// Writes, per block, C-row tiles zero past the chunk's last row:
//   cum [C]      running sum of log alpha (held constant past the end)
//   m   [C, C]   lower(Q K^T * Gamma), diagonal included. For C=64
//                the unused strict upper triangle stores transpose(T).
//   u   [C, dv]  L^-1 diag(beta) V
//   w   [C, dk]  L^-1 diag(beta gamma) K,   L = I + diag(beta) strict_lower(K K^T * Gamma)
// Shared memory: N (C*C) then cum, beta (C each).
// out(r, n, sum_k A(r, k) B(k, n)) for r < rows, n < cols: each warp takes
// 16 x 8 output tiles. 3xTF32 tensor cores with FP32 accumulation from sm_80,
// plain FP32 below. A and B are accessors, so the operands can be masked,
// scaled or two matrices side by side along k; the mapping of outputs to
// threads depends only on (rows, cols), so two calls with the same shape can
// update the same output without a barrier.
__device__ __forceinline__ void gdn_mma(float*c,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){
#if __CUDA_ARCH__>=800
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
    :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#endif
}
template<class FA,class FB,class FO>
__device__ __forceinline__ void gdn_mm(int rows,int cols,int K,FA A,FB B,FO out){
  int lane=threadIdx.x&31,warp=threadIdx.x>>5,warps=blockDim.x>>5;
  int tc=(cols+7)>>3,tiles=((rows+15)>>4)*tc,g=lane>>2,q=lane&3;
  for(int tile=warp;tile<tiles;tile+=warps){
    int r0=(tile/tc)<<4,n0=(tile%tc)<<3;
    float c[4]={0.f,0.f,0.f,0.f};
#if __CUDA_ARCH__>=800
    int ra=r0+g,rb=ra+8,nb=n0+g;bool va=ra<rows,vb=rb<rows,vn=nb<cols;
    for(int k0=0;k0<K;k0+=8){int ka=k0+q,kb=ka+4;bool ok=ka<K,ok2=kb<K;
      float a0=va&&ok?A(ra,ka):0.f,a1=vb&&ok?A(rb,ka):0.f,a2=va&&ok2?A(ra,kb):0.f,a3=vb&&ok2?A(rb,kb):0.f;
      float b0=vn&&ok?B(ka,nb):0.f,b1=vn&&ok2?B(kb,nb):0.f;
      // 3xTF32: each operand as a TF32 head plus a TF32 tail; the three
      // products other than tail x tail keep FP32-level accuracy, which
      // the parity tolerances need (one TF32 pass misses them by 5e-4).
      unsigned hi[6],lo[6];float f[6]={a0,a1,a2,a3,b0,b1};
#pragma unroll
      for(int j=0;j<6;j++){asm("cvt.rna.tf32.f32 %0, %1;":"=r"(hi[j]):"f"(f[j]));
        float rest=f[j]-__uint_as_float(hi[j]);asm("cvt.rna.tf32.f32 %0, %1;":"=r"(lo[j]):"f"(rest));}
      gdn_mma(c,lo[0],lo[1],lo[2],lo[3],hi[4],hi[5]);
      gdn_mma(c,hi[0],hi[1],hi[2],hi[3],lo[4],lo[5]);
      gdn_mma(c,hi[0],hi[1],hi[2],hi[3],hi[4],hi[5]);}
    int rr[4]={r0+g,r0+g,r0+g+8,r0+g+8},nn[4]={n0+2*q,n0+2*q+1,n0+2*q,n0+2*q+1};
#else
    int rr[4],nn[4];
    for(int j=0;j<4;j++){rr[j]=r0+g+(j>>1)*8;nn[j]=n0+2*q+(j&1);
      if(rr[j]<rows&&nn[j]<cols)for(int k=0;k<K;k++)c[j]+=A(rr[j],k)*B(k,nn[j]);}
#endif
#pragma unroll
    for(int j=0;j<4;j++)if(rr[j]<rows&&nn[j]<cols)out(rr[j],nn[j],c[j]);
  }
}
extern "C" __global__ void gdn_chunk_prepare(float*u,float*w,float*m,float*cum_out,const float*q,
    const float*k,const float*v,int ldv,const float*beta,const float*log_alpha,int heads,int dk,int dv,
    int seq_len,int C,int chunks){
  extern __shared__ float sh[];float*n=sh,*cum=sh+C*C,*bt=cum+C;
  int b=blockIdx.x,chunk=b%chunks,sh_=b/chunks,h=sh_%heads,seq=sh_/heads;
  int row0=seq*seq_len+chunk*C,count=min(C,seq_len-chunk*C),tid=threadIdx.x,nt=blockDim.x,qk=heads*dk;
  if(tid==0){float s=0.f;for(int t=0;t<C;t++){float bv=0.f;
    if(t<count){s+=log_alpha[(size_t)(row0+t)*heads+h];bv=beta[(size_t)(row0+t)*heads+h];}
    cum[t]=s;bt[t]=bv;}}
  __syncthreads();
  float*mo=m+(size_t)b*C*C;
  const float*Q=q+(size_t)row0*qk+h*dk,*K=k+(size_t)row0*qk+h*dk;
  // [Q; K] K^T as one product with 2C rows: Q's half is M, K's half N.
  gdn_mm(2*C,C,dk,[&](int r,int c){int t=r<C?r:r-C;return t<count?(r<C?Q:K)[(size_t)t*qk+c]:0.f;},
    [&](int c,int i){return i<count?K[(size_t)i*qk+c]:0.f;},
    [&](int r,int i,float x){int t=r<C?r:r-C;float dec=t<count&&i<=t?expf(cum[t]-cum[i]):0.f;
      if(r<C)mo[t*C+i]=x*dec;else n[t*C+i]=i<t?x*dec:0.f;});
  for(int t=tid;t<C;t+=nt)cum_out[(size_t)b*C+t]=cum[t];
  __syncthreads();
  // T = (I + diag(beta) N)^-1 in place of N, a row at a time:
  // T_t = e_t - beta_t sum_{i<t} N_ti T_i. Then U = T diag(beta) V and
  // W^ = T diag(beta gamma) K on the tensor cores.
  if(C==64){
    // Each lane solves a whole column with ascending i, as in the scalar
    // recurrence. Separate shared storage avoids overwriting a pending N
    // coefficient. Only one barrier is needed for all 64 substitutions.
    float*inv=bt+64;
    if(tid<64){
      const int j=tid;
      for(int t=0;t<64;t++){
        float x=0.f;
        if(t==j)x=1.f;
        else if(j<t&&t<count){
          float acc=0.f;
          for(int i=j;i<t;i++)acc+=n[t*64+i]*inv[i*64+j];
          x=-bt[t]*acc;
        }
        inv[t*64+j]=x;
      }
    }
    __syncthreads();
    n=inv;
    // All reads of M in the scans are lower triangular. Spare its upper
    // triangle for the backward solve instead of allocating another tensor.
    for(int idx=tid;idx<64*64;idx+=nt){
      int t=idx/64,i=idx%64;
      if(t<i&&i<count)mo[idx]=inv[i*64+t];
    }
  }else{
    if(tid==0)n[0]=1.f;
    __syncthreads();
    for(int t=1;t<count;t++){float x[2];
      for(int j=tid,r=0;j<C&&r<2;j+=nt,r++){float acc=0.f;for(int i=j;i<t;i++)acc+=n[t*C+i]*n[i*C+j];
        x[r]=(j==t?1.f:0.f)-bt[t]*acc;}
      __syncthreads();
      for(int j=tid,r=0;j<C&&r<2;j+=nt,r++)n[t*C+j]=j<=t?x[r]:0.f;
      __syncthreads();}
  }
  const float*V=v+(size_t)row0*ldv+h*dv;
  gdn_mm(C,dv,count,[&](int t,int i){return t<count?n[t*C+i]:0.f;},
    [&](int i,int c){return bt[i]*V[(size_t)i*ldv+c];},[&](int t,int c,float x){u[(size_t)b*C*dv+t*dv+c]=x;});
  gdn_mm(C,dk,count,[&](int t,int i){return t<count?n[t*C+i]:0.f;},
    [&](int i,int c){return bt[i]*expf(cum[i])*K[(size_t)i*qk+c];},
    [&](int t,int c,float x){w[(size_t)b*C*dk+t*dk+c]=x;});
}

// On SM 8.6, separate entry points keep register allocation independent
// of the general path. These scans accept any head count, with a complete
// 16-column tile per block. On SM 12.0, specialize the full-chunk Spark shape in the three recurrent
// kernels. This lets NVRTC fold dynamic tile/stride arithmetic and tail
// predicates in gdn_mm. Keep the same reduction order and three TF32 terms.
// A partial final chunk, different head shape, or other SM takes the general
// path. The sequence length and number of sequences are still dynamic.
//
// The scan over chunks, first to last, inside one launch. Every value column
// a of the state S [dv, dk] evolves on its own (the write uses k, beta and
// v_a; the decay is per head), so block b = (seq*heads + h)*tiles + tile owns
// T value columns and needs no reduction. states holds chunks + 1 slots of
// [dv, dk] per (sequence, head): slot c is the state entering chunk c, slot
// chunks the final state.
//   D   = U - W^ S_0^T
//   O   = diag(gamma) Q S_0^T + M D          (zero on padding rows)
//   S_C = gamma_C S_0 + D^T diag(gamma_C / gamma) K
// Shared memory: the tile's state rows (T rows of dk + 1, padded against bank
// conflicts), D (C*T) and e = gamma_C / gamma (C).
template<bool Full,int DK=64,int DV=128>
__device__ __forceinline__ void gdn_chunk_scan_impl(float*o,float*states,const float*u,const float*w,
    const float*m,const float*cum_in,const float*q,const float*k,const int*valid,int heads,int dk,int dv,
    int seq_len,int C,int chunks,int T){
  if(Full){if(__CUDA_ARCH__ == 1200)heads=10;dk=DK;dv=DV;C=64;T=16;}
  extern __shared__ float sh[];
  int tiles=(dv+T-1)/T,s=blockIdx.x/tiles,a0=(blockIdx.x%tiles)*T,ta=Full?16:min(T,dv-a0);
  int h=s%heads,seq=s/heads,tid=threadIdx.x,nt=blockDim.x,qk=heads*dk,ld=dk+1;
  float*S=sh,*D=S+T*ld,*e=D+C*T;
  // The state entering the first chunk: zero, or a carried one in slot 0.
  const float*s0=states+(size_t)s*(chunks+1)*dv*dk+(size_t)a0*dk;
  for(int idx=tid;idx<T*ld;idx+=nt){int j=idx/ld,c=idx%ld;S[idx]=(j<ta&&c<dk)?s0[j*dk+c]:0.f;}
  __syncthreads();
  for(int chunk=0;chunk<chunks;chunk++){
    int row0=seq*seq_len+chunk*C,count=Full?64:min(C,seq_len-chunk*C);size_t b=(size_t)s*chunks+chunk;
    const float*U=u+b*C*dv,*W=w+b*C*dk,*M=m+b*C*C,*cum=cum_in+b*C;
    float*s1=states+((size_t)s*(chunks+1)+chunk+1)*dv*dk+(size_t)a0*dk;
    float cl=cum[count-1];
    for(int t=tid;t<count;t+=nt)e[t]=expf(cl-cum[t]);
    const float*Q=q+(size_t)row0*qk+h*dk,*K=k+(size_t)row0*qk+h*dk;
    // D = U - W^ S^T, then O = diag(gamma) Q S^T + M D with k over dk and
    // then the chunk, then S = gamma_C S + D^T diag(e) K in place.
    gdn_mm(count,ta,dk,[&](int t,int c){return W[t*dk+c];},[&](int c,int j){return S[j*ld+c];},
      [&](int t,int j,float x){D[t*T+j]=U[t*dv+a0+j]-x;});
    __syncthreads();
    gdn_mm(count,ta,dk+count,
      [&](int t,int j){return j<dk?expf(cum[t])*Q[(size_t)t*qk+j]:(j-dk<=t?M[t*C+j-dk]:0.f);},
      [&](int j,int a){return j<dk?S[a*ld+j]:D[(j-dk)*T+a];},
      [&](int t,int j,float x){o[(size_t)(row0+t)*heads*dv+h*dv+a0+j]=valid[row0+t]?x:0.f;});
    __syncthreads();
    float gl=expf(cl);
    gdn_mm(ta,dk,count,[&](int j,int t){return D[t*T+j]*e[t];},[&](int t,int c){return K[(size_t)t*qk+c];},
      [&](int j,int c,float x){x+=gl*S[j*ld+c];S[j*ld+c]=x;s1[j*dk+c]=x;});
    __syncthreads();
  }
}
#if __CUDA_ARCH__ == 860
extern "C" __global__ void __launch_bounds__(256,3) gdn_chunk_scan_full(float*o,float*states,const float*u,const float*w,
    const float*m,const float*cum_in,const float*q,const float*k,const int*valid,int heads,int dk,int dv,
    int seq_len,int C,int chunks,int T){
    if(dk==32) gdn_chunk_scan_impl<true,32,96>(o,states,u,w,m,cum_in,q,k,valid,heads,dk,dv,seq_len,C,chunks,T);
    else gdn_chunk_scan_impl<true>(o,states,u,w,m,cum_in,q,k,valid,heads,dk,dv,seq_len,C,chunks,T);
}
#endif
extern "C" __global__ void gdn_chunk_scan(float*o,float*states,const float*u,const float*w,
    const float*m,const float*cum_in,const float*q,const float*k,const int*valid,int heads,int dk,int dv,
    int seq_len,int C,int chunks,int T){
#if __CUDA_ARCH__ == 1200
  if(heads==10&&dk==64&&dv==128&&C==64&&seq_len%64==0&&T==16){
    gdn_chunk_scan_impl<true>(o,states,u,w,m,cum_in,q,k,valid,heads,dk,dv,seq_len,C,chunks,T);
    return;
  }
#endif
  gdn_chunk_scan_impl<false>(o,states,u,w,m,cum_in,q,k,valid,heads,dk,dv,seq_len,C,chunks,T);
}
// dL/dS after each chunk, chunks last to first, per (sequence, head, value
// tile) as in gdn_chunk_scan: dstate slot c is the gradient of the state
// leaving chunk c (zero for the last). With dS that gradient,
//   dD   = diag(e) K dS^T + M^T dO
//   dS_0 = gamma_C dS + dO^T diag(gamma) Q - dD^T W^
// which is all the recurrence carries; gdn_chunk_backward then runs every
// chunk at once. Shared memory: dS and the next dS (T rows of dk + 1 each),
// dD (C*T), gamma and e (C each).
template<bool Full,int DK=64,int DV=128>
__device__ __forceinline__ void gdn_chunk_dstate_impl(float*dstate,const float*go,const float*w,const float*m,
    const float*cum_in,const float*q,const float*k,const int*valid,int heads,int dk,int dv,int seq_len,
    int C,int chunks,int T,float* scratch=nullptr){
  if(Full){if(__CUDA_ARCH__ == 1200)heads=10;dk=DK;dv=DV;C=64;T=16;}
  extern __shared__ float sh[];
  int tiles=(dv+T-1)/T,s=blockIdx.x/tiles,a0=(blockIdx.x%tiles)*T,ta=Full?16:min(T,dv-a0);
  int h=s%heads,seq=s/heads,tid=threadIdx.x,nt=blockDim.x,qk=heads*dk,od=heads*dv,ld=dk+1;
  float*GS=sh,*GS2=GS+T*ld,*GD=GS2+T*ld,*gam=GD+C*T,*e=gam+C;
  for(int idx=tid;idx<T*ld;idx+=nt)GS[idx]=0.f;
  __syncthreads();
  for(int chunk=chunks-1;chunk>=0;chunk--){
    int row0=seq*seq_len+chunk*C,count=Full?64:min(C,seq_len-chunk*C),last=count-1;size_t b=(size_t)s*chunks+chunk;
    const float*W=w+b*C*dk,*M=m+b*C*C,*cm=cum_in+b*C;
    float*out=dstate+b*dv*dk+(size_t)a0*dk;
    for(int idx=tid;idx<ta*dk;idx+=nt)out[idx]=GS[(idx/dk)*ld+idx%dk];
    for(int t=tid;t<count;t+=nt){gam[t]=expf(cm[t]);e[t]=expf(cm[last]-cm[t]);}
    __syncthreads();
    const float*Q=q+(size_t)row0*qk+h*dk,*K=k+(size_t)row0*qk+h*dk;
#define GOJ(t,j) (valid[row0+(t)]?go[(size_t)(row0+(t))*od+h*dv+a0+(j)]:0.f)
    // dD = diag(e) K dS^T + M^T dO; dS_0 = gamma_C dS + dO^T diag(gamma) Q - dD^T W^.
    gdn_mm(count,ta,dk+count,
      [&](int t,int j){return j<dk?e[t]*K[(size_t)t*qk+j]:(j-dk>=t?M[(j-dk)*C+t]:0.f);},
      [&](int j,int a){return j<dk?GS[a*ld+j]:GOJ(j-dk,a);},[&](int t,int j,float x){GD[t*T+j]=x;
        // Full SM86 launches have one backward scratch slot per chunk.
        if(scratch){
          size_t per=3*C*C+2*C*dv+C*max(dv,dk)+2*C*dk;
          scratch[b*per+3*C*C+C*max(dv,dk)+t*dv+a0+j]=x;
        }});
    __syncthreads();
    gdn_mm(ta,dk,2*count,
      [&](int j,int t){return t<count?gam[t]*GOJ(t,j):-GD[(t-count)*T+j];},
      [&](int t,int c){return t<count?Q[(size_t)t*qk+c]:W[(t-count)*dk+c];},
      [&](int j,int c,float x){GS2[j*ld+c]=x+gam[last]*GS[j*ld+c];});
#undef GOJ
    __syncthreads();
    float*swap=GS;GS=GS2;GS2=swap;
  }
}
#if __CUDA_ARCH__ == 860
extern "C" __global__ void __launch_bounds__(256,3) gdn_chunk_dstate_full(float*dstate,const float*go,const float*w,const float*m,
    const float*cum_in,const float*q,const float*k,const int*valid,int heads,int dk,int dv,int seq_len,
    int C,int chunks,int T,float* scratch){
    if(dk==32) gdn_chunk_dstate_impl<true,32,96>(dstate,go,w,m,cum_in,q,k,valid,heads,dk,dv,seq_len,C,chunks,T,scratch);
    else gdn_chunk_dstate_impl<true>(dstate,go,w,m,cum_in,q,k,valid,heads,dk,dv,seq_len,C,chunks,T,scratch);
}
#endif
extern "C" __global__ void gdn_chunk_dstate(float*dstate,const float*go,const float*w,const float*m,
    const float*cum_in,const float*q,const float*k,const int*valid,int heads,int dk,int dv,int seq_len,
    int C,int chunks,int T){
#if __CUDA_ARCH__ == 1200
  if(heads==10&&dk==64&&dv==128&&C==64&&seq_len%64==0&&T==16){
    gdn_chunk_dstate_impl<true>(dstate,go,w,m,cum_in,q,k,valid,heads,dk,dv,seq_len,C,chunks,T);
    return;
  }
#endif
  gdn_chunk_dstate_impl<false>(dstate,go,w,m,cum_in,q,k,valid,heads,dk,dv,seq_len,C,chunks,T);
}
// A full tile has 16 rows and 32 columns. Reuse A across four MMA
// fragments and retain the three TF32 products in the same order as
// gdn_mm. The full backward only uses multiples of 32 columns and K % 8 == 0.
template<bool Full,class FA,class FB,class FO>
__device__ __forceinline__ void gdn_bwd_mm(int rows,int cols,int K,FA A,FB B,FO out){
#if __CUDA_ARCH__ == 860
  if(!Full){gdn_mm(rows,cols,K,A,B,out);return;}
  int lane=threadIdx.x&31,warp=threadIdx.x>>5,warps=blockDim.x>>5;
  int tc=cols/32,tiles=rows/16*tc,g=lane>>2,q=lane&3;
  for(int tile=warp;tile<tiles;tile+=warps){
    int r=(tile/tc)*16+g,n=(tile%tc)*32;
    float c[4][4]={};
#pragma unroll 1
    for(int k0=0;k0<K;k0+=8){
      int a=k0+q,b=a+4;
      float f[12]={A(r,a),A(r+8,a),A(r,b),A(r+8,b),B(a,n+g),B(b,n+g),B(a,n+g+8),B(b,n+g+8),B(a,n+g+16),B(b,n+g+16),B(a,n+g+24),B(b,n+g+24)};
      unsigned hi[12],lo[12];
#pragma unroll
      for(int j=0;j<12;j++){asm("cvt.rna.tf32.f32 %0, %1;":"=r"(hi[j]):"f"(f[j]));
        float rest=f[j]-__uint_as_float(hi[j]);asm("cvt.rna.tf32.f32 %0, %1;":"=r"(lo[j]):"f"(rest));}
#pragma unroll
      for(int x=0;x<4;x++){
        int z=4+x*2;
        gdn_mma(c[x],lo[0],lo[1],lo[2],lo[3],hi[z],hi[z+1]);
        gdn_mma(c[x],hi[0],hi[1],hi[2],hi[3],lo[z],lo[z+1]);
        gdn_mma(c[x],hi[0],hi[1],hi[2],hi[3],hi[z],hi[z+1]);
      }
    }
#pragma unroll
    for(int x=0;x<4;x++){
#pragma unroll
      for(int j=0;j<4;j++)out(r+8*(j/2),n+x*8+2*q+j%2,c[x][j]);
    }
  }
#else
  gdn_mm(rows,cols,K,A,B,out);
#endif
}
// The backward of the chunked recurrence, every chunk at once: the blocks
// stride over the (sequence, head, chunk) items, each chunk recomputed from
// its stored start state, U, W^, M and cum, and the gradient of the state
// leaving it read from gdn_chunk_dstate. Mirrors `gated_delta::chunk_backward`
// step by step. gv is written at column gvoff + h*dv of rows ldgv wide (the
// q | k | v gradient), v read the same way at voff / ldv. go is read as zero
// on padding rows. Scratch per block: N, dM, dN (C*C each), D, dD, dU-rhs
// (C*dv each), dW-rhs, dP (C*dk each).
// Shared memory: cum, beta, gamma, e, dgamma, dbeta, dc (7 C).
template<bool Full,int DK=64,int DV=128>
__device__ __forceinline__ void gdn_chunk_backward_impl(float*gq,float*gk,float*gv,int ldgv,int gvoff,
    float*gbeta,float*glog,float*scratch,const float*dstate,const float*go,const float*u,const float*w,const float*m,
    const float*cum_in,const float*states,const float*q,const float*k,const float*v,int ldv,int voff,
    const float*beta,const int*valid,int heads,int dk,int dv,int seq_len,int C,int chunks,int items){
  if(Full){if(__CUDA_ARCH__==1200)heads=10;dk=DK;dv=DV;C=64;}
  extern __shared__ float sh[];
  float*cum=sh,*bt=cum+C,*gam=bt+C,*e=gam+C,*gg=e+C,*gb=gg+C,*gc=gb+C;
  int tid=threadIdx.x,nt=blockDim.x,qk=heads*dk,od=heads*dv;
  size_t per=3*(size_t)C*C+2*(size_t)C*dv+(size_t)C*max(dv,dk)+2*(size_t)C*dk;
  float*N=scratch+(size_t)blockIdx.x*per,*GM=N+C*C,*GN=GM+C*C,*D=GN+C*C,*GD=D+C*max(dv,dk),*RU=GD+C*dv,
    *GW=RU+C*dv,*GP=GW+C*dk;
  for(int item=blockIdx.x;item<items;item+=gridDim.x){
    int s=item/chunks,chunk=item%chunks,h=s%heads,seq=s/heads;
    int row0=seq*seq_len+chunk*C,count=Full?64:min(C,seq_len-chunk*C),last=count-1;
    size_t b=(size_t)s*chunks+chunk;
    const float*S0=states+((size_t)s*(chunks+1)+chunk)*dv*dk,*U=u+b*C*dv,*W=w+b*C*dk,*M=m+b*C*C,
      *cm=cum_in+b*C,*GS=dstate+b*dv*dk;
#define QR(t) (q+(size_t)(row0+(t))*qk+h*dk)
#define KR(t) (k+(size_t)(row0+(t))*qk+h*dk)
#define GO(t,a) (valid[row0+(t)]?go[(size_t)(row0+(t))*od+h*dv+(a)]:0.f)
#define BIG(t,i) expf(cum[t]-cum[i])
    for(int t=tid;t<count;t+=nt){cum[t]=cm[t];bt[t]=beta[(size_t)(row0+t)*heads+h];gam[t]=expf(cm[t]);
      gg[t]=0.f;gb[t]=0.f;gc[t]=0.f;}
    __syncthreads();
    for(int t=tid;t<count;t+=nt)e[t]=expf(cum[last]-cum[t]);
    // N = strict lower (K K^T) o Gamma and D = U - W^ S_0^T.
    gdn_bwd_mm<Full>(count,C,dk,[&](int t,int c){return KR(t)[c];},[&](int c,int i){return i<count?KR(i)[c]:0.f;},
      [&](int t,int i,float x){N[t*C+i]=i<t?x*BIG(t,i):0.f;});
    gdn_bwd_mm<Full>(count,dv,dk,[&](int t,int c){return W[t*dk+c];},[&](int c,int a){return S0[a*dk+c];},
      [&](int t,int a,float x){D[t*dv+a]=U[t*dv+a]-x;});
    __syncthreads();
    // S_C = gamma_C S_0 + D^T diag(e) K and O = diag(gamma) Q S_0^T + M D.
    // dD = diag(e) K dS^T + M^T dO, k running over dk and then the chunk.
    if(!Full || __CUDA_ARCH__ != 860) gdn_bwd_mm<Full>(count,dv,dk+count,
      [&](int t,int j){return j<dk?e[t]*KR(t)[j]:(j-dk>=t?M[(j-dk)*C+t]:0.f);},
      [&](int j,int a){return j<dk?GS[a*dk+j]:GO(j-dk,a);},[&](int t,int a,float x){GD[t*dv+a]=x;});
    gdn_bwd_mm<Full>(count,dk,dv,[&](int t,int a){return D[t*dv+a];},[&](int a,int c){return GS[a*dk+c];},
      [&](int t,int c,float x){GP[t*dk+c]=x;});
    gdn_bwd_mm<Full>(count,C,dv,[&](int t,int a){return GO(t,a);},[&](int a,int i){return i<count?D[i*dv+a]:0.f;},
      [&](int t,int i,float x){GM[t*C+i]=i<=t?x:0.f;});
    // gg, gb and gc are sums over many terms: shared atomics.
    gdn_bwd_mm<Full>(count,dv,dk,[&](int t,int c){return QR(t)[c];},[&](int c,int a){return S0[a*dk+c];},
      [&](int t,int a,float x){float o=GO(t,a);if(o!=0.f)atomicAdd(&gg[t],o*x);});
    {float p=0.f;for(int idx=tid;idx<dv*dk;idx+=nt)p+=GS[idx]*S0[idx];atomicAdd(&gg[last],p);}
    __syncthreads();
    // D = U - W^ S_0^T: dW^'s right side -dD S_0, into D's room (D is
    // done with), and T = (I + diag(beta) N)^-1 into GN's (not yet used),
    // a row at a time: T_t = e_t - beta_t sum_{i<t} N_ti T_i.
    gdn_bwd_mm<Full>(count,dk,dv,[&](int t,int a){return GD[t*dv+a];},[&](int a,int c){return S0[a*dk+c];},
      [&](int t,int c,float x){D[t*dk+c]=-x;});
    if(C!=64){
      for(int j=tid;j<C;j+=nt)GN[j]=j==0?1.f:0.f;
      __syncthreads();
      for(int t=1;t<count;t++){
        for(int j=tid;j<C;j+=nt){float acc=0.f;for(int i=j;i<t;i++)acc+=N[t*C+i]*GN[i*C+j];
          GN[t*C+j]=j<=t?(j==t?1.f:0.f)-bt[t]*acc:0.f;}
        __syncthreads();}
    }else{
      // D is produced by different warps above. Retain the producer barrier.
      __syncthreads();
    }
    auto inverse_t = [&](int t,int i){
      if(C==64)return i>t?M[t*64+i]:(i==t?1.f:0.f);
      return GN[i*C+t];
    };
    // The solves' transposes: dW^ and dU are T^T times their right sides.
    gdn_bwd_mm<Full>(count,dk,count,inverse_t,[&](int i,int c){return D[i*dk+c];},
      [&](int t,int c,float x){GW[t*dk+c]=x;});
    gdn_bwd_mm<Full>(count,dv,count,inverse_t,[&](int i,int a){return GD[i*dv+a];},
      [&](int t,int a,float x){RU[t*dv+a]=x;});
    __syncthreads();
    // The solves' gradients in N and beta; W^'s right side beta gamma K, U's beta V.
    gdn_bwd_mm<Full>(count,C,dk+dv,[&](int t,int j){return j<dk?GW[t*dk+j]:RU[t*dv+j-dk];},
      [&](int j,int i){return i<count?(j<dk?W[i*dk+j]:U[i*dv+j-dk]):0.f;},
      [&](int t,int i,float x){float l=-x;if(i<t){GN[t*C+i]=bt[t]*l;atomicAdd(&gb[t],N[t*C+i]*l);}
        else GN[t*C+i]=0.f;});
#if __CUDA_ARCH__ == 860
    if(Full){
      // A warp owns a row, so adjacent lanes read adjacent features.
      // Include the last state's contribution to d(log alpha) here to
      // avoid a serial dot product inside the final tensor-core epilogue.
      int lane=tid&31;
      for(int t=tid/32;t<count;t+=nt/32){
        const float*kt=KR(t),*vt=v+(size_t)(row0+t)*ldv+voff+h*dv;
        float along=0.f,rv=0.f,p=0.f;
        for(int c=lane;c<dk;c+=32){along+=GW[t*dk+c]*kt[c];p+=GP[t*dk+c]*kt[c];}
        for(int a=lane;a<dv;a+=32)rv+=RU[t*dv+a]*vt[a];
        for(int step=16;step;step/=2){
          along+=__shfl_down_sync(0xffffffff,along,step);
          rv+=__shfl_down_sync(0xffffffff,rv,step);
          p+=__shfl_down_sync(0xffffffff,p,step);
        }
        if(!lane){
          atomicAdd(&gb[t],gam[t]*along+rv);atomicAdd(&gg[t],bt[t]*along);
          if(t<last){float term=p*e[t];atomicAdd(&gc[last],term);atomicAdd(&gc[t],-term);}
        }
      }
    }else
#endif
    {
      for(int t=tid;t<count;t+=nt){const float*kt=KR(t),*vt=v+(size_t)(row0+t)*ldv+voff+h*dv;
        float along=0.f,rv=0.f;for(int c=0;c<dk;c++)along+=GW[t*dk+c]*kt[c];
        for(int a=0;a<dv;a++)rv+=RU[t*dv+a]*vt[a];
        atomicAdd(&gb[t],gam[t]*along+rv);atomicAdd(&gg[t],bt[t]*along);}
    }
    for(int idx=tid;idx<count*dv;idx+=nt){int t=idx/dv,a=idx%dv;
      gv[(size_t)(row0+t)*ldgv+gvoff+h*dv+a]=bt[t]*RU[idx];}
    __syncthreads();
    // dQ = diag(gamma) dO S_0 + (dM o Gamma) K; dK from dP, dW^, dM^T Q and
    // both sides of dN, the two dN terms sharing K's rows.
    gdn_bwd_mm<Full>(count,dk,dv+count,
      [&](int t,int j){if(j<dv)return gam[t]*GO(t,j);int i=j-dv;return i<=t?GM[t*C+i]*BIG(t,i):0.f;},
      [&](int j,int c){return j<dv?S0[j*dk+c]:KR(j-dv)[c];},
      [&](int t,int c,float x){gq[(size_t)(row0+t)*qk+h*dk+c]=x;});
    gdn_bwd_mm<Full>(count,dk,2*count,
      [&](int t,int j){if(j<count)return j>=t?GM[j*C+t]*BIG(j,t):0.f;int i=j-count;
        return i<t?GN[t*C+i]*BIG(t,i):(i>t?GN[i*C+t]*BIG(i,t):0.f);},
      [&](int j,int c){return j<count?QR(j)[c]:KR(j-count)[c];},
      [&](int t,int c,float x){gk[(size_t)(row0+t)*qk+h*dk+c]=x+e[t]*GP[t*dk+c]+bt[t]*gam[t]*GW[t*dk+c];});
    // The gradient of Gamma, folded into the running sum c of log alpha: a
    // pair r > j adds its term to c_r and takes it from c_j. N already holds
    // (K_r . K_j) Gamma_rj.
    for(int t=tid;t<count;t+=nt)atomicAdd(&gc[t],gg[t]*gam[t]);
#if __CUDA_ARCH__ == 860
    if(Full){
      for(int idx=tid;idx<count*C;idx+=nt){
        int r=idx/C,j=idx%C;
        if(j<r){
          float term=GM[idx]*M[idx]+GN[idx]*N[idx];
          atomicAdd(&gc[r],term);atomicAdd(&gc[j],-term);
        }
      }
    }else
#endif
    {
      gdn_bwd_mm<Full>(count,count,dk,[&](int r,int c){return QR(r)[c];},[&](int c,int j){return KR(j)[c];},
        [&](int r,int j,float x){if(j>=r)return;float term=GM[r*C+j]*x*BIG(r,j)+GN[r*C+j]*N[r*C+j];
          if(r==last){const float*kj=KR(j);float p=0.f;for(int c=0;c<dk;c++)p+=GP[j*dk+c]*kj[c];term+=p*BIG(r,j);}
          atomicAdd(&gc[r],term);atomicAdd(&gc[j],-term);});
    }
    __syncthreads();
    if(tid==0){float sum=0.f;for(int t=last;t>=0;t--){sum+=gc[t];size_t at=(size_t)(row0+t)*heads+h;
      bool ok=valid[row0+t];glog[at]=ok?sum:0.f;gbeta[at]=ok?gb[t]:0.f;}}
    __syncthreads();
#undef QR
#undef KR
#undef GO
#undef BIG
  }
}
#if __CUDA_ARCH__ == 860
extern "C" __global__ void __launch_bounds__(256,3) gdn_chunk_backward_full(float*gq,float*gk,float*gv,int ldgv,int gvoff,
    float*gbeta,float*glog,float*scratch,const float*dstate,const float*go,const float*u,const float*w,const float*m,
    const float*cum_in,const float*states,const float*q,const float*k,const float*v,int ldv,int voff,
    const float*beta,const int*valid,int heads,int dk,int dv,int seq_len,int C,int chunks,int items){
    if(dk==32) gdn_chunk_backward_impl<true,32,96>(gq,gk,gv,ldgv,gvoff,gbeta,glog,scratch,dstate,go,u,w,m,cum_in,states,q,k,v,ldv,voff,beta,valid,heads,dk,dv,seq_len,C,chunks,items);
    else gdn_chunk_backward_impl<true>(gq,gk,gv,ldgv,gvoff,gbeta,glog,scratch,dstate,go,u,w,m,cum_in,states,q,k,v,ldv,voff,beta,valid,heads,dk,dv,seq_len,C,chunks,items);
}
#endif
extern "C" __global__ void gdn_chunk_backward(float*gq,float*gk,float*gv,int ldgv,int gvoff,
    float*gbeta,float*glog,float*scratch,const float*dstate,const float*go,const float*u,const float*w,const float*m,
    const float*cum_in,const float*states,const float*q,const float*k,const float*v,int ldv,int voff,
    const float*beta,const int*valid,int heads,int dk,int dv,int seq_len,int C,int chunks,int items){
#if __CUDA_ARCH__ == 1200
  if(heads==10&&dk==64&&dv==128&&C==64&&seq_len%64==0){
    gdn_chunk_backward_impl<true>(gq,gk,gv,ldgv,gvoff,gbeta,glog,scratch,dstate,go,u,w,m,cum_in,states,q,k,v,ldv,voff,beta,valid,heads,dk,dv,seq_len,C,chunks,items);
    return;
  }
#endif
  gdn_chunk_backward_impl<false>(gq,gk,gv,ldgv,gvoff,gbeta,glog,scratch,dstate,go,u,w,m,cum_in,states,q,k,v,ldv,voff,beta,valid,heads,dk,dv,seq_len,C,chunks,items);
}
"#;

/// The Gated DeltaNet kernels on one device.
pub(crate) struct GdnKernels {
    pub(crate) conv_silu: CudaFunction,
    pub(crate) conv_silu_backward: CudaFunction,
    pub(crate) conv_taps_backward: CudaFunction,
    pub(crate) conv_taps4: CudaFunction,
    pub(crate) l2norm: CudaFunction,
    pub(crate) l2norm_backward: CudaFunction,
    pub(crate) gates: CudaFunction,
    pub(crate) gates_backward: CudaFunction,
    pub(crate) out_norm_gate: CudaFunction,
    pub(crate) out_norm_gate_backward: CudaFunction,
    pub(crate) chunk_prepare: CudaFunction,
    pub(crate) chunk_scan: CudaFunction,
    pub(crate) chunk_scan_full: Option<CudaFunction>,
    pub(crate) chunk_dstate: CudaFunction,
    pub(crate) chunk_dstate_full: Option<CudaFunction>,
    pub(crate) chunk_backward: CudaFunction,
    pub(crate) chunk_backward_full: Option<CudaFunction>,
    pub(crate) decode_conv: CudaFunction,
    pub(crate) decode_step: CudaFunction,
    pub(crate) conv_sources: CudaFunction,
    pub(crate) conv_silu_indexed: CudaFunction,
    pub(crate) conv_silu_backward_indexed: CudaFunction,
    pub(crate) conv_taps_backward_indexed: CudaFunction,
}

/// Compiled and loaded once per device. Fails closed: a
/// Gated DeltaNet layer has no other device path.
pub(crate) fn kernels(
    device: usize,
    context: &Arc<CudaContext>,
) -> Result<Arc<GdnKernels>, NetworkError> {
    static LOADED: OnceLock<Mutex<HashMap<usize, Arc<GdnKernels>>>> = OnceLock::new();
    let mut loaded = LOADED
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| NetworkError::Cuda("Gated DeltaNet kernel cache lock was poisoned".into()))?;
    if let Some(kernels) = loaded.get(&device) {
        return Ok(kernels.clone());
    }
    let module = context
        .load_module(compile_for(context, KERNELS).map_err(cuda_err("Gated DeltaNet compilation"))?)
        .map_err(cuda_err("Gated DeltaNet module loading"))?;
    let get = |name: &str| {
        module
            .load_function(name)
            .map_err(cuda_err("Gated DeltaNet kernel lookup"))
    };
    let sm86 = matches!(crate::cuda_flash::device_arch(context), Some((86, _)));
    let kernels = Arc::new(GdnKernels {
        conv_silu: get("gdn_conv_silu")?,
        conv_silu_backward: get("gdn_conv_silu_backward")?,
        conv_taps_backward: get("gdn_conv_taps_backward")?,
        conv_taps4: get("gdn_conv_taps4")?,
        l2norm: get("gdn_l2norm")?,
        l2norm_backward: get("gdn_l2norm_backward")?,
        gates: get("gdn_gates")?,
        gates_backward: get("gdn_gates_backward")?,
        out_norm_gate: get("gdn_out_norm_gate")?,
        out_norm_gate_backward: get("gdn_out_norm_gate_backward")?,
        chunk_prepare: get("gdn_chunk_prepare")?,
        chunk_scan: get("gdn_chunk_scan")?,
        chunk_scan_full: sm86.then(|| get("gdn_chunk_scan_full")).transpose()?,
        chunk_dstate: get("gdn_chunk_dstate")?,
        chunk_dstate_full: sm86.then(|| get("gdn_chunk_dstate_full")).transpose()?,
        chunk_backward: get("gdn_chunk_backward")?,
        chunk_backward_full: sm86.then(|| get("gdn_chunk_backward_full")).transpose()?,
        decode_conv: get("gdn_decode_conv")?,
        decode_step: get("gdn_decode_step")?,
        conv_sources: get("gdn_conv_sources")?,
        conv_silu_indexed: get("gdn_conv_silu_indexed")?,
        conv_silu_backward_indexed: get("gdn_conv_silu_backward_indexed")?,
        conv_taps_backward_indexed: get("gdn_conv_taps_backward_indexed")?,
    });
    loaded.insert(device, kernels.clone());
    Ok(kernels)
}
