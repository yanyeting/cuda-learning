#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cassert>

#include <cooperative_groups.h>
#include <cuda/barrier>

#define OFFSET(row, col, ld) ((row) * (ld) + (col))
#define FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])
#define CHECK(call)                                   \
do                                                    \
{                                                     \
    const cudaError_t error_code = call;              \
    if (error_code != cudaSuccess)                    \
    {                                                 \
        printf("CUDA Error:\n");                      \
        printf("    File:       %s\n", __FILE__);     \
        printf("    Line:       %d\n", __LINE__);     \
        printf("    Error code: %d\n", error_code);   \
        printf("    Error text: %s\n",                \
            cudaGetErrorString(error_code));          \
        exit(1);                                      \
    }                                                 \
} while (0)

const int BM = 128, BN = 128, TM = 8, TN = 8;
const int BK = 8;


float testError(void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *), 
            const int M, const int N, const int K, const dim3 &blockDim, const dim3 &gridDim);
float testPerformance(
    void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *),
    dim3 gridDim, dim3 blockDim, const int M, const int N, const int K, const int repeat);

void cpuSgemm(
    const int M, const int N, const int K, const float alpha, const float *A, const float *B, const float beta, float *C) {

    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float psum = 0.0;
            for (int k = 0; k < K; k++) {
                psum += A[OFFSET(m, k, K)] * B[OFFSET(k, n, N)];
            }
            C[OFFSET(m, n, N)] = alpha * psum + beta * C[OFFSET(m, n, N)];
        }
    }
}


__global__ void sgemm1DBlocktiling(int M, int N, int K, float alpha,
                                   const float *A, const float *B, float beta,
                                   float *C) {
  // If we flip x and y here we get ~30% less performance for large matrices.
  // The current, 30% faster configuration ensures that blocks with sequential
  // blockIDs access columns of B sequentially, while sharing the same row of A.
  // The slower configuration would share columns of A, but access into B would
  // be non-sequential. So the faster configuration has better spatial locality
  // and hence a greater L2 hit rate.
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // each warp will calculate 32*TM elements, with 32 being the columnar dim.
  const int threadCol = threadIdx.x % BN;
  const int threadRow = threadIdx.x / BN;

  // allocate space for the current blocktile in SMEM
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // todo: adjust this to each thread to load multiple entries and
  // better exploit the cache sizes
  assert(BM * BK == blockDim.x);
  assert(BN * BK == blockDim.x);
  const uint innerColA = threadIdx.x % BK; // warp-level GMEM coalescing
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColB = threadIdx.x % BN; // warp-level GMEM coalescing
  const uint innerRowB = threadIdx.x / BN;

  // allocate thread-local cache for results in registerfile
  float threadResults[TM] = {0.0};

  // outer loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
    Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
    __syncthreads();

    // advance blocktile
    A += BK;
    B += BK * N;

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // we make the dotproduct loop the outside loop, which facilitates
      // reuse of the Bs entry, which we can cache in a tmp var.
      float tmpB = Bs[dotIdx * BN + threadCol];
      for (uint resIdx = 0; resIdx < TM; ++resIdx) {
        threadResults[resIdx] +=
            As[(threadRow * TM + resIdx) * BK + dotIdx] * tmpB;
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdx = 0; resIdx < TM; ++resIdx) {
    C[(threadRow * TM + resIdx) * N + threadCol] =
        alpha * threadResults[resIdx] +
        beta * C[(threadRow * TM + resIdx) * N + threadCol];
  }
}

__global__ void sgemmVectorize(int M, int N, int K, float alpha, const float *A,
                               const float *B, float beta, float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    float4 tmp =
        reinterpret_cast<const float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
        reinterpret_cast<const float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
      }
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
}

__global__ void sgemmResolveBankConflicts(int M, int N, int K, float alpha,
                                          const float *A, const float *B, float beta,
                                          float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    float4 tmp =
        reinterpret_cast<const float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    // "linearize" Bs while storing it
    tmp = reinterpret_cast<const float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 0) * 16 + innerColB / 2] = tmp.x;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 1) * 16 + innerColB / 2] = tmp.y;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 2) * 16 + innerColB / 2] = tmp.z;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 3) * 16 + innerColB / 2] = tmp.w;
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[(dotIdx * 8 + i) * 16 + threadCol];
      }
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
}

__global__ void sgemmResolveBankExtraCol(int M, int N, int K, float alpha,
                                         const float *A, const float *B, float beta,
                                         float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  const int extraCols = 5;
  __shared__ float Bs[BK * (BN + extraCols)];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    float4 tmp =
        reinterpret_cast<const float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    tmp = reinterpret_cast<const float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 0] = tmp.x;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 1] = tmp.y;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 2] = tmp.z;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 3] = tmp.w;
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * (BN + extraCols) + threadCol * TN + i];
      }
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
}

template<class T>
__global__ void gemm_native(const int M, const int N, const int K, const float alpha,
    const T * __restrict__ A, const T * __restrict__ B, const float beta,
     T * __restrict__ C) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        T sum = .0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = alpha * sum + beta * C[row * N + col];
    }
}


template<class T>
__global__ void gemm_smem(const int M, const int N, const int K, const float alpha,
    const T * __restrict__ A, const T * __restrict__ B, const float beta,
     T * __restrict__ C) {
    __shared__ T As[BK][BK];
    __shared__ T Bs[BK][BK];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int thx = threadIdx.x, thy = threadIdx.y;
    T tmp(0);
    for (int bk = 0; bk < K; bk += BK) {
        As[thy][thx] = (row < M && thx + bk < K) ? A[row * K + thx + bk] : T(0);
        Bs[thy][thx] = ((thy + bk) < K && col < N) ? B[(thy + bk) * N + col] : T(0);

        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            tmp += As[thy][k] * Bs[k][thx];
        }
        __syncthreads(); 
    }

    if (row < M && col < N) {
        C[row * N + col] = alpha * tmp + beta * C[row * N + col];
    }
}

#define THREAD_M 8

template<class T>
__global__ void my_gemm_1d_tile(const int M, const int N, const int K, const float alpha,
    const T * __restrict__ A, const T * __restrict__ B, const float beta,
     T * __restrict__ C) {
    __shared__ T As[BK][BK];
    __shared__ T Bs[BK][BK];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int thx = threadIdx.x, thy = threadIdx.y;
    T accum[THREAD_M] = {0, 0};
    for (int bk = 0; bk < K; bk += BK) {
        for (int i = 0; i < THREAD_M; ++i) {
            int a_row = thy * THREAD_M + i;
            As[a_row][thx] = (row * THREAD_M + i < M && thx + bk < K) ? A[(row * THREAD_M + i) * K + thx + bk] : T(0);
            // std::cout << row << " " << col << " " << a_row << " " << thx << '\n';
            // if ((row * THREAD_M + i) == 255 && thx + bk == 255) printf("%d %d %d %d %d %d\n", row, col, a_row, thx, (row * THREAD_M + i), thx + bk);
            Bs[a_row][thx] = (thy * THREAD_M + bk + i < K && col < N) ? B[(thy * THREAD_M + bk + i) * N + col] : T(0);
            // if (row == 1 && col == 1) printf("%d %d %d %d %d %d\n", row, col, a_row, thx, (thy * THREAD_M + bk + i), col);
        }

        __syncthreads();
        // if (row == 0 && col == 0 && bk == 32) {
        //     for (int i = 0; i < 32; ++i) {
        //         for (int j = 0; j < 32; ++j) {
        //             printf("%f ", As[0][j]);
        //         }
        //         printf("\n");
        //     }
        //     for (int i = 0; i < 32; ++i) {
        //         for (int j = 0; j < 32; ++j) {
        //             printf("%f ", A[j + bk]);
        //         }
        //         printf("\n");
        //     }
        // }
        for (int k = 0; k < BK; ++k) {
            T bVal = Bs[k][thx];
            for (int i = 0; i < THREAD_M; ++i) {
                // assert(As[thy * THREAD_M + i][k] != 0);
                // assert(bVal != 0);
                accum[i] += As[thy * THREAD_M + i][k] * bVal;
            }
        }
        __syncthreads(); 
    }

    for (int i = 0; i < THREAD_M; ++i) {
        int c_row = row * THREAD_M + i;
        if (c_row < M && col < N) {
            C[c_row * N + col] = alpha * accum[i] + beta * C[c_row * N + col];
        }
    }
}


template<class T>
__global__ void gemm_1d_tile(const int M, const int N, const int K, const float alpha,
    const T * __restrict__ A, const T * __restrict__ B, const float beta,
     T * __restrict__ C) {
    __shared__ T As[BM * BK];
    __shared__ T Bs[BK * BN];
    
    assert(BM * BK == blockDim.x);
    assert(BK * BN == blockDim.x);
    const int a_row = threadIdx.x / BK;
    const int a_col = threadIdx.x % BK;
    const int b_row = threadIdx.x / BN;
    const int b_col = threadIdx.x % BN;
    
    const int A_row = blockIdx.y * BM + a_row;
    const int B_col = blockIdx.x * BN + b_col;

    const int t_row = threadIdx.x / BN;
    const int t_col = threadIdx.x % BN;

    T accum[TM] = {.0};
    for (int bk = 0; bk < K; bk += BK) {
        As[a_row * BK + a_col] = A[A_row * K + bk + a_col];
        Bs[b_row * BN + b_col] = B[(bk + b_row) * N + B_col];

        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            T bVal = Bs[k * BN + b_col];
            for (int i = 0; i < TM; ++i) {
                accum[i] += As[(t_row * TM + i) * BK + k] * bVal;
            }
        }
        __syncthreads(); 
    }

    int C_col = blockIdx.x * BN + t_col;
    for (int i = 0; i < TM; ++i) {
        int C_row = blockIdx.y * BM + t_row * TM + i;
        if (C_row < M && C_col < N) {
            C[C_row * N + C_col] = alpha * accum[i] + beta * C[C_row * N + C_col];
        }
    }
}


__global__ void 
    sgemm2DBlocktiling(int M, int N, int K, float alpha, const float *A,
                       const float *B, float beta, float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  const uint totalResultsBlocktile = BM * BN;
  // A thread is responsible for calculating TM*TN elements in the blocktile
  const uint numThreadsBlocktile = totalResultsBlocktile / (TM * TN);

  // ResultsPerBlock / ResultsPerThread == ThreadsPerBlock
  assert(numThreadsBlocktile == blockDim.x);

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColA = threadIdx.x % BK;
  // calculates the number of rows of As that are being loaded in a single step
  // by a single block
  const uint strideA = numThreadsBlocktile / BK;
  const uint innerRowB = threadIdx.x / BN;
  const uint innerColB = threadIdx.x % BN;
  // for both As and Bs we want each load to span the full column-width, for
  // better GMEM coalescing (as opposed to spanning full row-width and iterating
  // across columns)
  const uint strideB = numThreadsBlocktile / BN;

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  // register caches for As and Bs
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      As[(innerRowA + loadOffset) * BK + innerColA] =
          A[(innerRowA + loadOffset) * K + innerColA];
    }
    for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
      Bs[(innerRowB + loadOffset) * BN + innerColB] =
          B[(innerRowB + loadOffset) * N + innerColB];
    }
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
      }
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
      }
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
    for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
      C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN] =
          alpha * threadResults[resIdxM * TN + resIdxN] +
          beta * C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN];
    }
  }
}

#define MAP(X, Y, L) (((X) * (L)) + (Y))

template<class T>
__global__ void gemm_2d_tile(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {
    
    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T As[BM * BK];
    __shared__ T Bs[BK * BN];

    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int numThreads = BM * BN / (TM * TN);

    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int t_row = threadIdx.x / (BN / TN);
    const int t_col = threadIdx.x % (BN / TN);

    const int a_row = threadIdx.x / BK;
    const int a_col = threadIdx.x % BK;
    const int stepa = numThreads / BK;
    
    const int b_row = threadIdx.x / BN;
    const int b_col = threadIdx.x % BN;
    const int stepb = numThreads / BN;
    // const int A_row = blockIdx.y * BM + a_row;
    // const int B_col = blockIdx.x * BN + b_col;


    T accum[TM * TN] = {.0};
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};

    for (int bk = 0; bk < K; bk += BK) {
        #pragma unroll
        for (int i = 0; i < BM; i += stepa) {
            // As[a_row + i][a_col] = A[(A_row + i) * K + bk + a_col];
            As[MAP(a_row + i, a_col, BK)] = A[MAP(a_row + i, a_col, K)];
        }
        #pragma unroll
        for (int i = 0; i < BK; i += stepb) {
            // Bs[b_row + i][b_col] = B[(bk + b_row + i) * N + B_col];
            Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
        }

        __syncthreads();

        A += BK;
        B += BK * N;

        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                A_reg[i] = As[MAP(t_row * TM + i, k, BK)];
            }
            #pragma unroll
            for (int i = 0; i < TN; ++i) {
                B_reg[i] = Bs[MAP(k, t_col * TN + i, BN)];
            }

            for (int i = 0; i < TM; ++i) {
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }
        __syncthreads(); 
    }

    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            C[MAP(t_row * TM + i, t_col * TN + j, N)] = alpha * accum[MAP(i, j, TN)] + beta * C[MAP(t_row * TM + i, t_col * TN + j, N)];
        }
    }
}

template<class T>
__global__ void gemm_vectorize(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {

    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T As[BM * BK];
    __shared__ T Bs[BK * BN];

    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int numThreads = BM * BN / (TM * TN);
    assert(BM * BK % (numThreads * 4) == 0);
    assert(TN % 4 == 0);
    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int t_row = threadIdx.x / (BN / TN);
    const int t_col = threadIdx.x % (BN / TN);

    const int a_row = threadIdx.x / (BK / 4);
    const int a_col = threadIdx.x % (BK / 4);
    const int stepa = numThreads / (BK / 4);

    const int b_row = threadIdx.x / (BN / 4);
    const int b_col = threadIdx.x % (BN / 4);
    const int stepb = numThreads / (BN / 4);


    T accum[TM * TN] = {.0};
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};

    for (int bk = 0; bk < K; bk += BK) {
        #pragma unroll
        for (int i = 0; i < BM; i += stepa) {
            // As[MAP(a_row + i, a_col, BK)] = A[MAP(a_row + i, a_col, K)];
            // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
            float4 tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
            As[MAP(a_col * 4, a_row + i, BM)] = tmp.x;
            As[MAP(a_col * 4 + 1, a_row + i, BM)] = tmp.y;
            As[MAP(a_col * 4 + 2, a_row + i, BM)] = tmp.z;
            As[MAP(a_col * 4 + 3, a_row + i, BM)] = tmp.w;

        }
        #pragma unroll
        for (int i = 0; i < BK; i += stepb) {
            // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
            reinterpret_cast<float4 *>(&Bs[MAP(b_row + i, b_col * 4, BN)])[0] = reinterpret_cast<const float4 *>(&B[MAP(b_row + i, b_col * 4, N)])[0];
        }

        __syncthreads();

        A += BK;
        B += BK * N;
        for (int k = 0; k < BK; ++k) {
            // #pragma unroll
            // for (int i = 0; i < TM; ++i) {
            //     A_reg[i] = As[MAP(t_row * TM + i, k, BK)];
            // }
            reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM, BM)])[0];
            reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM, BM)])[1];
            // #pragma unroll
            // for (int i = 0; i < TN; ++i) {
            //     B_reg[i] = Bs[MAP(k, t_col * TN + i, BN)];
            // }
            reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TM, BN)])[0];
            reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TM, BN)])[1];

            for (int i = 0; i < TM; ++i) {
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }
        __syncthreads();
    }

    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            // C[MAP(t_row * TM + i, t_col * TN + j, N)] = alpha * accum[MAP(i, j, TN)] + beta * C[MAP(t_row * TM + i, t_col * TN + j, N)];
            float4 tmp = reinterpret_cast<float4 *>(&C[MAP(t_row * TM + i, t_col * TN + j, N)])[0];
            tmp.x = alpha * accum[MAP(i, j, TN)] + beta * tmp.x;
            tmp.y = alpha * accum[MAP(i, j + 1, TN)] + beta * tmp.y;
            tmp.z = alpha * accum[MAP(i, j + 2, TN)] + beta * tmp.z;
            tmp.w = alpha * accum[MAP(i, j + 3, TN)] + beta * tmp.w;
            reinterpret_cast<float4 *>(&C[MAP(t_row * TM + i, t_col * TN + j, N)])[0] = tmp;
        }
    }
}



#define SWZ(ADDR) ((ADDR) ^ (((ADDR) >> 5) & 0x3))

template<class T>
__global__ void gemm_bank_conflict_free(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {
    
    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T As[BM * BK];
    __shared__ T Bs[BK * BN];

    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int numThreads = BM * BN / (TM * TN);
    assert(BM * BK % (numThreads * 4) == 0);
    assert(TN % 4 == 0);
    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int t_row = threadIdx.x / (BN / TN);
    const int t_col = threadIdx.x % (BN / TN);

    const int a_row = threadIdx.x / (BK / 4);
    const int a_col = threadIdx.x % (BK / 4);
    const int stepa = numThreads / (BK / 4);
    
    const int b_row = threadIdx.x / (BN / 4);
    const int b_col = threadIdx.x % (BN / 4);
    const int stepb = numThreads / (BN / 4);


    T accum[TM * TN] = {.0};
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};

    for (int bk = 0; bk < K; bk += BK) {
        for (int i = 0; i < BM; i += stepa) {
            // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
            float4 tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
            As[MAP(a_col * 4, a_row + i, BM)] = tmp.x;
            As[MAP(a_col * 4 + 1, a_row + i, BM)] = tmp.y;
            As[MAP(a_col * 4 + 2, a_row + i, BM)] = tmp.z;
            As[MAP(a_col * 4 + 3, a_row + i, BM)] = tmp.w;
        }
        for (int i = 0; i < BK; i += stepb) {
            // reinterpret_cast<float4 *>(&Bs[MAP(b_row + i, b_col * 4, BN)])[0] = reinterpret_cast<const float4 *>(&B[MAP(b_row + i, b_col * 4, N)])[0];
            float4 tmp = reinterpret_cast<const float4 *>(&B[MAP(b_row + i, b_col * 4, N)])[0];
            Bs[SWZ(MAP(b_row + i, b_col * 4, BN))] = tmp.x;
            Bs[SWZ(MAP(b_row + i, b_col * 4 + 1, BN))] = tmp.y;
            Bs[SWZ(MAP(b_row + i, b_col * 4 + 2, BN))] = tmp.z;
            Bs[SWZ(MAP(b_row + i, b_col * 4 + 3, BN))] = tmp.w;
        }

        __syncthreads();

        A += BK;
        B += BK * N;

        for (int k = 0; k < BK; ++k) {
            for (int i = 0; i < TM; ++i) {
                A_reg[i] = As[MAP(k, t_row * TM + i, BM)];
            }
            for (int i = 0; i < TN; ++i) {
                B_reg[i] = Bs[SWZ(MAP(k, t_col * TN + i, BN))];
            }

            for (int i = 0; i < TM; ++i) {
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }
        __syncthreads(); 
    }

    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; j += 4) {
            // C[MAP(t_row * TM + i, t_col * TN + j, N)] = alpha * accum[MAP(i, j, TN)] + beta * C[MAP(t_row * TM + i, t_col * TN + j, N)];
            float4 tmp = reinterpret_cast<float4 *>(&C[MAP(t_row * TM + i, t_col * TN + j, N)])[0];
            tmp.x = alpha * accum[MAP(i, j, TN)] + beta * tmp.x;
            tmp.y = alpha * accum[MAP(i, j + 1, TN)] + beta * tmp.y;
            tmp.z = alpha * accum[MAP(i, j + 2, TN)] + beta * tmp.z;
            tmp.w = alpha * accum[MAP(i, j + 3, TN)] + beta * tmp.w;
            reinterpret_cast<float4 *>(&C[MAP(t_row * TM + i, t_col * TN + j, N)])[0] = tmp;
        }
    }
}

template<class T>
__device__ void swap(T &a, T &b) {
    T tmp = a;
    a = b;
    b = tmp;
}

// template<class T>
// __global__ void gemm_double_buffer(int M, int N, int K, float alpha,
//     const T * __restrict__ A, const T * __restrict__ B, float beta,
//      T * __restrict__ C) {

//     const int c_row = blockIdx.y;
//     const int c_col = blockIdx.x;
//     __shared__ T _As[2 * BM * BK];
//     __shared__ T _Bs[2 * BK * BN];
//     T *As = _As, *Bs = _Bs;
//     T *As_copy = _As + BM * BK, *Bs_copy = _Bs + BK * BN;

//     A += c_row * BM * K;
//     B += c_col * BN;
//     C += c_row * BM * N + c_col * BN;

//     const int numThreads = BM * BN / (TM * TN);
//     assert(BM * BK % (numThreads * 4) == 0);
//     assert(TN % 4 == 0);
//     // assert(blockDim.x == numThreads);
//     // assert(BK <= numThreads);
//     // assert(BN <= numThreads);
//     const int t_row = threadIdx.x / (BN / TN);
//     const int t_col = threadIdx.x % (BN / TN);

//     const int a_row = threadIdx.x / (BK / 4);
//     const int a_col = threadIdx.x % (BK / 4);
//     const int stepa = numThreads / (BK / 4);

//     const int b_row = threadIdx.x / (BN / 4);
//     const int b_col = threadIdx.x % (BN / 4);
//     const int stepb = numThreads / (BN / 4);


//     T accum[TM * TN] = {.0};
//     T A_reg[TM] = {.0};
//     T B_reg[TN] = {.0};

//     for (int bk = 0; bk < K; bk += BK) {
//         #pragma unroll
//         for (int i = 0; i < BM; i += stepa) {
//             // As[MAP(a_row + i, a_col, BK)] = A[MAP(a_row + i, a_col, K)];
//             // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
//             float4 tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
//             As_copy[MAP(a_col * 4, a_row + i, BM)] = tmp.x;
//             As_copy[MAP(a_col * 4 + 1, a_row + i, BM)] = tmp.y;
//             As_copy[MAP(a_col * 4 + 2, a_row + i, BM)] = tmp.z;
//             As_copy[MAP(a_col * 4 + 3, a_row + i, BM)] = tmp.w;

//         }
//         #pragma unroll
//         for (int i = 0; i < BK; i += stepb) {
//             // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
//             reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row + i, b_col * 4, BN)])[0] = reinterpret_cast<const float4 *>(&B[MAP(b_row + i, b_col * 4, N)])[0];
//         }
//         swap(As, As_copy);
//         swap(Bs, Bs_copy);
//         __syncthreads();

//         A += BK;
//         B += BK * N;
//         for (int k = 0; k < BK; ++k) {
//             // #pragma unroll
//             // for (int i = 0; i < TM; ++i) {
//             //     A_reg[i] = As[MAP(t_row * TM + i, k, BK)];
//             // }
//             reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM, BM)])[0];
//             reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM, BM)])[1];
//             // #pragma unroll
//             // for (int i = 0; i < TN; ++i) {
//             //     B_reg[i] = Bs[MAP(k, t_col * TN + i, BN)];
//             // }
//             reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN, BN)])[0];
//             reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN, BN)])[1];

//             for (int i = 0; i < TM; ++i) {
//                 for (int j = 0; j < TN; ++j) {
//                     accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
//                 }
//             }
//         }
//         // __syncthreads();
//     }

//     for (int i = 0; i < TM; ++i) {
//         #pragma unroll
//         for (int j = 0; j < TN; j += 4) {
//             // C[MAP(t_row * TM + i, t_col * TN + j, N)] = alpha * accum[MAP(i, j, TN)] + beta * C[MAP(t_row * TM + i, t_col * TN + j, N)];
//             float4 tmp = reinterpret_cast<float4 *>(&C[MAP(t_row * TM + i, t_col * TN + j, N)])[0];
//             tmp.x = alpha * accum[MAP(i, j, TN)] + beta * tmp.x;
//             tmp.y = alpha * accum[MAP(i, j + 1, TN)] + beta * tmp.y;
//             tmp.z = alpha * accum[MAP(i, j + 2, TN)] + beta * tmp.z;
//             tmp.w = alpha * accum[MAP(i, j + 3, TN)] + beta * tmp.w;
//             reinterpret_cast<float4 *>(&C[MAP(t_row * TM + i, t_col * TN + j, N)])[0] = tmp;
//         }
//     }
// }

template<class T>
__global__ void gemm_double_buffer(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {

    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T _As[2 * BM * BK];
    __shared__ T _Bs[2 * BK * BN];
    T *As = _As, *Bs = _Bs;
    T *As_copy = _As + BM * BK, *Bs_copy = _Bs + BK * BN;

    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int numThreads = BM * BN / (TM * TN);
    assert(BM * BK % (numThreads * 4) == 0);
    assert(TN % 4 == 0);
    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int t_row = threadIdx.x / (BN / TN);
    const int t_col = threadIdx.x % (BN / TN);

    const int a_row = threadIdx.x / (BK / 4);
    const int a_col = threadIdx.x % (BK / 4);

    const int b_row = threadIdx.x / (BN / 4);
    const int b_col = threadIdx.x % (BN / 4);


    T accum[TM * TN] = {.0};
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};


    float4 tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row, a_col * 4, K)])[0];
    float4 tmp1 = reinterpret_cast<const float4 *>(&B[MAP(b_row, b_col * 4, N)])[0];
    // As[MAP(a_row + i, a_col, BK)] = A[MAP(a_row + i, a_col, K)];
    // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
    As_copy[MAP(a_col * 4, a_row, BM)] = tmp.x;
    As_copy[MAP(a_col * 4 + 1, a_row, BM)] = tmp.y;
    As_copy[MAP(a_col * 4 + 2, a_row, BM)] = tmp.z;
    As_copy[MAP(a_col * 4 + 3, a_row, BM)] = tmp.w;

    // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
    reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row, b_col * 4, BN)])[0] = tmp1;

    A += BK;
    B += BK * N;
    swap(As, As_copy);
    swap(Bs, Bs_copy);
    __syncthreads();


    #pragma unroll
    for (int bk = BK; bk < K; bk += BK) {
        tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row, a_col * 4, K)])[0];
        tmp1 = reinterpret_cast<const float4 *>(&B[MAP(b_row, b_col * 4, N)])[0];

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM, BM)])[0];
            reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM, BM)])[1];
            reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN, BN)])[0];
            reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN, BN)])[1];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
            #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }
        // __syncthreads();

        As_copy[MAP(a_col * 4, a_row, BM)] = tmp.x;
        As_copy[MAP(a_col * 4 + 1, a_row, BM)] = tmp.y;
        As_copy[MAP(a_col * 4 + 2, a_row, BM)] = tmp.z;
        As_copy[MAP(a_col * 4 + 3, a_row, BM)] = tmp.w;

        reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row, b_col * 4, BN)])[0] = tmp1;
        swap(As, As_copy);
        swap(Bs, Bs_copy);

        A += BK;
        B += BK * N;
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
        reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM, BM)])[0];
        reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM, BM)])[1];
        reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN, BN)])[0];
        reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN, BN)])[1];
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
        #pragma unroll
            for (int j = 0; j < TN; ++j) {
                accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            // C[MAP(t_row * TM + i, t_col * TN + j, N)] = alpha * accum[MAP(i, j, TN)] + beta * C[MAP(t_row * TM + i, t_col * TN + j, N)];
            float4 tmp = reinterpret_cast<float4 *>(&C[MAP(t_row * TM + i, t_col * TN + j, N)])[0];
            tmp.x = alpha * accum[MAP(i, j, TN)] + beta * tmp.x;
            tmp.y = alpha * accum[MAP(i, j + 1, TN)] + beta * tmp.y;
            tmp.z = alpha * accum[MAP(i, j + 2, TN)] + beta * tmp.z;
            tmp.w = alpha * accum[MAP(i, j + 3, TN)] + beta * tmp.w;
            reinterpret_cast<float4 *>(&C[MAP(t_row * TM + i, t_col * TN + j, N)])[0] = tmp;
        }
    }
}

template<class T>
__global__ void gemm_warptiling(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {

    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T _As[2 * BM * BK];
    __shared__ T _Bs[2 * BK * BN];
    T *As = _As, *Bs = _Bs;
    T *As_copy = _As + BM * BK, *Bs_copy = _Bs + BK * BN;

    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int numThreads = BM * BN / (TM * TN);
    assert(BM * BK % (numThreads * 4) == 0);
    assert(TN % 4 == 0);
    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int t_row = threadIdx.x / (BN / TN);
    const int t_col = threadIdx.x % (BN / TN);

    const int a_row = threadIdx.x / (BK / 4);
    const int a_col = threadIdx.x % (BK / 4);
    // const int stepa = numThreads / (BK / 4);

    const int b_row = threadIdx.x / (BN / 4);
    const int b_col = threadIdx.x % (BN / 4);
    // const int stepb = numThreads / (BN / 4);


    T accum[TM * TN] = {.0};
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};

    float4 tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row, a_col * 4, K)])[0];
    float4 tmp1 = reinterpret_cast<const float4 *>(&B[MAP(b_row, b_col * 4, N)])[0];
    // As[MAP(a_row + i, a_col, BK)] = A[MAP(a_row + i, a_col, K)];
    // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
    As_copy[MAP(a_col * 4, a_row, BM)] = tmp.x;
    As_copy[MAP(a_col * 4 + 1, a_row, BM)] = tmp.y;
    As_copy[MAP(a_col * 4 + 2, a_row, BM)] = tmp.z;
    As_copy[MAP(a_col * 4 + 3, a_row, BM)] = tmp.w;

    // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
    reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row, b_col * 4, BN)])[0] = tmp1;

    A += BK;
    B += BK * N;
    swap(As, As_copy);
    swap(Bs, Bs_copy);
    __syncthreads();

    #pragma unroll
    for (int bk = BK; bk < K; bk += BK) {

        tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row, a_col * 4, K)])[0];
        tmp1 = reinterpret_cast<const float4 *>(&B[MAP(b_row, b_col * 4, N)])[0];
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM)])[0];
            reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM)])[0];
            reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2, BN)])[0];
            reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2 + BN / 2, BN)])[0];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
            #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }
        As_copy[MAP(a_col * 4, a_row, BM)] = tmp.x;
        As_copy[MAP(a_col * 4 + 1, a_row, BM)] = tmp.y;
        As_copy[MAP(a_col * 4 + 2, a_row, BM)] = tmp.z;
        As_copy[MAP(a_col * 4 + 3, a_row, BM)] = tmp.w;

        reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row, b_col * 4, BN)])[0] = tmp1;
        swap(As, As_copy);
        swap(Bs, Bs_copy);

        __syncthreads();

        A += BK;
        B += BK * N;
        // __syncthreads();
    }
    
    // #pragma unroll
    for (int k = 0; k < BK; ++k) {
        reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM)])[0];
        reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM)])[0];
        reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2, BN)])[0];
        reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2 + BN / 2, BN)])[0];

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
        #pragma unroll
            for (int j = 0; j < TN; ++j) {
                accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < TM / 2; ++i) {
        // C[MAP(t_row * TM + i, t_col * TN + j, N)] = alpha * accum[MAP(i, j, TN)] + beta * C[MAP(t_row * TM + i, t_col * TN + j, N)];
        float4 tmp = reinterpret_cast<float4 *>(&C[MAP(t_row * TM / 2 + i, t_col * TN / 2, N)])[0];
        tmp.x = alpha * accum[MAP(i, 0, TN)] + beta * tmp.x;
        tmp.y = alpha * accum[MAP(i, 1, TN)] + beta * tmp.y;
        tmp.z = alpha * accum[MAP(i, 2, TN)] + beta * tmp.z;
        tmp.w = alpha * accum[MAP(i, 3, TN)] + beta * tmp.w;
        reinterpret_cast<float4 *>(&C[MAP(t_row * TM / 2 + i, t_col * TN / 2,  N)])[0] = tmp;

        float4 tmp1 = reinterpret_cast<float4 *>(&C[MAP(t_row * TM / 2 + i, t_col * TN / 2 + BN / 2, N)])[0];
        tmp1.x = alpha * accum[MAP(i, 4, TN)] + beta * tmp1.x;
        tmp1.y = alpha * accum[MAP(i, 5, TN)] + beta * tmp1.y;
        tmp1.z = alpha * accum[MAP(i, 6, TN)] + beta * tmp1.z;
        tmp1.w = alpha * accum[MAP(i, 7, TN)] + beta * tmp1.w;
        reinterpret_cast<float4 *>(&C[MAP(t_row * TM / 2 + i, t_col * TN / 2 + BN / 2, N)])[0] = tmp1;
    }

    #pragma unroll
    for (int i = 0; i < TM / 2; ++i) {
        float4 tmp = reinterpret_cast<float4 *>(&C[MAP(t_row * TM / 2 + BM / 2 + i, t_col * TN / 2, N)])[0];
        tmp.x = alpha * accum[MAP(i + TM / 2, 0, TN)] + beta * tmp.x;
        tmp.y = alpha * accum[MAP(i + TM / 2, 1, TN)] + beta * tmp.y;
        tmp.z = alpha * accum[MAP(i + TM / 2, 2, TN)] + beta * tmp.z;
        tmp.w = alpha * accum[MAP(i + TM / 2, 3, TN)] + beta * tmp.w;
        reinterpret_cast<float4 *>(&C[MAP(t_row * TM / 2 + BM / 2 + i, t_col * TN / 2,  N)])[0] = tmp;

        float4 tmp1 = reinterpret_cast<float4 *>(&C[MAP(t_row * TM / 2 + BM / 2 + i, t_col * TN / 2 + BN / 2, N)])[0];
        tmp1.x = alpha * accum[MAP(i + TM / 2, 4, TN)] + beta * tmp1.x;
        tmp1.y = alpha * accum[MAP(i + TM / 2, 5, TN)] + beta * tmp1.y;
        tmp1.z = alpha * accum[MAP(i + TM / 2, 6, TN)] + beta * tmp1.z;
        tmp1.w = alpha * accum[MAP(i + TM / 2, 7, TN)] + beta * tmp1.w;
        reinterpret_cast<float4 *>(&C[MAP(t_row * TM / 2 + BM / 2 + i, t_col * TN / 2 + BN / 2, N)])[0] = tmp1;
    }
}

template<class T>
__global__ void gemm_warptiling2(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {

    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T _As[2 * BM * BK];
    __shared__ T _Bs[2 * BK * BN];
    T *As = _As, *Bs = _Bs;
    T *As_copy = _As + BM * BK, *Bs_copy = _Bs + BK * BN;

    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int numThreads = BM * BN / (TM * TN);
    assert(BM * BK % (numThreads * 4) == 0);
    assert(TN % 4 == 0);
    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int t_row = threadIdx.x / (BN / TN);
    const int t_col = threadIdx.x % (BN / TN);

    const int a_row = threadIdx.x / (BK / 4);
    const int a_col = threadIdx.x % (BK / 4);
    // const int stepa = numThreads / (BK / 4);

    const int b_row = threadIdx.x / (BN / 4);
    const int b_col = threadIdx.x % (BN / 4);
    // const int stepb = numThreads / (BN / 4);


    T accum[TM * TN] = {.0};
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};

    float4 tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row, a_col * 4, K)])[0];
    float4 tmp1 = reinterpret_cast<const float4 *>(&B[MAP(b_row, b_col * 4, N)])[0];
    // As[MAP(a_row + i, a_col, BK)] = A[MAP(a_row + i, a_col, K)];
    // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
    As_copy[MAP(a_col * 4, a_row, BM)] = tmp.x;
    As_copy[MAP(a_col * 4 + 1, a_row, BM)] = tmp.y;
    As_copy[MAP(a_col * 4 + 2, a_row, BM)] = tmp.z;
    As_copy[MAP(a_col * 4 + 3, a_row, BM)] = tmp.w;

    // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
    reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row, b_col * 4, BN)])[0] = tmp1;

    A += BK;
    B += BK * N;
    swap(As, As_copy);
    swap(Bs, Bs_copy);
    __syncthreads();

    // #pragma unroll
    for (int bk = BK; bk < K; bk += BK) {

        tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row, a_col * 4, K)])[0];
        tmp1 = reinterpret_cast<const float4 *>(&B[MAP(b_row, b_col * 4, N)])[0];
        // #pragma unroll
        for (int k = 0; k < BK; ++k) {
            reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM)])[0];
            reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM)])[0];
            // reinterpret_cast<float2 *>(&A_reg[0])[0] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4), BM)])[0];
            // reinterpret_cast<float2 *>(&A_reg[0])[1] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM / 4, BM)])[0];
            // reinterpret_cast<float2 *>(&A_reg[0])[2] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM / 2, BM)])[0];
            // reinterpret_cast<float2 *>(&A_reg[0])[3] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM * 3 / 4, BM)])[0];
            reinterpret_cast<float2 *>(&B_reg[0])[0] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4), BN)])[0];
            reinterpret_cast<float2 *>(&B_reg[0])[1] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN / 4, BN)])[0];
            reinterpret_cast<float2 *>(&B_reg[0])[2] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN / 2, BN)])[0];
            reinterpret_cast<float2 *>(&B_reg[0])[3] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN * 3 / 4, BN)])[0];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
            #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }
        As_copy[MAP(a_col * 4, a_row, BM)] = tmp.x;
        As_copy[MAP(a_col * 4 + 1, a_row, BM)] = tmp.y;
        As_copy[MAP(a_col * 4 + 2, a_row, BM)] = tmp.z;
        As_copy[MAP(a_col * 4 + 3, a_row, BM)] = tmp.w;

        reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row, b_col * 4, BN)])[0] = tmp1;
        swap(As, As_copy);
        swap(Bs, Bs_copy);

        __syncthreads();

        A += BK;
        B += BK * N;
        // __syncthreads();
    }
    
    // #pragma unroll
    for (int k = 0; k < BK; ++k) {
        reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM)])[0];
        reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM)])[0];
        // reinterpret_cast<float2 *>(&A_reg[0])[0] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4), BM)])[0];
        // reinterpret_cast<float2 *>(&A_reg[0])[1] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM / 4, BM)])[0];
        // reinterpret_cast<float2 *>(&A_reg[0])[2] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM / 2, BM)])[0];
        // reinterpret_cast<float2 *>(&A_reg[0])[3] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM * 3 / 4, BM)])[0];
        reinterpret_cast<float2 *>(&B_reg[0])[0] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4), BN)])[0];
        reinterpret_cast<float2 *>(&B_reg[0])[1] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN / 4, BN)])[0];
        reinterpret_cast<float2 *>(&B_reg[0])[2] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN / 2, BN)])[0];
        reinterpret_cast<float2 *>(&B_reg[0])[3] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN * 3 / 4, BN)])[0];
        // reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * (TN / 2), BN)])[0];
        // reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * (TN / 2) + BN / 2, BN)])[0];

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
        #pragma unroll
            for (int j = 0; j < TN; ++j) {
                accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
            }
        }
    }
    float2 tmp2;
    #pragma unroll 
    for (int i = 0 ; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp2 = reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2), t_col * TN / 4 + j * (BN / 4), N)])[0];
            tmp2.x = alpha * accum[MAP(i << 2, j << 1, TN)] + beta * tmp2.x;
            tmp2.y = alpha * accum[MAP(i << 2, j << 1 | 1, TN)] + beta * tmp2.y;
            reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2), t_col * TN / 4 + j * (BN / 4), N)])[0] = tmp2;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp2 = reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 1, t_col * TN / 4 + j * (BN / 4), N)])[0];
            tmp2.x = alpha * accum[MAP(i << 2 | 1, j << 1, TN)] + beta * tmp2.x;
            tmp2.y = alpha * accum[MAP(i << 2 | 1, j << 1 | 1, TN)] + beta * tmp2.y;
            reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 1, t_col * TN / 4 + j * (BN / 4), N)])[0] = tmp2;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp2 = reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 2, t_col * TN / 4 + j * (BN / 4), N)])[0];
            tmp2.x = alpha * accum[MAP(i << 2 | 2, j << 1, TN)] + beta * tmp2.x;
            tmp2.y = alpha * accum[MAP(i << 2 | 2, j << 1 | 1, TN)] + beta * tmp2.y;
            reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 2, t_col * TN / 4 + j * (BN / 4), N)])[0] = tmp2;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp2 = reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 3, t_col * TN / 4 + j * (BN / 4), N)])[0];
            tmp2.x = alpha * accum[MAP(i << 2 | 3, j << 1, TN)] + beta * tmp2.x;
            tmp2.y = alpha * accum[MAP(i << 2 | 3, j << 1 | 1, TN)] + beta * tmp2.y;
            reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 3, t_col * TN / 4 + j * (BN / 4), N)])[0] = tmp2;
        }
    }
}

template<const int BM, const int BN, const int BK, const int TM, const int TN, class T>
__global__ void  my_gemm(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {

    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T _As[2 * (BM + 4) * BK];
    __shared__ T _Bs[2 * BK * BN];
    T *As = _As, *Bs = _Bs;
    T *As_copy = _As + (BM + 4) * BK, *Bs_copy = _Bs + BK * BN;
    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int numThreads = BM * BN / (TM * TN);
    assert(BM * BK % (numThreads * 4) == 0);
    assert(TN % 4 == 0);
    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int t_row = threadIdx.x / (BN / TN);
    const int t_col = threadIdx.x % (BN / TN);

    const int a_row = threadIdx.x / (BK / 4);
    const int a_col = threadIdx.x % (BK / 4);
    // const int stepa = numThreads / (BK / 4);

    const int b_row = threadIdx.x / (BN / 4);
    const int b_col = threadIdx.x % (BN / 4);
    // const int stepb = numThreads / (BN / 4);


    T accum[TM * TN] = {.0};
    // float4 tmp, tmp1;

    {
        float4 tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row, a_col * 4, K)])[0];
        float4 tmp1 = reinterpret_cast<const float4 *>(&B[MAP(b_row, b_col * 4, N)])[0];

        // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];
        As_copy[MAP(a_col * 4, a_row, BM + 4)] = tmp.x;
        As_copy[MAP(a_col * 4 + 1, a_row, BM + 4)] = tmp.y;
        As_copy[MAP(a_col * 4 + 2, a_row, BM + 4)] = tmp.z;
        As_copy[MAP(a_col * 4 + 3, a_row, BM + 4)] = tmp.w;

        // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
        reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row, b_col * 4, BN)])[0] = tmp1;
        A += BK;
        B += BK * N;
        swap(As, As_copy);
        swap(Bs, Bs_copy);
        __syncthreads();
    }

    #pragma unroll
    for (int bk = BK; bk < K; bk += BK) {

        float4 tmp = reinterpret_cast<const float4 *>(&A[MAP(a_row, a_col * 4, K)])[0];
        float4 tmp1 = reinterpret_cast<const float4 *>(&B[MAP(b_row, b_col * 4, N)])[0];
        T A_reg[TM] = {.0};
        T B_reg[TN] = {.0};
        // #pragma unroll
        for (int k = 0; k < BK; ++k) {
            reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM + 4)])[0];
            reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM + 4)])[0];
            // reinterpret_cast<float2 *>(&A_reg[0])[0] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4), BM)])[0];
            // reinterpret_cast<float2 *>(&A_reg[0])[1] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM / 4, BM)])[0];
            // reinterpret_cast<float2 *>(&A_reg[0])[2] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM / 2, BM)])[0];
            // reinterpret_cast<float2 *>(&A_reg[0])[3] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM * 3 / 4, BM)])[0];
            reinterpret_cast<float2 *>(&B_reg[0])[0] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4), BN)])[0];
            reinterpret_cast<float2 *>(&B_reg[0])[1] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN / 4, BN)])[0];
            reinterpret_cast<float2 *>(&B_reg[0])[2] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN / 2, BN)])[0];
            reinterpret_cast<float2 *>(&B_reg[0])[3] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN * 3 / 4, BN)])[0];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
            #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }
        As_copy[MAP(a_col * 4, a_row, BM + 4)] = tmp.x;
        As_copy[MAP(a_col * 4 + 1, a_row, BM + 4)] = tmp.y;
        As_copy[MAP(a_col * 4 + 2, a_row, BM + 4)] = tmp.z;
        As_copy[MAP(a_col * 4 + 3, a_row, BM + 4)] = tmp.w;

        reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row, b_col * 4, BN)])[0] = tmp1;
        swap(As, As_copy);
        swap(Bs, Bs_copy);

        __syncthreads();

        A += BK;
        B += BK * N;
        // __syncthreads();
    }
    
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};
    // #pragma unroll
    for (int k = 0; k < BK; ++k) {
        reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM + 4)])[0];
        reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM + 4)])[0];
        // reinterpret_cast<float2 *>(&A_reg[0])[0] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4), BM)])[0];
        // reinterpret_cast<float2 *>(&A_reg[0])[1] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM / 4, BM)])[0];
        // reinterpret_cast<float2 *>(&A_reg[0])[2] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM / 2, BM)])[0];
        // reinterpret_cast<float2 *>(&A_reg[0])[3] = reinterpret_cast<float2 *> (&As[MAP(k, t_row * (TM / 4) + BM * 3 / 4, BM)])[0];
        reinterpret_cast<float2 *>(&B_reg[0])[0] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4), BN)])[0];
        reinterpret_cast<float2 *>(&B_reg[0])[1] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN / 4, BN)])[0];
        reinterpret_cast<float2 *>(&B_reg[0])[2] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN / 2, BN)])[0];
        reinterpret_cast<float2 *>(&B_reg[0])[3] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * (TN / 4) + BN * 3 / 4, BN)])[0];
        // reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * (TN / 2), BN)])[0];
        // reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * (TN / 2) + BN / 2, BN)])[0];

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
        #pragma unroll
            for (int j = 0; j < TN; ++j) {
                accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
            }
        }
    }
    float2 tmp2;
    #pragma unroll 
    for (int i = 0 ; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp2 = reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2), t_col * TN / 4 + j * (BN / 4), N)])[0];
            tmp2.x = alpha * accum[MAP(i << 2, j << 1, TN)] + beta * tmp2.x;
            tmp2.y = alpha * accum[MAP(i << 2, j << 1 | 1, TN)] + beta * tmp2.y;
            reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2), t_col * TN / 4 + j * (BN / 4), N)])[0] = tmp2;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp2 = reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 1, t_col * TN / 4 + j * (BN / 4), N)])[0];
            tmp2.x = alpha * accum[MAP(i << 2 | 1, j << 1, TN)] + beta * tmp2.x;
            tmp2.y = alpha * accum[MAP(i << 2 | 1, j << 1 | 1, TN)] + beta * tmp2.y;
            reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 1, t_col * TN / 4 + j * (BN / 4), N)])[0] = tmp2;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp2 = reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 2, t_col * TN / 4 + j * (BN / 4), N)])[0];
            tmp2.x = alpha * accum[MAP(i << 2 | 2, j << 1, TN)] + beta * tmp2.x;
            tmp2.y = alpha * accum[MAP(i << 2 | 2, j << 1 | 1, TN)] + beta * tmp2.y;
            reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 2, t_col * TN / 4 + j * (BN / 4), N)])[0] = tmp2;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp2 = reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 3, t_col * TN / 4 + j * (BN / 4), N)])[0];
            tmp2.x = alpha * accum[MAP(i << 2 | 3, j << 1, TN)] + beta * tmp2.x;
            tmp2.y = alpha * accum[MAP(i << 2 | 3, j << 1 | 1, TN)] + beta * tmp2.y;
            reinterpret_cast<float2 *>(&C[MAP(t_row * TM / 2 + i * (BM / 2) + 3, t_col * TN / 4 + j * (BN / 4), N)])[0] = tmp2;
        }
    }
}

const int WARP_SUM = 32, WM = 4;
const int WN = WARP_SUM / WM;
// const int WMITER = 2, WNITER = 2;


template<const int BM, const int BN, const int BK, const int TM, const int TN, const int WM, const int WN, const int WMITER, const int WNITER, class T>
__global__ void my_gemm2(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {
    
    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T _As[2 * BM * BK];
    __shared__ T _Bs[2 * BK * BN];
    T *As = _As, *Bs = _Bs;
    T *As_copy = _As + BM * BK, *Bs_copy = _Bs + BK * BN;

    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int warp_id = threadIdx.x / WARP_SUM;
    const int warp_row = warp_id / (BN / TN / WN);
    const int warp_col = warp_id % (BN / TN / WN);
    const int numThreads = BM * BN / (TM * TN);

    // assert(BM * BK % (numThreads * 4) == 0);
    assert(TM == WMITER * 4);
    assert(TN == WNITER * 4);
    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int tid = threadIdx.x % WARP_SUM;
    const int t_row = tid / WN + warp_row * WM;
    const int t_col = tid % WN + warp_col * WN;

    const int a_row = threadIdx.x / (BK / 4);
    const int a_col = threadIdx.x % (BK / 4);
    const int stepa = numThreads / (BK / 4);

    const int b_row = threadIdx.x / (BN / 4);
    const int b_col = threadIdx.x % (BN / 4);
    const int stepb = numThreads / (BN / 4);

    T accum[TM * TN] = {.0};
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};

    {
        float4 tmpa[BM / stepa];
        float4 tmpb[BK / stepb]; 
        #pragma unroll
        for (int i = 0; i < BM / stepa; ++i) {
            tmpa[i] = reinterpret_cast<const float4*> (&A[MAP(a_row + i * stepa, a_col * 4, K)])[0];
        }
        #pragma unroll
        for (int i = 0; i < BK / stepb; ++i) {
            tmpb[i] = reinterpret_cast<const float4*> (&B[MAP(b_row + i * stepb, b_col * 4, N)])[0];
        }
        // As[MAP(a_row + i, a_col, BK)] = A[MAP(a_row + i, a_col, K)];
        // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];

        #pragma unroll
        for (int i = 0; i < BM / stepa; ++i) {
            As_copy[MAP(a_col * 4 + 0, a_row + i * stepa, BM)] = tmpa[i].x;
            As_copy[MAP(a_col * 4 + 1, a_row + i * stepa, BM)] = tmpa[i].y;
            As_copy[MAP(a_col * 4 + 2, a_row + i * stepa, BM)] = tmpa[i].z;
            As_copy[MAP(a_col * 4 + 3, a_row + i * stepa, BM)] = tmpa[i].w;
        }

        // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
        #pragma unroll
        for (int i = 0; i < BK / stepb; ++i) {
            reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row + i * stepb, b_col * 4, BN)])[0] = tmpb[i];
        }
    }

    A += BK;
    B += BK * N;
    swap(As, As_copy);
    swap(Bs, Bs_copy);
    __syncthreads();

    #pragma unroll
    for (int bk = BK; bk < K; bk += BK) {

        float4 tmpa[BM / stepa];
        float4 tmpb[BK / stepb]; 
        #pragma unroll
        for (int i = 0; i < BM / stepa; ++i) {
            tmpa[i] = reinterpret_cast<const float4*> (&A[MAP(a_row + i * stepa, a_col * 4, K)])[0];
        }
        #pragma unroll
        for (int i = 0; i < BK / stepb; ++i) {
            tmpb[i] = reinterpret_cast<const float4*> (&B[MAP(b_row + i * stepb, b_col * 4, N)])[0];
        }
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < WMITER; ++i) {
                reinterpret_cast<float4 *>(&A_reg[0])[i] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / WMITER + i * BM / WMITER, BM)])[0];
            }
            #pragma unroll
            for (int i = 0; i < WNITER; ++i) {
                reinterpret_cast<float4 *>(&B_reg[0])[i] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / WNITER + i * BN / WNITER, BN)])[0];
            }
            // reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM)])[0];
            // reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM)])[0];
            // reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2, BN)])[0];
            // reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2 + BN / 2, BN)])[0];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
            #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < BM / stepa; ++i) {
            As_copy[MAP(a_col * 4 + 0, a_row + i * stepa, BM)] = tmpa[i].x;
            As_copy[MAP(a_col * 4 + 1, a_row + i * stepa, BM)] = tmpa[i].y;
            As_copy[MAP(a_col * 4 + 2, a_row + i * stepa, BM)] = tmpa[i].z;
            As_copy[MAP(a_col * 4 + 3, a_row + i * stepa, BM)] = tmpa[i].w;
        }

        // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
        #pragma unroll
        for (int i = 0; i < BK / stepb; ++i) {
            reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row + i * stepb, b_col * 4, BN)])[0] = tmpb[i];
        }

        swap(As, As_copy);
        swap(Bs, Bs_copy);
        A += BK;
        B += BK * N;
        __syncthreads();

        // __syncthreads();
    }
    
    // #pragma unroll
    for (int k = 0; k < BK; ++k) {
        #pragma unroll
        for (int i = 0; i < WMITER; ++i) {
            reinterpret_cast<float4 *>(&A_reg[0])[i] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / WMITER + i * BM / WMITER, BM)])[0];
        }
        #pragma unroll
        for (int i = 0; i < WNITER; ++i) {
            reinterpret_cast<float4 *>(&B_reg[0])[i] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / WNITER + i * BN / WNITER, BN)])[0];
        }
        // reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM)])[0];
        // reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM)])[0];
        // reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2, BN)])[0];
        // reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2 + BN / 2, BN)])[0];

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
        #pragma unroll
            for (int j = 0; j < TN; ++j) {
                accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
            }
        }
    }

    C += MAP(t_row * TM / WMITER, t_col * TN / WNITER, N);
    #pragma unroll
    for (int wmiter = 0; wmiter < WMITER; ++wmiter) {
            // float *_C = C;
            // C += MAP(wmiter * BM / WMITER, wniter * BN / WNITER, N);
    #pragma unroll
        for (int wniter = 0; wniter < WNITER; ++wniter) {
            float4 tmp[2];
            float4 *tmpc_copy = tmp + 1, *tmpc = tmp;
            tmpc[0] = reinterpret_cast<float4 *>(&C[MAP(wmiter * BM / WMITER, wniter * BN / WNITER, N)])[0];
            #pragma unroll
            for (int i = 0; i < TM / WMITER - 1; ++i) {
                tmpc_copy[0] = reinterpret_cast<float4 *>(&C[MAP(wmiter * BM / WMITER + i + 1, wniter * BN / WNITER, N)])[0];
                const int id = MAP(wmiter * TM / WMITER + i, wniter * TN / WNITER, TN);
                tmpc[0].x = alpha * accum[id + 0] + beta * tmpc[0].x;
                tmpc[0].y = alpha * accum[id + 1] + beta * tmpc[0].y;
                tmpc[0].z = alpha * accum[id + 2] + beta * tmpc[0].z;
                tmpc[0].w = alpha * accum[id + 3] + beta * tmpc[0].w;
                reinterpret_cast<float4 *>(&C[MAP(wmiter * BM / WMITER + i, wniter * BN / WNITER, N)])[0] = tmpc[0];
                swap(tmpc, tmpc_copy);
            }
            const int id = MAP(wmiter * TM / WMITER + (TM / WMITER) - 1, wniter * TN / WNITER, TN);
            tmpc[0].x = alpha * accum[id + 0] + beta * tmpc[0].x;
            tmpc[0].y = alpha * accum[id + 1] + beta * tmpc[0].y;
            tmpc[0].z = alpha * accum[id + 2] + beta * tmpc[0].z;
            tmpc[0].w = alpha * accum[id + 3] + beta * tmpc[0].w;
            reinterpret_cast<float4 *>(&C[MAP(wmiter * BM / WMITER + (TM / WMITER) - 1, wniter * BN / WNITER, N)])[0] = tmpc[0];
            // C = _C;
        }
    }
}

template<const int BM, const int BN, const int BK, const int TM, const int TN, const int WM, const int WN, const int WMITER, const int WNITER, class T>
__global__ void my_gemm3(int M, int N, int K, float alpha,
    const T * __restrict__ A, const T * __restrict__ B, float beta,
     T * __restrict__ C) {
    
    const int c_row = blockIdx.y;
    const int c_col = blockIdx.x;
    __shared__ T _As[2 * (BM + 4) * BK];
    __shared__ T _Bs[2 * BK * BN];
    T *As = _As, *Bs = _Bs;
    T *As_copy = _As + (BM + 4) * BK, *Bs_copy = _Bs + BK * BN;

    A += c_row * BM * K;
    B += c_col * BN;
    C += c_row * BM * N + c_col * BN;

    const int warp_id = threadIdx.x / WARP_SUM;
    const int warp_row = warp_id / (BN / TN / WN);
    const int warp_col = warp_id % (BN / TN / WN);
    const int numThreads = BM * BN / (TM * TN);

    // assert(BM * BK % (numThreads * 4) == 0);
    assert(TM == WMITER * 4);
    assert(TN == WNITER * 2);
    // assert(blockDim.x == numThreads);
    // assert(BK <= numThreads);
    // assert(BN <= numThreads);
    const int tid = threadIdx.x % WARP_SUM;
    const int t_row = tid / WN + warp_row * WM;
    const int t_col = tid % WN + warp_col * WN;

    const int a_row = threadIdx.x / (BK / 4);
    const int a_col = threadIdx.x % (BK / 4);
    const int stepa = numThreads / (BK / 4);

    const int b_row = threadIdx.x / (BN / 4);
    const int b_col = threadIdx.x % (BN / 4);
    const int stepb = numThreads / (BN / 4);

    T accum[TM * TN] = {.0};
    T A_reg[TM] = {.0};
    T B_reg[TN] = {.0};

    {
        float4 tmpa[BM / stepa];
        float4 tmpb[BK / stepb]; 
        #pragma unroll
        for (int i = 0; i < BM / stepa; ++i) {
            tmpa[i] = reinterpret_cast<const float4*> (&A[MAP(a_row + i * stepa, a_col * 4, K)])[0];
        }
        #pragma unroll
        for (int i = 0; i < BK / stepb; ++i) {
            tmpb[i] = reinterpret_cast<const float4*> (&B[MAP(b_row + i * stepb, b_col * 4, N)])[0];
        }
        // As[MAP(a_row + i, a_col, BK)] = A[MAP(a_row + i, a_col, K)];
        // reinterpret_cast<float4 *>(&As[MAP(a_row + i, a_col * 4, BK)])[0] = reinterpret_cast<const float4 *>(&A[MAP(a_row + i, a_col * 4, K)])[0];

        #pragma unroll
        for (int i = 0; i < BM / stepa; ++i) {
            As_copy[MAP(a_col * 4 + 0, a_row + i * stepa, BM + 4)] = tmpa[i].x;
            As_copy[MAP(a_col * 4 + 1, a_row + i * stepa, BM + 4)] = tmpa[i].y;
            As_copy[MAP(a_col * 4 + 2, a_row + i * stepa, BM + 4)] = tmpa[i].z;
            As_copy[MAP(a_col * 4 + 3, a_row + i * stepa, BM + 4)] = tmpa[i].w;
        }

        // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
        #pragma unroll
        for (int i = 0; i < BK / stepb; ++i) {
            reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row + i * stepb, b_col * 4, BN)])[0] = tmpb[i];
        }
    }

    A += BK;
    B += BK * N;
    swap(As, As_copy);
    swap(Bs, Bs_copy);
    __syncthreads();

    // #pragma unroll
    for (int bk = BK; bk < K; bk += BK) {

        float4 tmpa[BM / stepa];
        float4 tmpb[BK / stepb]; 
        #pragma unroll
        for (int i = 0; i < BM / stepa; ++i) {
            tmpa[i] = reinterpret_cast<const float4*> (&A[MAP(a_row + i * stepa, a_col * 4, K)])[0];
        }
        #pragma unroll
        for (int i = 0; i < BK / stepb; ++i) {
            tmpb[i] = reinterpret_cast<const float4*> (&B[MAP(b_row + i * stepb, b_col * 4, N)])[0];
        }
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < WMITER; ++i) {
                reinterpret_cast<float4 *>(&A_reg[0])[i] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / WMITER + i * BM / WMITER, BM + 4)])[0];
            }
            #pragma unroll
            for (int i = 0; i < WNITER; ++i) {
                reinterpret_cast<float2 *>(&B_reg[0])[i] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * TN / WNITER + i * BN / WNITER, BN)])[0];
            }
            // reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM)])[0];
            // reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM)])[0];
            // reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2, BN)])[0];
            // reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2 + BN / 2, BN)])[0];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
            #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < BM / stepa; ++i) {
            As_copy[MAP(a_col * 4 + 0, a_row + i * stepa, BM + 4)] = tmpa[i].x;
            As_copy[MAP(a_col * 4 + 1, a_row + i * stepa, BM + 4)] = tmpa[i].y;
            As_copy[MAP(a_col * 4 + 2, a_row + i * stepa, BM + 4)] = tmpa[i].z;
            As_copy[MAP(a_col * 4 + 3, a_row + i * stepa, BM + 4)] = tmpa[i].w;
        }

        // Bs[MAP(b_row + i, b_col, BN)] = B[MAP(b_row + i, b_col, N)];
        #pragma unroll
        for (int i = 0; i < BK / stepb; ++i) {
            reinterpret_cast<float4 *>(&Bs_copy[MAP(b_row + i * stepb, b_col * 4, BN)])[0] = tmpb[i];
        }

        swap(As, As_copy);
        swap(Bs, Bs_copy);
        A += BK;
        B += BK * N;
        __syncthreads();

        // __syncthreads();
    }
    
    // #pragma unroll
    for (int k = 0; k < BK; ++k) {
        #pragma unroll
        for (int i = 0; i < WMITER; ++i) {
            reinterpret_cast<float4 *>(&A_reg[0])[i] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / WMITER + i * BM / WMITER, BM + 4)])[0];
        }
        #pragma unroll
        for (int i = 0; i < WNITER; ++i) {
            reinterpret_cast<float2 *>(&B_reg[0])[i] = reinterpret_cast<float2 *> (&Bs[MAP(k, t_col * TN / WNITER + i * BN / WNITER, BN)])[0];
        }
        // reinterpret_cast<float4 *>(&A_reg[0])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2, BM)])[0];
        // reinterpret_cast<float4 *>(&A_reg[4])[0] = reinterpret_cast<float4 *> (&As[MAP(k, t_row * TM / 2 + BM / 2, BM)])[0];
        // reinterpret_cast<float4 *>(&B_reg[0])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2, BN)])[0];
        // reinterpret_cast<float4 *>(&B_reg[4])[0] = reinterpret_cast<float4 *> (&Bs[MAP(k, t_col * TN / 2 + BN / 2, BN)])[0];

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
        #pragma unroll
            for (int j = 0; j < TN; ++j) {
                accum[MAP(i, j, TN)] += A_reg[i] * B_reg[j];
            }
        }
    }

    C += MAP(t_row * TM / WMITER, t_col * TN / WNITER, N);
    #pragma unroll
    for (int wmiter = 0; wmiter < WMITER; ++wmiter) {
            // float *_C = C;
            // C += MAP(wmiter * BM / WMITER, wniter * BN / WNITER, N);
        #pragma unroll
        for (int wniter = 0; wniter < WNITER; ++wniter) {
            float2 tmp[2];
            float2 *tmpc_copy = tmp + 1, *tmpc = tmp;
            tmpc[0] = reinterpret_cast<float2 *>(&C[MAP(wmiter * BM / WMITER, wniter * BN / WNITER, N)])[0];
            #pragma unroll
            for (int i = 0; i < TM / WMITER - 1; ++i) {
                tmpc_copy[0] = reinterpret_cast<float2 *>(&C[MAP(wmiter * BM / WMITER + i + 1, wniter * BN / WNITER, N)])[0];
                const int id = MAP(wmiter * TM / WMITER + i, wniter * TN / WNITER, TN);
                tmpc[0].x = alpha * accum[id + 0] + beta * tmpc[0].x;
                tmpc[0].y = alpha * accum[id + 1] + beta * tmpc[0].y;
                reinterpret_cast<float2 *>(&C[MAP(wmiter * BM / WMITER + i, wniter * BN / WNITER, N)])[0] = tmpc[0];
                swap(tmpc, tmpc_copy);
            }
            const int id = MAP(wmiter * TM / WMITER + (TM / WMITER) - 1, wniter * TN / WNITER, TN);
            tmpc[0].x = alpha * accum[id + 0] + beta * tmpc[0].x;
            tmpc[0].y = alpha * accum[id + 1] + beta * tmpc[0].y;
            reinterpret_cast<float2 *>(&C[MAP(wmiter * BM / WMITER + (TM / WMITER) - 1, wniter * BN / WNITER, N)])[0] = tmpc[0];
            // C = _C;
        }
    }
}


int main(void) {
    // printf("\nKernal = gemm_native\n");
    const int M_list[15] = {128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384};
    const int N_list[15] = {128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384};
    const int K_list[15] = {1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 2048, 1024, 1024, 1024, 1024, 1024, 1024};
    
    const int outer_repeat = 2, inner_repeat = 1;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = gemm_2d_tile;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = sgemm2DBlocktiling;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = gemm_vectorize;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = sgemmVectorize;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = gemm_bank_conflict_free;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = sgemmResolveBankConflicts;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = sgemmResolveBankExtraCol;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = gemm_double_buffer;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = gemm_warptiling;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = gemm_warptiling2;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = my_gemm<128, 128, 8, 8, 8>;
    void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = my_gemm2<128, 128, 8, 8, 8, 4, 8, 2, 2>;
    // void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *) = my_gemm3<128, 256, 8, 8, 16, 2, 16, 2, 8>;

    
    for (int i = 0; i < 2; ++i) {
        int M = 512, N = 512, K = 1024;
        dim3 blockDim((BN * BM) / TN / TM);
        // dim3 blockDim(128);
        dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
        // printf("%d\n", gridDim.y);
        float max_error = testError(gpuSgemm, M, N, K, blockDim, gridDim);
        printf("Max Error rate= %f\n", max_error);
    }

    const int TESTNUM = 8;

    for (int i = 6; i < TESTNUM; i++) {
        const int M = M_list[i], N = N_list[i], K = K_list[i];

        dim3 blockDim(BN / TN * BM / TM);
        // dim3 blockDim(128);
        dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);

        double max_sec = 0.0;
        double min_sec = DBL_MAX;
        double total_sec = 0.0;

        for (int j = 0; j < outer_repeat; j++) {
            double this_sec = testPerformance(gpuSgemm, gridDim, blockDim, M, N, K, inner_repeat) * 1000;
            max_sec = max(max_sec, this_sec);
            min_sec = min(min_sec, this_sec);
            total_sec += this_sec;
        }

        double avg_sec = total_sec / outer_repeat;
        double avg_Gflops = ((double)M) * N * K * 2 / 1024 / 1024 / 1024 / avg_sec * 1000;

        printf("M N K = %6d %6d %6d, Time = %12.8lf(min) %12.8lf(avg) %12.8lf(max) ms, AVG Performance = %10.4lf Gflops\n", M, N, K, min_sec, avg_sec, max_sec, avg_Gflops);
    }
    return 0;
}


float testError(void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *), 
            const int M, const int N, const int K, const dim3 &blockDim, const dim3 &gridDim) {

    const float alpha = 0.5, beta = 0.5;

    size_t size_a = M * K * sizeof(float);
    size_t size_b = K * N * sizeof(float);
    size_t size_c = M * N * sizeof(float);

    float *h_a, *h_b, *h_c, *d_a, *d_b, *d_c, *h_d_c;
    h_a = (float *)malloc(size_a);
    h_b = (float *)malloc(size_b);
    h_c = (float *)malloc(size_c);
    cudaMalloc(&d_a, size_a);
    cudaMalloc(&d_b, size_b);
    cudaMalloc(&d_c, size_c);
    h_d_c = (float *)malloc(size_c);

    srand(time(0));
    for (int i = 0; i < M * K; i++) {
        h_a[i] = rand() % 5 + 1.;
        // h_a[i] = rand() / float(RAND_MAX);
    }
    for (int i = 0; i < K * N; i++) {
        h_b[i] = rand() % 3 + 1.;
        // h_b[i] = rand() / float(RAND_MAX);
    }
    for (int i = 0; i < M * N; ++i) {
        h_c[i] = rand() % 2 + 1;
        // h_c[i] = 0;
        // h_c[i] = rand() / float(RAND_MAX);
    }
    cudaMemset(d_c, 15, size_c);


    cudaMemcpy(d_a, h_a, size_a, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, h_c, size_c, cudaMemcpyHostToDevice);
    gpuSgemm<<<gridDim, blockDim>>>(M, N, K, alpha, d_a, d_b, beta, d_c);
    cudaMemcpy(h_d_c, d_c, size_c, cudaMemcpyDeviceToHost);

    cpuSgemm(M, N, K, alpha, h_a, h_b, beta, h_c);

    float max_error = 0.0;
    // for (int i = 0; i < 32; ++i) {
    //     printf("%f %f\n", h_d_c[i], h_c[i]);
    // }
    for (int i = 0; i < M * N; i++) {
        float this_error = abs(h_d_c[i] - h_c[i]);
        max_error = this_error / max(h_d_c[i], h_c[i]);
    }

    free(h_a);
    free(h_b);
    free(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_d_c);

    return max_error;
}


float testPerformance(
    void (*gpuSgemm) (const int, const int, const int, const float, const float *, const float *, const float, float *),
    dim3 gridDim, dim3 blockDim, const int M, const int N, const int K, const int repeat) {

    size_t size_a = M * K * sizeof(float);
    size_t size_b = K * N * sizeof(float);
    size_t size_c = M * N * sizeof(float);
    const float alpha = 0.5f, beta = 0.5f;
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, size_a);
    cudaMalloc(&d_b, size_b);
    cudaMalloc(&d_c, size_c);

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cudaEventRecord(start);
    for (int i = 0; i < repeat; i++)
        gpuSgemm<<<gridDim, blockDim>>>(M, N, K, alpha, d_a, d_b, beta, d_c);
    cudaEventRecord(end);
    cudaEventSynchronize(end);

    float msec, sec;
    cudaEventElapsedTime(&msec, start, end);
    sec = msec / 1000.0 / repeat;

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return sec;
}


