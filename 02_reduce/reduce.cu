#include "error.cuh"
#include <stdio.h>

// #ifdef USE_DP
//     typedef double real;
// #else
//     typedef float real;
// #endif
typedef int real;
typedef real T;

const int NUM_REPEATS = 3;
const int N = 1 << 25;
const int M = sizeof(real) * N;
const int BLOCK_SIZE = 256;

real reduce(const real *x, const int n);

void timing(real *h_x, real *d_x, const size_t n, const int method);

int main(void)
{
    real *h_x = (real *) malloc(M);
    for (int n = 0; n < N; ++n)
    {
        h_x[n] = 2;
    }
    real *d_x;
    CHECK(cudaMalloc(&d_x, M));

    // printf("\nUsing global memory only:\n");
    // timing(h_x, d_x, 0);
    // printf("\nUsing static shared memory:\n");
    // timing(h_x, d_x, 1);
    // printf("\nUsing dynamic shared memory:\n");
    // timing(h_x, d_x, 2);
    int kernel_sum = 6;
    for (int i = 0; i < kernel_sum; ++i) {
        timing(h_x, d_x, N, i);
    }

    free(h_x);
    CHECK(cudaFree(d_x));
    return 0;
}

real reduce(const real *x, const int n)
{
    real sum = 0.0;
    for (int i = 0; i < n; ++i)
    {
        sum += x[i];
    }
    return sum;
}



void __global__ reduce_global(real *d_x, real *d_y)
{
    const int tid = threadIdx.x;
    real *x = d_x + blockDim.x * blockIdx.x;

    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1)
    {
        if (tid < offset)
        {
            x[tid] += x[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        d_y[blockIdx.x] = x[0];
    }
}

void __global__ reduce_shared(real *d_x, real *d_y)
{
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ real s_y[128];
    s_y[tid] = (idx < N) ? d_x[idx] : 0.0;
    __syncthreads();

    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1)
    {

        if (tid < offset)
        {
            s_y[tid] += s_y[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        d_y[blockIdx.x] = s_y[0];
    }
}

void __global__ reduce_dynamic(real *d_x, real *d_y)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n = bid * blockDim.x + tid;
    extern __shared__ real s_y[];
    s_y[tid] = (n < N) ? d_x[n] : 0.0;
    __syncthreads();

    for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1)
    {

        if (tid < offset)
        {
            s_y[tid] += s_y[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        d_y[bid] = s_y[0];
    }
}

template<class T>
__global__ void atomic_sum_kernel(T *result, const T *input, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(result, input[idx]);
    }
}

template<class T>
__global__ void reduce_warp_global_kernel(T *result, const T *input, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    unsigned int lane_id = tid % 32; // Warp内线程ID
    if (lane_id == 0) {
        T warp_sum = 0;

        for (int i = 0; i < 32; ++i) {
            for (int j = idx + i; j < n; j += blockDim.x * gridDim.x) {
                warp_sum += input[j];
            }
        }

        atomicAdd(result, warp_sum);
    }
}

template<class T>
__global__ void reduce_block_global_kernel(T *result, const T *input, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    if (tid == 0) {
        T block_sum = 0;

        for (int i = 0; i < blockDim.x; ++i) {
            for (int j = idx + i; j < n; j += blockDim.x * gridDim.x) {
                block_sum += input[j];
            }
        }

        atomicAdd(result, block_sum);
    }
}

template<class T>
__global__ void reduce_smem_tree_kernel(T *result, const T *input, size_t n) {
    extern __shared__ T smem[];
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    smem[tid] = (idx < n) ? input[idx] : 0;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, smem[0]);
    }
}

template<class T>
__global__ void reduce_warp_shfl_register_kernel(T *result, const T *input, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;

    T sum = 0;
    for (size_t i = idx; i < n; i += blockDim.x * gridDim.x) {
        sum += input[i];
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }

    if (tid % 32 == 0) {
        atomicAdd(result, sum);
    }
}

template<class T>
__device__ T warp_reduce(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

template<class T>
__global__ void reduce_warp_shuffle_kernel(T *result, const T *input, size_t n) {
    extern __shared__ T smem[];
    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + tid;

    T sum = 0;
    for (size_t i = idx; i < n; i += blockDim.x * gridDim.x) {
        sum += input[i];
    }

    T warp_sum = warp_reduce(sum);

    if (tid % 32 == 0) {
        smem[tid / 32] = warp_sum; // 每个warp的第一个线程将结果写入共享内存
    }
    __syncthreads();

    if (tid < 32) {
        T block_sum = (tid < (blockDim.x / 32)) ? smem[tid] : 0; // 只有前几个线程参与最终的reduce
        block_sum = warp_reduce(block_sum); // 最终reduce

        if (tid == 0) {
            atomicAdd(result, block_sum);
        }
    }
}

template<class T>
T reduce_kernel(T *d_x, const size_t n, const int method) {
    dim3 block_size(BLOCK_SIZE);
    dim3 grid_size((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    size_t smem_size = block_size.x * sizeof(T);
    T *d_result;
    CHECK(cudaMalloc(&d_result, sizeof(T)));
    CHECK(cudaMemset(d_result, 0, sizeof(T)));

    switch (method) {
        case 0:
            printf("\nUsing atomic add:\n");
            atomic_sum_kernel<<<grid_size, block_size>>>(d_result, d_x, n);
            break;
        case 1:
            printf("\nUsing reduce warp atomic add:\n");
            reduce_warp_global_kernel<<<grid_size, block_size>>>(d_result, d_x, n);
            break;
        case 2:
            printf("\nUsing reduce block atomic add:\n");    
            reduce_block_global_kernel<<<grid_size, block_size>>>(d_result, d_x, n);
            break;
        case 3:
            printf("\nUsing reduce smem tree add:\n");    
            reduce_smem_tree_kernel<<<grid_size, block_size, smem_size>>>(d_result, d_x, n);
            break;
        case 4:
            printf("\nUsing reduce shfl register add:\n");    
            reduce_warp_shfl_register_kernel<<<grid_size, block_size>>>(d_result, d_x, n);
            break;
        case 5:
            printf("\nUsing reduce smem shfl add:\n");    
            reduce_warp_shuffle_kernel<<<grid_size, block_size, (block_size.x / 32) * sizeof(T)>>>(d_result, d_x, n);
            break;
        default :
            exit(1);
    }
    T *h_result = (T *)malloc(sizeof(T));
    CHECK(cudaMemcpy(h_result, d_result, sizeof(T), cudaMemcpyDeviceToHost));
    T res = *h_result;
    free(h_result);
    CHECK(cudaFree(d_result));

    return res;
}

// real reduce(real *d_x, const int method, const size_t n)
// {
//     int grid_size = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
//     const int ymem = sizeof(real) * grid_size;
//     const int smem = sizeof(real) * BLOCK_SIZE;
//     real *d_y;
//     CHECK(cudaMalloc(&d_y, ymem));
//     real *h_y = (real *) malloc(ymem);

//     switch (method)
//     {
//         case 0:
//             reduce_global<<<grid_size, BLOCK_SIZE>>>(d_x, d_y);
//             break;
//         case 1:
//             reduce_shared<<<grid_size, BLOCK_SIZE>>>(d_x, d_y);
//             break;
//         case 2:
//             reduce_dynamic<<<grid_size, BLOCK_SIZE, smem>>>(d_x, d_y);
//             break;
//         default:
//             printf("Error: wrong method\n");
//             exit(1);
//             break;
//     }

//     CHECK(cudaMemcpy(h_y, d_y, ymem, cudaMemcpyDeviceToHost));

//     real result = 0.0;
//     for (int n = 0; n < grid_size; ++n)
//     {
//         result += h_y[n];
//     }

//     free(h_y);
//     CHECK(cudaFree(d_y));
//     return result;
// }

void timing(real *h_x, real *d_x, const size_t n, const int method)
{
    real sum = 0;

    for (int repeat = 0; repeat < NUM_REPEATS; ++repeat)
    {
        CHECK(cudaMemcpy(d_x, h_x, M, cudaMemcpyHostToDevice));

        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        cudaEventQuery(start);

        sum = reduce_kernel(d_x, n, method);

        CHECK(cudaEventRecord(stop));

        CHECK(cudaEventSynchronize(stop));
        float elapsed_time;
        CHECK(cudaEventElapsedTime(&elapsed_time, start, stop));
        printf("Time = %g ms.\n", elapsed_time);

        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
    }

    printf("sum = %d.\n", sum);
    T ans = reduce(h_x, n);
    printf("ans = %d.\n", ans);
    printf("verify : %s\n", fabs(ans - sum) < 1e-8 ? "OK" : "WA");
}


