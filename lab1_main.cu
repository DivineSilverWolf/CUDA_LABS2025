#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>

#define N 1000000000
#define PI 3.14159265358979323846

// Макрос для проверки ошибок CUDA
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(err__));           \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ================= CUDA-ядра =================

__global__ void sinfKernel_fast(float *arr, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n)
        arr[i] = __sinf((i % 360) * PI / 180.0f);
}

__global__ void sinfKernel(float *arr, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n)
        arr[i] = sinf((i % 360) * PI / 180.0f);
}

__global__ void sinKernel(float *arr, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n)
        arr[i] = sinf((i % 360) * PI / 180.0f);   // можно sinf, точность та же, быстрее
}

__global__ void sinKernel_double(double *arr, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n)
        arr[i] = sin((i % 360) * PI / 180.0);
}

// ============== функции для ошибки ==============

__host__ float computeError_float(const float *arr, int n) {
    double err = 0.0;
    for (int i = 0; i < n; i++) {
        double exact = sin((i % 360) * PI / 180.0);
        err += fabs((float)exact - arr[i]);
    }
    return (float)(err / n);
}

__host__ double computeError_double(const double *arr, int n) {
    double err = 0.0;
    for (int i = 0; i < n; i++) {
        double exact = sin((i % 360) * PI / 180.0);
        err += fabs(exact - arr[i]);
    }
    return err / n;
}

// ============== запуск ядра + измерение ==============

template <typename T>
void runKernel(T *h_arr, T *d_arr, int n,
               void (*kernel)(T *, int),
               const char *name)
{
    const int threadsPerBlock = 512;
    const int blocksPerGrid   = (n + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Время работы ядра
    CUDA_CHECK(cudaEventRecord(start));
    kernel<<<blocksPerGrid, threadsPerBlock>>>(d_arr, n);
    CUDA_CHECK(cudaGetLastError());             // проверяем запуск ядра
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));
    printf("%s kernel time: %.3f ms\n", name, kernel_ms);

    // Время копирования с устройства на хост
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(h_arr, d_arr, n * sizeof(T),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float copy_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&copy_ms, start, stop));
    printf("%s copy   time: %.3f ms\n", name, copy_ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

int main() {
    int n = N;

    // ---------- FLOAT ----------
    printf("\n=== FLOAT ===\n");

    size_t size_float = n * sizeof(float);
    float *h_arr_f = (float *)malloc(size_float);
    if (!h_arr_f) {
        fprintf(stderr, "Host malloc failed for float array\n");
        return EXIT_FAILURE;
    }

    float *d_arr_f = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_arr_f, size_float));

    runKernel(h_arr_f, d_arr_f, n, sinKernel, "sin");
    printf("sin  error : %e\n", computeError_float(h_arr_f, n));

    runKernel(h_arr_f, d_arr_f, n, sinfKernel, "sinf");
    printf("sinf error : %e\n", computeError_float(h_arr_f, n));

    runKernel(h_arr_f, d_arr_f, n, sinfKernel_fast, "__sinf");
    printf("__sinf error: %e\n", computeError_float(h_arr_f, n));

    CUDA_CHECK(cudaFree(d_arr_f));
    free(h_arr_f);

    // ---------- DOUBLE ----------
    printf("\n=== DOUBLE ===\n");

    size_t size_double = n * sizeof(double);
    double *h_arr_d = (double *)malloc(size_double);
    if (!h_arr_d) {
        fprintf(stderr, "Host malloc failed for double array\n");
        return EXIT_FAILURE;
    }

    double *d_arr_d = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_arr_d, size_double));

    runKernel(h_arr_d, d_arr_d, n, sinKernel_double, "double sin");
    printf("double sin error: %e\n", computeError_double(h_arr_d, n));

    CUDA_CHECK(cudaFree(d_arr_d));
    free(h_arr_d);

    CUDA_CHECK(cudaDeviceReset());
    return 0;
}
