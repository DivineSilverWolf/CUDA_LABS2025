// filters.cu
// Пример наложения фильтров на изображение с использованием CUDA
//  - 3 фильтра: размытие, выделение границ, удаление шума (медианный)
//  - два варианта: через разделяемую память и через текстуры (texture objects, CUDA 12+)
//  - формат изображений: PPM (P3 или P6, RGB, до 8 бит)

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <iomanip>
#include <cstdlib>
#include <sstream>

using namespace std;

// Утилита для проверки ошибок CUDA
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            cerr << "CUDA error: " << cudaGetErrorString(err)              \
                 << " at " << __FILE__ << ":" << __LINE__ << endl;         \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

// Размер блока и тайла для shared memory
#define BLOCK_W 16
#define BLOCK_H 16

// Общие утилиты для device/host
__host__ __device__ inline unsigned char clampToByte(int v)
{
    if (v < 0)   v = 0;
    if (v > 255) v = 255;
    return static_cast<unsigned char>(v);
}

// Медиана 9-ти значений (для медианного фильтра)
__device__ unsigned char median9(unsigned char v[9])
{
    for (int i = 0; i < 9; ++i)
    {
        for (int j = i + 1; j < 9; ++j)
        {
            if (v[j] < v[i])
            {
                unsigned char tmp = v[i];
                v[i] = v[j];
                v[j] = tmp;
            }
        }
    }
    return v[4]; // медиана
}

// Загрузка тайла в разделяемую память (shared memory)
__device__ void loadSharedTile(const uchar4* input,
                               uchar4 tile[BLOCK_H + 2][BLOCK_W + 2],
                               int width, int height,
                               int x, int y)
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    const uchar4 zero = make_uchar4(0, 0, 0, 255);

    // Центр тайла
    if (x < width && y < height)
        tile[ty + 1][tx + 1] = input[y * width + x];
    else
        tile[ty + 1][tx + 1] = zero;

    // Левый "хало"-столбец
    if (tx == 0)
    {
        int xLeft = x - 1;
        if (xLeft >= 0 && y < height)
            tile[ty + 1][0] = input[y * width + xLeft];
        else
            tile[ty + 1][0] = zero;
    }

    // Правый "хало"-столбец
    if (tx == BLOCK_W - 1)
    {
        int xRight = x + 1;
        if (xRight < width && y < height)
            tile[ty + 1][BLOCK_W + 1] = input[y * width + xRight];
        else
            tile[ty + 1][BLOCK_W + 1] = zero;
    }

    // Верхняя строка
    if (ty == 0)
    {
        int yTop = y - 1;
        if (yTop >= 0 && x < width)
            tile[0][tx + 1] = input[yTop * width + x];
        else
            tile[0][tx + 1] = zero;
    }

    // Нижняя строка
    if (ty == BLOCK_H - 1)
    {
        int yBottom = y + 1;
        if (yBottom < height && x < width)
            tile[BLOCK_H + 1][tx + 1] = input[yBottom * width + x];
        else
            tile[BLOCK_H + 1][tx + 1] = zero;
    }

    // Четыре угла "хало"
    if (tx == 0 && ty == 0)
    {
        int xx = x - 1;
        int yy = y - 1;
        if (xx >= 0 && yy >= 0)
            tile[0][0] = input[yy * width + xx];
        else
            tile[0][0] = zero;
    }
    if (tx == BLOCK_W - 1 && ty == 0)
    {
        int xx = x + 1;
        int yy = y - 1;
        if (xx < width && yy >= 0)
            tile[0][BLOCK_W + 1] = input[yy * width + xx];
        else
            tile[0][BLOCK_W + 1] = zero;
    }
    if (tx == 0 && ty == BLOCK_H - 1)
    {
        int xx = x - 1;
        int yy = y + 1;
        if (xx >= 0 && yy < height)
            tile[BLOCK_H + 1][0] = input[yy * width + xx];
        else
            tile[BLOCK_H + 1][0] = zero;
    }
    if (tx == BLOCK_W - 1 && ty == BLOCK_H - 1)
    {
        int xx = x + 1;
        int yy = y + 1;
        if (xx < width && yy < height)
            tile[BLOCK_H + 1][BLOCK_W + 1] = input[yy * width + xx];
        else
            tile[BLOCK_H + 1][BLOCK_W + 1] = zero;
    }
}

// 1. ФИЛЬТР РАЗМЫТИЯ - вариант с разделяемой памятью
__global__ void blurSharedKernel(const uchar4* input,
                                 uchar4* output,
                                 int width, int height)
{
    __shared__ uchar4 tile[BLOCK_H + 2][BLOCK_W + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x  = blockIdx.x * BLOCK_W + tx;
    int y  = blockIdx.y * BLOCK_H + ty;

    loadSharedTile(input, tile, width, height, x, y);

    __syncthreads();

    if (x >= width || y >= height)
        return;

    int r = 0, g = 0, b = 0;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            uchar4 p = tile[ty + 1 + dy][tx + 1 + dx];
            r += p.x;
            g += p.y;
            b += p.z;
        }
    }

    uchar4 out;
    out.x = static_cast<unsigned char>(r / 9);
    out.y = static_cast<unsigned char>(g / 9);
    out.z = static_cast<unsigned char>(b / 9);
    out.w = 255;

    output[y * width + x] = out;
}

// 2. ФИЛЬТР ВЫДЕЛЕНИЯ ГРАНИЦ (Sobel) - shared memory
__global__ void edgeSharedKernel(const uchar4* input,
                                 uchar4* output,
                                 int width, int height)
{
    __shared__ uchar4 tile[BLOCK_H + 2][BLOCK_W + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x  = blockIdx.x * BLOCK_W + tx;
    int y  = blockIdx.y * BLOCK_H + ty;

    loadSharedTile(input, tile, width, height, x, y);

    __syncthreads();

    if (x >= width || y >= height)
        return;

    int kx[3][3] = {
            { -1,  0,  1 },
            { -2,  0,  2 },
            { -1,  0,  1 }
    };
    int ky[3][3] = {
            {  1,  2,  1 },
            {  0,  0,  0 },
            { -1, -2, -1 }
    };

    int gx_r = 0, gy_r = 0;
    int gx_g = 0, gy_g = 0;
    int gx_b = 0, gy_b = 0;

    for (int j = -1; j <= 1; ++j)
    {
        for (int i = -1; i <= 1; ++i)
        {
            uchar4 p = tile[ty + 1 + j][tx + 1 + i];
            int wx = kx[j + 1][i + 1];
            int wy = ky[j + 1][i + 1];

            gx_r += wx * p.x;
            gy_r += wy * p.x;
            gx_g += wx * p.y;
            gy_g += wy * p.y;
            gx_b += wx * p.z;
            gy_b += wy * p.z;
        }
    }

    int magR = abs(gx_r) + abs(gy_r);
    int magG = abs(gx_g) + abs(gy_g);
    int magB = abs(gx_b) + abs(gy_b);

    uchar4 out;
    out.x = clampToByte(magR);
    out.y = clampToByte(magG);
    out.z = clampToByte(magB);
    out.w = 255;

    output[y * width + x] = out;
}

// 3. ФИЛЬТР УДАЛЕНИЯ ШУМА (медианный 3x3) - shared memory
__global__ void denoiseSharedKernel(const uchar4* input,
                                    uchar4* output,
                                    int width, int height)
{
    __shared__ uchar4 tile[BLOCK_H + 2][BLOCK_W + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x  = blockIdx.x * BLOCK_W + tx;
    int y  = blockIdx.y * BLOCK_H + ty;

    loadSharedTile(input, tile, width, height, x, y);

    __syncthreads();

    if (x >= width || y >= height)
        return;

    unsigned char vr[9], vg[9], vb[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            uchar4 p = tile[ty + 1 + dy][tx + 1 + dx];
            vr[idx] = p.x;
            vg[idx] = p.y;
            vb[idx] = p.z;
            ++idx;
        }
    }

    uchar4 out;
    out.x = median9(vr);
    out.y = median9(vg);
    out.z = median9(vb);
    out.w = 255;

    output[y * width + x] = out;
}

// Варианты с ТЕКСТУРНЫМИ ОБЪЕКТАМИ (texture objects, CUDA 12+)

// 1. Размытие - вариант с texture object
__global__ void blurTextureKernel(cudaTextureObject_t texObj,
                                  uchar4* output,
                                  int width, int height)
{
    int x = blockIdx.x * BLOCK_W + threadIdx.x;
    int y = blockIdx.y * BLOCK_H + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int r = 0, g = 0, b = 0;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            uchar4 p = tex2D<uchar4>(texObj, x + dx + 0.5f, y + dy + 0.5f);
            r += p.x;
            g += p.y;
            b += p.z;
        }
    }

    uchar4 out;
    out.x = static_cast<unsigned char>(r / 9);
    out.y = static_cast<unsigned char>(g / 9);
    out.z = static_cast<unsigned char>(b / 9);
    out.w = 255;

    output[y * width + x] = out;
}

// 2. Выделение границ (Sobel) - вариант с texture object
__global__ void edgeTextureKernel(cudaTextureObject_t texObj,
                                  uchar4* output,
                                  int width, int height)
{
    int x = blockIdx.x * BLOCK_W + threadIdx.x;
    int y = blockIdx.y * BLOCK_H + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int kx[3][3] = {
            { -1,  0,  1 },
            { -2,  0,  2 },
            { -1,  0,  1 }
    };
    int ky[3][3] = {
            {  1,  2,  1 },
            {  0,  0,  0 },
            { -1, -2, -1 }
    };

    int gx_r = 0, gy_r = 0;
    int gx_g = 0, gy_g = 0;
    int gx_b = 0, gy_b = 0;

    for (int j = -1; j <= 1; ++j)
    {
        for (int i = -1; i <= 1; ++i)
        {
            uchar4 p = tex2D<uchar4>(texObj, x + i + 0.5f, y + j + 0.5f);
            int wx = kx[j + 1][i + 1];
            int wy = ky[j + 1][i + 1];

            gx_r += wx * p.x;  gy_r += wy * p.x;
            gx_g += wx * p.y;  gy_g += wy * p.y;
            gx_b += wx * p.z;  gy_b += wy * p.z;
        }
    }

    int magR = abs(gx_r) + abs(gy_r);
    int magG = abs(gx_g) + abs(gy_g);
    int magB = abs(gx_b) + abs(gy_b);

    uchar4 out;
    out.x = clampToByte(magR);
    out.y = clampToByte(magG);
    out.z = clampToByte(magB);
    out.w = 255;

    output[y * width + x] = out;
}

// 3. Медианный фильтр (удаление шума) - вариант с texture object
__global__ void denoiseTextureKernel(cudaTextureObject_t texObj,
                                     uchar4* output,
                                     int width, int height)
{
    int x = blockIdx.x * BLOCK_W + threadIdx.x;
    int y = blockIdx.y * BLOCK_H + threadIdx.y;

    if (x >= width || y >= height)
        return;

    unsigned char vr[9], vg[9], vb[9];
    int idx = 0;

    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            uchar4 p = tex2D<uchar4>(texObj, x + dx + 0.5f, y + dy + 0.5f);
            vr[idx] = p.x;
            vg[idx] = p.y;
            vb[idx] = p.z;
            ++idx;
        }
    }

    uchar4 out;
    out.x = median9(vr);
    out.y = median9(vg);
    out.z = median9(vb);
    out.w = 255;

    output[y * width + x] = out;
}

// Чтение PPM (P3 или P6) в host-память
bool readPPM(const std::string& filename, int& width, int& height, std::vector<uchar4>& data)
{
    std::ifstream file(filename.c_str(), std::ios::binary);
    if (!file)
    {
        std::cerr << "Cannot open file: " << filename << std::endl;
        return false;
    }

    // 1. Читаем magic ("P3" или "P6")
    std::string magic;
    file >> magic;
    if (magic != "P3" && magic != "P6")
    {
        std::cerr << "Unsupported PPM format (need P3 or P6)." << std::endl;
        return false;
    }

    // Добиваем остаток строки после magic (до конца первой строки)
    std::string line;
    std::getline(file, line);

    // 2. Считываем width, height, maxval, игнорируя комментарии '#'
    int w = 0, h = 0, maxval = 0;
    std::vector<int> headerValues;
    headerValues.reserve(3);

    while (headerValues.size() < 3 && std::getline(file, line))
    {
        // Обрезаем комментарий начиная с '#'
        std::size_t hashPos = line.find('#');
        if (hashPos != std::string::npos)
            line = line.substr(0, hashPos);

        // Парсим числа из строки
        std::stringstream ss(line);
        int v;
        while (ss >> v)
        {
            headerValues.push_back(v);
            if (headerValues.size() == 3)
                break;
        }
    }

    if (headerValues.size() < 3)
    {
        std::cerr << "Failed to read PPM header (width/height/maxval)." << std::endl;
        return false;
    }

    w      = headerValues[0];
    h      = headerValues[1];
    maxval = headerValues[2];

    if (w <= 0 || h <= 0 || maxval <= 0 || maxval > 255)
    {
        std::cerr << "Invalid PPM header or unsupported maxval: " << maxval << std::endl;
        return false;
    }

    width  = w;
    height = h;

    std::size_t numPixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    data.resize(numPixels);

    if (magic == "P6")
    {
        // бинарный PPM
        std::vector<unsigned char> rgb(numPixels * 3);

        file.read(reinterpret_cast<char*>(rgb.data()), rgb.size());
        if (!file)
        {
            std::cerr << "Failed to read P6 PPM pixel data." << std::endl;
            return false;
        }

        for (std::size_t i = 0; i < numPixels; ++i)
        {
            data[i].x = rgb[3 * i + 0];
            data[i].y = rgb[3 * i + 1];
            data[i].z = rgb[3 * i + 2];
            data[i].w = 255;
        }
    }
    else // magic == "P3"
    {
        // ASCII PPM
        for (std::size_t i = 0; i < numPixels; ++i)
        {
            int r = 0, g = 0, b = 0;
            if (!(file >> r >> g >> b))
            {
                std::cerr << "Failed to read P3 PPM pixel data." << std::endl;
                return false;
            }

            data[i].x = static_cast<unsigned char>((r * 255 + maxval / 2) / maxval);
            data[i].y = static_cast<unsigned char>((g * 255 + maxval / 2) / maxval);
            data[i].z = static_cast<unsigned char>((b * 255 + maxval / 2) / maxval);
            data[i].w = 255;
        }
    }

    return true;
}

// Запись PPM (P3, ASCII) из host-памяти
bool writePPM(const string& filename, int width, int height, const vector<uchar4>& data)
{
    ofstream file(filename.c_str());
    if (!file)
    {
        cerr << "Cannot open file for writing: " << filename << endl;
        return false;
    }

    // Пишем как P3 (ASCII)
    file << "P3\n" << width << " " << height << "\n255\n";

    size_t numPixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    for (size_t i = 0; i < numPixels; ++i)
    {
        file << static_cast<int>(data[i].x) << ' '
             << static_cast<int>(data[i].y) << ' '
             << static_cast<int>(data[i].z);

        // Для читаемости - по одной строке на каждый пиксель строки изображения
        if ((i + 1) % width == 0)
            file << '\n';
        else
            file << ' ';
    }

    if (!file)
    {
        cerr << "Failed to write PPM pixel data." << endl;
        return false;
    }

    return true;
}

// Функции запуска фильтров + замер времени
float runBlurShared(const uchar4* d_in, uchar4* d_out, int w, int h,
                    dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    blurSharedKernel<<<grid, block>>>(d_in, d_out, w, h);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

float runEdgeShared(const uchar4* d_in, uchar4* d_out, int w, int h,
                    dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    edgeSharedKernel<<<grid, block>>>(d_in, d_out, w, h);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

float runDenoiseShared(const uchar4* d_in, uchar4* d_out, int w, int h,
                       dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    denoiseSharedKernel<<<grid, block>>>(d_in, d_out, w, h);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

// Варианты с texture object
float runBlurTexture(cudaTextureObject_t texObj,
                     uchar4* d_out, int w, int h,
                     dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    blurTextureKernel<<<grid, block>>>(texObj, d_out, w, h);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

float runEdgeTexture(cudaTextureObject_t texObj,
                     uchar4* d_out, int w, int h,
                     dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    edgeTextureKernel<<<grid, block>>>(texObj, d_out, w, h);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

float runDenoiseTexture(cudaTextureObject_t texObj,
                        uchar4* d_out, int w, int h,
                        dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    denoiseTextureKernel<<<grid, block>>>(texObj, d_out, w, h);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

// Функция сравнения фильтров (по времени)
void compareFilter(const string& name, float tShared, float tTex)
{
    cout << fixed << setprecision(3);
    cout << "Фильтр: " << name << endl;
    cout << "  shared memory : " << tShared << " ms" << endl;
    cout << "  texture       : " << tTex    << " ms" << endl;
    if (tTex > 0.0f)
        cout << "  ratio (shared/texture) = " << (tShared / tTex) << endl;
    cout << endl;
}

// Вспомогательная функция для имён выходных файлов
string makeOutputName(const string& base, const string& suffix)
{
    // Ищем последний '.' чтобы отделить расширение
    size_t dotPos = base.find_last_of('.');
    if (dotPos == string::npos)
    {
        // Без точки: просто добавим _suffix и расширение .ppm
        return base + "_" + suffix + ".ppm";
    }
    else
    {
        string name = base.substr(0, dotPos);
        string ext  = base.substr(dotPos); // включая точку
        return name + "_" + suffix + ext;
    }
}

int main(int argc, char** argv)
{
    system("chcp 65001");
    if (argc != 3)
    {
        cerr << "Usage: " << argv[0] << " input.ppm output_base.ppm" << endl;
        cerr << "Example: " << argv[0] << " input.ppm result.ppm" << endl;
        cerr << "Result files: result_blur_shared.ppm, result_blur_tex.ppm, ..." << endl;
        return EXIT_FAILURE;
    }

    string inputFile  = argv[1];
    string outputBase = argv[2];

    int width = 0, height = 0;
    vector<uchar4> hInput;

    if (!readPPM(inputFile, width, height, hInput))
    {
        cerr << "Failed to read input image." << endl;
        return EXIT_FAILURE;
    }

    cout << "Loaded image: " << width << " x " << height << endl;

    size_t numPixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    size_t bytes     = numPixels * sizeof(uchar4);

    // Память для варианта с shared memory
    uchar4* dInput  = nullptr;
    uchar4* dOutput = nullptr;

    CUDA_CHECK(cudaMalloc(&dInput,  bytes));
    CUDA_CHECK(cudaMalloc(&dOutput, bytes));
    CUDA_CHECK(cudaMemcpy(dInput, hInput.data(), bytes, cudaMemcpyHostToDevice));

    // cudaArray + texture object для варианта с текстурами
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uchar4>();
    cudaArray* dArray = nullptr;
    CUDA_CHECK(cudaMallocArray(&dArray, &channelDesc, width, height));

    CUDA_CHECK(cudaMemcpy2DToArray(dArray, 0, 0,
                                   hInput.data(), width * sizeof(uchar4),
                                   width * sizeof(uchar4), height,
                                   cudaMemcpyHostToDevice));

    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = dArray;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0]   = cudaAddressModeClamp;
    texDesc.addressMode[1]   = cudaAddressModeClamp;
    texDesc.filterMode       = cudaFilterModePoint;
    texDesc.readMode         = cudaReadModeElementType;
    texDesc.normalizedCoords = false;

    cudaTextureObject_t texObj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    dim3 block(BLOCK_W, BLOCK_H);
    dim3 grid((width  + BLOCK_W - 1) / BLOCK_W,
              (height + BLOCK_H - 1) / BLOCK_H);

    vector<uchar4> hOut(numPixels);

    // 1. Размытие
    float blurSharedMs = runBlurShared(dInput, dOutput, width, height, grid, block);
    CUDA_CHECK(cudaMemcpy(hOut.data(), dOutput, bytes, cudaMemcpyDeviceToHost));
    writePPM(makeOutputName(outputBase, "blur_shared"), width, height, hOut);

    float blurTexMs = runBlurTexture(texObj, dOutput, width, height, grid, block);
    CUDA_CHECK(cudaMemcpy(hOut.data(), dOutput, bytes, cudaMemcpyDeviceToHost));
    writePPM(makeOutputName(outputBase, "blur_tex"), width, height, hOut);

    compareFilter("Размытие", blurSharedMs, blurTexMs);

    // 2. Выделение границ
    float edgeSharedMs = runEdgeShared(dInput, dOutput, width, height, grid, block);
    CUDA_CHECK(cudaMemcpy(hOut.data(), dOutput, bytes, cudaMemcpyDeviceToHost));
    writePPM(makeOutputName(outputBase, "edge_shared"), width, height, hOut);

    float edgeTexMs = runEdgeTexture(texObj, dOutput, width, height, grid, block);
    CUDA_CHECK(cudaMemcpy(hOut.data(), dOutput, bytes, cudaMemcpyDeviceToHost));
    writePPM(makeOutputName(outputBase, "edge_tex"), width, height, hOut);

    compareFilter("Выделение границ (Sobel)", edgeSharedMs, edgeTexMs);

    // 3. Медианный фильтр (удаление шума)
    float denoiseSharedMs = runDenoiseShared(dInput, dOutput, width, height, grid, block);
    CUDA_CHECK(cudaMemcpy(hOut.data(), dOutput, bytes, cudaMemcpyDeviceToHost));
    writePPM(makeOutputName(outputBase, "denoise_shared"), width, height, hOut);

    float denoiseTexMs = runDenoiseTexture(texObj, dOutput, width, height, grid, block);
    CUDA_CHECK(cudaMemcpy(hOut.data(), dOutput, bytes, cudaMemcpyDeviceToHost));
    writePPM(makeOutputName(outputBase, "denoise_tex"), width, height, hOut);

    compareFilter("Удаление шума (медианный 3x3)", denoiseSharedMs, denoiseTexMs);

    // Освобождаем ресурсы
    CUDA_CHECK(cudaDestroyTextureObject(texObj));
    CUDA_CHECK(cudaFreeArray(dArray));
    CUDA_CHECK(cudaFree(dInput));
    CUDA_CHECK(cudaFree(dOutput));

    CUDA_CHECK(cudaDeviceReset());

    return EXIT_SUCCESS;
}
