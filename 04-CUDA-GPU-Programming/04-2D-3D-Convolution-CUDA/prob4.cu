#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <numeric>
#include <sys/time.h>

#define THRESHOLD (std::numeric_limits<float>::epsilon())

using std::cerr;
using std::cout;
using std::endl;

#define cudaCheckError(ans)               \
  {                                       \
    gpuAssert((ans), __FILE__, __LINE__); \
  }
inline void gpuAssert(cudaError_t code, const char *file, int line,
                      bool abort = true)
{
  if (code != cudaSuccess)
  {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

const uint64_t N = (1 << 8);
const uint64_t filter_dim = (7);
// const uint64_t N = (3);
// const uint64_t filter_dim = (2);

// TODO: Edit the function definition as required
__global__ void kernel2D_basic(const float *input, float *output, const float *filter, int N, int K)
{
  int i = blockIdx.y * blockDim.y + threadIdx.y; // row
  int j = blockIdx.x * blockDim.x + threadIdx.x; // col

  int r = K / 2; // padding radius

  if (i >= r && i < N - (K - r - 1) && j >= r && j < N - (K - r - 1))
  {
    float sum = 0.0f;
    for (int fi = 0; fi < K; ++fi)
    {
      for (int fj = 0; fj < K; ++fj)
      {
        int ni = i + fi - r;
        int nj = j + fj - r;
        sum += input[ni * N + nj] * filter[fi * K + fj];
      }
    }
    output[i * N + j] = sum;
  }
}

__constant__ float d_filter[49]; // max filter size 7x7

__global__ void kernel2D_opt(const float *input, float *output, int N, int K)
{
  int r = K / 2; // filter radius

  // Thread indices
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int bx = blockIdx.x * blockDim.x;
  int by = blockIdx.y * blockDim.y;

  // Output coordinates
  int j = bx + tx; // col
  int i = by + ty; // row

  // Shared memory tile
  extern __shared__ float tile[];
  int tile_size = blockDim.x + K - 1; // tile width including halo

  // Each thread loads 1 or more elements into shared memory
  for (int y = ty; y < blockDim.y + K - 1; y += blockDim.y)
  {
    for (int x = tx; x < blockDim.x + K - 1; x += blockDim.x)
    {
      int global_i = by + y - r;
      int global_j = bx + x - r;

      if (global_i >= 0 && global_i < N && global_j >= 0 && global_j < N)
        tile[y * tile_size + x] = input[global_i * N + global_j];
      else
        tile[y * tile_size + x] = 0.0f; // zero-padding
    }
  }

  __syncthreads();

  // Only threads that correspond to valid output elements compute convolution
  if (i >= r && i < N - (K - r - 1) && j >= r && j < N - (K - r - 1))
  {
    float sum = 0.0f;

#pragma unroll
    for (int fi = 0; fi < K; ++fi)
    {
#pragma unroll
      for (int fj = 0; fj < K; ++fj)
      {
        sum += tile[(ty + fi) * tile_size + (tx + fj)] * d_filter[fi * K + fj];
      }
    }
    output[i * N + j] = sum;
  }
}

__global__ void kernel3D_basic(const float *input, float *output, const float *filter, int N, int K)
{
  int i = blockIdx.z * blockDim.z + threadIdx.z; // depth (z)
  int j = blockIdx.y * blockDim.y + threadIdx.y; // row (y)
  int k = blockIdx.x * blockDim.x + threadIdx.x; // col (x)

  int pad = K / 2;

  if (i >= pad && i < N - (K - pad - 1) &&
      j >= pad && j < N - (K - pad - 1) &&
      k >= pad && k < N - (K - pad - 1))
  {
    float sum = 0.0f;
    for (int fi = 0; fi < K; ++fi)
    {
      for (int fj = 0; fj < K; ++fj)
      {
        for (int fk = 0; fk < K; ++fk)
        {
          int ni = i + fi - pad;
          int nj = j + fj - pad;
          int nk = k + fk - pad;
          sum += input[ni * N * N + nj * N + nk] *
                 filter[fi * K * K + fj * K + fk];
        }
      }
    }
    output[i * N * N + j * N + k] = sum;
  }
}

__constant__ float d_filter3D[343]; // max 7x7x7

__global__ void kernel3D_opt(const float *input, float *output, int N, int K)
{
  int r = K / 2;
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int tz = threadIdx.z;

  int i = blockIdx.z * blockDim.z + tz; // depth (z)
  int j = blockIdx.y * blockDim.y + ty; // row (y)
  int k = blockIdx.x * blockDim.x + tx; // col (x)

  int tile_dim_x = blockDim.x + K - 1;
  int tile_dim_y = blockDim.y + K - 1;
  int tile_dim_z = blockDim.z + K - 1;

  extern __shared__ float tile[];

  // 3D index in shared memory
  int tile_x = tx + r;
  int tile_y = ty + r;
  int tile_z = tz + r;

  // Load main tile (handle halo + boundaries)
  for (int dz = tz; dz < blockDim.z + K - 1; dz += blockDim.z)
  {
    for (int dy = ty; dy < blockDim.y + K - 1; dy += blockDim.y)
    {
      for (int dx = tx; dx < blockDim.x + K - 1; dx += blockDim.x)
      {
        int gi = blockIdx.z * blockDim.z + dz - r;
        int gj = blockIdx.y * blockDim.y + dy - r;
        int gk = blockIdx.x * blockDim.x + dx - r;

        int s_idx = dz * tile_dim_y * tile_dim_x + dy * tile_dim_x + dx;
        if (gi >= 0 && gi < N && gj >= 0 && gj < N && gk >= 0 && gk < N)
          tile[s_idx] = input[gi * N * N + gj * N + gk];
        else
          tile[s_idx] = 0.0f; // zero-padding
      }
    }
  }

  __syncthreads();

  // Only compute valid outputs
  if (i >= r && i < N - (K - r - 1) &&
      j >= r && j < N - (K - r - 1) &&
      k >= r && k < N - (K - r - 1))
  {

    float sum = 0.0f;
    for (int fi = 0; fi < K; ++fi)
    {
      for (int fj = 0; fj < K; ++fj)
      {
        for (int fk = 0; fk < K; ++fk)
        {
          int s_idx = (tile_z + fi - r) * tile_dim_y * tile_dim_x +
                      (tile_y + fj - r) * tile_dim_x +
                      (tile_x + fk - r);
          sum += tile[s_idx] * d_filter3D[fi * K * K + fj * K + fk];
        }
      }
    }
    output[i * N * N + j * N + k] = sum;
  }
}

__host__ void check_result(const float ***w_ref, const float ***w_opt)
{
  double maxdiff = 0.0;
  int numdiffs = 0;

  for (uint64_t i = 0; i < N; i++)
  {
    for (uint64_t j = 0; j < N; j++)
    {
      for (uint64_t k = 0; k < N; k++)
      {
        double this_diff =
            w_ref[i + N * j + N * N * k] - w_opt[i + N * j + N * N * k];
        if (std::fabs(this_diff) > THRESHOLD)
        {
          numdiffs++;
          if (this_diff > maxdiff)
          {
            maxdiff = this_diff;
          }
        }
      }
    }
  }

  if (numdiffs > 0)
  {
    cout << numdiffs << " Diffs found over THRESHOLD " << THRESHOLD
         << "; Max Diff = " << maxdiff << endl;
  }
  else
  {
    cout << "No differences found between base and test versions\n";
  }
}

__host__ void print2D(const float *A)
{
  for (int i = 0; i < N; ++i)
  {
    for (int j = 0; j < N; ++j)
    {
      cout << A[i * N + j] << "\t";
    }
    cout << "\n";
  }
}

void print3D(const float *A)
{
  for (int i = 0; i < N; ++i)
  {
    for (int j = 0; j < N; ++j)
    {
      for (int k = 0; k < N; ++k)
      {
        cout << A[i * N * N + j * N + k] << "\t";
      }
      cout << "\n";
    }
    cout << "\n";
  }
}

double rtclock()
{ // Seconds
  struct timezone Tzp;
  struct timeval Tp;
  int stat;
  stat = gettimeofday(&Tp, &Tzp);
  if (stat != 0)
  {
    cout << "Error return from gettimeofday: " << stat << "\n";
  }
  return (Tp.tv_sec + Tp.tv_usec * 1.0e-6);
}

void cpu_convolution_2d(const float *in, float *out, const float *filter, int N, int K)
{
  int r = K / 2; // integer division
  for (int i = r; i < N - (K - r - 1); ++i)
  {
    for (int j = r; j < N - (K - r - 1); ++j)
    {
      float sum = 0.0f;
      for (int fi = 0; fi < K; ++fi)
      {
        for (int fj = 0; fj < K; ++fj)
        {
          int ni = i + fi - r;
          int nj = j + fj - r;
          sum += in[ni * N + nj] * filter[fi * K + fj];
        }
      }
      out[i * N + j] = sum;
    }
  }
}

void cpu_convolution_3d(const float *in, float *out, const float *filter, int N, int K)
{
  int pad = K / 2; // works for both even and odd K

  for (int i = pad; i < N - (K - pad - 1); ++i)
  {
    for (int j = pad; j < N - (K - pad - 1); ++j)
    {
      for (int k = pad; k < N - (K - pad - 1); ++k)
      {
        float sum = 0.0f;

        // Convolution window
        for (int fi = 0; fi < K; ++fi)
        {
          for (int fj = 0; fj < K; ++fj)
          {
            for (int fk = 0; fk < K; ++fk)
            {
              int ni = i + fi - pad;
              int nj = j + fj - pad;
              int nk = k + fk - pad;

              sum += in[ni * N * N + nj * N + nk] *
                     filter[fi * K * K + fj * K + fk];
            }
          }
        }

        out[i * N * N + j * N + k] = sum;
      }
    }
  }
}

__host__ void check_result_2D(const float *ref, const float *opt)
{
  double maxdiff = 0.0;
  int numdiffs = 0;

  for (uint64_t i = 0; i < N; i++)
  {
    for (uint64_t j = 0; j < N; j++)
    {
      double this_diff = ref[i * N + j] - opt[i * N + j];
      if (std::fabs(this_diff) > THRESHOLD)
      {
        numdiffs++;
        if (std::fabs(this_diff) > maxdiff)
        {
          maxdiff = std::fabs(this_diff);
        }
      }
    }
  }

  if (numdiffs > 0)
  {
    cout << numdiffs << " differences found (THRESHOLD = " << THRESHOLD
         << "); Max diff = " << maxdiff << endl;
  }
  else
  {
    cout << "No differences found between base and test versions\n";
  }
}

__host__ void check_result_3D(const float *ref, const float *opt)
{
  double maxdiff = 0.0;
  int numdiffs = 0;

  for (uint64_t i = 0; i < N; i++)
  {
    for (uint64_t j = 0; j < N; j++)
    {
      for (uint64_t k = 0; k < N; k++)
      {
        uint64_t idx = i * N * N + j * N + k;
        double this_diff = ref[idx] - opt[idx];
        if (std::fabs(this_diff) > THRESHOLD)
        {
          numdiffs++;
          if (std::fabs(this_diff) > maxdiff)
            maxdiff = std::fabs(this_diff);
        }
      }
    }
  }

  if (numdiffs > 0)
  {
    cout << numdiffs << " differences found (THRESHOLD = " << THRESHOLD
         << "); Max diff = " << maxdiff << endl;
  }
  else
  {
    cout << "No differences found between base and test versions\n";
  }
}

int main()
{
  // --- 2D Kernel Section ---
  float *cpu_input = new float[N * N]{};
  float *filter_2D = new float[filter_dim * filter_dim]{};
  for (int i = 0; i < filter_dim * filter_dim; ++i)
    filter_2D[i] = 2.0f;
  for (int i = 0; i < N * N; ++i)
    cpu_input[i] = 1.0f;
  
  float *cpu_output = new float[N * N]{0};
  float *gpu_mem_output = new float[N * N]{0};

  // Compute CPU reference convolution
  cpu_convolution_2d(cpu_input, cpu_output, filter_2D, N, filter_dim);

  float *gpu_input;
  float *gpu_output;
  float *gpu_filter_2D;
  cudaMalloc((void **)&gpu_filter_2D, filter_dim * filter_dim * sizeof(float));
  cudaMalloc((void **)&gpu_input, N * N * sizeof(float));
  cudaMalloc((void **)&gpu_output, N * N * sizeof(float));
  cudaMemcpy(gpu_filter_2D, filter_2D, filter_dim * filter_dim * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(gpu_input, cpu_input, N * N * sizeof(float), cudaMemcpyHostToDevice);
  
  dim3 blockDim(8, 8);
  dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
               (N + blockDim.y - 1) / blockDim.y);
               
  double start = rtclock();
  kernel2D_basic<<<gridDim, blockDim>>>(gpu_input, gpu_output, gpu_filter_2D, N, filter_dim);
  cudaCheckError(cudaDeviceSynchronize());
  cudaCheckError(cudaGetLastError());
  double end = rtclock();
  
  cudaMemcpy(gpu_mem_output, gpu_output, N * N * sizeof(float), cudaMemcpyDeviceToHost);
  std::cout<<"Kernel 2D analytics :\n";
  std::cout<<"Correctness : ";check_result_2D(cpu_output, gpu_mem_output);
  float kernel_time = (end - start) * 1000.0f;
  cout << "Kernel2D_basic time (ms): " << kernel_time << "\n";
  std::cout<<"\n";

  // --- Kernel2D_opt ---
  cudaMemcpyToSymbol(d_filter, filter_2D, filter_dim * filter_dim * sizeof(float));

  dim3 blockDim2(8, 8);
  dim3 gridDim2((N + blockDim.x - 1) / blockDim.x,
                (N + blockDim.y - 1) / blockDim.y);

  size_t shared_mem_size = (blockDim2.x + filter_dim - 1) * (blockDim2.y + filter_dim - 1) * sizeof(float);

  // Clear output buffer before timing
  cudaMemset(gpu_output, 0, N * N * sizeof(float)); 
  double start2 = rtclock();
  kernel2D_opt<<<gridDim2, blockDim2, shared_mem_size>>>(gpu_input, gpu_output, N, filter_dim);
  cudaCheckError(cudaDeviceSynchronize());
  cudaCheckError(cudaGetLastError());
  double end2 = rtclock();
  float kernel_time2 = (end2 - start2) * 1000.0f;

  cudaMemcpy(gpu_mem_output, gpu_output, N * N * sizeof(float), cudaMemcpyDeviceToHost);

  std::cout<<"Kernel 2D opt analytics : \n";
  std::cout<<"Correctness : ";check_result_2D(cpu_output, gpu_mem_output);
  cout << "Kernel2D_opt time (ms): " << kernel_time2 << "\n";
  std::cout<<"\n";
  
  // Free 2D GPU memory
  cudaFree(gpu_input);
  cudaFree(gpu_output);
  cudaFree(gpu_filter_2D);

  // --- 3D Kernel Section ---
  float *cpu_input_3D = new float[N * N * N]{};
  float *filter_3D = new float[filter_dim * filter_dim * filter_dim]{};
  for (int i = 0; i < filter_dim * filter_dim * filter_dim; ++i)
    filter_3D[i] = 2.0f;
  for (int i = 0; i < N * N * N; ++i)
    cpu_input_3D[i] = 1.0f;
    
  float *cpu_output_3D = new float[N * N * N]{0};
  float *gpu_mem_output_3D = new float[N * N * N]{0};

  // Compute CPU reference convolution
  cpu_convolution_3d(cpu_input_3D, cpu_output_3D, filter_3D, N, filter_dim);

  float *gpu_input_3D;
  float *gpu_output_3D;
  float *gpu_filter_3D;
  cudaMalloc((void **)&gpu_filter_3D, filter_dim * filter_dim * filter_dim * sizeof(float));
  cudaMalloc((void **)&gpu_input_3D, N * N * N * sizeof(float));
  cudaMalloc((void **)&gpu_output_3D, N * N * N * sizeof(float));
  cudaMemcpy(gpu_filter_3D, filter_3D, filter_dim * filter_dim * filter_dim * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(gpu_input_3D, cpu_input_3D, N * N * N * sizeof(float), cudaMemcpyHostToDevice);
  
  dim3 blockDim3(8, 8, 8);
  dim3 gridDim3((N + blockDim3.x - 1) / blockDim3.x,
                (N + blockDim3.y - 1) / blockDim3.y,
                (N + blockDim3.z - 1) / blockDim3.z);
                
  double start3 = rtclock();
  kernel3D_basic<<<gridDim3, blockDim3>>>(gpu_input_3D, gpu_output_3D, gpu_filter_3D, N, filter_dim);
  cudaCheckError(cudaDeviceSynchronize());
  cudaCheckError(cudaGetLastError());
  double end3 = rtclock();
  
  cudaMemcpy(gpu_mem_output_3D, gpu_output_3D, N * N * N * sizeof(float), cudaMemcpyDeviceToHost);
  std::cout<<"3D kernel analytics : \n";
  std::cout<<"Correctness : ";check_result_3D(cpu_output_3D, gpu_mem_output_3D);
  kernel_time = (end3 - start3) * 1000.0f;
  cout << "Kernel3D_basic time (ms): " << kernel_time << "\n";
  std::cout<<"\n";

  // *** THE BUG WAS HERE: You freed the 3D buffers before using them again ***

  // --- Kernel3D_opt ---
  cudaMemcpyToSymbol(d_filter3D, filter_3D, filter_dim * filter_dim * filter_dim * sizeof(float));

  dim3 blockDim4(8, 8, 8); // small blocks to fit shared memory
  dim3 gridDim4((N + blockDim4.x - 1) / blockDim4.x,
                (N + blockDim4.y - 1) / blockDim4.y,
                (N + blockDim4.z - 1) / blockDim4.z);

  size_t shared_mem_size4 = (blockDim4.x + filter_dim - 1) *
                           (blockDim4.y + filter_dim - 1) *
                           (blockDim4.z + filter_dim - 1) * sizeof(float);
                           
  // Clear output buffer before timing
  cudaMemset(gpu_output_3D, 0, N * N * N * sizeof(float)); 
  double start4 = rtclock();
  kernel3D_opt<<<gridDim4, blockDim4, shared_mem_size4>>>(gpu_input_3D, gpu_output_3D, N, filter_dim);
  cudaCheckError(cudaDeviceSynchronize()); // This was line 520
  cudaCheckError(cudaGetLastError());
  double end4 = rtclock();
  double kernel_time4 = (end4 - start4) * 1000.0f;
  
  cudaMemcpy(gpu_mem_output_3D, gpu_output_3D, N * N * N * sizeof(float), cudaMemcpyDeviceToHost);

  std::cout<<"Kernel 3D opt analytics : \n";
  std::cout<<"Correctness : ";check_result_3D(cpu_output_3D, gpu_mem_output_3D);
  cout << "Kernel3D_opt time (ms): " << kernel_time4 << "\n";
  std::cout<<"\n";

  // --- Cleanup ALL memory at the end ---

  // Free 3D GPU memory
  cudaFree(gpu_input_3D);
  cudaFree(gpu_output_3D);
  cudaFree(gpu_filter_3D);

  // Free 2D CPU memory
  delete[] cpu_input;
  delete[] filter_2D;
  delete[] cpu_output;
  delete[] gpu_mem_output;

  // Free 3D CPU memory
  delete[] cpu_input_3D;
  delete[] filter_3D;
  delete[] cpu_output_3D;
  delete[] gpu_mem_output_3D;

  return EXIT_SUCCESS;
}