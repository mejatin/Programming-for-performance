// problem2.cu
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <numeric>
#include <iterator>
#include <vector>
#include <algorithm>

using std::cerr;
using std::cout;
using std::endl;

using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::duration_cast;
using std::chrono::milliseconds;

const uint64_t N = (1ull << 28); // adjust to test oversubscription
const int BLOCK_SIZE = 256;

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

// simple kernel to add an offset to each element
__global__ void add_offset_kernel(uint32_t *data, size_t n, uint32_t offset)
{
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n)
  {
    data[tid] += offset;
  }
}

// ------------------------------------------------------------------
// Block-level inclusive scan (Kogge-Stone style) in shared memory.
// Writes per-element inclusive scan into d_out and block total into d_block_sums.
// ------------------------------------------------------------------
__global__ void block_scan_kernel(const uint32_t *d_in, uint32_t *d_out, size_t n, uint32_t *d_block_sums)
{
  extern __shared__ uint32_t s_data[]; // size = BLOCK_SIZE * sizeof(uint32_t) at launch
  const int tid = threadIdx.x;
  const size_t gid = (size_t)blockIdx.x * blockDim.x + tid;

  // Load or zero
  s_data[tid] = (gid < n) ? d_in[gid] : 0u;
  __syncthreads();

  // Kogge-Stone inclusive scan (in-place)
  for (int offset = 1; offset < blockDim.x; offset <<= 1)
  {
    uint32_t val = 0u;
    if (tid >= offset) val = s_data[tid - offset];
    __syncthreads();
    s_data[tid] += val;
    __syncthreads();
  }

  if (gid < n)
  {
    d_out[gid] = s_data[tid];
  }

  // last thread writes block total (works even for partial final block)
  if (tid == blockDim.x - 1)
  {
    d_block_sums[blockIdx.x] = s_data[tid];
  }
}

// ------------------------------------------------------------------
// Add the exclusive-scan of block sums to each block's elements.
// We read the offset into shared memory (scalar) and apply to all threads.
// ------------------------------------------------------------------
__global__ void add_block_sums_kernel(uint32_t *d_out, size_t n, const uint32_t *d_scanned_block_sums)
{
  extern __shared__ uint32_t s_data[]; // allocate 1 uint32_t
  if (threadIdx.x == 0)
  {
    s_data[0] = (blockIdx.x > 0) ? d_scanned_block_sums[blockIdx.x - 1] : 0u;
  }
  __syncthreads();

  uint32_t offset = s_data[0];
  const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < n)
  {
    d_out[gid] += offset;
  }
}

// ------------------------------------------------------------------
// host wrapper: hierarchical multi-block inclusive scan.
// Note: This implementation is recursive on the device block-sums array.
// For large arrays this is fine because the block-sum array is small.
// ------------------------------------------------------------------
__host__ void device_inclusive_scan(uint32_t *d_in, uint32_t *d_out, size_t n)
{
  if (n == 0) return;

  size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

  // allocate device memory for block sums (one per block)
  uint32_t *d_block_sums = nullptr;
  uint32_t *d_scanned_block_sums = nullptr;
  cudaCheckError(cudaMalloc(&d_block_sums, num_blocks * sizeof(uint32_t)));

  // Pass 1: block-local scans
  size_t smem_bytes = BLOCK_SIZE * sizeof(uint32_t);
  block_scan_kernel<<<(unsigned)num_blocks, BLOCK_SIZE, smem_bytes>>>(d_in, d_out, n, d_block_sums);
  cudaCheckError(cudaGetLastError());
  // we can't return until block sums are available for next pass; synchronize here
  cudaCheckError(cudaDeviceSynchronize());

  if (num_blocks > 1)
  {
    // Pass 2: scan the block sums (recursively)
    cudaCheckError(cudaMalloc(&d_scanned_block_sums, num_blocks * sizeof(uint32_t)));
    device_inclusive_scan(d_block_sums, d_scanned_block_sums, num_blocks);

    // Pass 3: add scanned block sums (exclusive) back to each block
    add_block_sums_kernel<<<(unsigned)num_blocks, BLOCK_SIZE, sizeof(uint32_t)>>>(d_out, n, d_scanned_block_sums);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaDeviceSynchronize());
  }

  // cleanup
  cudaCheckError(cudaFree(d_block_sums));
  if (d_scanned_block_sums)
    cudaCheckError(cudaFree(d_scanned_block_sums));
}

int main()
{
  cout << "Running with N = " << N << endl;
  const size_t data_size_bytes = (size_t)N * sizeof(uint32_t);

  // NOTE: Be careful with host RAM for large N. If host can't hold N elements,
  // consider streaming from disk or using smaller N for local tests.
  cout << "Allocating host input/output arrays (host memory)..." << endl;

  // Using std::vector (pageable). For maximum host->device bandwidth in CTE,
  // you can use cudaHostAlloc(...) to allocate pinned host memory.
  std::vector<uint32_t> h_input;
  std::vector<uint32_t> h_output_gpu;
  try {
    h_input.resize(N);
    h_output_gpu.resize(N);
  } catch (std::bad_alloc &e) {
    cerr << "Host allocation failed: " << e.what() << endl;
    return EXIT_FAILURE;
  }

  std::fill_n(h_input.data(), N, 1u);

  size_t free_bytes = 0, total_bytes = 0;
  cudaCheckError(cudaMemGetInfo(&free_bytes, &total_bytes));
  size_t usable_bytes = (size_t)(free_bytes * 0.8);
  if (usable_bytes < sizeof(uint32_t)) {
    cerr << "Not enough free GPU memory!" << endl;
    return EXIT_FAILURE;
  }

  size_t elements_fit = usable_bytes / sizeof(uint32_t);
  if (elements_fit > N) elements_fit = N;
  size_t num_chunks = (N + elements_fit - 1) / elements_fit;

  cout << "GPU total: " << (total_bytes / (1024.0 * 1024.0)) << " MB\n";
  cout << "GPU free:  " << (free_bytes / (1024.0 * 1024.0)) << " MB\n";
  cout << "Using 80% free: " << (usable_bytes / (1024.0 * 1024.0)) << " MB\n";
  cout << "Elements per chunk: " << elements_fit << "\n";
  cout << "Total chunks: " << num_chunks << "\n";

  // Allocate device buffers for CTE (we will reuse for each chunk)
  uint32_t *gpu_input = nullptr;
  uint32_t *gpu_output = nullptr;
  cudaCheckError(cudaMalloc((void **)&gpu_input, elements_fit * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc((void **)&gpu_output, elements_fit * sizeof(uint32_t)));

  // ------------------ Copy-Then-Execute (CTE) ------------------
  cout << "\nStarting Copy-Then-Execute (CTE) version..." << endl;
  uint32_t total_offset = 0;
  HRTimer cte_start = HR::now();

  for (size_t i = 0; i < num_chunks; ++i)
  {
    size_t chunk_start = i * elements_fit;
    size_t chunk_size = std::min(elements_fit, (size_t)(N - chunk_start));
    size_t chunk_bytes = chunk_size * sizeof(uint32_t);

    // Copy host -> device
    cudaCheckError(cudaMemcpy(gpu_input, h_input.data() + chunk_start, chunk_bytes, cudaMemcpyHostToDevice));

    // Inclusive scan on device chunk
    device_inclusive_scan(gpu_input, gpu_output, chunk_size);

    // Add the offset from previous chunks
    if (total_offset != 0)
    {
      size_t num_blocks = (chunk_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
      add_offset_kernel<<<(unsigned)num_blocks, BLOCK_SIZE>>>(gpu_output, chunk_size, total_offset);
      cudaCheckError(cudaGetLastError());
      cudaCheckError(cudaDeviceSynchronize());
    }

    // Read the last element (new total offset)
    cudaCheckError(cudaMemcpy(&total_offset, gpu_output + (chunk_size - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // Copy device -> host
    cudaCheckError(cudaMemcpy(h_output_gpu.data() + chunk_start, gpu_output, chunk_bytes, cudaMemcpyDeviceToHost));
  }

  HRTimer cte_stop = HR::now();
  auto cte_time = duration_cast<milliseconds>(cte_stop - cte_start).count();
  cout << "CTE finished. Time: " << cte_time << " ms\n";
  cout << "CTE last element: " << h_output_gpu[N - 1] << "\n";
  cout << ((h_output_gpu[N - 1] == N) ? "CTE Sanity: PASSED\n" : "CTE Sanity: FAILED\n");

  // Free CTE device buffers & release large host vectors to free RAM for UVM section
  cudaCheckError(cudaFree(gpu_input));
  cudaCheckError(cudaFree(gpu_output));
  h_input.clear();
  h_input.shrink_to_fit();
  h_output_gpu.clear();
  h_output_gpu.shrink_to_fit();

  // ------------------ UVM (cudaMallocManaged) ------------------
  cout << "\nStarting UVM version (cudaMallocManaged)..." << endl;

  uint32_t *uvm_input = nullptr;
  uint32_t *uvm_output = nullptr;

  cout << "Allocating UVM arrays (two arrays, " << (data_size_bytes / (1024.0 * 1024.0)) << " MB each) ..." << endl;
  cudaCheckError(cudaMallocManaged(&uvm_input, data_size_bytes));
  cudaCheckError(cudaMallocManaged(&uvm_output, data_size_bytes));

  // init uvm input on host
  cout << "Initializing UVM input on CPU ..." << endl;
  for (uint64_t i = 0; i < N; ++i) uvm_input[i] = 1u;

  int dev = 0;
  cudaCheckError(cudaGetDevice(&dev));
  cudaStream_t stream;
  cudaCheckError(cudaStreamCreate(&stream));

  // Advise and prefetch hints
  cudaCheckError(cudaMemAdvise(uvm_input, data_size_bytes, cudaMemAdviseSetReadMostly, dev));
  cudaCheckError(cudaMemAdvise(uvm_output, data_size_bytes, cudaMemAdviseSetPreferredLocation, dev));

  uint32_t total_offset_uvm = 0;
  HRTimer uvm_start = HR::now();

  // We reuse the previously computed elements_fit and num_chunks (based on free GPU mem)
  for (size_t i = 0; i < num_chunks; ++i)
  {
    size_t chunk_start = i * elements_fit;
    size_t chunk_size = std::min(elements_fit, (size_t)(N - chunk_start));
    size_t chunk_bytes = chunk_size * sizeof(uint32_t);

    uint32_t *d_chunk_input = uvm_input + chunk_start;
    uint32_t *d_chunk_output = uvm_output + chunk_start;

    // Prefetch to device (hint to driver)
    cudaCheckError(cudaMemPrefetchAsync(d_chunk_input, chunk_bytes, dev, stream));
    cudaCheckError(cudaMemPrefetchAsync(d_chunk_output, chunk_bytes, dev, stream));
    // Ensure prefetch completes before kernel uses the memory
    cudaCheckError(cudaStreamSynchronize(stream));

    // Perform the scan using device pointers (same function)
    device_inclusive_scan(d_chunk_input, d_chunk_output, chunk_size);

    // Add offset
    if (total_offset_uvm != 0)
    {
      size_t num_blocks = (chunk_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
      add_offset_kernel<<<(unsigned)num_blocks, BLOCK_SIZE>>>(d_chunk_output, chunk_size, total_offset_uvm);
      cudaCheckError(cudaGetLastError());
    }

    cudaCheckError(cudaDeviceSynchronize());

    // read new offset (UVM permits direct host read; driver handles migration of that page)
    total_offset_uvm = d_chunk_output[chunk_size - 1];

    // advise / prefetch chunk back to CPU (free GPU residency)
    cudaCheckError(cudaMemPrefetchAsync(d_chunk_output, chunk_bytes, cudaCpuDeviceId, stream));
  }

  // wait final prefetchs
  cudaCheckError(cudaStreamSynchronize(stream));
  HRTimer uvm_stop = HR::now();
  auto uvm_time = duration_cast<milliseconds>(uvm_stop - uvm_start).count();

  // Prefetch final element to CPU for sanity check (ensure it's visible)
  cudaCheckError(cudaMemPrefetchAsync(uvm_output + (N - 1), sizeof(uint32_t), cudaCpuDeviceId, stream));
  cudaCheckError(cudaStreamSynchronize(stream));

  cout << "UVM finished. Time: " << uvm_time << " ms\n";
  cout << "UVM last element: " << uvm_output[N - 1] << "\n";
  cout << ((uvm_output[N - 1] == N) ? "UVM Sanity: PASSED\n" : "UVM Sanity: FAILED\n");

  // cleanup
  cudaCheckError(cudaStreamDestroy(stream));
  cudaCheckError(cudaFree(uvm_input));
  cudaCheckError(cudaFree(uvm_output));

  return EXIT_SUCCESS;
}
