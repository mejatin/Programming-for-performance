#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits.h>
#include <immintrin.h> // Include for SSE/AVX intrinsics

using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

const uint32_t NX = 256;
const uint32_t NY = 256;
const uint32_t NZ = 256;
const uint64_t TOTAL_SIZE = (NX * NY * NZ);

const uint32_t N_ITERATIONS = 100;
const uint64_t INITIAL_VAL = 1000000;

void scalar_3d_gradient(const uint64_t* A, uint64_t* B) {
  const uint64_t stride_i = (NY * NZ);
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 0; j < NY; ++j) {
      for (int k = 0; k < NZ; ++k) {
        uint64_t base_idx = (i * NY * NZ) + j * NZ + k;
        // A[i+1, j, k]
        uint64_t A_right = A[base_idx + stride_i];
        // A[i-1, j, k]
        uint64_t A_left = A[base_idx - stride_i];
        B[base_idx] = A_right - A_left;
      }
    }
  }
}

/**
 * @brief Computes the 3D gradient using SSE4 intrinsics.
 * An SSE register (__m128i) is 128 bits wide, so it can hold two
 * 64-bit unsigned integers (uint64_t). We vectorize the innermost
 * loop (k) by processing 2 elements at a time.
 */
void sse_3d_gradient(const uint64_t* A, uint64_t* B) {
  const uint64_t stride_i = (NY * NZ);
  // SSE registers hold 2 uint64_t values
  const int vec_width = 2;

  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 0; j < NY; ++j) {
      // Vectorize the inner 'k' loop
      // NZ (128) is a multiple of vec_width (2), so no remainder loop is needed.
      for (int k = 0; k < NZ; k += vec_width) {
        uint64_t base_idx = (i * NY * NZ) + j * NZ + k;

        // 1. Load 2 elements from A[i+1, j, k] (unaligned load for safety)
        __m128i v_right = _mm_loadu_si128((__m128i const*)(&A[base_idx + stride_i]));
        // 2. Load 2 elements from A[i-1, j, k]
        __m128i v_left = _mm_loadu_si128((__m128i const*)(&A[base_idx - stride_i]));
        // 3. Compute v_right - v_left (vector subtraction)
        __m128i v_result = _mm_sub_epi64(v_right, v_left);
        // 4. Store 2 results in B[i, j, k] (unaligned store for safety)
        _mm_storeu_si128((__m128i*)(&B[base_idx]), v_result);
      }
    }
  }
}

/**
 * @brief Computes the 3D gradient using AVX2 intrinsics.
 * An AVX2 register (__m256i) is 256 bits wide, so it can hold four
 * 64-bit unsigned integers (uint64_t). We vectorize the innermost
 * loop (k) by processing 4 elements at a time.
 */
void avx_3d_gradient(const uint64_t* A, uint64_t* B) {
  const uint64_t stride_i = (NY * NZ);
  // AVX2 registers hold 4 uint64_t values
  const int vec_width = 4;

  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 0; j < NY; ++j) {
      // Vectorize the inner 'k' loop
      // NZ (128) is a multiple of vec_width (4), so no remainder loop is needed.
      for (int k = 0; k < NZ; k += vec_width) {
        uint64_t base_idx = (i * NY * NZ) + j * NZ + k;

        // 1. Load 4 elements from A[i+1, j, k] (unaligned load for safety)
        __m256i v_right = _mm256_loadu_si256((__m256i const*)(&A[base_idx + stride_i]));
        // 2. Load 4 elements from A[i-1, j, k]
        __m256i v_left = _mm256_loadu_si256((__m256i const*)(&A[base_idx - stride_i]));
        // 3. Compute v_right - v_left (vector subtraction)
        __m256i v_result = _mm256_sub_epi64(v_right, v_left);
        // 4. Store 4 results in B[i, j, k] (unaligned store for safety)
        _mm256_storeu_si256((__m256i*)(&B[base_idx]), v_result);
      }
    }
  }
}


long compute_checksum(const uint64_t* grid) {
  uint64_t sum = 0;
  for (int i = 1; i < (NX - 1); i++) {
    for (int j = 0; j < NY; j++) {
      for (int k = 0; k < NZ; k++) {
        sum += grid[i * NY * NZ + j * NZ + k];
      }
    }
  }
  return sum;
}

int main() {
  // Allocate and initialize input grid
  auto* i_grid = new uint64_t[TOTAL_SIZE];
   for (int i = 0; i < NX; i++) {
    for (int j = 0; j < NY; j++) {
      for (int k = 0; k < NZ; k++) {
        i_grid[i*NY*NZ+j*NZ+k] = (INITIAL_VAL + i +
                                  2 * j + 3 * k);
      }
    }
  }

  // --- Scalar Version ---
  auto* o_grid1 = new uint64_t[TOTAL_SIZE];
  std::fill_n(o_grid1, TOTAL_SIZE, 0);

  auto start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    scalar_3d_gradient(i_grid, o_grid1);
  }
  auto end = HR::now();
  auto duration = duration_cast<milliseconds>(end - start).count();
  cout << "Scalar kernel time (ms): " << duration << "\n";

  uint64_t scalar_checksum = compute_checksum(o_grid1);
  cout << "Scalar Checksum: " << scalar_checksum << "\n";
  cout << "--------------------------------\n";

  // --- SSE4 Version ---
  auto* o_grid2 = new uint64_t[TOTAL_SIZE];
  std::fill_n(o_grid2, TOTAL_SIZE, 0);

  auto sse_start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    sse_3d_gradient(i_grid, o_grid2);
  }
  auto sse_end = HR::now();
  auto sse_duration = duration_cast<milliseconds>(sse_end - sse_start).count();
  cout << "SSE4 kernel time (ms):   " << sse_duration << "\n";

  uint64_t sse_checksum = compute_checksum(o_grid2);
  cout << "SSE4 Checksum:   " << sse_checksum << "\n";

  if (scalar_checksum != sse_checksum) {
    cout << "ERROR: SSE4 Checksum does not match scalar!" << endl;
  } else {
    cout << "SSE4 Checksum matches." << endl;
  }
  
  // Prevent division by zero if timing is too fast
  if (sse_duration > 0) {
    double speedup = (double)duration / sse_duration;
    cout << "Speedup (Scalar / SSE4): " << std::fixed << std::setprecision(2) << speedup << "x\n";
  }
  cout << "--------------------------------\n";

  // --- AVX2 Version ---
  auto* o_grid3 = new uint64_t[TOTAL_SIZE];
  std::fill_n(o_grid3, TOTAL_SIZE, 0);

  auto avx_start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    avx_3d_gradient(i_grid, o_grid3);
  }
  auto avx_end = HR::now();
  auto avx_duration = duration_cast<milliseconds>(avx_end - avx_start).count();
  cout << "AVX2 kernel time (ms):   " << avx_duration << "\n";

  uint64_t avx_checksum = compute_checksum(o_grid3);
  cout << "AVX2 Checksum:   " << avx_checksum << "\n";

  if (scalar_checksum != avx_checksum) {
    cout << "ERROR: AVX2 Checksum does not match scalar!" << endl;
  } else {
    cout << "AVX2 Checksum matches." << endl;
  }

  if (avx_duration > 0) {
    double avx_speedup = (double)duration / avx_duration;
    cout << "Speedup (Scalar / AVX2): " << std::fixed << std::setprecision(2) << avx_speedup << "x\n";
  }

  // --- Cleanup ---
  delete[] i_grid;
  delete[] o_grid1;
  delete[] o_grid2;
  delete[] o_grid3;

  return EXIT_SUCCESS;
}
