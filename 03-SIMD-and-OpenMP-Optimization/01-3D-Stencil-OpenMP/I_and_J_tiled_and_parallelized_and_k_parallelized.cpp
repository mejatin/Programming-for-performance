#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits.h>
#include <omp.h>
#include <algorithm>

using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

const uint64_t TIMESTEPS = 100;

const double W_OWN = (1.0 / 7.0);
const double W_NEIGHBORS = (1.0 / 7.0);

const uint64_t NX = 66; // 64 interior points + 2 boundary points
const uint64_t NY = 66;
const uint64_t NZ = 66;
const uint64_t TOTAL_SIZE = NX * NY * NZ;

const static double EPSILON = std::numeric_limits<double>::epsilon();

void stencil_3d_7pt_tiled_openmp(const double *curr, double *next, int BLOCK_I, int BLOCK_J, int BLOCK_K)
{
#pragma omp parallel for collapse(2) schedule(static)
  for (int ii = 1; ii < (int)NX - 1; ii += BLOCK_I)
  {
    for (int jj = 1; jj < (int)NY - 1; jj += BLOCK_J)
    {
      for (int kk = 1; kk < (int)NZ - 1; kk += BLOCK_K)
      {
        int i_end = std::min(ii + BLOCK_I, (int)NX - 1);
        int j_end = std::min(jj + BLOCK_J, (int)NY - 1);
        int k_end = std::min(kk + BLOCK_K, (int)NZ - 1);
        for (int i = ii; i < i_end; ++i)
        {
          for (int j = jj; j < j_end; ++j)
          {
            const double *__restrict__ ptr_curr_own = &curr[i * NY * NZ + j * NZ];
            const double *__restrict__ ptr_curr_ip1 = &curr[(i + 1) * NY * NZ + j * NZ];
            const double *__restrict__ ptr_curr_im1 = &curr[(i - 1) * NY * NZ + j * NZ];
            const double *__restrict__ ptr_curr_jp1 = &curr[i * NY * NZ + (j + 1) * NZ];
            const double *__restrict__ ptr_curr_jm1 = &curr[i * NY * NZ + (j - 1) * NZ];
            double *__restrict__ ptr_next_own = &next[i * NY * NZ + j * NZ];

#pragma omp simd
            for (int k = kk; k < k_end; ++k)
            {
              double neighbors_sum = ptr_curr_ip1[k] +
                                     ptr_curr_im1[k] +
                                     ptr_curr_jp1[k] +
                                     ptr_curr_jm1[k] +
                                     ptr_curr_own[k + 1] +
                                     ptr_curr_own[k - 1];

              ptr_next_own[k] = W_OWN * ptr_curr_own[k] +
                                W_NEIGHBORS * neighbors_sum;
            }
          }
        }
      }
    }
  }
}

int main()
{
  int min = INT_MAX;
  int min_block_size;

  for (int i = 0; i < 66; i++)
  {
    std::cout << "Block size : " << i + 1 << "\n";
    auto *grid1 = new double[TOTAL_SIZE];
    std::fill_n(grid1, TOTAL_SIZE, 0.0);
    grid1[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

    auto *grid2 = new double[TOTAL_SIZE];
    std::fill_n(grid2, TOTAL_SIZE, 0.0);
    grid2[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)] = 100.0;

    double *current_grid = grid1;
    double *next_grid = grid2;

    auto start = HR::now();
    for (int t = 0; t < TIMESTEPS; t++)
    {
      stencil_3d_7pt_tiled_openmp(current_grid, next_grid, i + 1, i + 1, i + 1);
      std::swap(current_grid, next_grid);
    }
    auto end = HR::now();
    auto duration = duration_cast<milliseconds>(end - start).count();

    cout << "Tiled Loop kernel time: " << duration << " ms" << endl;

    if (duration < min)
    {
      min = duration;
      min_block_size = i + 1;
    }

    double final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
    cout << "Final value at center: " << final << "\n";

    double total_sum = 0.0;
    for (size_t idx = 0; idx < TOTAL_SIZE; idx++)
    {
      total_sum += current_grid[idx];
    }
    cout << "Total sum : " << total_sum << "\n";

    delete[] grid1;
    delete[] grid2;
    std::cout << "\n\n";
  }

  std::cout << "The minimum duration is " << min
            << " ms for the block size : " << min_block_size << "\n";

  return EXIT_SUCCESS;
}
