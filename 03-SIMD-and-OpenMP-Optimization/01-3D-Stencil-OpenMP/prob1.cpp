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

void stencil_3d_7pt(const double *curr, double *next)
{
  for (int i = 1; i < NX - 1; ++i)
  {
    for (int j = 1; j < NY - 1; ++j)
    {
      for (int k = 1; k < NZ - 1; ++k)
      {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] =
            W_OWN * curr[i * NY * NZ + j * NZ + k] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

void stencil_3d_7pt_openmp(const double *curr, double *next)
{
#pragma omp parallel for collapse(3) schedule(static)
  for (int i = 1; i < NX - 1; ++i)
  {
    for (int j = 1; j < NY - 1; ++j)
    {
      for (int k = 1; k < NZ - 1; ++k)
      {
        double neighbors_sum = 0.0;
        neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
        neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

        next[i * NY * NZ + j * NZ + k] =
            W_OWN * curr[i * NY * NZ + j * NZ + k] +
            W_NEIGHBORS * neighbors_sum;
      }
    }
  }
}

// #define BLOCK_I 16
// #define BLOCK_J 16
// #define BLOCK_K 16

void stencil_3d_7pt_tiled(const double *curr, double *next, int BLOCK_I, int BLOCK_J, int BLOCK_K)
{
  for (int ii = 1; ii < (int)NX - 1; ii += BLOCK_I)
  {
    for (int jj = 1; jj < (int)NY - 1; jj += BLOCK_J)
    {
      for (int kk = 1; kk < (int)NZ - 1; kk += BLOCK_K)
      {

        // Type-safe tile boundaries
        int i_end = std::min(ii + BLOCK_I, (int)NX - 1);
        int j_end = std::min(jj + BLOCK_J, (int)NY - 1);
        int k_end = std::min(kk + BLOCK_K, (int)NZ - 1);

        // Compute within each block
        for (int i = ii; i < i_end; ++i)
        {
          for (int j = jj; j < j_end; ++j)
          {
            for (int k = kk; k < k_end; ++k)
            {

              double neighbors_sum = 0.0;
              neighbors_sum += curr[(i + 1) * NY * NZ + j * NZ + k];
              neighbors_sum += curr[(i - 1) * NY * NZ + j * NZ + k];
              neighbors_sum += curr[i * NY * NZ + (j + 1) * NZ + k];
              neighbors_sum += curr[i * NY * NZ + (j - 1) * NZ + k];
              neighbors_sum += curr[i * NY * NZ + j * NZ + (k + 1)];
              neighbors_sum += curr[i * NY * NZ + j * NZ + (k - 1)];

              next[i * NY * NZ + j * NZ + k] =
                  W_OWN * curr[i * NY * NZ + j * NZ + k] +
                  W_NEIGHBORS * neighbors_sum;
            }
          }
        }
      }
    }
  }
}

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

#pragma omp simd // vectorize innermost loop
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
    stencil_3d_7pt(current_grid, next_grid);
    std::swap(current_grid, next_grid);
  }
  auto end = HR::now();
  auto duration = duration_cast<milliseconds>(end - start).count();
  cout << "Scalar kernel time: " << duration << " ms" << endl;
  double final = current_grid[(NX / 2) * NY * NZ + (NY / 2) * NZ + (NZ / 2)];
  cout << "Final value at center: " << final << "\n";
  double total_sum = 0.0;
  for (size_t i = 0; i < TOTAL_SIZE; i++)
  {
    total_sum += current_grid[i];
  }
  cout << "Total sum : " << total_sum << "\n";

  delete[] grid1;
  delete[] grid2;
  return EXIT_SUCCESS;
}
