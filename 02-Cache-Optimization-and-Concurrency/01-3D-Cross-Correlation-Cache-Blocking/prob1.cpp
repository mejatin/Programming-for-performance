#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include<vector>
#include<papi.h>
#include<chrono>



using std::cerr;
using std::cout;
using std::endl;
using std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t;

#define INP_H (1 << 6)
#define INP_W (1 << 6)
#define INP_D (1 << 6)
#define FIL_H (3)
#define FIL_W (3)
#define FIL_D (3)
#define BLK_H (16)
#define BLK_W (16)
#define BLK_D (16)

/** Cross-correlation without padding */
void cc_3d_no_padding(const uint64_t* input,
                      const uint64_t (*kernel)[FIL_W][FIL_D], uint64_t* result,
                      const uint64_t outputHeight, const uint64_t outputWidth,
                      const uint64_t outputDepth) {
  for (uint64_t i = 0; i < outputHeight; i++) {
    for (uint64_t j = 0; j < outputWidth; j++) {
      for (uint64_t k = 0; k < outputDepth; k++) {
        uint64_t sum = 0;
        for (uint64_t ki = 0; ki < FIL_H; ki++) {
          for (uint64_t kj = 0; kj < FIL_W; kj++) {
            for (uint64_t kk = 0; kk < FIL_D; kk++) {
              sum += input[(i + ki) * INP_W * INP_D + (j + kj) * INP_D +
                           (k + kk)] *
                     kernel[ki][kj][kk];
            }
          }
        }
        result[i * outputWidth * outputDepth + j * outputDepth + k] += sum;
      }
    }
  }
}

void Blockedcc_3d_no_padding(const uint64_t* input,
                      const uint64_t (*kernel)[FIL_W][FIL_D], uint64_t* result,
                      const uint64_t outputHeight, const uint64_t outputWidth,
                      const uint64_t outputDepth) {
  for (uint64_t i = 0; i < outputHeight; i += BLK_H) {
    for (uint64_t j = 0; j < outputWidth; j += BLK_W) {
      for (uint64_t k = 0; k < outputDepth; k += BLK_D) {
        for (uint64_t i1 = i; i1 < std::min(i + BLK_H, outputHeight); i1++) {
          for (uint64_t j1 = j; j1 < std::min(j + BLK_W, outputWidth); j1++) {
            for (uint64_t k1 = k; k1 < std::min(k + BLK_D, outputDepth); k1++) {
              uint64_t sum = 0;
              for (uint64_t u = 0; u < FIL_H; u++) {
                for (uint64_t v = 0; v < FIL_W; v++) {
                  for (uint64_t w = 0; w < FIL_D; w++) {
                    sum += input[(i1 + u) * INP_W * INP_D + (j1 + v) * INP_D + (k1 + w)] * kernel[u][v][w];
                  }
                }
              }
              result[i1 * outputWidth * outputDepth + j1 * outputDepth + k1] = sum;
            }
          }
        }
      }
    }
  }
}

// Declaree krna pdega vrna error aata h.
void handle_papi_error(int retval) {
    if (retval != PAPI_OK) {
        std::cerr << "PAPI error: " << PAPI_strerror(retval) << std::endl;
        exit(1);
    }
}

int main() {
  // uint64_t counter = 0;   
  uint64_t* input = new uint64_t[INP_H * INP_W * INP_D];
  std::fill_n(input, INP_H * INP_W * INP_D, 1);

  uint64_t filter[FIL_H][FIL_W][FIL_D] = {{{2, 1, 3}, {2, 1, 3}, {2, 1, 3}},
                                          {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}},
                                          {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}}};

  uint64_t outputHeight = INP_H - FIL_H + 1;
  uint64_t outputWidth = INP_W - FIL_W + 1;
  uint64_t outputDepth = INP_D - FIL_D + 1;

  auto* result = new uint64_t[outputHeight * outputWidth * outputDepth]{0};
  
  int retval = PAPI_library_init(PAPI_VER_CURRENT);  //PAPI start
  if (retval != PAPI_VER_CURRENT) {
    fprintf(stderr, "PAPI library init error!\n");
    exit(1);
  }
  
  int events[] = {PAPI_TOT_CYC, PAPI_TOT_INS, PAPI_L1_DCM, PAPI_L2_DCM};  // EVENTS BATANA
  const char* event_names[] = {"Total Cycles", "Total Instructions", "L1 Data Cache Misses", "L2 Data Cache Misses"};
  int num_events = sizeof(events) / sizeof(int);
  long long values[num_events];               
  
  int eventSet = PAPI_NULL;      // EVENTS SET BNANANA
  
  handle_papi_error(PAPI_create_eventset(&eventSet));
  
  handle_papi_error(PAPI_add_events(eventSet, events, num_events)); // Events add krna in eventset

  handle_papi_error(PAPI_start(eventSet));                   // PAPI chl gyiiiiii
  
  // function chalaoooo

  // time record bi krlo
  auto start = std::chrono::high_resolution_clock::now();


  cc_3d_no_padding(input, filter, result, outputHeight, outputWidth,outputDepth);
  // Blockedcc_3d_no_padding(input, filter, result, outputHeight, outputWidth,outputDepth);

  // end time bi record krloooo
  auto end = std::chrono::high_resolution_clock::now();
  
  //Duration nikaallo
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

  //PAPI ko rokoo
  handle_papi_error(PAPI_stop(eventSet, values));
  // cout<<"PAPI ruk gyiiiii"<<endl;

  //Results dekheee ?
   cout << "------ PAPI Performance Analysis --- :)" << endl;
  for (int i = 0; i < num_events; ++i) {
  cout<<event_names[i]<<": "<<values[i]<<endl;
  }
  // cout<<"Results itne hi thee"<<endl;

  //Time or dekhleee ?
   cout << "------------------------------------" << endl;
  cout << "Execution time of loop: " << duration.count() << " milliseconds" << endl;
  cout << "------------------------------------" << endl << endl;

  //PAPI ko sula diya jaaye
  handle_papi_error(PAPI_cleanup_eventset(eventSet));
  handle_papi_error(PAPI_destroy_eventset(&eventSet));
  PAPI_shutdown();
  
  // cout << "3D convolution without padding:\n";
  // for (uint64_t i = 0; i < outputHeight; i++) {
  //   for (uint64_t j = 0; j < outputWidth; j++) {
  //     for (uint64_t k = 0; k < outputDepth; k++) {
  //       cout << result[i * outputWidth * outputDepth + j * outputDepth + k]
  //            << " ";
  //            counter++;
  //     }
  //     cout << "\n";
  //   }
  //   cout << "\n";
  // }
  // cout<<counter<<endl;
  delete[] result;

  return EXIT_SUCCESS;
}
