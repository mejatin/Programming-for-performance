#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h> // <-- Include OpenMP header

#define NSEC_SEC_MUL (1.0e9)

// Refactored function prototype
void gridloopsearch(
    double* b,   // Pointer to grid parameters (30 elements)
    double* a,   // Pointer to disp parameters (120 elements)
    double kk);

struct timespec begin_grid, end_main;

// to store values of disp.txt
double a[120];

// to store values of grid.txt
double b[30];

int main() {
    int i, j;

    // --- Improved file reading for disp.txt ---
    i = 0;
    FILE* fp = fopen("./disp.txt", "r");
    if (fp == NULL) {
        printf("Error: could not open disp.txt\n");
        return 1;
    }
    // Correct way to read file: check fscanf's return value
    while (i < 120 && fscanf(fp, "%lf", &a[i]) == 1) {
        i++;
    }
    fclose(fp);
    if (i != 120) {
         printf("Error: Expected 120 values in disp.txt, but found %d\n", i);
         exit(EXIT_FAILURE);
    }

    // --- Improved file reading for grid.txt ---
    j = 0;
    FILE* fpq = fopen("./grid.txt", "r");
    if (fpq == NULL) {
        printf("Error: could not open grid.txt\n");
        return 1;
    }
    // Correct way to read file: check fscanf's return value
    while (j < 30 && fscanf(fpq, "%lf", &b[j]) == 1) {
        j++;
    }
    fclose(fpq);
    if (j != 30) {
         printf("Error: Expected 30 values in grid.txt, but found %d\n", j);
         exit(EXIT_FAILURE);
    }

    // grid value initialize
    // initialize value of kk;
    double kk = 0.3;

    clock_gettime(CLOCK_MONOTONIC_RAW, &begin_grid);

    // Call the refactored function with array pointers
    gridloopsearch(b, a, kk);

    clock_gettime(CLOCK_MONOTONIC_RAW, &end_main);
    printf("Total time = %f seconds\n", (end_main.tv_nsec - begin_grid.tv_nsec) / NSEC_SEC_MUL +
                                          (end_main.tv_sec - begin_grid.tv_sec));

    return EXIT_SUCCESS;
}

// grid search function with loop variables
void gridloopsearch(double* b, double* a, double kk) {
    // results values
    double x1, x2, x3, x4, x5, x6, x7, x8, x9, x10;

    // constraint values
    double q1, q2, q3, q4, q5, q6, q7, q8, q9, q10;

    // results points
    long pnts = 0;

    // re-calculated limits (using array 'a' indices)
    // ey1 = a[11], ey2 = a[23], ..., ey10 = a[119]
    double e1, e2, e3, e4, e5, e6, e7, e8, e9, e10;
    e1 = kk * a[11];
    e2 = kk * a[23];
    e3 = kk * a[35];
    e4 = kk * a[47];
    e5 = kk * a[59];
    e6 = kk * a[71];
    e7 = kk * a[83];
    e8 = kk * a[95];
    e9 = kk * a[107];
    e10 = kk * a[119];

    // for loop upper values (using array 'b' indices)
    int s1, s2, s3, s4, s5, s6, s7, s8, s9, s10;
    s1 = floor((b[1] - b[0]) / b[2]);   // (dd2 - dd1) / dd3
    s2 = floor((b[4] - b[3]) / b[5]);   // (dd5 - dd4) / dd6
    s3 = floor((b[7] - b[6]) / b[8]);   // (dd8 - dd7) / dd9
    s4 = floor((b[10] - b[9]) / b[11]); // ...
    s5 = floor((b[13] - b[12]) / b[14]);
    s6 = floor((b[16] - b[15]) / b[17]);
    s7 = floor((b[19] - b[18]) / b[20]);
    s8 = floor((b[22] - b[21]) / b[23]);
    s9 = floor((b[25] - b[24]) / b[26]);
    s10 = floor((b[28] - b[27]) / b[29]);

    // opening the "results-v0.txt" for writing he results
    FILE* fptr = fopen("./results-v0.txt", "w");
    if (fptr == NULL) {
        printf("Error in creating file !");
        exit(1);
    }

    // grid search starts
    // We parallelize the outermost loop (r1) for best granularity.
    #pragma omp parallel for \
        private(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, \
                q1, q2, q3, q4, q5, q6, q7, q8, q9, q10) \
        reduction(+:pnts)
    for (int r1 = 0; r1 < s1; ++r1) {
        x1 = b[0] + r1 * b[2]; // x1 = dd1 + r1 * dd3

        for (int r2 = 0; r2 < s2; ++r2) {
            x2 = b[3] + r2 * b[5]; // x2 = dd4 + r2 * dd6

            for (int r3 = 0; r3 < s3; ++r3) {
                x3 = b[6] + r3 * b[8]; // x3 = dd7 + r3 * dd9

                for (int r4 = 0; r4 < s4; ++r4) {
                    x4 = b[9] + r4 * b[11]; // x4 = dd10 + r4 * dd12

                    for (int r5 = 0; r5 < s5; ++r5) {
                        x5 = b[12] + r5 * b[14]; // x5 = dd13 + r5 * dd15

                        for (int r6 = 0; r6 < s6; ++r6) {
                            x6 = b[15] + r6 * b[17]; // x6 = dd16 + r6 * dd18

                            for (int r7 = 0; r7 < s7; ++r7) {
                                x7 = b[18] + r7 * b[20]; // x7 = dd19 + r7 * dd21

                                for (int r8 = 0; r8 < s8; ++r8) {
                                    x8 = b[21] + r8 * b[23]; // x8 = dd22 + r8 * dd24

                                    for (int r9 = 0; r9 < s9; ++r9) {
                                        x9 = b[24] + r9 * b[26]; // x9 = dd25 + r9 * dd27

                                        for (int r10 = 0; r10 < s10; ++r10) {
                                            x10 = b[27] + r10 * b[29]; // x10 = dd28 + r10 * dd30

                                            // constraints
                                            q1 = fabs(a[0]*x1 + a[1]*x2 + a[2]*x3 + a[3]*x4 + a[4]*x5 + a[5]*x6 + a[6]*x7 + a[7]*x8 + a[8]*x9 + a[9]*x10 - a[10]);
                                            q2 = fabs(a[12]*x1 + a[13]*x2 + a[14]*x3 + a[15]*x4 + a[16]*x5 + a[17]*x6 + a[18]*x7 + a[19]*x8 + a[20]*x9 + a[21]*x10 - a[22]);
                                            q3 = fabs(a[24]*x1 + a[25]*x2 + a[26]*x3 + a[27]*x4 + a[28]*x5 + a[29]*x6 + a[30]*x7 + a[31]*x8 + a[32]*x9 + a[33]*x10 - a[34]);
                                            q4 = fabs(a[36]*x1 + a[37]*x2 + a[38]*x3 + a[39]*x4 + a[40]*x5 + a[41]*x6 + a[42]*x7 + a[43]*x8 + a[44]*x9 + a[45]*x10 - a[46]);
                                            q5 = fabs(a[48]*x1 + a[49]*x2 + a[50]*x3 + a[51]*x4 + a[52]*x5 + a[53]*x6 + a[54]*x7 + a[55]*x8 + a[56]*x9 + a[57]*x10 - a[58]);
                                            q6 = fabs(a[60]*x1 + a[61]*x2 + a[62]*x3 + a[63]*x4 + a[64]*x5 + a[65]*x6 + a[66]*x7 + a[67]*x8 + a[68]*x9 + a[69]*x10 - a[70]);
                                            q7 = fabs(a[72]*x1 + a[73]*x2 + a[74]*x3 + a[75]*x4 + a[76]*x5 + a[77]*x6 + a[78]*x7 + a[79]*x8 + a[80]*x9 + a[81]*x10 - a[82]);
                                            q8 = fabs(a[84]*x1 + a[85]*x2 + a[86]*x3 + a[87]*x4 + a[88]*x5 + a[89]*x6 + a[90]*x7 + a[91]*x8 + a[92]*x9 + a[93]*x10 - a[94]);
                                            q9 = fabs(a[96]*x1 + a[97]*x2 + a[98]*x3 + a[99]*x4 + a[100]*x5 + a[101]*x6 + a[102]*x7 + a[103]*x8 + a[104]*x9 + a[105]*x10 - a[106]);
                                            q10 = fabs(a[108]*x1 + a[109]*x2 + a[110]*x3 + a[111]*x4 + a[112]*x5 + a[113]*x6 + a[114]*x7 + a[115]*x8 + a[116]*x9 + a[117]*x10 - a[118]);

                                            if ((q1 <= e1) && (q2 <= e2) && (q3 <= e3) && (q4 <= e4) && (q5 <= e5) &&
                                                (q6 <= e6) && (q7 <= e7) && (q8 <= e8) && (q9 <= e9) && (q10 <= e10)) {
                                                
                                                pnts = pnts + 1; // Handled by reduction

                                                // This write operation MUST be atomic to prevent garbled output
                                                #pragma omp critical
                                                {
                                                    fprintf(fptr, "%lf\t", x1);
                                                    fprintf(fptr, "%lf\t", x2);
                                                    fprintf(fptr, "%lf\t", x3);
                                                    fprintf(fptr, "%lf\t", x4);
                                                    fprintf(fptr, "%lf\t", x5);
                                                    fprintf(fptr, "%lf\t", x6);
                                                    fprintf(fptr, "%lf\t", x7);
                                                    fprintf(fptr, "%lf\t", x8);
                                                    fprintf(fptr, "%lf\t", x9);
                                                    fprintf(fptr, "%lf\n", x10);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fclose(fptr);
    printf("result pnts: %ld\n", pnts);
}
