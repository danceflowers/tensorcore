// =============================================================================
// main.cpp — OpenTensorCore Cycle-Accurate Simulator Test Harness
// Tests: random 8×8×8 matrix multiplications across FP4/FP8/FP16 precisions
// Validates: pipelined results match combinational reference (bit-exact)
// Reports: pipeline latency, cycle counts, and output visualization
//
// Usage:
//   ./tensorcore_sim                          Run all tests, all precisions
//   ./tensorcore_sim --prec FP8_E4M3          Restrict to one precision
//   ./tensorcore_sim --test 3                 Run only test 3
//   ./tensorcore_sim --prec FP16 --test 1     Combine filters
//   ./tensorcore_sim --rm RTZ                 Set rounding mode
//   ./tensorcore_sim --seed 12345             Fixed RNG seed
//   ./tensorcore_sim --help                   Show usage
// =============================================================================
// #include "tensor_core_sim.h"
// #include "tensor_core_cfg.h"
#include "tensor_core_top.h"
#include "config_register.h"
#include "fp_types.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <vector>
#include <string>
#include <cstring>

// =============================================================================
// Global configuration (populated from command-line arguments)
// =============================================================================
// struct Config {
//     std::vector<PrecisionType> precisions;
//     std::vector<PrecisionType> out_precisions;
//     int  test_id    = 0;       // 0 = all, 1-6 = specific test
//     RoundingMode rm = RNE;
//     uint32_t seed   = 0;       // 0 = use time
//     bool show_help  = false;
// };

// static Config g_cfg;

// =============================================================================
// Random matrix generation
// =============================================================================
static uint32_t rng_state = 42;
inline uint32_t xorshift32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

inline double rand_double(double lo, double hi) {
    return lo + (hi - lo) * (double)(xorshift32() & 0xFFFF) / 65535.0;
}

struct MatrixSet {
    // uint16_t a_fp9[8][8];
    // uint16_t b_fp9[8][8];
    // uint32_t c_fp22[8][8];
    uint32_t a_raw[8][8];
    uint32_t b_raw[8][8];
    uint32_t c_raw[8][8];
};

double raw_to_double(uint32_t bits, PrecisionType prec) {
    switch (prec) {
        case PREC_FP4_E2M1: return fp4_to_double((uint8_t)(bits & 0xF));
        case PREC_FP8_E4M3: return fp8_e4m3_to_double((uint8_t)(bits & 0xFF));
        case PREC_FP8_E5M2: return fp8_e5m2_to_double((uint8_t)(bits & 0xFF));
        case PREC_FP16:     return fp16_to_double((uint16_t)(bits & 0xFFFF));
        case PREC_FP32: {
            float f = 0.0f;
            uint32_t raw = bits;
            std::memcpy(&f, &raw, sizeof(float));
            return (double)f;
        }
        default: return 0.0;
    }
}

MatrixSet generate_random_matrices(PrecisionType prec) {
    MatrixSet ms = {};
    double range_lo, range_hi;

    switch (prec) {
        case PREC_FP4_E2M1: range_lo = -3.0/10; range_hi = 3.0/10; break;
        case PREC_FP8_E4M3: range_lo = -8.0/10; range_hi = 8.0/10; break;
        case PREC_FP8_E5M2: range_lo = -4.0/10; range_hi = 4.0/10; break;
        case PREC_FP16:     range_lo = -10.0/10; range_hi = 10.0/10; break;
        default:            range_lo = -1.0/10; range_hi = 1.0/10; break;
    }

    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
 
            // double va = rand_double(range_lo, range_hi);
            // double vb = rand_double(range_lo, range_hi);
            // double vc = rand_double(range_lo * 0.5, range_hi * 0.5);
            double va = (rand() % 200 - 100) / 100.0;
            double vb = (rand() % 200 - 100) / 100.0;
            double vc = (rand() % 200 - 100) / 100.0;
            switch (prec) {
                case PREC_FP4_E2M1:
                    ms.a_raw[i][j] = double_to_fp4(va);
                    ms.b_raw[i][j] = double_to_fp4(vb);
                    ms.c_raw[i][j] = double_to_fp16(vc);
                    // ms.a_fp9[i][j] = fp4_to_fp9(ms.a_raw[i][j]);
                    // ms.b_fp9[i][j] = fp4_to_fp9(ms.b_raw[i][j]);
                    // ms.c_fp22[i][j] = fp9_to_fp22(fp4_to_fp9(ms.c_raw[i][j]));
                    break;
                case PREC_FP8_E4M3:
                    ms.a_raw[i][j] = double_to_fp8_e4m3(va);
                    ms.b_raw[i][j] = double_to_fp8_e4m3(vb);
                    ms.c_raw[i][j] = double_to_fp16(vc);
                    // ms.a_fp9[i][j] = fp8_e4m3_to_fp9(ms.a_raw[i][j]);
                    // ms.b_fp9[i][j] = fp8_e4m3_to_fp9(ms.b_raw[i][j]);
                    // ms.c_fp22[i][j] = fp9_to_fp22(fp8_e4m3_to_fp9(ms.c_raw[i][j]));
                    break;
                case PREC_FP8_E5M2:
                    ms.a_raw[i][j] = double_to_fp8_e5m2(va);
                    ms.b_raw[i][j] = double_to_fp8_e5m2(vb);
                    ms.c_raw[i][j] = double_to_fp16(vc);
                    // ms.a_fp9[i][j] = fp8_e5m2_to_fp9(ms.a_raw[i][j]);
                    // ms.b_fp9[i][j] = fp8_e5m2_to_fp9(ms.b_raw[i][j]);
                    // ms.c_fp22[i][j] = fp9_to_fp22(fp8_e5m2_to_fp9(ms.c_raw[i][j]));
                    break;
                case PREC_FP16:
                    ms.a_raw[i][j] = double_to_fp16(va);
                    ms.b_raw[i][j] = double_to_fp16(vb);
                    ms.c_raw[i][j] = double_to_fp16(vc);
                    // ms.a_fp9[i][j] = fp16_to_fp9(ms.a_raw[i][j]);
                    // ms.b_fp9[i][j] = fp16_to_fp9(ms.b_raw[i][j]);
                    // ms.c_fp22[i][j] = fp16_to_fp22(ms.c_raw[i][j]);
                    break;
                default: break;
            }
        }
    }
    return ms;
}

// =============================================================================
// Precision name string
// =============================================================================
const char* prec_name(PrecisionType p) {
    switch (p) {
        case PREC_FP4_E2M1: return "FP4_E2M1";
        case PREC_FP8_E4M3: return "FP8_E4M3";
        case PREC_FP8_E5M2: return "FP8_E5M2";
        case PREC_FP16:     return "FP16";
        case PREC_FP32:     return "FP32";
        default:            return "UNKNOWN";
    }
}

// void print_matrix_fp22(const char* title, const uint32_t m[8][8]) {
//     printf("    %s\n", title);
//     for (int i = 0; i < 8; i++) {
//         printf("      ");
//         for (int j = 0; j < 8; j++) {
//             printf("%9.4f ", fp22_to_double(m[i][j]));
//         }
//         printf("\n");
//     }
// }

double output_bits_to_double(uint32_t bits, PrecisionType output_prec) {
    switch (output_prec) {
        case PREC_FP8_E4M3: return fp8_e4m3_to_double((uint8_t)(bits & 0xFF));
        case PREC_FP8_E5M2: return fp8_e5m2_to_double((uint8_t)(bits & 0xFF));
        case PREC_FP16:     return fp16_to_double((uint16_t)(bits & 0xFFFF));
        case PREC_FP32: {
            float f = 0.0f;
            uint32_t raw = bits;
            std::memcpy(&f, &raw, sizeof(float));
            return (double)f;
        }
        case PREC_FP4_E2M1:
        default:            return 0.0;
    }
}

void print_matrix_double(const char* title, const double m[8][8]) {
    printf("    %s\n", title);
    for (int i = 0; i < 8; i++) {
        printf("      ");
        for (int j = 0; j < 8; j++) {
            printf("%9.4f ", m[i][j]);
        }
        printf("\n");
    }
}


void print_matrix_output(const char* title, const uint32_t m[8][8], PrecisionType out_prec) {
    printf("    %s\n", title);
    for (int i = 0; i < 8; i++) {
        printf("      ");
        for (int j = 0; j < 8; j++) {
            printf("%9.4f ", output_bits_to_double(m[i][j], out_prec));
        }
        printf("\n");
    }
}

void golden_fp32_matmul(const MatrixSet& ms, PrecisionType in_prec, double out[8][8]) {
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            float acc = 0.0f;
            for (int k = 0; k < 8; k++) {
                float a = (float)raw_to_double(ms.a_raw[i][k], in_prec);
                float b = (float)raw_to_double(ms.b_raw[k][j], in_prec);
                acc += a * b;
            }
            float c = (float)raw_to_double(ms.c_raw[i][j], in_prec);
            out[i][j] = (double)(acc + c);
        }
    }
}

// void quantized_golden_from_fp22(const uint32_t golden_fp22[8][8], PrecisionType out_prec, RoundingMode rm,
//                                 uint32_t out_bits[8][8]) {
//     for (int i = 0; i < 8; i++)
//         for (int j = 0; j < 8; j++)
//             out_bits[i][j] = convert_fp22_to_output_bits(golden_fp22[i][j], out_prec, rm);
// }

const char* rm_name(RoundingMode rm) {
    switch (rm) {
        case RNE: return "RNE (Round to Nearest, ties to Even)";
        case RTZ: return "RTZ (Round toward Zero)";
        case RDN: return "RDN (Round Down / toward -Inf)";
        case RUP: return "RUP (Round Up / toward +Inf)";
        case RMM: return "RMM (Round to Nearest, ties to Max Magnitude)";
        default:  return "UNKNOWN";
    }
}

// =============================================================================
// Compare FP22 results
// =============================================================================
// bool compare_fp22(uint32_t a, uint32_t b) {
//     int ae = (a >> 13) & 0xFF, am = a & 0x1FFF;
//     int be = (b >> 13) & 0xFF, bm = b & 0x1FFF;
//     if (ae == 255 && am != 0 && be == 255 && bm != 0) return true;
//     return a == b;
// }


// =============================================================================
// Test 2: Back-to-back pipelined matmuls
// =============================================================================
void test_pipelined_throughput() {
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║  Test 2: Back-to-Back Pipelined MatMuls                    ║\n");
    printf("╚══════════════════════════════════════════════════════════════╝\n\n");

    TensorCoreTop sim;
    sim.reset();

    struct JobResult {
        uint32_t d_out[8][8];
        double ref[8][8];
        // PrecisionType prec;
        // PrecisionType out_prec;
        int cycles;
    };

    // std::vector<PrecisionType> job_precs;
    // std::vector<PrecisionType> job_out_precs;
    //     for (auto p : g_cfg.precisions) job_precs.push_back(p);
    
     int num_jobs = 8;
    std::vector<JobResult> results;
    int total_cycles = 0;
    sim.reset();
     for (int job = 0; job < num_jobs; job++) {
        MatrixSet ms = generate_random_matrices(g_cfg.precisions[0]);
        JobResult jr;
        uint16_t a_fp9[8][8];
        uint16_t b_fp9[8][8];
        uint32_t c_fp22[8][8];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                a_fp9[i][j] = convert_to_fp9(ms.a_raw[i][j], g_cfg.precisions[0]);
                b_fp9[i][j] = convert_to_fp9(ms.b_raw[i][j], g_cfg.precisions[0]);
                c_fp22[i][j] = fp16_to_fp22((uint16_t)(ms.c_raw[i][j] & 0xFFFF));
            }
        }
        reference_matmul(a_fp9, b_fp9, c_fp22, jr.ref, g_cfg.rm);
        uint16_t a_in[8][8];
        uint16_t b_in[8][8];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                a_in[i][j] = (uint16_t)(ms.a_raw[i][j] & 0xFFFF);
                b_in[i][j] = (uint16_t)(ms.b_raw[i][j] & 0xFFFF);
            }
        }
        sim.load_inputs(a_in, b_in, c_fp22);
        if (sim.run()){
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 8; j++)
                    jr.d_out[i][j] = sim.d_out[i][j];
            results.push_back(jr);
        }
        
     }
     

    for (int job = 0; job < num_jobs; job++) {
        auto& jr = results[job];
        print_matrix_double("REF", jr.ref);
        print_matrix_output("OUTPUT", jr.d_out,g_cfg.precisions[0]);
    }
        

    printf("\n  Total: %d cycles for %d jobs | %.1f cycles/matmul ",
           sim.cycle_count, num_jobs, sim.cycle_count / (double)num_jobs);
}

// // =============================================================================
// // Test 3: Stress test — many random matrices
// // =============================================================================
// void test_stress() {
//     printf("╔══════════════════════════════════════════════════════════════╗\n");
//     printf("║  Test 3: Stress Test (10 random matrices per precision)   ║\n");
//     printf("╚══════════════════════════════════════════════════════════════╝\n\n");

//     int tests_per_prec = 10;

//     for (auto prec : g_cfg.precisions) {
//         for (auto out_prec : g_cfg.out_precisions) {
//             if (!(out_prec == PREC_FP8_E4M3 || out_prec == PREC_FP8_E5M2 || out_prec == PREC_FP16 || out_prec == PREC_FP32))
//                 continue;
//             int pass = 0, fail = 0;
//             double max_rel_err_vs_fp32 = 0;
//             int total_cycles = 0;

//             for (int t = 0; t < tests_per_prec; t++) {
//                 MatrixSet ms = generate_random_matrices(prec);
//                 double ref[8][8];
//                 reference_matmul(ms.a_fp9, ms.b_fp9, ms.c_fp22, ref, g_cfg.rm);
//                 //uint32_t q_golden[8][8];
//                 //quantized_golden_from_fp22(ref, out_prec, g_cfg.rm, q_golden);
//                 double fp32_golden[8][8];
//                 golden_fp32_matmul(ms, prec, fp32_golden);

//                 TensorCoreTop sim;
//                 sim.reset();
//                 // TensorCoreCfg cfg;
//                 // cfg.input_prec = prec;
//                 // cfg.output_prec = out_prec;
//                 // cfg.rm = g_cfg.rm;
//                 sim.load_inputs(ms.a_fp9, ms.b_fp9, ms.c_fp22, prec, out_prec, g_cfg.rm);
//                 int cycles = sim.run_to_completion();
//                 total_cycles += cycles;

//                 for (int i = 0; i < 8; i++) {
//                     for (int j = 0; j < 8; j++) {
//                         double expected = fp32_golden[i][j];
//                         double actual = output_bits_to_double(sim.d_out[i][j], out_prec);
//                         if (expected != 0 && !std::isnan(expected) && !std::isinf(expected)) {
//                             double rel = fabs(actual - expected) / fabs(expected);
//                             if (rel > max_rel_err_vs_fp32) max_rel_err_vs_fp32 = rel;
//                         }
//                     }
//                 }

//                 print_matrix_double("REF", ref);
                
//                 print_matrix_output("OUTPUT", sim.d_out, out_prec);
//             }

//          printf("  In %-10s -> Out %-8s:  avg %.1f cyc/matmul | max rel err vs FP32: %.2e\n",
//                     prec_name(prec), prec_name(out_prec), 
//                     total_cycles / (double)tests_per_prec, max_rel_err_vs_fp32);
//         }
//     }
//     printf("\n");
// }

// // =============================================================================
// // Test 4: Pipeline visualization — show stage occupancy cycle by cycle
// // =============================================================================
// void test_pipeline_visualization(){
//     PrecisionType viz_prec = g_cfg.precisions.empty() ? PREC_FP8_E4M3 : g_cfg.precisions[0];
//     printf("  Using precision: %s\n\n", prec_name(viz_prec));

//     MatrixSet ms = generate_random_matrices(viz_prec);
//     TensorCoreSim sim;
//     sim.reset();
//     sim.load_inputs(ms.a_fp9, ms.b_fp9, ms.c_fp22, viz_prec, g_cfg.out_precisions[0],g_cfg.rm);

//     printf("  Cycle-by-cycle stage occupancy for dot product [0][0]:\n\n");
//     printf("  Cyc │ MUL1 MUL2 │ L0_1 L0_2 │ L1_1 L1_2 │ L2_1 L2_2 │ FA_1 FA_2 │ CONV │\n");
//     printf("  ────┼───────────┼───────────┼───────────┼───────────┼───────────┼──────┤\n");

//     for (int c = 0; c < 15; c++) {
//         sim.tick();
//         auto& p = sim.dp[0][0];

//         bool mul_v1 = false, mul_v2 = false;
//         for (int k = 0; k < 8; k++) {
//             if (p.mul_pipe[k].valid1) mul_v1 = true;
//             if (p.mul_pipe[k].valid2) mul_v2 = true;
//         }
//         bool l0_v1 = false, l0_v2 = false;
//         for (int a = 0; a < 4; a++) {
//             if (p.add_L0[a].valid1) l0_v1 = true;
//             if (p.add_L0[a].valid2) l0_v2 = true;
//         }
//         bool l1_v1 = false, l1_v2 = false;
//         for (int a = 0; a < 2; a++) {
//             if (p.add_L1[a].valid1) l1_v1 = true;
//             if (p.add_L1[a].valid2) l1_v2 = true;
//         }

//         printf("  %3d │  %c    %c   │  %c    %c   │  %c    %c   │  %c    %c   │  %c    %c   │  %c   │\n",
//                c + 1,
//                mul_v1 ? '#' : '.', mul_v2 ? '#' : '.',
//                l0_v1 ? '#' : '.', l0_v2 ? '#' : '.',
//                l1_v1 ? '#' : '.', l1_v2 ? '#' : '.',
//                p.add_L2.valid1 ? '#' : '.', p.add_L2.valid2 ? '#' : '.',
//                p.final_add.valid1 ? '#' : '.', p.final_add.valid2 ? '#' : '.',
//                p.conv_valid ? '#' : '.');

//         if (sim.d_valid[0][0]) {
//             printf("\n  Output available at cycle %d\n", c + 1);
//             break;
//         }
//     }

//     double ref[8][8];
//     reference_matmul(ms.a_fp9, ms.b_fp9, ms.c_fp22, ref, g_cfg.rm);
  
// }

// // =============================================================================
// // Test 5: Output format conversion test
// // =============================================================================
// void test_output_conversion() {
//     printf("╔══════════════════════════════════════════════════════════════╗\n");
//     printf("║  Test 5: FP22 → Output Format Conversion                   ║\n");
//     printf("╚══════════════════════════════════════════════════════════════╝\n\n");

//     PrecisionType conv_prec = g_cfg.precisions.empty() ? PREC_FP8_E4M3 : g_cfg.precisions[0];
//     MatrixSet ms = generate_random_matrices(conv_prec);
//     TensorCoreSim sim;
//     sim.reset();
//     sim.load_inputs(ms.a_fp9, ms.b_fp9, ms.c_fp22, conv_prec, g_cfg.out_precisions[0] , g_cfg.rm);
//     sim.run_to_completion();

//     printf("  Input precision: %s\n", prec_name(conv_prec));
//     printf("  Sample FP22 accumulator outputs → converted formats:\n\n");
//     printf("  [i][j] │   FP22 (hex)  │  FP22 (dec)  │  →FP8_E4M3 │  →FP8_E5M2 │  →FP16   │\n");
//     printf("  ───────┼───────────────┼──────────────┼────────────┼────────────┼──────────┤\n");

//     for (int i = 0; i < 4; i++) {
//         for (int j = 0; j < 4; j++) {
//             uint32_t fp22 = sim.d_fp22[i][j];
//             uint8_t  fp8_e4m3 = fp22_to_fp8_e4m3(fp22);
//             uint8_t  fp8_e5m2 = fp22_to_fp8_e5m2(fp22);
//             uint16_t fp16     = fp22_to_fp16(fp22);

//             printf("  [%d][%d] │  0x%06X     │ %+11.4f │    0x%02X    │    0x%02X    │  0x%04X  │\n",
//                    i, j, fp22, fp22_to_double(fp22),
//                    fp8_e4m3, fp8_e5m2, fp16);
//         }
//     }
//     printf("\n");
// }



// =============================================================================
// Architecture summary
// =============================================================================
// void print_summary() {
  
// }

// =============================================================================
// Print active configuration
// =============================================================================
// void print_config() {
//     printf("  Configuration:\n");
//     printf("    Precisions : ");
//     for (size_t i = 0; i < g_cfg.precisions.size(); i++) {
//         if (i > 0) printf(", ");
//         printf("%s", prec_name(g_cfg.precisions[i]));
//     }
//     printf("\n");
//     printf("    Out Prec   : ");
//     for (size_t i = 0; i < g_cfg.out_precisions.size(); i++) {
//         if (i > 0) printf(", ");
//         printf("%s", prec_name(g_cfg.out_precisions[i]));
//     }
//     printf("\n");
//     printf("    Rounding   : %s\n", rm_name(g_cfg.rm));
//     printf("    RNG seed   : %u\n", rng_state);
//     if (g_cfg.test_id == 0)
//         printf("    Tests      : ALL (1-6)\n");
//     else
//         printf("    Tests      : %d only\n", g_cfg.test_id);
//     printf("\n");
// }


// =============================================================================
// Argument parsing
// =============================================================================
PrecisionType parse_precision(const char* s) {
    if (strcmp(s, "FP4_E2M1") == 0 || strcmp(s, "FP4") == 0)     return PREC_FP4_E2M1;
    if (strcmp(s, "FP8_E4M3") == 0 || strcmp(s, "E4M3") == 0)    return PREC_FP8_E4M3;
    if (strcmp(s, "FP8_E5M2") == 0 || strcmp(s, "E5M2") == 0)    return PREC_FP8_E5M2;
    if (strcmp(s, "FP16") == 0)                                    return PREC_FP16;
    if (strcmp(s, "FP32") == 0)                                    return PREC_FP32;
    fprintf(stderr, "  Error: Unknown precision '%s'\n", s);
    fprintf(stderr, "  Valid: FP4_E2M1 | FP8_E4M3 | FP8_E5M2 | FP16 | FP32\n\n");
    exit(1);
}

RoundingMode parse_rounding(const char* s) {
    if (strcmp(s, "RNE") == 0) return RNE;
    if (strcmp(s, "RTZ") == 0) return RTZ;
    if (strcmp(s, "RDN") == 0) return RDN;
    if (strcmp(s, "RUP") == 0) return RUP;
    if (strcmp(s, "RMM") == 0) return RMM;
    fprintf(stderr, "  Error: Unknown rounding mode '%s'\n", s);
    fprintf(stderr, "  Valid: RNE | RTZ | RDN | RUP | RMM\n\n");
    exit(1);
}

bool parse_args(int argc, char* argv[]) {
    g_cfg.precisions.clear();
    g_cfg.out_precisions.clear();
    g_cfg.test_id  = 0;
    g_cfg.rm       = RNE;
    g_cfg.seed     = 0;
    g_cfg.show_help = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            g_cfg.show_help = true;
            return true;
        } else if (strcmp(argv[i], "--prec") == 0 && i + 1 < argc) {
            g_cfg.precisions.push_back(parse_precision(argv[++i]));
        } else if (strcmp(argv[i], "--out-prec") == 0 && i + 1 < argc) {
            g_cfg.out_precisions.push_back(parse_precision(argv[++i]));
        } else if (strcmp(argv[i], "--test") == 0 && i + 1 < argc) {
            g_cfg.test_id = atoi(argv[++i]);
            if (g_cfg.test_id < 1 || g_cfg.test_id > 6) {
                fprintf(stderr, "  Error: Test ID must be 1-6, got %d\n\n", g_cfg.test_id);
                return false;
            }
        } else if (strcmp(argv[i], "--rm") == 0 && i + 1 < argc) {
            g_cfg.rm = parse_rounding(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            g_cfg.seed = (uint32_t)atol(argv[++i]);
        } else {
            fprintf(stderr, "  Error: Unknown argument '%s'\n\n", argv[i]);
            return false;
        }
    }

    if (g_cfg.precisions.empty()) {
        g_cfg.precisions = {PREC_FP4_E2M1, PREC_FP8_E4M3, PREC_FP8_E5M2, PREC_FP16};
    }
    if (g_cfg.out_precisions.empty()) {
        g_cfg.out_precisions = {PREC_FP8_E4M3, PREC_FP8_E5M2, PREC_FP16, PREC_FP32};
    }

    return true;
}


static void print_summary() {}

// =============================================================================
// Main
// =============================================================================
int main(int argc, char* argv[]) {
    if (!parse_args(argc, argv)) {
        //print_usage(argv[0]);
        return 1;
    }

    // if (g_cfg.show_help) {
    //     print_usage(argv[0]);
    //     return 0;
    // }

    rng_state = g_cfg.seed ? g_cfg.seed : (uint32_t)time(nullptr);


    //print_config();

    bool run_all = (g_cfg.test_id == 0);

    if (run_all) print_summary();

    if (run_all || g_cfg.test_id == 2) test_pipelined_throughput();
    // if (run_all || g_cfg.test_id == 3) test_stress();
    // if (run_all || g_cfg.test_id == 4) test_pipeline_visualization();
    // if (run_all || g_cfg.test_id == 5) test_output_conversion();
   // if (run_all || g_cfg.test_id == 6) test_edge_cases();

    printf("  ════════════════════════════════════════════════════════════\n");
    printf("  All tests completed.\n\n");

    return 0;
}
