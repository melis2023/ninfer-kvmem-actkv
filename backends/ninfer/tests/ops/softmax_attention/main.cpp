#include <cstdlib>
#include <exception>
#include <iostream>
#include <string_view>

int run_softmax_attention_causal_cache_tests();
int run_softmax_attention_dflash2_tests();
int run_softmax_attention_int8_prompt_tests();
int run_softmax_attention_prompt_split_tests();
int run_softmax_attention_small_t_tier_tests();
int run_softmax_attention_fp8_prompt_tests();
int run_softmax_attention_pack_gqa_tests();
int run_softmax_attention_nvfp4_tests();
int run_softmax_attention_k8v4_tests();
int run_softmax_attention_rk4v4_e8_tests();
int run_softmax_attention_rk2v4_e8_tests();
int run_softmax_attention_plain_and_packed_tests();
int run_softmax_attention_context_tests();
int run_softmax_attention_wide_tests();
int run_softmax_attention_parallel_tile_tests();
int run_softmax_attention_quantized_depth_tests();
int run_softmax_attention_tensor_share_tests();
int run_softmax_attention_position_split_tests();
int run_softmax_attention_invariant_tests();
int run_softmax_attention_history_rescale_tests();

namespace {

// Without this, any throw out of a suite leaves MSVC to terminate the process with
// STATUS_STACK_BUFFER_OVERRUN (0xC0000409) and no output at all -- which reads exactly like memory
// corruption in a CUDA kernel and is not. That misdiagnosis cost real time on the DFlash2 sweep:
// the actual fault was a std::vector index out of range in the host-side reference, and it took
// compute-sanitizer reporting zero device errors to rule the GPU out.
int run_guarded(const char* what, int (*suite)()) {
    try {
        return suite();
    } catch (const std::exception& error) {
        std::cerr << "softmax_attention: " << what << " threw: " << error.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "softmax_attention: " << what << " threw a non-std exception\n";
        return 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--quantized-depth-only")
        return run_guarded("quantized depth", run_softmax_attention_quantized_depth_tests);
    if (argc == 2 && std::string_view(argv[1]) == "--wide-only")
        return run_guarded("wide", run_softmax_attention_wide_tests);
    if (argc == 2 && std::string_view(argv[1]) == "--parallel-tiles-only")
        return run_guarded("parallel tiles", run_softmax_attention_parallel_tile_tests);
    if (argc == 2 && std::string_view(argv[1]) == "--dflash2-only")
        return run_guarded("dflash2", run_softmax_attention_dflash2_tests);
    if (argc == 2 && std::string_view(argv[1]) == "--int8-prompt-only")
        return run_guarded("int8 prompt", run_softmax_attention_int8_prompt_tests);
    if (argc == 2 && std::string_view(argv[1]) == "--prompt-splits-only") {
        // The split policy is read once, at the first prompt launch.
#ifdef _WIN32
        _putenv_s("NINFER_PROMPT_SPLITS", "3");
#else
        setenv("NINFER_PROMPT_SPLITS", "3", 1);
#endif
        return run_guarded("split-key prompt", run_softmax_attention_prompt_split_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--small-t-tiers-only")
        return run_guarded("small-T tiers", run_softmax_attention_small_t_tier_tests);
    if (argc == 2 && std::string_view(argv[1]) == "--fp8-prompt-only")
        return run_guarded("fp8 prompt", run_softmax_attention_fp8_prompt_tests);
    if (argc == 2 && std::string_view(argv[1]) == "--pack-gqa-only") {
        // Both switches are read once, at the first prompt launch.
#ifdef _WIN32
        _putenv_s("NINFER_PROMPT_FAST", "0");
        _putenv_s("NINFER_PROMPT_PACK_GQA", "1");
#else
        setenv("NINFER_PROMPT_FAST", "0", 1);
        setenv("NINFER_PROMPT_PACK_GQA", "1", 1);
#endif
        return run_guarded("packed-GQA prompt", run_softmax_attention_pack_gqa_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--nvfp4-only") {
        return run_guarded("nvfp4", run_softmax_attention_nvfp4_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--k8v4-only") {
        return run_guarded("k8v4", run_softmax_attention_k8v4_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--rk4v4-e8-only") {
        return run_guarded("rk4v4-e8", run_softmax_attention_rk4v4_e8_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--rk2v4-e8-only") {
        return run_guarded("rk2v4-e8", run_softmax_attention_rk2v4_e8_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--tensor-shares-only") {
        return run_guarded("tensor shares", run_softmax_attention_tensor_share_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--position-split-only") {
        return run_guarded("position split", run_softmax_attention_position_split_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--invariant-only") {
        return run_guarded("invariant", run_softmax_attention_invariant_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--history-rescale-only") {
        return run_guarded("history rescale", run_softmax_attention_history_rescale_tests);
    }
    if (argc == 2 && std::string_view(argv[1]) == "--plain-packed-only") {
        return run_guarded("plain/packed", run_softmax_attention_plain_and_packed_tests);
    }
    if (argc != 1) {
        std::cerr
            << "usage: ninfer_softmax_attention_test "
               "[--dflash2-only|--nvfp4-only|--k8v4-only|--rk4v4-e8-only|--rk2v4-e8-only|"
               "--int8-prompt-only|--prompt-splits-only|--small-t-tiers-only|--fp8-prompt-only|"
               "--pack-gqa-only|--wide-only|--parallel-tiles-only|--quantized-depth-only|"
               "--tensor-shares-only|--position-split-only|--invariant-only|"
               "--history-rescale-only|--plain-packed-only]\n";
        return 2;
    }
    const int causal = run_guarded("causal cache", run_softmax_attention_causal_cache_tests);
    if (causal == 77) return 77;

    const int plain_and_packed = run_guarded("plain/packed", run_softmax_attention_plain_and_packed_tests);
    if (plain_and_packed == 77) return 77;

    const int context = run_guarded("context", run_softmax_attention_context_tests);
    if (context == 77) return 77;

    const int failures = causal + plain_and_packed + context;
    std::cout << (failures == 0 ? "softmax_attention: PASS\n" : "softmax_attention: FAIL\n");
    return failures == 0 ? 0 : 1;
}
