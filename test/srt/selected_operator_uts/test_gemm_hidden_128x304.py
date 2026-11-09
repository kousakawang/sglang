from gemm_ut_helper import run_gemm_cases

if __name__ == "__main__":
    run_gemm_cases(
        candidate_id="s2-prefill-05",
        expected_kernel="nvjet_sm90_tst_128x304_64x3_2x1_v_bz_coopA_TNT",
        cases=[
            {"name": "attention_out_projection_extend_8133", "m": 8133, "k": 1536, "n": 2560},
            {"name": "shared_expert_down_extend_8133", "m": 8133, "k": 160, "n": 2560},
            {"name": "ple_value_projection_extend_8133", "m": 8133, "k": 2560, "n": 2560},
        ],
    )
