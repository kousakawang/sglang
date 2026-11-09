from gemm_ut_helper import run_gemm_cases

if __name__ == "__main__":
    run_gemm_cases(
        candidate_id="s2-prefill-08",
        expected_kernel="nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN",
        cases=[
            {"name": "full_attention_qkv_extend_8133", "m": 8133, "k": 2560, "n": 7168},
            {"name": "hc_input_mix_up_extend_8174", "m": 8174, "k": 320, "n": 10240},
            {"name": "ple_key_projection_extend_8192", "m": 8192, "k": 2560, "n": 10240},
        ],
    )
