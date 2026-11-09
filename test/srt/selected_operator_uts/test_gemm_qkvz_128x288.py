from gemm_ut_helper import run_gemm_cases

if __name__ == "__main__":
    run_gemm_cases(
        candidate_id="s2-prefill-10",
        expected_kernel="nvjet_sm90_tst_128x288_64x4_2x1_v_bz_coopA_TNT",
        cases=[{"name": "linear_attention_qkvz_extend_8174", "m": 8174, "k": 2560, "n": 4096}],
    )
