from gemm_ut_helper import run_gemm_cases

if __name__ == "__main__":
    run_gemm_cases(
        candidate_id="s2-prefill-09",
        expected_kernel="nvjet_sm90_tst_64x272_64x5_1x1_h_bz_TNT",
        cases=[
            {"name": "hc_input_mix_down_extend_8174", "m": 8174, "k": 10240, "n": 320},
            {"name": "shared_expert_gate_up_extend_8174", "m": 8174, "k": 2560, "n": 320},
        ],
    )
