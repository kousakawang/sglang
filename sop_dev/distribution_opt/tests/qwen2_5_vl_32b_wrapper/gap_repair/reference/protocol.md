# Isolated multi_uniform gap repair A/B

Only experiment files under this directory may be written. No changes to original SOP or framework.
A = frozen n06_multi_uniform; B = n06_multi_gap_repaired. Preserve 6 fetched layers per rank,
owner sequence at every fetch ordinal, first/last fetch, even count, total source payload,
and 2 receive buffers. Minimize changed positions subject to every within-forward gap >=9.

Predeclared order: A B B A. Four fresh service-group launches, one 96-request trial each,
concurrency=80. Same real input/EOS, radix flush then natural reuse, full CUDA Graph,
compute/DMA/Event/coord_none, same sample-every-4 decode Event probe as distribution_opt.
No per-layer profiler, no barrier among forwards, no new native baseline. The control is A.

Primary: compare decode-forward latency/throughput under common actual B/Graph B/context buckets
across all four trials. Require valid eight-rank samples and >=50% common support.
Secondary: raw decode rates, per-rank B/KV/retractions, client elapsed and output tokens/s
(with identical Event sampling). Min/max are observations, not confidence intervals.
Do not tune the plan or request set after seeing results. No benefit is an acceptable outcome.
