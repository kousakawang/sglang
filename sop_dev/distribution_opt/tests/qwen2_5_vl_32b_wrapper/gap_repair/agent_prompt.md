阅读 `sidp/SIDP_SOP/sop_dev/distribution_opt/README.md` 和 `tests/qwen2_5_vl_32b_wrapper/gap_repair/README.md`（后一个路径相对 distribution_opt），完成这轮间距修复 A/B 的离线核对。

使用 gap_repair/reference/inputs/config.json、protocol.md 和归档产物，不调用 wrapper，不启动服务，不重新发送请求。按 README 调用 verify_gap_reference.py，核对原始 trace/请求、匹配后的 decode 指标、新生成器与实测 plan 的一致性，以及原 golden/ranking/top3 未变。

总结原版与修正版的间距、通信源与 buffer 如何保持，报告实测差异及证据边界：当前 decode 基本持平，不能因为相邻 fetch 就断言阻塞。保留原版、新增修正版候补供未来任务实测；multi_pairs 保留成对对照。不要将本次 A/B 的绝对吞吐混入旧批次重排 best3，不覆盖归档。
