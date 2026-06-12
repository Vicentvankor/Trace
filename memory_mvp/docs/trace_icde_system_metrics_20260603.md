# TRACE ICDE System Metrics

All rows are computed from frozen full-500 JSONL artifacts.  Rate is reader-facing rendered evidence tokens unless otherwise noted; latency is recorded prediction latency in the artifact and should be read as artifact-side API latency, not a universal deployment benchmark.

## Final Rows

| run | n | accuracy | avg_rendered_tokens | p95_rendered_tokens | avg_estimated_input_tokens | operator_or_specialized_decoder_rate | avg_latency_ms | p95_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s500_full500 | 500 | 0.684 | 1437.6 | 2549.2 | 1513.6 | 0.252 | 2679.8 | 4487.8 |
| m500 | 500 | 0.576 | 1504.5 | 2641.5 | 1580.5 | 0.258 | 4036.9 | 6392.4 |
| o500 | 500 | 0.714 | 1060.5 | 2325.7 | 1136.5 | 0.15 | 1951.7 | 3030.5 |
| locomo_qa500 | 500 | 0.614 | 2893.3 | 4107.0 | 3046.1 | 0.238 | 1216.9 | 1977.6 |

## Codeword Distribution

| run | codeword | n | share | accuracy | avg_rendered_tokens | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- |
| s500_full500 | abstention_code | 2 | 0.004 | 1.0 | 2170.5 | 1990.6 |
| s500_full500 | assistant_act_code | 47 | 0.094 | 0.9787 | 1198.6 | 2767.3 |
| s500_full500 | assistant_act_operator | 5 | 0.01 | 1.0 | 1109.0 | 2641.9 |
| s500_full500 | constraint_code | 28 | 0.056 | 0.4643 | 969.3 | 4094.5 |
| s500_full500 | numeric_or_count_operator | 30 | 0.06 | 0.7667 | 2090.2 | 3011.8 |
| s500_full500 | raw_or_default_code | 16 | 0.032 | 0.625 | 8573.0 | 4376.1 |
| s500_full500 | set_aggregation_code | 84 | 0.168 | 0.6429 | 2018.9 | 2887.3 |
| s500_full500 | set_aggregation_operator | 17 | 0.034 | 0.7059 | 2170.9 | 2767.0 |
| s500_full500 | state_or_entity_code | 128 | 0.256 | 0.8438 | 691.5 | 2753.0 |
| s500_full500 | temporal_anchor_code | 71 | 0.142 | 0.2958 | 910.0 | 1864.0 |
| s500_full500 | temporal_anchor_operator | 72 | 0.144 | 0.6667 | 916.0 | 1990.5 |
| m500 | abstention_code | 1 | 0.002 | 1.0 | 2315.0 | 2959.6 |
| m500 | assistant_act_code | 46 | 0.092 | 0.9565 | 1212.7 | 3749.7 |
| m500 | assistant_act_operator | 6 | 0.012 | 1.0 | 1152.5 | 3556.4 |
| m500 | constraint_code | 28 | 0.056 | 0.2143 | 962.9 | 6554.7 |
| m500 | numeric_or_count_operator | 30 | 0.06 | 0.6 | 2197.7 | 3058.0 |
| m500 | raw_or_default_code | 16 | 0.032 | 0.5 | 9692.1 | 5917.3 |
| m500 | set_aggregation_code | 80 | 0.16 | 0.5 | 2088.6 | 4065.1 |
| m500 | set_aggregation_operator | 21 | 0.042 | 0.2857 | 2188.6 | 3578.2 |
| m500 | state_or_entity_code | 128 | 0.256 | 0.7422 | 713.1 | 3949.9 |
| m500 | temporal_anchor_code | 73 | 0.146 | 0.2329 | 916.2 | 3779.4 |
| m500 | temporal_anchor_operator | 71 | 0.142 | 0.662 | 958.6 | 3801.1 |
| o500 | assistant_act_code | 48 | 0.096 | 0.9792 | 1110.4 | 1806.3 |
| o500 | assistant_act_operator | 4 | 0.008 | 1.0 | 903.0 | 1960.7 |
| o500 | constraint_code | 28 | 0.056 | 0.75 | 954.8 | 2213.6 |
| o500 | raw_or_default_code | 16 | 0.032 | 0.75 | 3221.1 | 1795.2 |
| o500 | set_aggregation_code | 94 | 0.188 | 0.5532 | 1709.8 | 2147.4 |
| o500 | set_aggregation_operator | 19 | 0.038 | 0.8947 | 1443.3 | 2225.1 |
| o500 | state_or_entity_code | 172 | 0.344 | 0.7558 | 619.4 | 1710.9 |
| o500 | temporal_anchor_code | 67 | 0.134 | 0.5373 | 783.8 | 2245.0 |
| o500 | temporal_anchor_operator | 52 | 0.104 | 0.7308 | 920.8 | 1957.5 |
| locomo_qa500 | entity_property_code | 41 | 0.082 | 0.4878 | 1572.0 | 991.0 |
| locomo_qa500 | graph_date_code | 81 | 0.162 | 0.7654 | 510.7 | 1694.6 |
| locomo_qa500 | raw_or_default_code | 142 | 0.284 | 0.5845 | 3627.8 | 1159.3 |
| locomo_qa500 | relation_path_code | 20 | 0.04 | 0.6 | 1659.5 | 1081.5 |
| locomo_qa500 | set_aggregation_code | 29 | 0.058 | 0.5862 | 3980.7 | 1119.5 |
| locomo_qa500 | set_coverage_code | 35 | 0.07 | 0.8 | 3430.6 | 1190.6 |
| locomo_qa500 | set_distortion_gate_code | 23 | 0.046 | 0.7391 | 3247.8 | 1138.4 |
| locomo_qa500 | state_or_entity_code | 101 | 0.202 | 0.5446 | 3695.2 | 1090.6 |
| locomo_qa500 | temporal_anchor_code | 28 | 0.056 | 0.4643 | 3895.4 | 1207.6 |

## Ablation / Recovery Rows

| run | n | accuracy | avg_rendered_tokens | p95_rendered_tokens | operator_or_specialized_decoder_rate | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- |
| s500_clean_rd | 500 | 0.544 | 1374.9 | 2603.5 | 0.042 | 3751.4 |
| s500_codebook_v12 | 500 | 0.684 | 1437.6 | 2549.2 | 0.252 | 2679.8 |
| m500_clean_rd | 500 | 0.436 | 1469.8 | 2761.8 | 0.042 | 5179.8 |
| m500_codebook_v12 | 500 | 0.576 | 1504.5 | 2641.5 | 0.258 | 4036.9 |
| o500_clean_rd | 500 | 0.66 | 1060.5 | 2325.7 | 0.046 | 1951.7 |
| o500_temporal_datefix | 500 | 0.714 | 1060.5 | 2325.7 | 0.15 | 1951.7 |
| locomo_clean_rd | 500 | 0.388 | 2486.4 | 4318.2 | 0.0 | 1966.7 |
| locomo_graph_set_entity | 500 | 0.59 | 2982.6 | 4107.0 | 0.162 | 1216.9 |
| locomo_graph_set_entity_relation | 500 | 0.598 | 2893.3 | 4107.0 | 0.202 | 1216.9 |
| locomo_event_safe_distortion_gate | 500 | 0.614 | 2893.3 | 4107.0 | 0.238 | 1216.9 |

## Interpretation

- The ICDE system claim should be framed as a query-time evidence-codebook operator under a rate budget.
- The LoCoMo artifact is a conservative composition experiment; a deployed policy would choose one codeword family before decoding instead of running every diagnostic branch.
- Operator firing is reported to separate deterministic or specialized readout from plain LLM reading.
