# Five-seed tracked receiver sweep

Accepted full acquisitions: 20/20.

All compared methods use the causal two-state phase/frequency tracker. The CNN heads,original BONG priors and common soft Viterbi remain unchanged.512-byte PSDU,TGn-B,8% nonlinear EVM,0.5-degree AMPM,depth2,100 packets/SNR,TX -20dB/manualRX +30dB. Primary endpoint:10% BLER;5% secondary.

Files: fig6.pdf/png (pre-Viterbi coded BER),fig7.pdf/png (RF-opportunity BLER),fig6_postfec.pdf/png,fig7_host.pdf/png,table_I.tex,table_II.tex,table_III.tex,table_latency.tex,CSV companions,per_seed_thresholds.csv,measurements.csv andphase_health.json.

Per-seed thresholds use monotone bracket interpolation,no extrapolation. Means require allfive paired thresholds; unresolved targets remain blank/dashes with resolution counts retained in CSV. Curves average seeds equally on their common measured-SNR support. No confidence or statistical superiority claim is made. The original0-10% common-working-region calculation is retained for latency summaries.

RF misses and host L-SIG failures count as failures rather than being filtered. Post-FEC BER retains the host-L-SIG whole-payload erasure convention. ARM gate counters include startup/tuning and must not be equated with missed scored slots. Live rate audits are soft real-time pipeline bounds,not hard per-packet deadlines. Failed-rate acquisitions remain recorded and are excluded explicitly from accepted summaries.

No pre-tracker A/B sweep is repeated here;TableII compares tracked CNN-BONG against equally tracked LS-MMSE andCNN-SGD. No paper or release files are updated.

Rerun the same sweep command to resume completed acquisitions. Source/settings changes require a new output directory.

Metadata correction: the historical README said 5% EVM; the saved protocol and campaign are 8%. Numeric results are unchanged.
