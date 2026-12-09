# Re-snapshot the SFT pipeline code from the live working repo.
# Long-Horizon is the single working copy - edit there, then run this.
$src = 'D:\TrustMed-RL\Long-Horizon'
$dst = $PSScriptRoot
$files = @('sp_consult.py','gate_engine_bridge.py','prompts_sft.py','prompts_eval.py',
           'prompts_rl.py','prompts_v3.py','sft_sampler.py','topup_b5.py',
           'collect_sft.py','panel_judge.py','judge_adapter.py','qc_filter.py',
           'score_records.py','export_sft.py','split_sft.py','build_review.py',
           'render_contract3.py')
foreach ($f in $files) { Copy-Item (Join-Path $src $f) (Join-Path $dst $f) -Force }
$tests = @('test_sft_tooling.py','test_post_baseline.py','test_panel_assets.py',
           'test_v4_redesign.py','test_modular_prompts.py','test_gate_flow.py',
           'test_gate_loop.py')
foreach ($t in $tests) { Copy-Item (Join-Path $src "tests\$t") (Join-Path $dst "tests\$t") -Force }
foreach ($e in @('Reward.py','verdict_fusion.py','ontology_check.py')) {
    Copy-Item "D:\TrustMed-RL\code\eval\$e" (Join-Path $dst "eval_canon\$e") -Force }
$head = (git -C $src rev-parse --short HEAD)
"synced from Long-Horizon @ $head, $(Get-Date -Format 'yyyy-MM-dd HH:mm') - update README provenance if HEAD moved"
