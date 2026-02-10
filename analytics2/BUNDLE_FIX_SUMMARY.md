# Bundle MCMC Fix Summary

## Problem Identified

The original code had a **critical train-test routing mismatch** that caused catastrophic generalization failure:

### What was happening:
1. SA/MCMC rewired only TRAIN rows of the mask table
2. Test examples still indexed into the SAME mask table (at positions Ntr..Ntot-1)
3. Those test positions contained REWIRED patterns that didn't match test inputs
4. Result: test routing was essentially random/mismatched → train acc 0.99, test acc 0.12

### Why this broke the causal story:
- The test collapse happened **immediately at epoch 11** when routing was first enabled
- At that point, overlap was ~0.997 (only 0.3% edges changed)
- So the failure couldn't be due to "destroyed bundle structure"
- It was a **routing indexing artifact**, not a bundle causality signal

## The Fix (Option A: Global Indexing with Train/Test Separation)

### Changes made to `mcmc_3101.py`:

1. **Test masks now stay at baseline** (lines 898-908):
   ```python
   # Create intervention mask: rewired train + baseline test
   intervention_mask = np.empty_like(best_mask)
   intervention_mask[:Ntr] = best_mask[:Ntr]  # rewired train routing
   intervention_mask[Ntr:] = baseline_mask_copy[Ntr:]  # baseline test routing
   ```

2. **SA evaluation restricted to train rows** (lines 467-473):
   - `score_idx` and `eval_idx` now sampled from train labels only
   - Metrics and overlap computed only on rows being modified

3. **Added documentation** explaining the causal interpretation:
   - Train routing: rewired by SA (tests "what if bundles changed")
   - Test routing: baseline gates (deterministic from test inputs)

## What This Enables

Now you can validly test the bundle causality hypothesis:

### Expected behavior with fix:
- **Baseline test routing**: test acc should stay reasonable (not collapse to 0.12)
- **Random rewiring (train)**: should decrease J → worse test performance vs baseline
- **SA optimized (train)**: should maintain/improve J → better test vs random at same overlap
- **Volume curve**: can now plot test acc vs overlap distance meaningfully

### Key metrics to track:
- `overlap`: how far rewired train routing has drifted from baseline train gates
- `J` (CKA, eigenmass, blockiness): bundle structure of TRAIN routing
- Train acc: should fit well (using rewired routing)
- Test acc: now depends on "downstream refit quality" + whether train bundle structure generalizes

## Verification Checklist

To confirm the fix works:

1. ✅ Test acc should NOT crater at epoch 11 anymore
2. ✅ Test acc at no-refit should be > 0.5 (random chance is 0.1 for 10 classes)
3. ✅ After refit, test acc should recover toward baseline levels
4. ✅ SA vs random should show meaningful difference (SA keeps higher J → better test)

## Alternative Approaches (Not Implemented)

### Option B: Routing Rule (no per-example table)
- Define `m(x)` as a function of input/features (e.g., hash routing, prototype matching)
- Test routing would be well-defined without a table
- More elegant but requires redesigning intervention mechanism

### Option C: Disable routing at test time
- Set `route_layer=0` during eval (no intervention on test)
- Only shows "can train routing be changed" without testing generalization
- Less clean for thesis narrative

## File Changes

### `/home/goring/path_kernel/analytics2/mcmc_3101.py`
- Added `n_train` parameter to `run_sa()`
- Modified SA to sample/evaluate only on train rows
- Fixed intervention mask construction to preserve test baseline routing
- Added comprehensive documentation

### `/home/goring/path_kernel/analytics2/3103_mcmc2.py`
- Added `offset` parameter to `make_loader()` for global indexing
- Modified mask initialization to extract from train+test concatenated
- Added `row_pool` parameter to routing functions to restrict swaps to train rows
- After each routing update, test masks are restored to baseline
- Changed mask_table size from [Ntr, width] to [Ntot, width]
- Test loader now uses offset indices [Ntr..Ntr+Nte-1]
- Added comprehensive documentation explaining the causal interpretation

## Next Steps

1. Re-run experiments with fixed code
2. Verify test acc doesn't collapse at routing enable
3. Compare SA vs random rewiring (should see difference now)
4. Build volume curves: test acc vs overlap for bundle causality story
