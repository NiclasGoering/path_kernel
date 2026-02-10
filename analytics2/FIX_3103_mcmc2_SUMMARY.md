# Fix for 3103_mcmc2.py - Bundle Causality Train-Test Routing Separation

## Problem Identified

The original code had a **critical train-test routing mismatch**:

### Original Behavior:
1. `mask_table` was only size `[Ntr, width]` (train samples only)
2. Train loader had indices `[0..Ntr-1]`, test loader had indices `[0..Nte-1]`
3. When test evaluated with `model(x, idx)`, it indexed `mask_table[idx]`
4. Test indices in range `[0..Nte-1]` were fetching **TRAIN routing masks**
5. Result: test got random/mismatched routing → catastrophic failure

### Symptoms:
- Test acc craters to ~0.12 (near chance) immediately when routing enabled
- Train acc → ~0.99 (perfect memorization via routing keys)
- Test loss explodes to 30-50 (confident but wrong)
- Happens at epoch 11 (first routing epoch) when overlap still ~0.997

## The Fix

### 1. Global Indexing with Train-Test Concatenation

**Changed `make_loader()` to support index offsets:**
```python
def make_loader(X, y, batch_size, shuffle, offset=0):
    idx = torch.arange(X.shape[0], dtype=torch.long) + offset
    # ...
```

**Updated data loading with global indices:**
```python
Ntr, Nte = Xtr.shape[0], Xte.shape[0]
Ntot = Ntr + Nte

# Train: indices [0..Ntr-1]
train_loader = make_loader(Xtr, ytr, batch_size, shuffle=True, offset=0)

# Test: indices [Ntr..Ntr+Nte-1]
test_loader = make_loader(Xte, yte, batch_size, shuffle=False, offset=Ntr)
```

### 2. Extract Masks for Both Train and Test

**Changed mask initialization to concatenated train+test:**
```python
# Create concatenated loader
X_concat = torch.cat([Xtr, Xte], dim=0)
y_concat = torch.cat([ytr, yte], dim=0)
concat_loader = make_loader(X_concat, y_concat, batch_size, shuffle=False, offset=0)

# Extract baseline ReLU gates for ALL samples
relu_mask = model.extract_relu_mask(concat_loader, device, layer, N=Ntot)
mask_table = relu_mask.clone()  # [Ntot, width] on device
baseline_mask = mask_table.cpu().numpy().copy()  # save for restoration
```

### 3. Restrict Routing Updates to Train Rows Only

**Added `row_pool` parameter to routing functions:**
```python
def propose_double_edge_swap(..., row_pool=None):
    if row_pool is not None:
        i1 = int(rng.choice(row_pool))
        i2 = int(rng.choice(row_pool))
    # ...

def routing_update(..., row_pool=None):
    # Only swaps rows in row_pool
    # ...
```

**Routing updates only modify train rows:**
```python
train_row_pool = np.arange(Ntr, dtype=np.int64)

routing_update(
    mode=mode,
    # ...
    row_pool=train_row_pool  # CRITICAL: only swap train rows
)
```

### 4. Restore Test Masks to Baseline After Each Update

**After every routing update:**
```python
# CRITICAL: Restore test rows to baseline
mask_table[Ntr:] = torch.from_numpy(baseline_mask[Ntr:]).to(device)
test_bits = MaskBits.from_bool_matrix(baseline_mask[Ntr:])
mask_bits.bits[Ntr:] = test_bits.bits
```

### 5. Overlap Computed on Train Rows Only

**Updated overlap function:**
```python
def edge_overlap_fraction(bits0, bits, row_pool=None):
    if row_pool is not None:
        bits0 = bits0[row_pool]
        bits = bits[row_pool]
    # compute overlap...
```

This ensures overlap metric tracks train routing drift, not contaminated by test (which never changes).

## Key Changes Summary

| Component | Before | After |
|-----------|--------|-------|
| `mask_table` size | `[Ntr, width]` | `[Ntot, width]` |
| Train indices | `[0..Ntr-1]` | `[0..Ntr-1]` ✓ |
| Test indices | `[0..Nte-1]` ❌ | `[Ntr..Ntot-1]` ✓ |
| Routing updates | All rows | Train rows only ✓ |
| Test routing | Rewired (wrong) ❌ | Baseline gates ✓ |
| Overlap metric | All rows | Train rows only ✓ |

## What This Enables

### Now you can validly test the bundle causality hypothesis:

✅ **Test routing is deterministic** from test inputs (baseline ReLU gates)  
✅ **No train-test routing mismatch** (test won't collapse to 0.12 anymore)  
✅ **SA vs random should show meaningful difference** (SA preserves bundle structure)  
✅ **Can build volume curves**: test acc vs overlap distance from baseline  

### Expected Behavior After Fix:

1. **At epoch 11** (first routing epoch):
   - Test acc should **NOT collapse** to ~0.12
   - Should stay reasonable (> 0.5, ideally > 0.7)

2. **During training**:
   - Train acc: fits well using rewired routing
   - Test acc: depends on whether train bundle structure generalizes

3. **SA vs random rewiring**:
   - Random: degrades J → worse test performance
   - SA: maintains/improves J → better test vs random at same overlap

4. **Overlap metric**:
   - Tracks train routing drift from baseline
   - Not contaminated by test (which stays at 1.0 overlap)

## Verification Checklist

After running with fix:

- [ ] Test acc > 0.5 at epoch 11 (not ~0.12)
- [ ] Test acc recovers/stays reasonable throughout training
- [ ] SA maintains higher J than random
- [ ] SA achieves better test acc than random at similar overlap
- [ ] Train acc still fits well (~0.95+)

## Implementation Notes

### Files Modified:
- `/home/goring/path_kernel/analytics2/3103_mcmc2.py`

### Key Functions Changed:
- `make_loader()`: added `offset` parameter
- `propose_double_edge_swap()`: added `row_pool` parameter
- `routing_update()`: added `row_pool` parameter
- `edge_overlap_fraction()`: added `row_pool` parameter
- `main()`: comprehensive rewrite of mask initialization and routing logic

### Documentation Added:
- Docstring in `main()` explaining the causal interpretation
- Comments throughout explaining train-test separation
- Updated `routing_update()` docstring with `row_pool` explanation

## Comparison to Other Approaches

### ✅ Option A: Global Indexing (Implemented)
- Train+test masks in one table with offset indices
- Train routing rewired, test stays baseline
- Clean, enables causal interpretation

### ❌ Option B: Routing Rule (Not Implemented)
- Would require `m(x)` as function of input
- More elegant but requires major redesign
- Future work

### ❌ Option C: Disable Test Routing (Not Implemented)
- Set `route_layer=0` during eval
- Only shows "can train routing change", not generalization
- Less useful for thesis narrative
