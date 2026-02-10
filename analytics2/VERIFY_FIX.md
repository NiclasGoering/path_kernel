# Verification Guide for Bundle Causality Fix

## Quick Test Commands

### Test the fix with SVHN + route_random:
```bash
python analytics2/3103_mcmc2.py \
  --dataset svhn \
  --algo route_random \
  --route_warmup_epochs 10 \
  --epochs 30 \
  --width 512 \
  --depth 4 \
  --route_layer 3 \
  --batch_size 256 \
  --outdir ./test_fix_random \
  --device cuda
```

### Test with route_sa:
```bash
python analytics2/3103_mcmc2.py \
  --dataset svhn \
  --algo route_sa \
  --route_warmup_epochs 10 \
  --epochs 30 \
  --width 512 \
  --depth 4 \
  --route_layer 3 \
  --batch_size 256 \
  --outdir ./test_fix_sa \
  --device cuda
```

## What to Check

### 1. Epoch 11 (First Routing Epoch) - CRITICAL
Look at the CSV trace or terminal output for epoch 11:

**BEFORE FIX:**
```
[epoch  11] train acc 0.9400 test acc 0.3800  | J 0.7800 overlap 0.997
```
❌ Test acc craters immediately

**AFTER FIX (Expected):**
```
[epoch  11] train acc 0.9400 test acc 0.7800  | J 0.7800 overlap 0.997
```
✅ Test acc stays reasonable

### 2. Throughout Training
Check `train_trace.csv`:

```python
import pandas as pd
df = pd.read_csv('test_fix_sa/train_trace.csv')

# Plot test accuracy over time
import matplotlib.pyplot as plt
plt.plot(df['epoch'], df['test_acc'], label='test')
plt.plot(df['epoch'], df['train_acc'], label='train')
plt.axvline(x=10, color='r', linestyle='--', label='routing enabled')
plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Train vs Test Accuracy (with fix)')
plt.savefig('verify_fix.png')
```

**Expected pattern:**
- Epochs 1-10: normal training curve
- Epoch 11: test acc **should NOT drop** dramatically
- Epochs 11+: test acc may fluctuate but stays > 0.5

### 3. SA vs Random Comparison

Run both algorithms and compare:

```python
import pandas as pd

df_sa = pd.read_csv('test_fix_sa/train_trace.csv')
df_rand = pd.read_csv('test_fix_random/train_trace.csv')

# Compare final performance
print("SA final test acc:", df_sa.iloc[-1]['test_acc'])
print("Random final test acc:", df_rand.iloc[-1]['test_acc'])

# Compare J values
print("SA final J:", df_sa.iloc[-1]['route_J'])
print("Random final J:", df_rand.iloc[-1]['route_J'])

# SA should maintain higher J and better test acc
```

**Expected:** SA > random on both J and test_acc

### 4. Overlap Metric
```python
import matplotlib.pyplot as plt

# Plot overlap vs test acc
mask = df_sa['route_overlap'].notna()
plt.scatter(df_sa[mask]['route_overlap'], df_sa[mask]['test_acc'], label='SA')
plt.xlabel('Overlap with baseline (train routing)')
plt.ylabel('Test Accuracy')
plt.title('Bundle Volume Curve')
plt.savefig('volume_curve.png')
```

**Expected:** As overlap decreases (train routing drifts), test acc should degrade if bundles matter

## Red Flags (Signs Fix Didn't Work)

❌ **Test acc drops to ~0.10-0.15 at epoch 11**  
→ Routing mismatch still present, check offset logic

❌ **Test loss explodes to 20-50**  
→ Model is confident but wrong, routing key problem

❌ **Train acc → 0.99, test acc → 0.12, stable**  
→ Classic memorization via routing keys, indexing bug

❌ **SA and random give identical results**  
→ Either both broken or not enough differentiation in objective

## Success Criteria

✅ **Test acc at epoch 11 > 0.50** (ideally > 0.70)  
✅ **Test acc stays reasonable throughout** (> 0.50)  
✅ **SA maintains higher J than random**  
✅ **SA achieves better test acc than random** (even if small difference)  
✅ **Overlap metric decreases over time** (train routing drifts)  
✅ **Train acc fits well** (~0.95+)

## Debug Tips

### If test still collapses:

1. **Check loader indices:**
```python
# Add debug print in main():
for x, y, idx in test_loader:
    print("Test indices:", idx[:10])
    break
# Should print: tensor([Ntr, Ntr+1, Ntr+2, ...])
```

2. **Check mask_table size:**
```python
# Add after mask initialization:
print(f"mask_table.shape = {mask_table.shape}")  # Should be [Ntot, width]
print(f"Ntr={Ntr}, Nte={Nte}, Ntot={Ntot}")
```

3. **Verify test rows unchanged:**
```python
# After routing update:
test_changed = (mask_table[Ntr:].cpu().numpy() != baseline_mask[Ntr:]).sum()
print(f"Test mask changes: {test_changed}")  # Should be 0
```

## Long-term Verification

For full experiments (80+ epochs), check:

1. **Bundle degradation curve**: random should degrade J faster than SA
2. **Volume curve**: plot test acc vs overlap on train routing
3. **Refit experiments**: test whether baseline routing can be recovered

If all checks pass, the fix is working correctly and you can proceed with bundle causality experiments!
