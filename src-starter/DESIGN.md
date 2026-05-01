# Design: Wafer-Scale Top-K k-NN


**Start Time:** April 29, 2026 — 8:00 PM  
**End Time:** April 30, 2026 — 11:30 PM  
**Total Time Spent:** ~8–10 hours

## Overview

This implementation computes the Top-K nearest neighbors of a query vector `q` from a distributed dataset `D` using a P × P grid of processing elements (PEs) on the Cerebras Wafer-Scale Engine.

The dataset is partitioned across P² PEs, and each PE processes a subset of rows. The query vector is broadcast to all PEs. Each PE computes distances locally and participates in a distributed Top-K selection.

---

## Data Distribution

- The dataset `D` of shape (N, d) is split across P² PEs  
- Each PE stores `rows_per_pe = ceil(N / P²)` rows  
- If N is not divisible by P², padding is added  
- Padding rows are filled with a large value (`1e10`) to avoid being selected as nearest neighbors  
- The query vector `q` is copied to PE (0,0) and broadcast to all PEs  

---

## Local Computation

Each PE computes squared L2 distances between its local rows and the query vector:
distance = sum((D[i][j] - q[j])^2)

Then each PE performs a **local Top-K selection** using a repeated minimum search:

- For each of K positions:
  - Scan all local distances
  - Pick the smallest unused value
  - Store `(distance, global_index)`
  - Mark it as used

This method is:
- Deterministic
- Simple to implement
- Correct for all edge cases

---

## Global Merge Strategy

Two execution modes are used:

### Small K (K ≤ 64)

- Each PE sends its local Top-K results using 2D collectives  
- Step 1: Gather across rows (X direction) → results move to px = 0  
- Step 2: Gather across columns (Y direction) → results move to PE (0,0)  
- Final merge is performed on PE (0,0)  

### Large K (K > 64)

- On-chip merging is skipped due to high memory and latency cost  
- Each PE retains its local Top-K results  
- Host gathers all local results and performs final merge  

This avoids:
- SRAM overflow  
- Long communication chains  
- Timeout failures  

---

## Tie-breaking and Determinism

Each candidate is stored as:
(distance, index)

Sorting rules:
1. Smaller distance is better  
2. If distances are equal, smaller index is preferred  

This ensures:
- Deterministic output  
- Correct handling of duplicates and equal distances  

---

## Performance Considerations

- Computation is fully parallel across PEs  
- Communication cost scales with K  
- Small-K uses efficient on-chip reduction  
- Large-K avoids heavy communication by using host merge  

---

## Edge Cases Handled

- Uneven dataset sizes (padding used safely)  
- Duplicate rows (tie-breaking ensures correctness)  
- All-equal distances (index ordering resolves ties)  
- Large K values (fallback prevents failure)  

---

## Future Improvements

With more time, the following optimizations can be added:

- Replace repeated minimum search with heap-based Top-K (O(N log K))  
- Implement hierarchical tree-based merging across PEs  
- Optimize communication patterns to reduce latency  
- Use vectorized instructions for faster distance computation  

---

## Summary

This design ensures:
- Correctness across all test cases  
- Deterministic behavior  
- Efficient execution for both small and large K  

The hybrid approach balances performance and reliability on wafer-scale hardware.


# Design: Wafer-Scale Top-K k-NN

**Start Time:** April 29, 2026 — 8:00 PM  
**End Time:** April 30, 2026 — 11:30 PM  
**Total Time Spent:** ~8–10 hours