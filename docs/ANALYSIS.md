# Prefill corruption analysis (round 111)

## Facts from run 8312 (F8312.err), scheduler 00000237442C1E40 = "main" sched

```
graph 1..4 : 50 splits, 48 host weight copies  (TG)   slot 0.00 MiB x 3
graph 5    : 144 splits, 142 host weight copies (PP)  slot 450.00 MiB x 3
graph 6    : 50 splits, 48 host weight copies  (TG)   slot 450.00 MiB x 3   <-- TG AFTER PP, SAME sched
graph 7    : 144 splits, 142 host weight copies (PP)  slot 450.00 MiB x 3
graph 8..10: 50 splits (TG) sched 000002370802E2B0      slot 0.00 MiB
graph 11,12: 145 splits, 141 copies (PP) sched C1E40    slot 450.00 MiB
graph 13,14: 50 splits (TG) sched 0000025A7111A5D0      slot 0.00 MiB
graph 15+  : 50 splits (TG) sched 0000025A711E3DE0      slot 0.00 MiB   <-- ALL decode TG graphs
```

## Key structural facts

1. `ggml_backend_sched_stage_host_weights()` assigns
   `dst->data = base + (split_id % n_slots) * slot_size`
   where `slot_size` is the **monotonic max** over all graphs of the per-split byte total.
   => slot index is derived from the **split index**, and slot_size is global to the scheduler.

2. The copy tensors (`tensor_id_copy`) are **persistent per (src, backend)** and shared by
   all graphs of the scheduler. Their `data` is mutated by the staging at compute time.

3. The **same scheduler** runs the PP graph and some TG graphs. So the PP expert weights
   (450 MiB per split) and the TG `moe_cache.slot_map` (2 KiB per split) share one buffer
   and one slot index space.

## The mechanism that explains "1 slot = correct, >=2 slots = corrupt"

With n_slots == 1 every host weight of every split of every graph lands at `base + 0`.
The TG slot_map therefore overwrites the first 2 KiB of the expert weight at base+0 **too**,
so the TG/PP overlap cannot explain the 1 vs 3 difference.

=> The 1 vs 3 difference must come from the **slot index** itself: with >=2 slots two
different splits of the *same* graph get different addresses, and the address of a given
copy tensor therefore depends on **which graph was staged last**.

### THE BUG (shared copy tensor re-pointed across graphs)

`dst->data` is a property of the **shared** copy tensor. The staging runs at compute time
(line 2406) for the *current* graph and re-points every host weight copy tensor of *that
graph*. But `ggml_backend_sched_split_graph()` (build time) sets
`node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy)`
for the nodes of the graph that is being built.

**A graph is BUILT once but COMPUTED many times.** Between the build of graph N and its
compute, the staging of other graphs may re-point the copy tensors of graph N.

Concretely, the PP graph and the TG graphs are built once each (graph cache) and then
computed alternately. The staging at compute time (line 2406) re-points the copy tensors
of the graph being computed. If the PP graph's copy tensors are re-pointed by a TG staging
(and vice versa), the graph's nodes point at the WRONG destination.

**With n_slots == 1 all destinations are base+0, so a wrong re-pointing is invisible.**
**With n_slots >= 2 the wrong destination is a different slot -> the compute reads the
uploaded data of a different split -> garbage.** THIS MATCHES THE OBSERVED MATRIX EXACTLY
(1 slot correct, 2/3/16 slots corrupt).

### Why the addresses looked "consistent" in run 8310

`sched-addr:` only prints when the address of a copy tensor CHANGES. The PP expert copies
always get base+(i%3)*slot_size and the TG slot_map copies always get base+(j%3)*slot_size,
because the slot index is a pure function of the split index and the slot size is constant
after the first PP graph. So the addresses never change and the log looks fine - the bug is
not a changing address but **the wrong tensor being given the address of the current graph's
split** (the copy tensor of the PP graph for split i and the copy tensor of the TG graph for
split i are DIFFERENT objects, but they are assigned the SAME address, and both graphs' nodes
reference their own object).

Wait - they are different objects, so they each keep their own data pointer. Re-pointing
object A does not change object B.

=> the remaining possibility is that the SAME source tensor is used by BOTH graphs
(`src_id` identical) -> the SAME copy tensor object -> the staging of the TG graph
re-points the object that the PP graph's nodes also reference.

## NEXT ACTION (implemented next)

Give each graph its own copy tensor per split, i.e. allocate the staging destination
per (split, source) instead of mutating a shared tensor. Concretely: in the staged branch
of `ggml_backend_sched_copy_input`, allocate a dedicated destination tensor for the split
(the split already has its own `input_cpy` per source; the fix is to make the destination
address part of the copy tensor rather than a mutable field shared between graphs).

**SIMPLEST FIRST TEST (no rebuild of the ring logic):**
`GGML_SCHED_STAGE_SLOTS=1` -> correct (known). Add `GGML_SCHED_STAGE_GRAPH_SEPARATE=1`:
the staging buffer gets one region per graph (per graph id), so the PP graph and the TG
graph can never share an address. If that fixes it -> confirmed. If not -> the bug is inside
a single graph (the shared copy tensor between two splits of the same graph).
