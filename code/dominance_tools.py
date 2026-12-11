
import numpy as np
import pandas as pd
from numba import njit
from collections import defaultdict


# ==========================
# Naive baseline + sanity tests
# ==========================

def naive_dominance(coverage: pd.Series, later_equal_dominates: bool = True) -> pd.Series:
    """
    Slow O(n^2) baseline for small datasets or testing.
    """
    sets_py = [set(s) for s in coverage]
    dominated = [False] * len(sets_py)
    for i, a in enumerate(sets_py):
        for j, b in enumerate(sets_py):
            if i == j:
                continue
            if a.issubset(b):
                if a != b:
                    dominated[i] = True
                    break
                if later_equal_dominates and j > i:
                    dominated[i] = True
                    break
    return pd.Series(dominated, index=coverage.index)


# ==========================
# Portable baseline (postings list)
# ==========================

def find_dominated_sets(sets: pd.Series, *, later_equal_dominates: bool = True) -> pd.Series:
    """
    Mark dominated sets in a Series of iterables of hashables.

    A is dominated if there exists B with A ⊆ B and (A != B or,
    when A == B, the later-equal-kept policy applies).

    Parameters
    ----------
    sets : pd.Series
        Series of sets or iterables (converted to set once).
    later_equal_dominates : bool, default True
        If True, identical sets dominate earlier duplicates (keep the last).

    Returns
    -------
    pd.Series[bool]
        True if dominated, index-aligned to input.
    """
    if not isinstance(sets, pd.Series):
        raise TypeError('`sets` must be a pandas Series.')

    idx = sets.index
    set_list = [s if isinstance(s, set) else set(s) for s in sets.to_list()]
    n = len(set_list)
    if n == 0:
        return pd.Series([], dtype=bool, index=idx)

    lengths = [len(s) for s in set_list]
    dominated = [False] * n

    if later_equal_dominates:
        last_pos: dict[frozenset, int] = {}
        for i, s in enumerate(set_list):
            last_pos[frozenset(s)] = i
        for i, s in enumerate(set_list):
            j = last_pos[frozenset(s)]
            if j != i:
                dominated[i] = True

    postings: dict = defaultdict(list)
    for i, s in enumerate(set_list):
        for el in s:
            postings[el].append(i)

    max_len = max(lengths)

    for i, a in enumerate(set_list):
        if dominated[i]:
            continue
        la = lengths[i]
        if la == max_len:
            continue
        if not a:
            # Empty set is dominated if any non-empty exists
            if max_len > 0:
                dominated[i] = True
            continue

        # Probe via rarest element
        rare_el = min(a, key=lambda e: len(postings.get(e, ())))
        for j in postings.get(rare_el, ()):
            if j == i or lengths[j] <= la:
                continue
            if a.issubset(set_list[j]):
                dominated[i] = True
                break

    return pd.Series(dominated, index=idx)

# ==========================
# High-performance bitmask path
# ==========================

def _validate_integer_sets(coverage: pd.Series,mode: str = 'off',sample_sets: int = 256,sample_elems_per_set: int = 64,) -> None:
    """
    Optional validation that all elements in all sets are integers.

    mode: 'off' | 'sample' | 'full'
    """
    if mode == 'off' or len(coverage) == 0:
        return
    if mode == 'sample':
        checked_sets = 0
        for s in coverage:
            k = 0
            for el in s:
                if not isinstance(el, (int, np.integer)):
                    raise TypeError('All elements must be integers (sampled check).')
                k += 1
                if k >= sample_elems_per_set:
                    break
            checked_sets += 1
            if checked_sets >= sample_sets:
                break
        return
    for s in coverage:
        for el in s:
            if not isinstance(el, (int, np.integer)):
                raise TypeError('All elements must be integers (full check).')


def _build_csr(coverage: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """
    CSR scaffolding: lengths (int32) and offsets (int64).
    """
    n = len(coverage)
    lengths64 = np.fromiter((len(s) for s in coverage), dtype=np.int64, count=n)
    lengths = lengths64.astype(np.int32, copy=False)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths64, out=offsets[1:])
    return lengths, offsets


@njit(cache=True)
def _encode_bitmasks_from_csr(values: np.ndarray, offsets: np.ndarray, n_words: int):
    """
    Encode sets (CSR) into bitmasks, 64-bit OR-signatures, lengths, and per-set minimum element.
    """
    n_sets = offsets.size - 1
    bitmasks = np.zeros((n_sets, n_words), dtype=np.uint64)
    sigs = np.zeros(n_sets, dtype=np.uint64)
    lengths = np.zeros(n_sets, dtype=np.int32)
    mins = np.full(n_sets, np.int32(2**31 - 1), dtype=np.int32)

    for i in range(n_sets):
        lo = offsets[i]
        hi = offsets[i + 1]
        li = hi - lo
        lengths[i] = li
        if li == 0:
            continue
        mmin = np.int32(2**31 - 1)
        for p in range(lo, hi):
            el = values[p]
            w = el >> 6
            off = el & 63
            b = np.uint64(1) << off
            bitmasks[i, w] |= b
            sigs[i] |= b
            if el < mmin:
                mmin = el
        mins[i] = mmin

    return bitmasks, sigs, lengths, mins


@njit(cache=True)
def _scan_all(bitmasks: np.ndarray,sigs: np.ndarray,lengths: np.ndarray,mins: np.ndarray,order: np.ndarray,batch_size: int,later_equal_dominates: bool,) -> np.ndarray:
    """
    Full dominance pass (A ⊆ B) inside Numba with optional equality policy.

    order is a stable-by-length permutation; only compare to j > i in that order.
    """
    n = lengths.shape[0]
    bm = bitmasks[order]
    sg = sigs[order]
    ln = lengths[order]
    mn = mins[order]

    dominated = np.zeros(n, dtype=np.bool_)

    nb = (n + batch_size - 1) // batch_size
    batch_sig_or = np.zeros(nb, dtype=np.uint64)
    batch_min = np.full(nb, np.int32(2**31 - 1), dtype=np.int32)
    for b in range(nb):
        lo = b * batch_size
        hi = min(lo + batch_size, n)
        s_or = np.uint64(0)
        mm = np.int32(2**31 - 1)
        for j in range(lo, hi):
            s_or |= sg[j]
            if mn[j] < mm:
                mm = mn[j]
        batch_sig_or[b] = s_or
        batch_min[b] = mm

    for i in range(n):
        if dominated[i]:
            continue

        sig_i = sg[i]
        min_i = mn[i]
        mask_i = bm[i]

        first_b = (i + 1) // batch_size
        for b in range(first_b, nb):
            blo = max(i + 1, b * batch_size)
            bhi = min((b + 1) * batch_size, n)

            if (sig_i & ~batch_sig_or[b]) != 0:
                continue
            if batch_min[b] > min_i:
                continue

            for j in range(blo, bhi):
                if mn[j] > min_i:
                    continue
                if (sig_i & ~sg[j]) != 0:
                    continue

                equal_masks = True
                ok_subset = True
                for w in range(mask_i.shape[0]):
                    a = mask_i[w]
                    bb = bm[j, w]
                    if (a & ~bb) != 0:
                        ok_subset = False
                        break
                    if a != bb:
                        equal_masks = False

                if not ok_subset:
                    continue
                if equal_masks:
                    if later_equal_dominates:
                        dominated[i] = True
                        break
                else:
                    dominated[i] = True
                    break

            if dominated[i]:
                break

    return dominated


def mark_dominated_bitmask_vectorized(coverage: pd.Series,batch_size: int = 4096,later_equal_dominates: bool = True,validate: str = 'off',) -> pd.Series:
    """
    Efficient subset-dominance detection (A ⊆ B) with optional equality policy.

    Parameters
    ----------
    coverage : pd.Series of set[int] or frozenset[int]
    batch_size : int, default 4096
    later_equal_dominates : bool, default True
    validate : {'off','sample','full'}, default 'off'

    Returns
    -------
    pd.Series[bool]
        True if dominated, index-aligned to input.
    """
    if not isinstance(coverage, pd.Series):
        raise TypeError('`coverage` must be a pandas Series.')
    if len(coverage) == 0:
        return pd.Series([], dtype=bool, index=coverage.index)

    _validate_integer_sets(coverage, mode=validate)

    # CSR packing
    lengths, offsets = _build_csr(coverage)

    # Flatten all elements and map to dense ids in one shot
    all_elems = np.concatenate([np.fromiter(s, dtype=np.int64) for s in coverage]) if offsets[-1] > 0 else np.array([], dtype=np.int64)
    if all_elems.size > 0:
        universe, inv = np.unique(all_elems, return_inverse=True)
        values = inv.astype(np.int32, copy=False)
        n_bits = int(universe.size)
    else:
        values = np.array([], dtype=np.int32)
        n_bits = 0

    n_words = (n_bits + 63) // 64 if n_bits > 0 else 1

    bitmasks, sigs, lengths32, mins = _encode_bitmasks_from_csr(values, offsets, n_words)

    # Stable sort by length (ties keep original order)
    order = np.argsort(lengths32, kind='stable')

    dominated_sorted = _scan_all(bitmasks, sigs, lengths32, mins, order, batch_size, later_equal_dominates)

    # Undo the order permutation
    rev = np.empty_like(order)
    rev[order] = np.arange(order.size)
    dominated = dominated_sorted[rev]
    return pd.Series(dominated, index=coverage.index)
