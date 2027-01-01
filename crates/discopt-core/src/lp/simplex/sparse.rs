//! Compressed sparse-column (CSC) view of the constraint matrix.
//!
//! The revised simplex prices every nonbasic column each iteration (reduced cost
//! `d_j = c_j − yᵀA_j`) and, for Devex, dots the pivot row against every nonbasic
//! column. Done from the dense row-major matrix these are `O(n·m)` per pass and
//! rebuild a dense column vector each time. Building this CSC once per solve makes
//! a column dot `O(nnz_j)` and a scatter into a dense buffer `O(nnz_j)`, which is
//! what lets cut-augmented LPs (many sparse cut rows + unit slacks) stay cheap.

/// CSC storage of an `m × n` matrix: `col_ptr[j..j+1]` bounds column `j`'s
/// nonzeros in `row_idx`/`vals`.
#[derive(Clone, Debug)]
pub struct SparseCols {
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    vals: Vec<f64>,
}

impl SparseCols {
    /// Build from a dense row-major `m × n` matrix (one `O(m·n)` pass per solve).
    pub fn from_dense(a: &[f64], m: usize, n: usize) -> Self {
        let mut col_ptr = vec![0usize; n + 1];
        for i in 0..m {
            let row = &a[i * n..(i + 1) * n];
            for j in 0..n {
                if row[j] != 0.0 {
                    col_ptr[j + 1] += 1;
                }
            }
        }
        for j in 0..n {
            col_ptr[j + 1] += col_ptr[j];
        }
        let nnz = col_ptr[n];
        let mut row_idx = vec![0usize; nnz];
        let mut vals = vec![0.0; nnz];
        let mut pos = col_ptr.clone();
        for i in 0..m {
            let row = &a[i * n..(i + 1) * n];
            for j in 0..n {
                let v = row[j];
                if v != 0.0 {
                    let p = pos[j];
                    row_idx[p] = i;
                    vals[p] = v;
                    pos[j] = p + 1;
                }
            }
        }
        Self {
            col_ptr,
            row_idx,
            vals,
        }
    }

    /// Read-only view of the raw CSC arrays (`col_ptr`, `row_idx`, `vals`). Lets
    /// the equilibration sweeps read every nonzero in storage order (cache-
    /// friendly) instead of striding the dense row-major matrix per column.
    #[inline]
    pub fn raw(&self) -> (&[usize], &[usize], &[f64]) {
        (&self.col_ptr, &self.row_idx, &self.vals)
    }

    /// Build directly from caller-supplied CSC arrays (one `O(nnz)` move, no dense
    /// `m·n` scan). `col_ptr` has length `n_cols + 1`; `row_idx`/`vals` are the
    /// column-major nonzeros. The sparse-native ingestion path for the warm LP
    /// solve, so a 0.3%-dense lifted relaxation is never materialized dense.
    ///
    /// **Repeated entries are summed (#2695).** A `(row, col)` coordinate listed
    /// more than once in a column means the SUM of its values -- the rule the
    /// modeling layer, the LP reader and the MILP assembly already apply. Such a
    /// column is canonicalized here (rows ascending, repeats summed, an exact
    /// zero total dropped), so every consumer (`dot`, `scatter`, both LU
    /// backends) sees one meaning. Before, `dot` summed repeats while `scatter`
    /// and the factorization overwrote them, and HFactor built a "full-rank"
    /// factor that skipped a row: the warm solve reported `Optimal` 0 on an LP
    /// whose minimum is −1. A column with no repeated row is kept exactly as
    /// given (order and explicit zeros included), so canonical input is
    /// bit-identical.
    pub fn from_csc(col_ptr: Vec<usize>, row_idx: Vec<usize>, vals: Vec<f64>) -> Self {
        debug_assert!(!col_ptr.is_empty());
        debug_assert_eq!(*col_ptr.last().unwrap(), row_idx.len());
        debug_assert_eq!(row_idx.len(), vals.len());
        let n = col_ptr.len().saturating_sub(1);
        let has_repeat = |a: usize, b: usize| -> bool {
            let rows = &row_idx[a..b];
            if rows.windows(2).all(|w| w[0] < w[1]) {
                return false;
            }
            let mut sorted = rows.to_vec();
            sorted.sort_unstable();
            sorted.windows(2).any(|w| w[0] == w[1])
        };
        if !(0..n).any(|j| has_repeat(col_ptr[j], col_ptr[j + 1])) {
            return Self {
                col_ptr,
                row_idx,
                vals,
            };
        }
        let mut out_ptr = Vec::with_capacity(col_ptr.len());
        let mut out_rows = Vec::with_capacity(row_idx.len());
        let mut out_vals = Vec::with_capacity(vals.len());
        out_ptr.push(0);
        for j in 0..n {
            let (a, b) = (col_ptr[j], col_ptr[j + 1]);
            if !has_repeat(a, b) {
                out_rows.extend_from_slice(&row_idx[a..b]);
                out_vals.extend_from_slice(&vals[a..b]);
            } else {
                for (r, v) in sum_repeated(
                    row_idx[a..b]
                        .iter()
                        .copied()
                        .zip(vals[a..b].iter().copied()),
                ) {
                    out_rows.push(r);
                    out_vals.push(v);
                }
            }
            out_ptr.push(out_rows.len());
        }
        Self {
            col_ptr: out_ptr,
            row_idx: out_rows,
            vals: out_vals,
        }
    }

    /// Append the columns of `more` (same row space) after the existing ones, whose
    /// storage is not touched.
    pub fn append(&mut self, more: &SparseCols) {
        let base = self.row_idx.len();
        self.col_ptr
            .extend(more.col_ptr[1..].iter().map(|p| p + base));
        self.row_idx.extend_from_slice(&more.row_idx);
        self.vals.extend_from_slice(&more.vals);
    }

    /// Number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.col_ptr.len() - 1
    }

    /// Smallest and largest nonzero magnitude (for the equilibration trigger), or
    /// `(inf, 0)` when all-zero. `O(nnz)`.
    pub fn value_range(&self) -> (f64, f64) {
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for &v in &self.vals {
            let av = v.abs();
            if av > 0.0 {
                lo = lo.min(av);
                hi = hi.max(av);
            }
        }
        (lo, hi)
    }

    /// Apply diagonal row/column scaling in place: `A[i,j] *= row[i] * col[j]`.
    /// `O(nnz)` — the sparse analogue of `scaling::Scaling::scale_matrix`, with no
    /// dense `m·n` copy.
    pub fn scale_in_place(&mut self, row: &[f64], col: &[f64]) {
        for (j, &cj) in col.iter().enumerate().take(self.ncols()) {
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                self.vals[k] *= row[self.row_idx[k]] * cj;
            }
        }
    }

    /// Nonzero `(row, value)` pairs of column `j`.
    #[inline]
    pub fn col(&self, j: usize) -> (&[usize], &[f64]) {
        let s = self.col_ptr[j];
        let e = self.col_ptr[j + 1];
        (&self.row_idx[s..e], &self.vals[s..e])
    }

    /// Sparse dot `yᵀ A_j`.
    #[inline]
    pub fn dot(&self, j: usize, y: &[f64]) -> f64 {
        let (rows, vals) = self.col(j);
        let mut s = 0.0;
        for (k, &r) in rows.iter().enumerate() {
            s += y[r] * vals[k];
        }
        s
    }

    /// Whether every column's row indices are strictly ascending. Then a row-wise
    /// pass over `y`'s nonzeros in ascending row order adds, to each `yᵀA_j`, the
    /// same terms in the same order as [`Self::dot`] (see [`SparseRows`]).
    pub fn rows_ascending(&self) -> bool {
        (0..self.ncols()).all(|j| self.col(j).0.windows(2).all(|w| w[0] < w[1]))
    }

    /// The row-wise copy of this `m`-row matrix; within a row, columns ascend.
    pub fn transpose_rows(&self, m: usize) -> SparseRows {
        let mut row_ptr = vec![0usize; m + 1];
        for &r in &self.row_idx {
            row_ptr[r + 1] += 1;
        }
        for i in 0..m {
            row_ptr[i + 1] += row_ptr[i];
        }
        let mut next = row_ptr.clone();
        let mut col_idx = vec![0u32; self.row_idx.len()];
        let mut vals = vec![0.0; self.row_idx.len()];
        assert!(u32::try_from(self.ncols()).is_ok(), "column index over u32");
        for j in 0..self.ncols() {
            let (rows, v) = self.col(j);
            for (k, &r) in rows.iter().enumerate() {
                col_idx[next[r]] = j as u32;
                vals[next[r]] = v[k];
                next[r] += 1;
            }
        }
        SparseRows {
            split: row_ptr[1..].to_vec(),
            row_ptr,
            col_idx,
            vals,
        }
    }

    /// Sparse dot `yᵀ A_j` **with the magnitudes its rounding error is bounded by**:
    /// returns `(Σ y_i a_ij, Σ|y_i a_ij|, k)` where `k` is the number of terms summed.
    /// The classic bound is `|fl(x·y) − x·y| ≤ γ_k · Σ|x_i y_i|` (Higham, *Accuracy and
    /// Stability of Numerical Algorithms*, §3.1) — the *result* alone says nothing
    /// about the error of a cancelling sum, so a rigorous consumer (the Farkas
    /// certificate in [`super::primal::farkas_ray_certifies_cols`]) needs the absolute
    /// sum and the length, not just the dot.
    #[inline]
    pub fn dot_with_magnitude(&self, j: usize, y: &[f64]) -> (f64, f64, usize) {
        let (rows, vals) = self.col(j);
        let mut s = 0.0;
        let mut abs = 0.0;
        for (k, &r) in rows.iter().enumerate() {
            let t = y[r] * vals[k];
            s += t;
            abs += t.abs();
        }
        (s, abs, rows.len())
    }

    /// Scatter column `j` into a dense buffer (only the nonzero rows are written;
    /// the caller must supply a zeroed buffer of length `m`).
    #[inline]
    pub fn scatter(&self, j: usize, buf: &mut [f64]) {
        let (rows, vals) = self.col(j);
        for (k, &r) in rows.iter().enumerate() {
            buf[r] = vals[k];
        }
    }
}

/// One column's `(row, value)` entries with repeated rows SUMMED (#2695): rows
/// ascending, values of a repeated row added in input order, an exact zero
/// total dropped. Entries of a row that is not repeated are kept as given
/// (explicit zeros included). The single canonical rule shared by
/// [`SparseCols::from_csc`] and the LU list path (`linsolve::factorize_sparse`).
pub fn sum_repeated<I: IntoIterator<Item = (usize, f64)>>(entries: I) -> Vec<(usize, f64)> {
    let mut e: Vec<(usize, f64)> = entries.into_iter().collect();
    e.sort_by_key(|&(r, _)| r); // stable: input order within a row is kept
    let mut out: Vec<(usize, f64)> = Vec::with_capacity(e.len());
    let mut k = 0;
    while k < e.len() {
        let r = e[k].0;
        let mut total = e[k].1;
        let mut cnt = 1;
        while k + cnt < e.len() && e[k + cnt].0 == r {
            total += e[k + cnt].1;
            cnt += 1;
        }
        if cnt == 1 || total != 0.0 {
            out.push((r, total));
        }
        k += cnt;
    }
    out
}

/// True when some row appears more than once in the `(row, value)` list.
/// Allocation-free for the common strictly-ascending column (the refactor hot
/// path); only an out-of-order column pays a sort of its row indices.
pub fn list_has_repeated_row(col: &[(usize, f64)]) -> bool {
    if col.windows(2).all(|w| w[0].0 < w[1].0) {
        return false;
    }
    let mut v: Vec<usize> = col.iter().map(|&(r, _)| r).collect();
    v.sort_unstable();
    v.windows(2).any(|w| w[0] == w[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #2695: repeats are summed, cancellations dropped, other columns untouched.
    #[test]
    fn from_csc_sums_repeated_rows() {
        let sp = SparseCols::from_csc(
            vec![0, 1, 4, 7, 9],
            vec![0, 0, 0, 1, 0, 2, 0, 2, 0],
            vec![1., -1., -1., 1., 1., 1., 1., 0.0, 3.0],
        );
        assert_eq!(sp.col(0), (&[0usize][..], &[1.0][..]));
        assert_eq!(sp.col(1), (&[0usize, 1][..], &[-2.0, 1.0][..]));
        assert_eq!(sp.col(2), (&[0usize, 2][..], &[2.0, 1.0][..]));
        // No repeat: kept as given (unsorted, explicit zero).
        assert_eq!(sp.col(3), (&[2usize, 0][..], &[0.0, 3.0][..]));
        let c = SparseCols::from_csc(vec![0, 3], vec![1, 0, 1], vec![2.0, 5.0, -2.0]);
        assert_eq!(c.col(0), (&[0usize][..], &[5.0][..]));
        // scatter agrees with dot.
        let y = [1.0, 10.0, 100.0];
        for j in 0..sp.ncols() {
            let mut buf = vec![0.0; 3];
            sp.scatter(j, &mut buf);
            let d: f64 = buf.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
            assert_eq!(d, sp.dot(j, &y), "col {j}");
        }
    }

    #[test]
    fn csc_roundtrip_dot_scatter() {
        // 3×3 dense, row-major.
        let a = [2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0];
        let sp = SparseCols::from_dense(&a, 3, 3);
        // column 0 = [2,0,4]
        let (r, v) = sp.col(0);
        assert_eq!(r, &[0, 2]);
        assert_eq!(v, &[2.0, 4.0]);
        // dot with y = [1,1,1] → col sums
        let y = [1.0, 1.0, 1.0];
        assert!((sp.dot(0, &y) - 6.0).abs() < 1e-12);
        assert!((sp.dot(1, &y) - 3.0).abs() < 1e-12);
        assert!((sp.dot(2, &y) - 6.0).abs() < 1e-12);
        // scatter column 2 = [1,0,5]
        let mut buf = vec![0.0; 3];
        sp.scatter(2, &mut buf);
        assert_eq!(buf, vec![1.0, 0.0, 5.0]);
    }
}

/// CSR copy of a [`SparseCols`] matrix ([`SparseCols::transpose_rows`]): the dual
/// simplex's pivot row `ρᵀA` computed over the nonzeros of `ρ` only (HiGHS's
/// row-wise PRICE), instead of one column dot per nonbasic column.
///
/// Like HiGHS's `HighsSparseMatrix` in its `kRowwisePartitioned` format, each row can
/// keep its nonbasic entries in front ([`Self::partition`],
/// [`Self::enter_basis`], [`Self::leave_basis`]), so PRICE runs over them without
/// testing every entry's status: about half the entries are basic, which makes that
/// test a branch the processor cannot predict.
pub struct SparseRows {
    row_ptr: Vec<usize>,
    /// Row `i`'s nonbasic entries are `row_ptr[i]..split[i]`.
    split: Vec<usize>,
    col_idx: Vec<u32>,
    vals: Vec<f64>,
}

impl SparseRows {
    /// Row `i`'s column indices (ascending until [`Self::partition`]) and values.
    pub fn row(&self, i: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.row_ptr[i], self.row_ptr[i + 1]);
        (&self.col_idx[a..b], &self.vals[a..b])
    }

    /// Row `i`'s nonbasic entries, in no particular order.
    #[inline]
    pub fn nonbasic_row(&self, i: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.row_ptr[i], self.split[i]);
        (&self.col_idx[a..b], &self.vals[a..b])
    }

    /// Put each row's nonbasic entries in front.
    pub fn partition(mut self, is_basic: impl Fn(usize) -> bool) -> Self {
        for i in 0..self.split.len() {
            let (mut k, mut end) = (self.row_ptr[i], self.row_ptr[i + 1]);
            while k < end {
                if is_basic(self.col_idx[k] as usize) {
                    end -= 1;
                    self.swap(k, end);
                } else {
                    k += 1;
                }
            }
            self.split[i] = end;
        }
        self
    }

    /// Column `j`, with entries in `rows`, became basic.
    pub fn enter_basis(&mut self, j: usize, rows: &[usize]) {
        for &i in rows {
            let (a, b) = (self.row_ptr[i], self.split[i]);
            let k = self.find(j, a, b);
            self.split[i] = b - 1;
            self.swap(k, b - 1);
        }
    }

    /// Column `j`, with entries in `rows`, became nonbasic.
    pub fn leave_basis(&mut self, j: usize, rows: &[usize]) {
        for &i in rows {
            let (a, b) = (self.split[i], self.row_ptr[i + 1]);
            let k = self.find(j, a, b);
            self.split[i] = a + 1;
            self.swap(k, a);
        }
    }

    fn find(&self, j: usize, a: usize, b: usize) -> usize {
        a + self.col_idx[a..b]
            .iter()
            .position(|&c| c as usize == j)
            .expect("the column has an entry in this part of the row")
    }

    fn swap(&mut self, k: usize, l: usize) {
        self.col_idx.swap(k, l);
        self.vals.swap(k, l);
    }
}

#[cfg(test)]
mod rowwise_tests {
    use super::*;

    /// Through random basis changes, `nonbasic_row` holds exactly the row's nonbasic
    /// entries with their values, and `row` still holds all of them (#2795).
    #[test]
    fn partitioned_rows_follow_the_basis() {
        let mut seed = 11u64;
        let mut next = |k: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % k
        };
        let (m, n) = (12, 30);
        let a: Vec<f64> = (0..m * n)
            .map(|k| if next(3) == 0 { 1.0 + k as f64 } else { 0.0 })
            .collect();
        let sp = SparseCols::from_dense(&a, m, n);
        let mut basic: Vec<bool> = (0..n).map(|j| j < m).collect();
        let mut rows = sp.transpose_rows(m).partition(|j| basic[j]);
        let mut compared = 0;
        for _ in 0..200 {
            let pick = |want: bool, k: usize| (0..n).filter(|&j| basic[j] == want).nth(k).unwrap();
            let (q, p) = (pick(false, next(n - m)), pick(true, next(m)));
            rows.enter_basis(q, sp.col(q).0);
            rows.leave_basis(p, sp.col(p).0);
            basic[q] = true;
            basic[p] = false;
            for i in 0..m {
                for all in [false, true] {
                    let (c, v) = if all {
                        rows.row(i)
                    } else {
                        rows.nonbasic_row(i)
                    };
                    let mut got: Vec<(usize, f64)> = c
                        .iter()
                        .map(|&j| j as usize)
                        .zip(v.iter().copied())
                        .collect();
                    got.sort_by_key(|e| e.0);
                    let want: Vec<(usize, f64)> = (0..n)
                        .map(|j| (j, a[i * n + j]))
                        .filter(|&(j, x)| x != 0.0 && (all || !basic[j]))
                        .collect();
                    assert_eq!(got, want, "row {i}");
                    compared += want.len();
                }
            }
        }
        assert!(compared > 1000);
    }

    /// The dual simplex's row-wise pivot row (`SparseRows`, over the nonzeros of `ρ` in
    /// ascending row order) equals the column dots `ρᵀA_j` bit for bit when every
    /// column's rows ascend -- the condition `run_dual` checks before using it. 200
    /// random matrices with explicit-zero-free values of mixed magnitude, `ρ` with
    /// zeros, negative zeros and values across 1e-12..1e8; counts its comparisons
    /// (CLAUDE.md section 6).
    #[test]
    fn rowwise_pivot_row_is_bit_identical_to_column_dots() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut compared = 0usize;
        for _ in 0..200 {
            let m = 1 + (next() % 40) as usize;
            let n = 1 + (next() % 40) as usize;
            let (mut cp, mut ri, mut vv) = (vec![0usize], Vec::new(), Vec::new());
            for _ in 0..n {
                for i in 0..m {
                    if next() % 4 == 0 {
                        ri.push(i);
                        let mag = 10f64.powi((next() % 17) as i32 - 8);
                        let sign = if next() % 2 == 0 { 1.0 } else { -1.0 };
                        vv.push(sign * mag * (1.0 + (next() % 1000) as f64 / 7.0));
                    }
                }
                cp.push(ri.len());
            }
            let a = SparseCols::from_csc(cp, ri, vv);
            assert!(a.rows_ascending());
            let rows = a.transpose_rows(m);
            let rho: Vec<f64> = (0..m)
                .map(|_| match next() % 5 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => {
                        let sign = if next() % 2 == 0 { 1.0 } else { -1.0 };
                        sign * 10f64.powi((next() % 21) as i32 - 12) * (next() % 97) as f64
                    }
                })
                .collect();
            let mut alpha = vec![0.0f64; n];
            for i in (0..m).filter(|&i| rho[i] != 0.0) {
                let (cols, vals) = rows.row(i);
                for (k, &j) in cols.iter().enumerate() {
                    alpha[j as usize] += rho[i] * vals[k];
                }
            }
            for j in 0..n {
                assert_eq!(alpha[j].to_bits(), a.dot(j, &rho).to_bits(), "column {j}");
                compared += 1;
            }
        }
        assert!(compared > 1000, "{compared}");
    }

    #[test]
    fn rows_ascending_detects_an_unsorted_column() {
        let a = SparseCols::from_csc(vec![0, 2], vec![1, 0], vec![1.0, 2.0]);
        assert!(!a.rows_ascending());
        let b = SparseCols::from_csc(vec![0, 2], vec![0, 1], vec![1.0, 2.0]);
        assert!(b.rows_ascending());
    }
}
