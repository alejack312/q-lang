//! Symbolic affine angle algebra for parametric quantum circuits.
//!
//! Represents rotation angles as exact affine linear forms
//! $c + \sum_i \alpha_i \theta_{p_i}$ over declared variational parameters
//! (`ParamId`). Terms are stored in strictly sorted, deduplicated order by
//! `ParamId` with near-zero coefficients ($|\alpha| < 10^{-14}$) pruned,
//! enabling exact symbolic gate merging, cancellation, basis translation,
//! OpenQASM 3.0 emission, and parameter-shift differentiation without
//! re-compiling or re-routing the circuit per variational step.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends std::fmt

use std::fmt;

/// Coefficient pruning threshold below which symbolic parameter terms vanish.
pub const COEFF_EPSILON: f64 = 1e-14;

/// Tolerance used when deciding whether a float formats as an exact integer or unit coefficient.
const FORMAT_EPSILON: f64 = 1e-12;

/// Zero-based index identifying a symbolic variational parameter inside a `Circuit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ParamId(usize);

impl ParamId {
    /// Constructs a `ParamId` from a zero-based parameter slot index.
    ///
    /// @param index Zero-based parameter slot index.
    /// @return Immutable `ParamId`.
    pub fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the underlying zero-based parameter slot index.
    ///
    /// @return Parameter slot index.
    pub fn get_index(self) -> usize {
        self.0
    }
}

impl fmt::Display for ParamId {
    /// Formats a parameter identifier as `p[index]`.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "p[{}]", self.0)
    }
}

/// Named symbolic variational parameter declaration stored on a parametric `Circuit`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDecl {
    id: ParamId,
    name: String,
}

impl ParamDecl {
    /// Constructs a new `ParamDecl`.
    ///
    /// @param id Allocated `ParamId`.
    /// @param name Surface/OpenQASM identifier (e.g. `"theta"` or `"theta_0"`).
    /// @return Immutable `ParamDecl`.
    pub fn new(id: ParamId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
        }
    }

    /// Returns the parameter identifier.
    ///
    /// @return Copy of `ParamId`.
    pub fn get_id(&self) -> ParamId {
        self.id
    }

    /// Returns the parameter name.
    ///
    /// @return Parameter identifier slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }
}

/// Exact affine linear angle expression $c + \sum_i \alpha_i \theta_{p_i}$.
///
/// Invariants:
/// - `terms` is strictly sorted by ascending `ParamId`.
/// - Every `(id, alpha)` in `terms` satisfies `alpha.abs() >= COEFF_EPSILON`.
/// - `-0.0` constants are normalized to `0.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct AngleExpr {
    constant: f64,
    terms: Vec<(ParamId, f64)>,
}

impl AngleExpr {
    /// Constructs a purely constant `AngleExpr` with no symbolic terms.
    ///
    /// @param value Constant angle in radians.
    /// @return Constant `AngleExpr`.
    pub fn constant(value: f64) -> Self {
        Self {
            constant: normalize_zero(value),
            terms: Vec::new(),
        }
    }

    /// Constructs a unit symbolic parameter expression $1 \cdot \theta_{\text{id}}$.
    ///
    /// @param id Target `ParamId`.
    /// @return Unit symbolic `AngleExpr`.
    pub fn param(id: ParamId) -> Self {
        Self {
            constant: 0.0,
            terms: vec![(id, 1.0)],
        }
    }

    /// Constructs a canonicalized `AngleExpr` from an arbitrary constant and term list.
    ///
    /// Sorts terms by `ParamId`, merges duplicate parameter entries, and prunes
    /// coefficients whose magnitude falls below `COEFF_EPSILON`.
    ///
    /// @param constant Constant offset $c$ in radians.
    /// @param raw_terms Unsorted or unmerged `(ParamId, f64)` pairs.
    /// @return Canonicalized `AngleExpr`.
    pub fn from_parts(constant: f64, mut raw_terms: Vec<(ParamId, f64)>) -> Self {
        raw_terms.sort_by_key(|(id, _)| *id);
        let mut merged: Vec<(ParamId, f64)> = Vec::with_capacity(raw_terms.len());
        for (id, coeff) in raw_terms {
            if let Some(last) = merged.last_mut() {
                if last.0 == id {
                    last.1 += coeff;
                    continue;
                }
            }
            merged.push((id, coeff));
        }
        merged.retain(|(_, c)| c.abs() >= COEFF_EPSILON);
        Self {
            constant: normalize_zero(constant),
            terms: merged,
        }
    }

    /// Returns the constant offset term $c$.
    ///
    /// @return Constant radians offset.
    pub fn get_constant(&self) -> f64 {
        self.constant
    }

    /// Returns the sorted slice of non-zero `(ParamId, coefficient)` terms.
    ///
    /// @return Slice of linear terms.
    pub fn get_terms(&self) -> &[(ParamId, f64)] {
        &self.terms
    }

    /// Returns the linear coefficient of `param` in this expression (`0.0` if absent).
    ///
    /// @param param Target `ParamId`.
    /// @return Linear coefficient $\alpha_{\text{param}}$.
    pub fn coeff_of(&self, param: ParamId) -> f64 {
        match self.terms.binary_search_by_key(&param, |(id, _)| *id) {
            Ok(idx) => self.terms[idx].1,
            Err(_) => 0.0,
        }
    }

    /// Adds two affine angle expressions: `self + other`.
    ///
    /// @param other Right-hand `AngleExpr`.
    /// @return Canonicalized sum `AngleExpr`.
    pub fn add(&self, other: &Self) -> Self {
        let mut combined = Vec::with_capacity(self.terms.len() + other.terms.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.terms.len() && j < other.terms.len() {
            let (id_a, c_a) = self.terms[i];
            let (id_b, c_b) = other.terms[j];
            if id_a == id_b {
                let sum = c_a + c_b;
                if sum.abs() >= COEFF_EPSILON {
                    combined.push((id_a, sum));
                }
                i += 1;
                j += 1;
            } else if id_a < id_b {
                combined.push((id_a, c_a));
                i += 1;
            } else {
                combined.push((id_b, c_b));
                j += 1;
            }
        }
        combined.extend_from_slice(&self.terms[i..]);
        combined.extend_from_slice(&other.terms[j..]);
        Self {
            constant: normalize_zero(self.constant + other.constant),
            terms: combined,
        }
    }

    /// Subtracts `other` from `self`: `self - other`.
    ///
    /// @param other Right-hand `AngleExpr`.
    /// @return Canonicalized difference `AngleExpr`.
    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    /// Negates this affine angle expression: `-self`.
    ///
    /// @return Negated `AngleExpr`.
    pub fn neg(&self) -> Self {
        Self {
            constant: normalize_zero(-self.constant),
            terms: self.terms.iter().map(|&(id, c)| (id, -c)).collect(),
        }
    }

    /// Scales this affine angle expression by a scalar factor `k`: `k * self`.
    ///
    /// @param k Finite floating-point multiplier.
    /// @return Scaled canonicalized `AngleExpr`.
    pub fn scale(&self, k: f64) -> Self {
        if k.abs() < COEFF_EPSILON {
            return Self::constant(0.0);
        }
        let terms: Vec<(ParamId, f64)> = self
            .terms
            .iter()
            .filter_map(|&(id, c)| {
                let scaled = c * k;
                if scaled.abs() >= COEFF_EPSILON {
                    Some((id, scaled))
                } else {
                    None
                }
            })
            .collect();
        Self {
            constant: normalize_zero(self.constant * k),
            terms,
        }
    }

    /// Returns `true` if this expression contains no symbolic parameters.
    ///
    /// @return `true` when purely constant.
    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns `Some(constant)` if purely constant, or `None` if symbolic.
    ///
    /// @return Optional constant angle in radians.
    pub fn as_constant(&self) -> Option<f64> {
        if self.terms.is_empty() {
            Some(self.constant)
        } else {
            None
        }
    }

    /// Evaluates this angle expression at concrete parameter values `values`.
    ///
    /// @param values Concrete parameter vector indexed by `ParamId::get_index()`.
    /// @return `Ok(radians)` or `Err(String)` if any referenced parameter is missing or non-finite.
    pub fn evaluate(&self, values: &[f64]) -> Result<f64, String> {
        let mut total = self.constant;
        for &(id, coeff) in &self.terms {
            let idx = id.get_index();
            let val = values.get(idx).copied().ok_or_else(|| {
                format!(
                    "Parameter {} out of bounds for binding vector of length {}",
                    id,
                    values.len()
                )
            })?;
            if !val.is_finite() {
                return Err(format!("Parameter {} bound to non-finite value {}", id, val));
            }
            total += coeff * val;
        }
        Ok(total)
    }

    /// Substitutes $\theta_{\text{param}} \mapsto \theta_{\text{param}} + \delta$ symbolically.
    ///
    /// Adds $\alpha_{\text{param}} \cdot \delta$ to the constant offset while leaving all
    /// linear parameter terms unchanged.
    ///
    /// @param param Parameter identifier to shift.
    /// @param delta Shift amount $\delta$ in radians.
    /// @return Shifted `AngleExpr`.
    pub fn shift_param(&self, param: ParamId, delta: f64) -> Self {
        let coeff = self.coeff_of(param);
        if coeff == 0.0 || delta == 0.0 {
            return self.clone();
        }
        Self {
            constant: normalize_zero(self.constant + coeff * delta),
            terms: self.terms.clone(),
        }
    }

    /// Formats this expression as a standards-compliant OpenQASM 3.0 angle expression.
    ///
    /// @param param_names Parameter names indexed by `ParamId::get_index()`.
    /// @return OpenQASM 3.0 expression string (e.g., `"2.0 * theta_0 + 1.570796326795"`).
    pub fn format_qasm(&self, param_names: &[String]) -> String {
        if self.terms.is_empty() {
            return format_qasm_float(self.constant);
        }

        let mut out = String::new();
        for (idx, &(id, coeff)) in self.terms.iter().enumerate() {
            let fallback;
            let name = match param_names.get(id.get_index()) {
                Some(n) => n.as_str(),
                None => {
                    fallback = format!("theta_{}", id.get_index());
                    fallback.as_str()
                }
            };
            let abs_c = coeff.abs();
            let is_unit = (abs_c - 1.0).abs() < FORMAT_EPSILON;

            if idx == 0 {
                if coeff < 0.0 {
                    out.push('-');
                }
                if is_unit {
                    out.push_str(name);
                } else {
                    out.push_str(&format!("{} * {}", format_qasm_coeff(abs_c), name));
                }
            } else {
                if coeff < 0.0 {
                    out.push_str(" - ");
                } else {
                    out.push_str(" + ");
                }
                if is_unit {
                    out.push_str(name);
                } else {
                    out.push_str(&format!("{} * {}", format_qasm_coeff(abs_c), name));
                }
            }
        }

        if self.constant.abs() >= FORMAT_EPSILON {
            if self.constant < 0.0 {
                out.push_str(" - ");
                out.push_str(&format_qasm_float(-self.constant));
            } else {
                out.push_str(" + ");
                out.push_str(&format_qasm_float(self.constant));
            }
        }

        out
    }
}

/// Normalizes negative zero (`-0.0`) and near-zero values below `COEFF_EPSILON` to `0.0`.
///
/// @param x Floating-point scalar.
/// @return Normalized scalar.
fn normalize_zero(x: f64) -> f64 {
    if x.abs() < COEFF_EPSILON {
        0.0
    } else {
        x
    }
}

/// Formats a positive scalar coefficient cleanly for OpenQASM 3.0 (`2.0` for exact integers, else 12 decimals).
///
/// @param val Positive floating-point coefficient.
/// @return Formatted numeric literal.
fn format_qasm_coeff(val: f64) -> String {
    let rounded = val.round();
    if (val - rounded).abs() < FORMAT_EPSILON && rounded.abs() < 1e9 {
        format!("{:.1}", rounded)
    } else {
        format!("{:.12}", val)
    }
}

/// Formats a floating-point constant angle for OpenQASM 3.0.
///
/// @param val Floating-point angle in radians.
/// @return Formatted numeric literal.
fn format_qasm_float(val: f64) -> String {
    let rounded = val.round();
    if (val - rounded).abs() < FORMAT_EPSILON && rounded.abs() < 1e9 {
        format!("{:.1}", rounded)
    } else {
        format!("{:.12}", val)
    }
}
