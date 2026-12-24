//! Unboxed 16-byte double-precision complex arithmetic for statevector simulation.
//!
//! Laid out contiguously (`#[repr(C)]`) as two `f64` fields so a $2^n$-amplitude
//! statevector occupies exactly $16 \cdot 2^n$ bytes with zero heap indirection.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends std::ops

use std::ops::{Add, AddAssign, Mul, Sub};

/// Double-precision complex number $a + b i$.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    /// Additive identity $0 + 0i$.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// Multiplicative identity $1 + 0i$.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    /// Imaginary unit $0 + 1i$.
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    /// Constructs a complex number from real and imaginary components.
    ///
    /// @param re Real part.
    /// @param im Imaginary part.
    /// @return Immutable `Complex`.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Constructs the unit-magnitude complex phase $e^{i\theta} = \cos\theta + i\sin\theta$.
    ///
    /// @param theta Phase angle in radians.
    /// @return Unit-norm `Complex`.
    #[inline]
    pub fn from_phase(theta: f64) -> Self {
        let (sin_t, cos_t) = theta.sin_cos();
        Self {
            re: cos_t,
            im: sin_t,
        }
    }

    /// Returns the real part.
    ///
    /// @return Real component `f64`.
    #[inline]
    pub const fn get_re(self) -> f64 {
        self.re
    }

    /// Returns the imaginary part.
    ///
    /// @return Imaginary component `f64`.
    #[inline]
    pub const fn get_im(self) -> f64 {
        self.im
    }

    /// Returns the complex conjugate $a - b i$.
    ///
    /// @return Conjugated `Complex`.
    #[inline]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Returns the squared modulus $|z|^2 = a^2 + b^2$ (Born-rule probability).
    ///
    /// @return Non-negative squared magnitude.
    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Scales this complex number by a real scalar `factor`.
    ///
    /// @param factor Real multiplier.
    /// @return Scaled `Complex`.
    #[inline]
    pub fn scale(self, factor: f64) -> Self {
        Self {
            re: self.re * factor,
            im: self.im * factor,
        }
    }
}

impl Add for Complex {
    type Output = Self;

    /// Adds two complex numbers component-wise.
    ///
    /// @param rhs Right-hand addend.
    /// @return Sum `self + rhs`.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for Complex {
    /// Adds `rhs` into `self` in-place.
    ///
    /// @param rhs Right-hand addend.
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for Complex {
    type Output = Self;

    /// Subtracts `rhs` from `self` component-wise.
    ///
    /// @param rhs Subtrahend.
    /// @return Difference `self - rhs`.
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex {
    type Output = Self;

    /// Multiplies two complex numbers $(a+bi)(c+di) = (ac-bd) + (ad+bc)i$.
    ///
    /// @param rhs Right-hand multiplicand.
    /// @return Product `self * rhs`.
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}
