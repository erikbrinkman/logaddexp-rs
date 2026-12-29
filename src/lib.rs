//! Crate for computing [`ln_add_exp`][LogAddExp::ln_add_exp] and
//! [`ln_sum_exp`][LogSumExp::ln_sum_exp]
//!
//! These functions allow more numerically stable implementations for this order of operations than
//! doing them naively. They come in handy when doing computation in log-space.
//!
//! # Examples
//!
//! If you have a large number in log space, you can add one to it by doing
//! ```
//! use logaddexp::LogAddExp;
//!
//! let ln_large_number: f64 = // ...
//! # 100.0;
//! let ln_large_number_1p = ln_large_number.ln_add_exp(0.0);
//! ```
//!
//! You can use [`LogSumExp`] to handle an [Iterator] of floats.
//!
//! ```
//! use logaddexp::LogSumExp;
//!
//! (1..100).map(f64::from).ln_sum_exp();
//! ```
#![forbid(unsafe_code)]
#![warn(clippy::pedantic, missing_docs)]

use num_traits::{Float, FloatConst, One};

/// A trait for computing `ln_add_exp`
pub trait LogAddExp<Rhs = Self> {
    /// The result of the computation
    type Output;

    /// Compute the log of the addition of the exponentials
    ///
    /// This computes the same value as `(self.exp() + other.exp()).ln()` but in a more
    /// numerically stable way than computing it using that formula.
    ///
    /// # Examples
    ///
    /// ```
    /// use logaddexp::LogAddExp;
    /// 100_f64.ln().ln_add_exp(0.0); // 101_f64.ln()
    /// ```
    #[must_use]
    fn ln_add_exp(self, other: Rhs) -> Self::Output;
}

impl<T> LogAddExp for T
where
    T: Float + FloatConst,
{
    type Output = T;

    fn ln_add_exp(self, other: Self) -> Self {
        if self == other {
            self + Self::LN_2()
        } else {
            let diff = self - other;
            if diff.is_nan() {
                diff
            } else if diff > Self::zero() {
                self + (-diff).exp().ln_1p()
            } else {
                other + diff.exp().ln_1p()
            }
        }
    }
}

impl<T> LogAddExp<&T> for T
where
    T: Float + FloatConst,
{
    type Output = T;

    fn ln_add_exp(self, other: &Self) -> T {
        self.ln_add_exp(*other)
    }
}

/// A trait for computing `ln_sum_exp`
pub trait LogSumExp {
    /// The result of the computation
    type Output;

    /// Compute the log of the sum of exponentials
    ///
    /// This computes the same value as `self.map(|v| v.exp()).sum().ln()` but in a more
    /// numerically stable way than computing it using that formula. This is also slightly more
    /// stable than doing `self.reduce(|a, b| a.ln_add_exp(b))`.
    ///
    /// # Examples
    ///
    /// ```
    /// use logaddexp::LogSumExp;
    /// [1.0, 2.0, 4.0].into_iter().ln_sum_exp();
    /// ```
    #[must_use]
    fn ln_sum_exp(self) -> Self::Output;
}

impl<T> LogSumExp for T
where
    T: Iterator,
    T::Item: Float,
{
    type Output = T::Item;

    fn ln_sum_exp(self) -> Self::Output {
        let mut max = Self::Output::neg_infinity();
        // the scaled sum less the one from the max itself, so small terms aren't rounded away
        let mut rest = -Self::Output::one();
        for val in self {
            if val > max {
                // rescale the previous accumulation onto the new, larger max
                rest = (rest + Self::Output::one()) * (max - val).exp();
                max = val;
            } else if val == max {
                // `val - max` would be `NaN` when both are `-inf`; add `exp(0) = 1`
                rest = rest + Self::Output::one();
            } else {
                rest = rest + (val - max).exp();
            }
        }
        rest.ln_1p() + max
    }
}

#[cfg(test)]
mod tests {
    use super::{LogAddExp, LogSumExp};

    macro_rules! assert_close {
        ($a:expr, $b:expr, rtol = $rtol:expr, atol = $atol:expr) => {{
            let a = $a;
            let b = $b;
            assert!(
                (a - b).abs() <= $atol + $rtol * b.abs(),
                "assertion failed: `(left !== right)`\n  left: `{:?}`,\n right: `{:?}`",
                a,
                b,
            );
        }};
        ($a:expr, $b:expr, atol = $atol:expr, rtol = $rtol:expr) => {
            assert_close!($a, $b, rtol = $rtol, atol = $atol);
        };
        ($a:expr, $b:expr, rtol = $rtol:expr) => {
            assert_close!($a, $b, rtol = $rtol, atol = 1e-8);
        };
        ($a:expr, $b:expr, atol = $atol:expr) => {
            assert_close!($a, $b, atol = $atol, rtol = 1e-5);
        };
        ($a:expr, $b:expr) => {
            assert_close!($a, $b, rtol = 1e-5);
        };
    }

    #[allow(clippy::float_cmp)]
    #[test]
    fn test_ln_add_exp() {
        assert_close!(
            f64::ln_add_exp(1.0, 1.0),
            1.0 + 2_f64.ln(),
            atol = 1e-8,
            rtol = 1e-5
        );
        assert_close!(
            1.0.ln_add_exp(2.0),
            (1_f64.exp() + 2_f64.exp()).ln(),
            atol = 1e-8
        );
        assert_close!(f64::ln_add_exp(0.0, &0.0), 2_f64.ln());
        assert_close!(2_f64.ln().ln_add_exp(&0.0), 3_f64.ln());
        assert!(f64::NAN.ln_add_exp(&1.0).is_nan());
        assert!(1.0.ln_add_exp(f64::NAN).is_nan());
        assert_eq!(f64::INFINITY.ln_add_exp(&0.0), f64::INFINITY);
        assert_eq!(1.0.ln_add_exp(f64::INFINITY), f64::INFINITY);
        assert_eq!(f64::INFINITY.ln_add_exp(f64::INFINITY), f64::INFINITY);
        assert_eq!(f64::NEG_INFINITY.ln_add_exp(f64::INFINITY), f64::INFINITY);
        assert_eq!(f64::INFINITY.ln_add_exp(f64::NEG_INFINITY), f64::INFINITY);
        assert_eq!(
            f64::NEG_INFINITY.ln_add_exp(f64::NEG_INFINITY),
            f64::NEG_INFINITY
        );
    }

    #[allow(clippy::float_cmp)]
    #[test]
    fn test_ln_sum_exp() {
        let raw = (1..10).map(|n| f64::from(n).ln());

        let binary = raw.clone().reduce(f64::ln_add_exp).unwrap();
        let expected: u32 = (1..10).sum();
        assert_close!(binary, f64::from(expected).ln());

        let actual = raw.ln_sum_exp();
        assert_close!(actual, binary);

        assert_eq!(<[f64; 0]>::into_iter([]).ln_sum_exp(), f64::NEG_INFINITY);
        assert_eq!(
            [f64::NEG_INFINITY; 2].into_iter().ln_sum_exp(),
            f64::NEG_INFINITY
        );
        assert_eq!([f64::INFINITY; 2].into_iter().ln_sum_exp(), f64::INFINITY);
        assert_eq!(
            [f64::NEG_INFINITY, f64::INFINITY].into_iter().ln_sum_exp(),
            f64::INFINITY
        );

        assert!([f64::NAN, 1.0].into_iter().ln_sum_exp().is_nan());
        assert!([1.0, f64::NAN].into_iter().ln_sum_exp().is_nan());
    }

    #[test]
    fn test_ln_sum_exp_single() {
        assert_close!([3.5_f64].into_iter().ln_sum_exp(), 3.5);
    }

    #[test]
    fn test_ln_sum_exp_stable_for_large_values() {
        // Naively `exp(1000)` overflows to infinity; the stable form must not.
        let actual = [1000.0_f64, 1000.0, 1000.0].into_iter().ln_sum_exp();
        assert_close!(actual, 1000.0 + 3_f64.ln());
        assert!(actual.is_finite());
    }

    #[test]
    fn test_ln_sum_exp_order_independent() {
        // The running rescale means the max can be encountered at any position.
        let ascending = [-5.0_f64, 0.0, 2.0, 7.5].into_iter().ln_sum_exp();
        let descending = [7.5_f64, 2.0, 0.0, -5.0].into_iter().ln_sum_exp();
        assert_close!(ascending, descending);
    }

    #[test]
    fn test_ln_sum_exp_keeps_small_terms() {
        for values in [[0.0_f64, -40.0], [-40.0, 0.0]] {
            let actual = values.into_iter().ln_sum_exp();
            assert_close!(actual, (-40_f64).exp(), rtol = 1e-12, atol = 0.0);
        }
    }

    #[test]
    fn test_ln_sum_exp_no_clone() {
        // `Vec::drain` yields a non-`Clone` iterator, which the previous
        // `Clone`-bounded implementation could not accept.
        let mut values = vec![0.0_f64, 1.0, 2.0];
        let actual = values.drain(..).ln_sum_exp();
        assert_close!(actual, [0.0_f64, 1.0, 2.0].into_iter().ln_sum_exp());
    }
}
