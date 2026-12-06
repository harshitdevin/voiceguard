/**
 * benford.js — Benford's Law Analysis Module
 * Applies Benford's Law to audio FFT magnitudes to detect synthetic voices.
 *
 * Natural audio signals follow a logarithmic distribution of leading digits.
 * AI/synthetic voices often deviate due to structured synthesis artifacts.
 */

'use strict';

const BenfordAnalyzer = (() => {

  /**
   * Expected Benford distribution: P(d) = log10(1 + 1/d) for d = 1..9
   */
  const EXPECTED = Array.from({ length: 9 }, (_, i) => {
    const d = i + 1;
    return Math.log10(1 + 1 / d);
  });

  /**
   * Extract the first significant digit from a positive number.
   * Returns 0 if the number is effectively zero.
   */
  function firstSignificantDigit(n) {
    if (!isFinite(n) || n <= 0) return 0;
    // Normalise to [1, 10) and floor
    const exp = Math.floor(Math.log10(n));
    const normalised = n / Math.pow(10, exp);
    const digit = Math.floor(normalised);
    // Guard against floating-point edge cases
    return (digit >= 1 && digit <= 9) ? digit : 0;
  }

  /**
   * Compute digit frequency distribution from an array of magnitudes.
   * Returns an array of 9 elements (index 0 = digit 1, ..., index 8 = digit 9).
   */
  function computeDigitFrequencies(magnitudes) {
    const counts = new Array(9).fill(0);
    let total = 0;

    for (let i = 0; i < magnitudes.length; i++) {
      const d = firstSignificantDigit(magnitudes[i]);
      if (d >= 1 && d <= 9) {
        counts[d - 1]++;
        total++;
      }
    }

    if (total === 0) return { frequencies: EXPECTED.slice(), total: 0 };

    const frequencies = counts.map(c => c / total);
    return { frequencies, total };
  }

  /**
   * Chi-squared goodness-of-fit between observed and expected Benford distribution.
   * Lower chi-squared → closer to natural Benford distribution.
   */
  function chiSquared(observed, total) {
    if (total === 0) return Infinity;
    let chi2 = 0;
    for (let i = 0; i < 9; i++) {
      const expected_count = EXPECTED[i] * total;
      const observed_count = observed[i] * total;
      if (expected_count > 0) {
        const diff = observed_count - expected_count;
        chi2 += (diff * diff) / expected_count;
      }
    }
    return chi2;
  }

  /**
   * Convert Mean Absolute Deviation (MAD) from Benford distribution to 0-100 score.
   * MAD is scale-invariant (works consistently for 2s mic clips and 60s files).
   */
  function madToScore(observed) {
    let mad = 0;
    for (let i = 0; i < 9; i++) {
      mad += Math.abs(observed[i] - EXPECTED[i]);
    }
    mad /= 9;

    if (mad <= 0.004) return 96;
    if (mad <= 0.012) return Math.round(96 - (mad - 0.004) / 0.008 * 30);
    if (mad <= 0.025) return Math.round(66 - (mad - 0.012) / 0.013 * 46);
    return Math.max(0, Math.round(20 - (mad - 0.025) / 0.025 * 20));
  }

  /**
   * Main entry point.
   * @param {Float32Array|Array} magnitudes  - FFT magnitude spectrum values (linear)
   * @returns {Object} benfordScore, chi2, observed frequencies, expected frequencies
   */
  function analyze(magnitudes) {
    if (!magnitudes || magnitudes.length === 0) {
      return {
        benfordScore: 50,
        chi2: 0,
        observed: EXPECTED.slice(),
        expected: EXPECTED.slice(),
        total: 0,
        valid: false,
      };
    }

    const { frequencies, total } = computeDigitFrequencies(magnitudes);
    const chi2 = chiSquared(frequencies, total);
    const benfordScore = madToScore(frequencies);

    return {
      benfordScore,
      chi2: parseFloat(chi2.toFixed(4)),
      observed: frequencies,
      expected: EXPECTED.slice(),
      total,
      valid: total > 50, // need enough data points for meaningful analysis
    };
  }

  /**
   * Analyse multiple frames and return an averaged result.
   * @param {Array<Float32Array>} frames - Array of magnitude spectra
   */
  function analyzeMultipleFrames(frames) {
    if (!frames || frames.length === 0) return analyze([]);

    // Pool all magnitudes together for more robust statistics
    let allMagnitudes = [];
    for (const frame of frames) {
      allMagnitudes = allMagnitudes.concat(Array.from(frame));
    }

    return analyze(allMagnitudes);
  }

  return {
    analyze,
    analyzeMultipleFrames,
    expectedDistribution: EXPECTED,
    firstSignificantDigit, // exposed for testing
  };
})();

// CommonJS-compatible export (also works as a plain global)
if (typeof module !== 'undefined' && module.exports) {
  module.exports = BenfordAnalyzer;
}
