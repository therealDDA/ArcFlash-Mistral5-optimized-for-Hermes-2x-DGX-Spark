#pragma once
// Length of one prefill slice while other sessions decode (AF_PF_CURSOR_TP2, AF_PF_QUANTUM_FRAC).

namespace nc {

// Running average of the decode step time. 0 means no step yet. A step that captured a graph takes a second or more, so one step
// counts with at most four times the average.
inline double af_pf_step_ema(double ema_ms, double step_ms) {
    if (ema_ms <= 0.0) return step_ms < 200.0 ? step_ms : 200.0;
    const double s = step_ms < 4.0 * ema_ms ? step_ms : 4.0 * ema_ms;
    return ema_ms + 0.2 * (s - ema_ms);
}

// The slice lasts frac_pct percent of a decode step, inside 16 to 80 ms. The upper bound limits the pause that a decoding session
// sees, the lower bound keeps the fixed cost of a slice small.
inline double af_pf_quantum_ms(int frac_pct, double ema_ms) {
    const double q = 0.01 * static_cast<double>(frac_pct) * ((ema_ms > 0.0) ? ema_ms : 50.0);
    return q < 16.0 ? 16.0 : (q > 80.0 ? 80.0 : q);
}

} // namespace nc
