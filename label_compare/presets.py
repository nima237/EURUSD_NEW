# presets.py
PRESETS_LSTM = {
  "multi_res_ema": {"deadzone": 0.45, "roll": 50, "pairs": [(8,21),(10,30),(12,26)]},
  "kalman_trend": {"deadzone": 0.40},
  "ema_slope": {"deadzone": 0.45},
  "ema_slope_hysteresis": {"delta_in": 0.30, "delta_out": 0.45},
  "regime_ema_slope": {"dz_low": 0.28, "dz_mid": 0.38, "dz_high": 0.48, "q_low": 0.33, "q_high": 0.66},
  "ordinal_two_thresholds": {"delta_down": 0.55, "delta_up": 0.40},
  "rolling_slope": {"win": 45, "ema_smooth": 10, "mode": "robust", "deadzone": 0.45, "lookback": 120},
  "triple_barrier": {"horizon": 1, "k_mult": 1.10, "tie": "neutral"},
  "weak_supervision": {"theta_agg": 0.60, "consensus": 2, "base_labelers": ["ema_slope","rolling_slope","kalman_trend"]}
}
DEFAULT_STRONG = [
  "multi_res_ema","kalman_trend","ema_slope","ema_slope_hysteresis",
  "regime_ema_slope","ordinal_two_thresholds","rolling_slope","triple_barrier","weak_supervision"
]
ALL_METHODS = list(DEFAULT_STRONG)  # after removal, all methods are these 9 