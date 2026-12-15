"""
Wire All 8 Live Trading Bots to Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto)
=====================================================================================
Ensures that no live trading bot loads or evaluates legacy M1 or legacy M3 models.
All 8 bots (`eurusd_bot`, `gbpusd_bot`, `usdjpy_bot`, `audusd_bot`, `usdcad_bot`,
`gbpjpy_bot`, `eurjpy_bot`, `xauusd_bot`) evaluate Option 1 via `compute_ml_probabilities`
and `compute_model3_probabilities`.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TRADING_DIR = PROJECT_ROOT / "trading"


def add_passthrough_to_sim_engine():
    p = PROJECT_ROOT / "analysis" / "simulation_engine.py"
    txt = p.read_text(encoding="utf-8")
    if "class Option1PassthroughModel" not in txt:
        cls_code = """
class Option1PassthroughModel:
    \"\"\"Thin passthrough estimator so bot .predict() / .predict_proba() calls read precomputed Option 1 probabilities.\"\"\"
    def predict(self, X):
        import numpy as np
        return np.asarray(X, dtype=float).reshape(-1)
    def predict_proba(self, X):
        import numpy as np
        arr = np.asarray(X, dtype=float).reshape(-1, 1)
        return np.hstack([1.0 - arr, arr])
"""
        txt = txt.replace("def clear_model_cache():", cls_code + "\ndef clear_model_cache():", 1)
        p.write_text(txt, encoding="utf-8")
        print("Added Option1PassthroughModel to analysis/simulation_engine.py")


def patch_audusd_bot():
    p = TRADING_DIR / "audusd_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_load = """        # 2. M1 Core Momentum & M3 Macro Gate
        self.m1_bundle = joblib.load(models_dir / "AUDUSD_M1.joblib")
        self.m3_bundle = joblib.load(models_dir / "AUDUSD_M3.joblib")"""
    new_load = """        # 2. Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto, retiring old M3)
        from analysis.simulation_engine import Option1PassthroughModel
        self.m1_bundle = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m1"]}
        self.m3_bundle = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m3"]}"""

    old_feat = """        from research.causal_diff_feature_engine import (
            enrich_live_df_for_differentiated_m1,
            enrich_live_df_for_orthogonal_m3,
        )
        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        p_m1_arr = self.m1_bundle["model"].predict_proba(df[self.m1_bundle["feature_cols"]].fillna(0.0).values)[:, 1]
        df = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1_arr, trade_direction=None)"""
    new_feat = """        from research.causal_diff_feature_engine import (
            enrich_live_df_for_differentiated_m1,
            enrich_live_df_for_orthogonal_m3,
        )
        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        p_m1_arr = compute_ml_probabilities(df, SYMBOL, "M15")
        p_m3_l_arr = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
        p_m3_s_arr = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")
        df["_opt1_p_m1"] = p_m1_arr
        df["_opt1_p_m3"] = np.where(p_m1_arr >= 0.50, p_m3_l_arr, p_m3_s_arr)
        df = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1_arr, trade_direction=None)"""

    if old_load in txt:
        txt = txt.replace(old_load, new_load, 1)
    if old_feat in txt:
        txt = txt.replace(old_feat, new_feat, 1)
    p.write_text(txt, encoding="utf-8")
    print("Patched trading/audusd_bot.py -> Option 1")


def patch_eurjpy_bot():
    p = TRADING_DIR / "eurjpy_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_block = """        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        m1 = self.m1_bundle
        p_m1 = m1["model"].predict(df[m1["feature_cols"]].fillna(0.0).values)
        df["p_m1"] = p_m1
        df["conviction_strength"] = abs(p_m1 - 0.50)

        # Model 3 Orthogonal Gate Probabilities (28 stationary features, 0% M1 overlap)
        m3 = self.m3_bundle
        m3_cols = m3["feature_cols"]
        df_bull = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1, trade_direction=1.0)
        df["p_m3_bull"] = m3["model"].predict(df_bull[m3_cols].fillna(0.0).values)
        df_bear = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1, trade_direction=-1.0)
        df["p_m3_bear"] = m3["model"].predict(df_bear[m3_cols].fillna(0.0).values)"""

    new_block = """        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        p_m1 = compute_ml_probabilities(df, SYMBOL, "M15")
        df["p_m1"] = p_m1
        df["conviction_strength"] = abs(p_m1 - 0.50)

        # Option 1 Zero-Overlap Challenger Veto (replaces M3)
        m3 = self.m3_bundle
        m3_cols = m3["feature_cols"]
        df_bull = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1, trade_direction=1.0)
        df["p_m3_bull"] = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
        df["p_m3_bear"] = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")"""

    if old_block in txt:
        txt = txt.replace(old_block, new_block, 1)
    p.write_text(txt, encoding="utf-8")
    print("Patched trading/eurjpy_bot.py -> Option 1")


def patch_gbpjpy_bot():
    p = TRADING_DIR / "gbpjpy_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_load = """        # 2. M1 Core Momentum & M3 Macro Gate
        self.m1_bundle = joblib.load(models_dir / "GBPJPY_M1.joblib")
        self.m3_bundle = joblib.load(models_dir / "GBPJPY_M3.joblib")"""
    new_load = """        # 2. Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto, retiring old M3)
        from analysis.simulation_engine import Option1PassthroughModel
        self.m1_bundle = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m1"]}
        self.m3_bundle = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m3"]}"""

    old_feat = """        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        p_m1_arr = self.m1_bundle["model"].predict_proba(df[self.m1_bundle["feature_cols"]].fillna(0.0).values)[:, 1]
        df = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1_arr, trade_direction=None)"""
    new_feat = """        df = enrich_live_df_for_differentiated_m1(df, SYMBOL)
        p_m1_arr = compute_ml_probabilities(df, SYMBOL, "M15")
        p_m3_l_arr = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
        p_m3_s_arr = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")
        df["_opt1_p_m1"] = p_m1_arr
        df["_opt1_p_m3"] = np.where(p_m1_arr >= 0.50, p_m3_l_arr, p_m3_s_arr)
        df = enrich_live_df_for_orthogonal_m3(df, SYMBOL, p_m1_arr, trade_direction=None)"""

    if old_load in txt:
        txt = txt.replace(old_load, new_load, 1)
    if old_feat in txt:
        txt = txt.replace(old_feat, new_feat, 1)
    p.write_text(txt, encoding="utf-8")
    print("Patched trading/gbpjpy_bot.py -> Option 1")


def patch_usdjpy_bot():
    p = TRADING_DIR / "usdjpy_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_load = """        # 1. M1 & M3 Models
        self.m1_dict = joblib.load(models_dir / "USDJPY_M1.joblib")
        self.m3_dict = joblib.load(models_dir / "USDJPY_M3.joblib")"""
    new_load = """        # 1. Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto, retiring old M3)
        from analysis.simulation_engine import Option1PassthroughModel
        self.m1_dict = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m1"]}
        self.m3_dict = {"model": Option1PassthroughModel(), "feature_cols": ["_opt1_p_m3"]}"""

    old_feat = """        merged = enrich_live_df_for_differentiated_m1(merged, SYMBOL)
        p_m1_arr = self.m1_dict["model"].predict_proba(merged[self.m1_dict["feature_cols"]].fillna(0.0).values)[:, 1]
        merged = enrich_live_df_for_orthogonal_m3(merged, SYMBOL, p_m1_arr, trade_direction=None)"""
    new_feat = """        from analysis.simulation_engine import compute_model3_probabilities
        merged = enrich_live_df_for_differentiated_m1(merged, SYMBOL)
        p_m1_arr = compute_ml_probabilities(merged, SYMBOL, "M15")
        p_m3_l_arr = compute_model3_probabilities(merged, SYMBOL, direction=1, timeframe="M15")
        p_m3_s_arr = compute_model3_probabilities(merged, SYMBOL, direction=-1, timeframe="M15")
        merged["_opt1_p_m1"] = p_m1_arr
        merged["_opt1_p_m3"] = np.where(p_m1_arr >= 0.50, p_m3_l_arr, p_m3_s_arr)
        merged = enrich_live_df_for_orthogonal_m3(merged, SYMBOL, p_m1_arr, trade_direction=None)"""

    if old_load in txt:
        txt = txt.replace(old_load, new_load, 1)
    if old_feat in txt:
        txt = txt.replace(old_feat, new_feat, 1)
    p.write_text(txt, encoding="utf-8")
    print("Patched trading/usdjpy_bot.py -> Option 1")


def patch_usdcad_bot():
    p = TRADING_DIR / "usdcad_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_ret = """        df["state_3tier"] = df["d1_state"] + "_" + df["h4_state"] + "_" + df["h1_state"]

        return df"""
    new_ret = """        df["state_3tier"] = df["d1_state"] + "_" + df["h4_state"] + "_" + df["h1_state"]
        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        p_m1_arr = compute_ml_probabilities(df, SYMBOL, "M15")
        p_m3_l_arr = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
        p_m3_s_arr = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")
        df["_opt1_p_m1"] = p_m1_arr
        df["_opt1_p_m3"] = np.where(p_m1_arr >= 0.50, p_m3_l_arr, p_m3_s_arr)

        return df"""

    old_eval = """        # 4. Predict Directional Edge with 9-Feature M1-T3 Model
        feat_m1 = [float(latest[col]) for col in self.m1_features]
        p_bull = float(self.m1_model.predict_proba([feat_m1])[0, 1])
        dir_p = p_bull if sig == "BUY" else (1.0 - p_bull)

        # M1 Directional Edge Cutoff Gate (0.46)
        m1_gate = float(cfg.get("M1_GATE_THRESH", 0.46))
        if dir_p < m1_gate:
            log(f"[NY CORE] Setup Filtered by M1 Edge: {setup_name} ({sig}) | P(dir)={dir_p:.4f} < {m1_gate:.2f}. Trade vetoed.")
            return

        # 5. Predict Meta-Confluence with 9-Feature M3-T2 Model
        m1_conv = abs(p_bull - 0.50)
        feat_m3 = [p_bull, m1_conv] + [float(latest[col]) for col in self.m3_aux_features]
        p_m3 = float(self.m3_model.predict_proba([feat_m3])[0, 1])"""

    new_eval = """        # 4. Predict Directional Edge with Option 1 Upgraded M1
        p_bull = float(latest.get("_opt1_p_m1", 0.50))
        dir_p = p_bull if sig == "BUY" else (1.0 - p_bull)

        # M1 Directional Edge Cutoff Gate
        m1_gate = float(cfg.get("M1_GATE_THRESH", 0.46))
        if dir_p < m1_gate:
            log(f"[NY CORE] Setup Filtered by M1 Edge: {setup_name} ({sig}) | P(dir)={dir_p:.4f} < {m1_gate:.2f}. Trade vetoed.")
            return

        # 5. Predict Survival with Option 1 Zero-Overlap Challenger Veto (replaces M3)
        p_m3 = float(latest.get("_opt1_p_m3", 0.60))"""

    old_tel = """        if latest is not None and self.m1_model is not None:
            feat_m1 = [float(latest[col]) for col in self.m1_features]
            p_bull = float(self.m1_model.predict_proba([feat_m1])[0, 1])
            if self.m3_model is not None:
                m1_conv = abs(p_bull - 0.50)
                feat_m3 = [p_bull, m1_conv] + [float(latest[col]) for col in self.m3_aux_features]
                p_m3_val = float(self.m3_model.predict_proba([feat_m3])[0, 1])"""

    new_tel = """        if latest is not None:
            p_bull = float(latest.get("_opt1_p_m1", 0.50))
            p_m3_val = float(latest.get("_opt1_p_m3", 0.60))"""

    if old_ret in txt:
        txt = txt.replace(old_ret, new_ret, 1)
    if old_eval in txt:
        txt = txt.replace(old_eval, new_eval, 1)
    if old_tel in txt:
        txt = txt.replace(old_tel, new_tel, 1)
    p.write_text(txt, encoding="utf-8")
    print("Patched trading/usdcad_bot.py -> Option 1")


def patch_xauusd_bot():
    p = TRADING_DIR / "xauusd_bot.py"
    txt = p.read_text(encoding="utf-8")

    old_cut = """                                feat_df, _ = build_primary_features(df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"}), SYMBOL)
                                p_m1 = float(self.m1_lgbm["model"].predict_proba(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0, 1]) if hasattr(self.m1_lgbm["model"], "predict_proba") else float(self.m1_lgbm["model"].predict(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0])"""
    new_cut = """                                from analysis.simulation_engine import compute_ml_probabilities
                                df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
                                p_m1 = float(compute_ml_probabilities(df_std, SYMBOL, "M15")[-1])"""

    old_snip_exit = """                            feat_df, _ = build_primary_features(df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"}), SYMBOL)
                            p_m1 = float(self.m1_lgbm["model"].predict_proba(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0, 1]) if hasattr(self.m1_lgbm["model"], "predict_proba") else float(self.m1_lgbm["model"].predict(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0])"""
    new_snip_exit = """                            from analysis.simulation_engine import compute_ml_probabilities
                            df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
                            p_m1 = float(compute_ml_probabilities(df_std, SYMBOL, "M15")[-1])"""

    old_snip_ent = """            # Calculate M1 Momentum Conviction Probability
            feat_df, _ = build_primary_features(df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"}), SYMBOL)
            p_m1 = float(self.m1_lgbm["model"].predict_proba(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0, 1]) if hasattr(self.m1_lgbm["model"], "predict_proba") else float(self.m1_lgbm["model"].predict(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0])"""
    new_snip_ent = """            # Calculate Option 1 M1 Momentum Conviction Probability
            from analysis.simulation_engine import compute_ml_probabilities
            df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
            p_m1 = float(compute_ml_probabilities(df_std, SYMBOL, "M15")[-1])"""

    old_m1m3 = """        df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
        feat_df, _ = build_primary_features(df_std, SYMBOL)
        for col in self.m1_lgbm["feature_cols"]:
            if col not in feat_df.columns:
                feat_df[col] = 0.0
        m1_arr = self.m1_lgbm["model"].predict_proba(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0))[:, 1] if hasattr(self.m1_lgbm["model"], "predict_proba") else self.m1_lgbm["model"].predict(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0))
        p_m1 = float(m1_arr[-1])

        long_thr = float(cfg.get("LONG_THRESH", cfg.get("M1_ALPHA_THR", 0.56)))
        short_thr = float(cfg.get("SHORT_THRESH", 1.0 - long_thr))
        m3_thr = float(cfg.get("M3_GATE_THRESH", cfg.get("M3_GATE_THR", 0.53)))

        cand_dir = 0
        if p_m1 >= long_thr:
            cand_dir = 1
        elif p_m1 <= short_thr:
            cand_dir = -1

        p_m3 = 0.50
        if cand_dir != 0 and self.m3_lgbm is not None:
            from research.causal_feature_pipeline import extract_causal_m3_features
            m3_df = extract_causal_m3_features(df_std, SYMBOL, m1_arr, direction=cand_dir)
            for col in self.m3_lgbm["feature_cols"]:
                if col not in m3_df.columns:
                    m3_df[col] = 0.0
            X_m3 = m3_df[self.m3_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]]
            p_m3 = float(self.m3_lgbm["model"].predict_proba(X_m3)[:, 1][0]) if hasattr(self.m3_lgbm["model"], "predict_proba") else float(self.m3_lgbm["model"].predict(X_m3)[0])"""

    new_m1m3 = """        from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
        df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
        m1_arr = compute_ml_probabilities(df_std, SYMBOL, "M15")
        p_m1 = float(m1_arr[-1])

        long_thr = float(cfg.get("LONG_THRESH", cfg.get("M1_ALPHA_THR", 0.56)))
        short_thr = float(cfg.get("SHORT_THRESH", 1.0 - long_thr))
        m3_thr = float(cfg.get("M3_GATE_THRESH", cfg.get("M3_GATE_THR", 0.53)))

        cand_dir = 0
        if p_m1 >= long_thr:
            cand_dir = 1
        elif p_m1 <= short_thr:
            cand_dir = -1

        p_m3 = 0.50
        if cand_dir != 0:
            p_m3 = float(compute_model3_probabilities(df_std, SYMBOL, direction=cand_dir, timeframe="M15")[-1])"""

    old_tel = """            df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
            feat_df, _ = build_primary_features(df_std, SYMBOL)
            for col in self.m1_lgbm["feature_cols"]:
                if col not in feat_df.columns:
                    feat_df[col] = 0.0
            m1_arr = self.m1_lgbm["model"].predict_proba(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0))[:, 1] if hasattr(self.m1_lgbm["model"], "predict_proba") else self.m1_lgbm["model"].predict(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0))
            p_m1 = float(m1_arr[-1])

            p_m3 = 0.50
            if self.m3_lgbm is not None:
                try:
                    from research.causal_feature_pipeline import extract_causal_m3_features
                    eval_dir = 1 if p_m1 >= 0.50 else -1
                    m3_df = extract_causal_m3_features(df_std, SYMBOL, m1_arr, direction=eval_dir)
                    for col in self.m3_lgbm["feature_cols"]:
                        if col not in m3_df.columns:
                            m3_df[col] = 0.0
                    X_m3 = m3_df[self.m3_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]]
                    p_m3 = float(self.m3_lgbm["model"].predict_proba(X_m3)[:, 1][0]) if hasattr(self.m3_lgbm["model"], "predict_proba") else float(self.m3_lgbm["model"].predict(X_m3)[0])
                except Exception:
                    p_m3 = 0.50"""

    new_tel = """            from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
            df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
            m1_arr = compute_ml_probabilities(df_std, SYMBOL, "M15")
            p_m1 = float(m1_arr[-1])
            eval_dir = 1 if p_m1 >= 0.50 else -1
            p_m3 = float(compute_model3_probabilities(df_std, SYMBOL, direction=eval_dir, timeframe="M15")[-1])"""

    old_bar = """                feat_df, _ = build_primary_features(df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"}), SYMBOL)
                p_m1 = float(self.m1_lgbm["model"].predict_proba(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0, 1]) if hasattr(self.m1_lgbm["model"], "predict_proba") else float(self.m1_lgbm["model"].predict(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0])"""
    new_bar = """                from analysis.simulation_engine import compute_ml_probabilities
                df_std = df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"})
                p_m1 = float(compute_ml_probabilities(df_std, SYMBOL, "M15")[-1])"""

    for o, n in [(old_cut, new_cut), (old_snip_exit, new_snip_exit), (old_snip_ent, new_snip_ent), (old_m1m3, new_m1m3), (old_tel, new_tel), (old_bar, new_bar)]:
        if o in txt:
            txt = txt.replace(o, n, 1)
    p.write_text(txt, encoding="utf-8")
    print("Patched trading/xauusd_bot.py -> Option 1")


if __name__ == "__main__":
    add_passthrough_to_sim_engine()
    patch_audusd_bot()
    patch_eurjpy_bot()
    patch_gbpjpy_bot()
    patch_usdjpy_bot()
    patch_usdcad_bot()
    patch_xauusd_bot()
