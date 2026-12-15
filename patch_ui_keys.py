with open('app_dual_engine.py', 'r') as f:
    content = f.read()

# Replace the bad checkboxes with ones that have unique keys
old_boxes = '''                    st.checkbox("Max Spread Cost Filter (Spread < 25% of Target)", value=True, disabled=True)
                    st.checkbox("Asia Session Consolidation Block", value=True, disabled=True)
                    st.checkbox("NY Overlap Consolidation Block", value=True, disabled=True)
                    st.checkbox("Fair Value Gap (FVG) Directional Requirement", value=True, disabled=True)
                    st.checkbox("M3 Cross-Asset Macro Gate Enforced", value=True, disabled=True, help="Filters trades using real yields, DXY, and ETF Flows.")
                    if asset == 'GBPUSD':
                        st.checkbox("EMA 200 Overextension Block (> 3.0 ATR)", value=True, disabled=True)
                    else:
                        st.checkbox("EMA 200 Overextension Block (> 3.0 ATR)", value=False, disabled=True, help="Disabled for Gold: Gold trends infinitely.")'''

new_boxes = '''                    st.checkbox("Max Spread Cost Filter (Spread < 25% of Target)", value=True, disabled=True, key=f"chk1_{asset}")
                    st.checkbox("Asia Session Consolidation Block", value=True, disabled=True, key=f"chk2_{asset}")
                    st.checkbox("NY Overlap Consolidation Block", value=True, disabled=True, key=f"chk3_{asset}")
                    st.checkbox("Fair Value Gap (FVG) Directional Requirement", value=True, disabled=True, key=f"chk4_{asset}")
                    st.checkbox("M3 Cross-Asset Macro Gate Enforced", value=True, disabled=True, help="Filters trades using real yields, DXY, and ETF Flows.", key=f"chk5_{asset}")
                    if asset == 'GBPUSD':
                        st.checkbox("EMA 200 Overextension Block (> 3.0 ATR)", value=True, disabled=True, key=f"chk6_{asset}")
                    else:
                        st.checkbox("EMA 200 Overextension Block (> 3.0 ATR)", value=False, disabled=True, help="Disabled for Gold: Gold trends infinitely.", key=f"chk6_{asset}")'''

content = content.replace(old_boxes, new_boxes)

with open('app_dual_engine.py', 'w') as f:
    f.write(content)
