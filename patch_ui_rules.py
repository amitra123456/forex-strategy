with open('app_dual_engine.py', 'r') as f:
    content = f.read()

rules_ui = '''
                st.markdown("---")
                st.markdown("##### Structural Rule-Based Filters")
                with st.expander("View Active Physics & Constraints"):
                    st.checkbox("Max Spread Cost Filter (Spread < 25% of Target)", value=True, disabled=True)
                    st.checkbox("Asia Session Consolidation Block", value=True, disabled=True)
                    st.checkbox("NY Overlap Consolidation Block", value=True, disabled=True)
                    st.checkbox("Fair Value Gap (FVG) Directional Requirement", value=True, disabled=True)
                    if asset == 'GBPUSD':
                        st.checkbox("EMA 200 Overextension Block (> 3.0 ATR)", value=True, disabled=True)
                    else:
                        st.checkbox("EMA 200 Overextension Block (> 3.0 ATR)", value=False, disabled=True, help="Disabled for Gold: Gold trends infinitely.")
                
                config[asset] = {'''

content = content.replace('                config[asset] = {', rules_ui)

with open('app_dual_engine.py', 'w') as f:
    f.write(content)
