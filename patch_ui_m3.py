with open('app_dual_engine.py', 'r') as f:
    content = f.read()

rule_add = '''                    st.checkbox("Fair Value Gap (FVG) Directional Requirement", value=True, disabled=True)
                    st.checkbox("M3 Cross-Asset Macro Gate Enforced", value=True, disabled=True, help="Filters trades using real yields, DXY, and ETF Flows.")'''

content = content.replace('                    st.checkbox("Fair Value Gap (FVG) Directional Requirement", value=True, disabled=True)', rule_add)

with open('app_dual_engine.py', 'w') as f:
    f.write(content)
