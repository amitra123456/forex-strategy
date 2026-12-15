with open('build_xauusd.py', 'r') as f:
    content = f.read()

patch = """def add_new_features(df):
    df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['dist_ema_20'] = (df['Close'] - df['ema_20']) / df['atr_15']
    df['dist_ema_50'] = (df['Close'] - df['ema_50']) / df['atr_15']
    df['dist_ema_200'] = (df['Close'] - df['ema_200']) / df['atr_15']
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['rsi_14'] = 100 - (100 / (1 + gain / loss))
    df['atr_4h'] = df['High'].rolling(16).max() - df['Low'].rolling(16).min()
    df['volatility_ratio'] = df['atr_15'] / df['atr_4h']
    
    # london_break_state
    if 'asian_high' in df.columns and 'asian_low' in df.columns:
        state = pd.Series(0, index=df.index)
        closed_above = df['Close'] > df['asian_high']
        closed_below = df['Close'] < df['asian_low']
        broke_above = df['High'] > df['asian_high']
        broke_below = df['Low'] < df['asian_low']
        state[closed_above] = 1
        state[closed_below] = -1
        state[broke_above & ~closed_above] = 2
        state[broke_below & ~closed_below] = -2
        if 'session' in df.columns:
            state[df['session'] == 'Asia'] = 0
        df['london_break_state'] = state
        
    # session_idx
    if 'session' in df.columns:
        df['session_idx'] = df['session'].astype('category').cat.codes
        
    return df"""

old = """def add_new_features(df):
    df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['dist_ema_20'] = (df['Close'] - df['ema_20']) / df['atr_15']
    df['dist_ema_50'] = (df['Close'] - df['ema_50']) / df['atr_15']
    df['dist_ema_200'] = (df['Close'] - df['ema_200']) / df['atr_15']
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['rsi_14'] = 100 - (100 / (1 + gain / loss))
    df['atr_4h'] = df['High'].rolling(16).max() - df['Low'].rolling(16).min()
    df['volatility_ratio'] = df['atr_15'] / df['atr_4h']
    return df"""

content = content.replace(old, patch)

with open('build_xauusd.py', 'w') as f:
    f.write(content)
