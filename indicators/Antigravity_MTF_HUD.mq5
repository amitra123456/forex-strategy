//+------------------------------------------------------------------+
//|                                           Antigravity_MTF_HUD.mq5|
//|                                  Copyright 2026, ANTIGRAVITY QUANT|
//|                         Live Multi-Timeframe Institutional Radar |
//+------------------------------------------------------------------+
#property copyright   "ANTIGRAVITY QUANT"
#property link        "https://antigravity.trade"
#property version     "2.00"
#property description "Live Multi-Timeframe (D1, H4, H1, M15) Institutional Conviction HUD"
#property indicator_chart_window
#property indicator_plots 0

//--- Input Parameters
input group "=== HUD Layout & Position ==="
input ENUM_BASE_CORNER  InpCorner     = CORNER_RIGHT_UPPER; // Screen Corner
input int               InpXOffset    = 20;                 // X Distance from Corner (pixels)
input int               InpYOffset    = 30;                 // Y Distance from Corner (pixels)
input int               InpWidth      = 260;                // Panel Width (pixels)
input int               InpHeight     = 210;                // Panel Height (pixels)

input group "=== Institutional Theme Colors ==="
input color             InpBgColor       = C'18,22,34';      // Panel Background (Dark Navy)
input color             InpBorderColor   = C'45,55,80';      // Panel Border Color
input color             InpHeaderColor   = C'0,229,255';     // Header Title Color (Cyan)
input color             InpTextColor     = C'220,225,235';   // Regular Label Text Color
input color             InpBullColor     = C'0,230,118';     // Bullish Color (Neon Green)
input color             InpBearColor     = C'255,23,68';      // Bearish Color (Neon Crimson)
input color             InpNeutralColor  = C'255,171,0';     // Neutral Color (Gold/Amber)

//--- Object Names Prefix
#define HUD_PREFIX "ANT_HUD_"

//--- State Storage
string g_d1_sig   = "NEUTRAL";
string g_h4_sig   = "NEUTRAL";
string g_h1_sig   = "NEUTRAL";
string g_m15_sig  = "NEUTRAL";
string g_d1_prob  = "0.0%";
string g_h4_prob  = "0.0%";
string g_h1_prob  = "0.0%";
string g_m15_prob = "0.0%";
string g_state    = "SYNCING...";
string g_m1_alpha = "0.500";
string g_m3_gate  = "0.500";
string g_engine   = "SCANNING";
string g_trade    = "FLAT";
string g_time     = "--:--:--";
string g_atr      = "-- pips";

//+------------------------------------------------------------------+
//| Custom indicator initialization function                         |
//+------------------------------------------------------------------+
int OnInit()
{
   DeleteHUD();
   CreateHUD();
   EventSetTimer(1); // 1-second timer for silky-smooth updates
   ReadTelemetryFile();
   UpdateHUD();
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Custom indicator deinitialization function                       |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   EventKillTimer();
   DeleteHUD();
}

//+------------------------------------------------------------------+
//| Timer function                                                   |
//+------------------------------------------------------------------+
void OnTimer()
{
   ReadTelemetryFile();
   UpdateHUD();
}

//+------------------------------------------------------------------+
//| Indicator calculation function                                   |
//+------------------------------------------------------------------+
int OnCalculate(const int rates_total,
                const int prev_calculated,
                const datetime &time[],
                const double &open[],
                const double &high[],
                const double &low[],
                const double &close[],
                const long &tick_volume[],
                const long &volume[],
                const int &spread[])
{
   return(rates_total);
}

//+------------------------------------------------------------------+
//| Reads ANT_MTF_{SYMBOL}.txt produced by Python Live Engine        |
//+------------------------------------------------------------------+
void ReadTelemetryFile()
{
   string sym = _Symbol;
   string filename = "ANT_MTF_" + sym + ".txt";
   
   // Try reading from local MQL5\Files first, then Common\Files
   int handle = FileOpen(filename, FILE_READ | FILE_TXT | FILE_ANSI);
   if(handle == INVALID_HANDLE)
   {
      handle = FileOpen(filename, FILE_READ | FILE_TXT | FILE_ANSI | FILE_COMMON);
   }
   
   // If failed, try first 6 characters (e.g. GBPUSD.raw -> GBPUSD)
   if(handle == INVALID_HANDLE && StringLen(sym) > 6)
   {
      string clean_sym = StringSubstr(sym, 0, 6);
      filename = "ANT_MTF_" + clean_sym + ".txt";
      handle = FileOpen(filename, FILE_READ | FILE_TXT | FILE_ANSI);
      if(handle == INVALID_HANDLE)
         handle = FileOpen(filename, FILE_READ | FILE_TXT | FILE_ANSI | FILE_COMMON);
   }
   
   if(handle == INVALID_HANDLE)
      return; // Waiting for telemetry writer
      
   while(!FileIsEnding(handle))
   {
      string line = FileReadString(handle);
      StringTrimLeft(line);
      StringTrimRight(line);
      if(StringLen(line) == 0) continue;
      
      int eq_idx = StringFind(line, "=");
      if(eq_idx < 0) continue;
      
      string key = StringSubstr(line, 0, eq_idx);
      string val = StringSubstr(line, eq_idx + 1);
      
      if(key == "D1_SIGNAL")        g_d1_sig   = val;
      else if(key == "D1_PROB")     g_d1_prob  = val;
      else if(key == "H4_SIGNAL")   g_h4_sig   = val;
      else if(key == "H4_PROB")     g_h4_prob  = val;
      else if(key == "H1_SIGNAL")   g_h1_sig   = val;
      else if(key == "H1_PROB")     g_h1_prob  = val;
      else if(key == "M15_SIGNAL")  g_m15_sig  = val;
      else if(key == "M15_PROB")    g_m15_prob = val;
      else if(key == "MTF_STATE")   g_state    = val;
      else if(key == "M1_ALPHA")    g_m1_alpha = val;
      else if(key == "M3_GATE")     g_m3_gate  = val;
      else if(key == "ENGINE")      g_engine   = val;
      else if(key == "TRADE")       g_trade    = val;
      else if(key == "ATR")         g_atr      = val;
      else if(key == "TIME")        g_time     = val;
   }
   
   FileClose(handle);
}

//+------------------------------------------------------------------+
//| Creates the graphical HUD objects                                |
//+------------------------------------------------------------------+
void CreateHUD()
{
   // Background Panel
   string bg_name = HUD_PREFIX + "BG";
   ObjectCreate(0, bg_name, OBJ_RECTANGLE_LABEL, 0, 0, 0);
   ObjectSetInteger(0, bg_name, OBJPROP_CORNER, InpCorner);
   ObjectSetInteger(0, bg_name, OBJPROP_XDISTANCE, InpXOffset);
   ObjectSetInteger(0, bg_name, OBJPROP_YDISTANCE, InpYOffset);
   ObjectSetInteger(0, bg_name, OBJPROP_XSIZE, InpWidth);
   ObjectSetInteger(0, bg_name, OBJPROP_YSIZE, InpHeight);
   ObjectSetInteger(0, bg_name, OBJPROP_BGCOLOR, InpBgColor);
   ObjectSetInteger(0, bg_name, OBJPROP_BORDER_COLOR, InpBorderColor);
   ObjectSetInteger(0, bg_name, OBJPROP_BORDER_TYPE, BORDER_FLAT);
   ObjectSetInteger(0, bg_name, OBJPROP_SELECTABLE, false);

   // Labels setup
   CreateLabel(HUD_PREFIX + "TITLE",     "⚡ ANTIGRAVITY MTF RADAR", 12, InpYOffset + 8,   InpHeaderColor, 9, true);
   CreateLabel(HUD_PREFIX + "SUBTITLE",  _Symbol + " · Live ML Stream", 12, InpYOffset + 24, InpTextColor,   8, false);
   
   // Timeframe Grid (Y rows)
   CreateLabel(HUD_PREFIX + "D1_TITLE",  "Daily (D1):",  12, InpYOffset + 46, InpTextColor, 9, false);
   CreateLabel(HUD_PREFIX + "D1_VAL",    "--",           110, InpYOffset + 46, InpNeutralColor, 9, true);
   
   CreateLabel(HUD_PREFIX + "H4_TITLE",  "4-Hour (H4):", 12, InpYOffset + 66, InpTextColor, 9, false);
   CreateLabel(HUD_PREFIX + "H4_VAL",    "--",           110, InpYOffset + 66, InpNeutralColor, 9, true);
   
   CreateLabel(HUD_PREFIX + "H1_TITLE",  "1-Hour (H1):", 12, InpYOffset + 86, InpTextColor, 9, false);
   CreateLabel(HUD_PREFIX + "H1_VAL",    "--",           110, InpYOffset + 86, InpNeutralColor, 9, true);
   
   CreateLabel(HUD_PREFIX + "M15_TITLE", "15-Min (M15):",12, InpYOffset + 106, InpTextColor, 9, false);
   CreateLabel(HUD_PREFIX + "M15_VAL",   "--",           110, InpYOffset + 106, InpNeutralColor, 9, true);
   
   // MTF State & Alpha
   CreateLabel(HUD_PREFIX + "STATE",     "MTF State: --", 12, InpYOffset + 130, InpHeaderColor, 9, true);
   CreateLabel(HUD_PREFIX + "AI_PROBS",  "M1: -- | M3: --", 12, InpYOffset + 148, InpTextColor, 8, false);
   CreateLabel(HUD_PREFIX + "ACTIVE_POS","Trade: --", 12, InpYOffset + 166, InpNeutralColor, 8, false);
   CreateLabel(HUD_PREFIX + "FOOTER",    "ATR: -- | --", 12, InpYOffset + 186, C'120,130,150', 8, false);
}

//+------------------------------------------------------------------+
//| Updates HUD text and colors live                                 |
//+------------------------------------------------------------------+
void UpdateHUD()
{
   // D1
   color d1_c = (g_d1_sig == "BULL") ? InpBullColor : ((g_d1_sig == "BEAR") ? InpBearColor : InpNeutralColor);
   UpdateLabel(HUD_PREFIX + "D1_VAL", g_d1_sig + " (" + g_d1_prob + ")", d1_c);
   
   // H4
   color h4_c = (g_h4_sig == "BULL") ? InpBullColor : ((g_h4_sig == "BEAR") ? InpBearColor : InpNeutralColor);
   UpdateLabel(HUD_PREFIX + "H4_VAL", g_h4_sig + " (" + g_h4_prob + ")", h4_c);
   
   // H1
   color h1_c = (g_h1_sig == "BULL") ? InpBullColor : ((g_h1_sig == "BEAR") ? InpBearColor : InpNeutralColor);
   UpdateLabel(HUD_PREFIX + "H1_VAL", g_h1_sig + " (" + g_h1_prob + ")", h1_c);
   
   // M15
   color m15_c = (g_m15_sig == "BULL") ? InpBullColor : ((g_m15_sig == "BEAR") ? InpBearColor : InpNeutralColor);
   UpdateLabel(HUD_PREFIX + "M15_VAL", g_m15_sig + " (" + g_m15_prob + ")", m15_c);
   
   // Composite State
   color state_c = InpHeaderColor;
   if(StringFind(g_state, "BULL_BULL") >= 0) state_c = InpBullColor;
   else if(StringFind(g_state, "BEAR_BEAR") >= 0) state_c = InpBearColor;
   UpdateLabel(HUD_PREFIX + "STATE", "MTF: " + g_state, state_c);
   
   // Machine Learning probabilities
   UpdateLabel(HUD_PREFIX + "AI_PROBS", "M1 Alpha: " + g_m1_alpha + " | M3 Gate: " + g_m3_gate, InpTextColor);
   
   // Active Trade status
   color trade_c = InpNeutralColor;
   if(StringFind(g_trade, "BUY") >= 0) trade_c = InpBullColor;
   else if(StringFind(g_trade, "SELL") >= 0) trade_c = InpBearColor;
   UpdateLabel(HUD_PREFIX + "ACTIVE_POS", "Pos: " + g_trade, trade_c);
   
   // Footer
   UpdateLabel(HUD_PREFIX + "FOOTER", "ATR: " + g_atr + " | " + g_time, C'140,150,170');
   
   ChartRedraw(0);
}

//+------------------------------------------------------------------+
//| Helper to create label object                                    |
//+------------------------------------------------------------------+
void CreateLabel(string name, string text, int x_pad, int y_pos, color clr, int font_size, bool bold)
{
   ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
   ObjectSetInteger(0, name, OBJPROP_CORNER, InpCorner);
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, InpXOffset + x_pad);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, y_pos);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
   ObjectSetString(0, name, OBJPROP_FONT, bold ? "Segoe UI Bold" : "Segoe UI");
   ObjectSetInteger(0, name, OBJPROP_FONTSIZE, font_size);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
}

//+------------------------------------------------------------------+
//| Helper to update label object                                    |
//+------------------------------------------------------------------+
void UpdateLabel(string name, string text, color clr)
{
   if(ObjectFind(0, name) >= 0)
   {
      ObjectSetString(0, name, OBJPROP_TEXT, text);
      ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   }
}

//+------------------------------------------------------------------+
//| Deletes all HUD objects                                          |
//+------------------------------------------------------------------+
void DeleteHUD()
{
   ObjectsDeleteAll(0, HUD_PREFIX);
   ChartRedraw(0);
}
//+------------------------------------------------------------------+
