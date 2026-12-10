#This code retrieves daily historical price data for 20 financial instruments from the EODHD API (2006–2026), organizes them by asset class and sector, 
#constructs an adjusted-price matrix, records instrument-level metadata, and exports both datasets to CSV files.

import os
import requests
import pandas as pd
import numpy as np
from datetime import datetime

# --------------------------------------------------
# EODHD CONFIGURATION
# --------------------------------------------------


BASE_URL = "https://eodhd.com/api/eod"

START_DATE = "2006-01-01"
END_DATE = "2026-12-09"

# Financial instrument universe
INSTRUMENTS = {
    # Broad market ETFs
    "SPY.US": ("Equities", "Market ETFs"),
    "QQQ.US": ("Equities", "Technology ETFs"),
    "IWM.US": ("Equities", "Small-Cap ETFs"),

    # Fixed income
    "TLT.US": ("Fixed Income", "Treasury ETFs"),

    # Commodities and alternatives
    "GLD.US": ("Alternatives", "Gold"),
    
    # Individual equities
    "AAPL.US": ("Equities", "Technology"),
    "MSFT.US": ("Equities", "Technology"),
    "NFLX.US": ("Equities", "Communication Services"),
    "XOM.US": ("Equities", "Energy"),
    "CVX.US": ("Equities", "Energy"),
    "GS.US": ("Equities", "Financials"),
    "JPM.US": ("Equities", "Financials"),
    "CAT.US": ("Equities", "Industrials"),
    "WM.US": ("Equities", "Industrials"),
    "WMT.US": ("Equities", "Consumer Staples"),
    "PG.US": ("Equities", "Consumer Staples"),
    "KO.US": ("Equities", "Consumer Staples"),
    "JNJ.US": ("Equities", "Healthcare"),
    "UNH.US": ("Equities", "Healthcare"),
    "LLY.US": ("Equities", "Healthcare"),
}

def fetch_eodhd(symbol, start=START_DATE, end=END_DATE):

    API_TOKEN = "YOUR API KEY"
    params = {
        "api_token": API_TOKEN,
        "from": start,
        "to": end,
        "period": "d",
        "order": "a",
        "fmt": "json"
    }

    url = f"{BASE_URL}/{symbol}"

    response = requests.get(
        url,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list) or not data:
        print(f"No data returned for {symbol}")
        return pd.DataFrame()

    df = pd.DataFrame(data)

    df["date"] = pd.to_datetime(df["date"])

    # Adjusted close is preferred for historical
    # return calculations where available.
    df["adjusted_close"] = pd.to_numeric(
        df["adjusted_close"], errors="coerce"
    )

    df["close"] = pd.to_numeric(
        df["close"], errors="coerce"
    )

    df["symbol"] = symbol

    return df.set_index("date").sort_index()


# --------------------------------------------------
# DOWNLOAD ALL INSTRUMENTS
# --------------------------------------------------

price_data = {}
metadata = []

for symbol, (asset_class, sector) in INSTRUMENTS.items():

    try:
        df = fetch_eodhd(symbol)

        if df.empty:
            continue

        price_data[symbol] = df["adjusted_close"].fillna(
            df["close"]
        )

        metadata.append({
            "symbol": symbol,
            "asset_class": asset_class,
            "sector": sector,
            "first_date": df.index.min(),
            "last_date": df.index.max(),
            "observations": len(df)
        })

        print(
            f"{symbol}: {len(df)} observations | "
            f"{df.index.min().date()} - "
            f"{df.index.max().date()}"
        )

    except Exception as e:
        print(f"Error downloading {symbol}: {e}")


# --------------------------------------------------
# BUILD PRICE MATRIX
# --------------------------------------------------

prices = pd.DataFrame(price_data).sort_index()

metadata_df = pd.DataFrame(metadata)

print("\nPrice matrix:", prices.shape)
print(metadata_df)

prices.to_csv("eodhd_prices_2006_2026.csv")
metadata_df.to_csv("instrument_metadata.csv", index=False)

SPY.US: 5267 observations | 2006-01-03 - 2026-12-09
QQQ.US: 5267 observations | 2006-01-03 - 2026-12-09
IWM.US: 5267 observations | 2006-01-03 - 2026-12-09
TLT.US: 5267 observations | 2006-01-03 - 2026-12-09
GLD.US: 5267 observations | 2006-01-03 - 2026-12-09
AAPL.US: 5267 observations | 2006-01-03 - 2026-12-09
MSFT.US: 5267 observations | 2006-01-03 - 2026-12-09
NFLX.US: 5267 observations | 2006-01-03 - 2026-12-09
XOM.US: 5267 observations | 2006-01-03 - 2026-12-09
CVX.US: 5267 observations | 2006-01-03 - 2026-12-09
GS.US: 5267 observations | 2006-01-03 - 2026-12-09
JPM.US: 5267 observations | 2006-01-03 - 2026-12-09
CAT.US: 5267 observations | 2006-01-03 - 2026-12-09
WM.US: 5267 observations | 2006-01-03 - 2026-12-09
WMT.US: 5267 observations | 2006-01-03 - 2026-12-09
PG.US: 5267 observations | 2006-01-03 - 2026-12-09
KO.US: 5267 observations | 2006-01-03 - 2026-12-09
JNJ.US: 5267 observations | 2006-01-03 - 2026-12-09
UNH.US: 5267 observations | 2006-01-03 - 2026-12-09
LLY.US: 5267 observations | 2006-01-03 - 2026-12-09

Price matrix: (5267, 20)
     symbol   asset_class                  sector first_date  last_date  \
0    SPY.US      Equities             Market ETFs 2006-01-03 2026-12-09   
1    QQQ.US      Equities         Technology ETFs 2006-01-03 2026-12-09   
2    IWM.US      Equities          Small-Cap ETFs 2006-01-03 2026-12-09   
3    TLT.US  Fixed Income           Treasury ETFs 2006-01-03 2026-12-09   
4    GLD.US  Alternatives                    Gold 2006-01-03 2026-12-09   
5   AAPL.US      Equities              Technology 2006-01-03 2026-12-09   
6   MSFT.US      Equities              Technology 2006-01-03 2026-12-09   
7   NFLX.US      Equities  Communication Services 2006-01-03 2026-12-09   
8    XOM.US      Equities                  Energy 2006-01-03 2026-12-09   
9    CVX.US      Equities                  Energy 2006-01-03 2026-12-09   
10    GS.US      Equities              Financials 2006-01-03 2026-12-09   
11   JPM.US      Equities              Financials 2006-01-03 2026-12-09   
12   CAT.US      Equities             Industrials 2006-01-03 2026-12-09   
13    WM.US      Equities             Industrials 2006-01-03 2026-12-09   
14   WMT.US      Equities        Consumer Staples 2006-01-03 2026-12-09   
15    PG.US      Equities        Consumer Staples 2006-01-03 2026-12-09   
16    KO.US      Equities        Consumer Staples 2006-01-03 2026-12-09   
17   JNJ.US      Equities              Healthcare 2006-01-03 2026-12-09   
18   UNH.US      Equities              Healthcare 2006-01-03 2026-12-09   
19   LLY.US      Equities              Healthcare 2006-01-03 2026-12-09   

    observations  
0           5267  
1           5267  
2           5267  
3           5267  
4           5267  
5           5267  
6           5267  
7           5267  
8           5267  
9           5267  
10          5267  
11          5267  
12          5267  
13          5267  
14          5267  
15          5267  
16          5267  
17          5267  
18          5267  
19          5267  
