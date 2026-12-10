#RETURNS AND PORTFOLIO VALUATION

returns = prices.pct_change(fill_method=None)

# First valid observation per instrument
returns = returns.replace([np.inf, -np.inf], np.nan)

# Equal initial capital allocation
initial_capital = 100_000

n_assets = prices.shape[1]

initial_weights = pd.Series(
    1 / n_assets,
    index=prices.columns
)

# Individual asset wealth indices
wealth = (1 + returns.fillna(0)).cumprod()

# Initial investment allocated equally
portfolio_values = wealth.mul(
    initial_capital * initial_weights,
    axis=1
)

# Latest valuation
latest_values = portfolio_values.iloc[-1]

# Annualized historical return
annualized_returns = (
    (wealth.iloc[-1] ** (252 / returns.notna().sum())) - 1
) * 100

# Annualized volatility
annualized_volatility = (
    returns.std() * np.sqrt(252) * 100
)

# Build security-level metrics
metrics = pd.DataFrame({
    "symbol": prices.columns,
    "market_value": latest_values.values,
    "annualized_return": annualized_returns.values,
    "volatility": annualized_volatility.values
})

metrics = metrics.merge(
    metadata_df[["symbol", "asset_class", "sector"]],
    on="symbol",
    how="left"
)

metrics["portfolio_weight"] = (
    metrics["market_value"] /
    metrics["market_value"].sum() * 100
)

print(metrics.sort_values(
    "portfolio_weight",
    ascending=False
))

 symbol   market_value  annualized_return  volatility   asset_class  \
7   NFLX.US  805428.648213          27.531321   49.231286      Equities   
5   AAPL.US  788428.827216          27.401198   31.517720      Equities   
19   LLY.US  220560.552451          19.866806   26.963052      Equities   
6   MSFT.US  123346.012111          16.579023   27.886329      Equities   
1    QQQ.US   92955.231495          15.011553   22.070017      Equities   
12   CAT.US   82885.410599          14.382223   32.504554      Equities   
13    WM.US   68704.309214          13.359704   21.075276      Equities   
11   JPM.US   66782.994246          13.205944   36.170517      Equities   
14   WMT.US   61798.633008          12.786512   20.866090      Equities   
10    GS.US   44382.588231          11.013898   35.312548      Equities   
16    KO.US   44243.060544          10.997172   18.402718      Equities   
0    SPY.US   41817.117506          10.698036   19.224034      Equities   
9    CVX.US   40148.965934          10.482595   28.331007      Equities   
17   JNJ.US   39446.815311          10.389353   17.580611      Equities   
18   UNH.US   38456.932683          10.255181   32.442747      Equities   
4    GLD.US   33203.125000           9.482856   18.602835  Alternatives   
8    XOM.US   28295.348620           8.648061   26.651028      Equities   
15    PG.US   27068.300925           8.417801   18.367630      Equities   
2    IWM.US   26322.653189           8.272972   24.278691      Equities   
3    TLT.US    8681.154914           2.675356   14.713829  Fixed Income   

                    sector  portfolio_weight  
7   Communication Services         30.020188  
5               Technology         29.386566  
19              Healthcare          8.220802  
6               Technology          4.597391  
1          Technology ETFs          3.464656  
12             Industrials          3.089331  
13             Industrials          2.560768  
11              Financials          2.489157  
14        Consumer Staples          2.303378  
10              Financials          1.654242  
16        Consumer Staples          1.649041  
0              Market ETFs          1.558621  
9                   Energy          1.496445  
17              Healthcare          1.470274  
18              Healthcare          1.433379  
4                     Gold          1.237557  
8                   Energy          1.054633  
15        Consumer Staples          1.008898  
2           Small-Cap ETFs          0.981106  
3            Treasury ETFs          0.323567  
