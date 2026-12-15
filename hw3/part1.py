
import pandas as pd
import yfinance as yf
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
weekly_World = yf.Ticker('URTH').history(start="2013-01-01", end="2026-06-30", auto_adjust=True)
weekly_World['Close'].resample('W').last()

weekly_ACWI = yf.Ticker('ACWI').history(start="2013-01-01", end="2026-06-30", auto_adjust=True)
weekly_ACWI['Close'].resample('W').last()

weekly_switzerland = yf.Ticker('EWL').history(start="2013-01-01", end="2026-06-30", auto_adjust=True)
weekly_switzerland['Close'].resample('W').last()

weekly_treasury = yf.Ticker('IEF').history(start="2013-01-01", end="2026-06-30", auto_adjust=True)
weekly_treasury['Close'].resample('W').last()

weekly_Tbill = yf.Ticker('^IRX').history(start="2013-01-01", end="2026-06-30", auto_adjust=True)
weekly_Tbill['Close'].resample('W').last()
#Question 3

def get_weekly(ticker):
    daily = yf.Ticker(ticker).history(start="2013-01-01", end="2026-06-30", auto_adjust=True)
    close = daily['Close']
    close.index = close.index.tz_localize(None)   # drop timezone so dates align
    return close.resample('W').last().dropna()    # weekly Series of prices

# Weekly price Series (not DataFrames)
prices_World       = get_weekly('URTH')
prices_ACWI        = get_weekly('ACWI')
prices_switzerland = get_weekly('EWL')
prices_treasury    = get_weekly('IEF')
prices_Tbill       = get_weekly('^IRX')

def regression_ETF(prices_x, prices_y):
    # Weekly returns, aligned on common dates
    rets = pd.concat([prices_x, prices_y], axis=1, keys=['x', 'y']).dropna().pct_change().dropna()
    X = sm.add_constant(rets['x'])
    model = sm.OLS(rets['y'], X).fit()
    return model, rets['x'], rets['y']

model, world_returns, acwi_returns = regression_ETF(prices_World, prices_ACWI)
print(model.summary())

alpha, beta = model.params['const'], model.params['x']

plt.figure(figsize=(7, 5))
plt.scatter(world_returns, acwi_returns, s=10, alpha=0.5)
x_line = np.sort(world_returns.values)
plt.plot(x_line, alpha + beta * x_line, color='red', label='Regression line')
plt.plot(x_line, x_line, color='gray', linestyle='--', label='y = x')
plt.text(0.05, 0.95,
         f'R²: {model.rsquared:.4f}\nα (weekly): {alpha:.5f}\nβ: {beta:.4f}',
         transform=plt.gca().transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
plt.xlabel('URTH weekly return')
plt.ylabel('ACWI weekly return')
plt.title('Regression of ACWI on URTH (weekly)')
plt.legend(loc='lower right')
plt.savefig('regression_analysis_q2.png', dpi=200, bbox_inches='tight')
plt.show()

#Question 3

def to_weekly(df):
    s = df['Close']
    s.index = s.index.tz_localize(None)   # drop the timezone
    return s.resample('W').last()

returns = pd.concat(
    [to_weekly(weekly_ACWI), to_weekly(weekly_switzerland), to_weekly(weekly_treasury)],
    axis=1, keys=['ACWI', 'EWL', 'IEF']
).pct_change().dropna()

annualized_returns = returns.mean() * 52
annualized_volatility = returns.std() * np.sqrt(52)
correlation_matrix = returns.corr() 
covariance_matrix = returns.cov() * 52
avg_tbill_rate = weekly_Tbill['Close'].mean() / 100
print("Annualized Returns:\n", annualized_returns)
print("\nAnnualized Volatility:\n", annualized_volatility)
print("\nCorrelation Matrix:\n", correlation_matrix)    
print("\nT-Bill Rate:\n", avg_tbill_rate)
def tangency_portfolio(returns, risk_free_rate):
    cov_matrix = returns.cov() * 52
    excess = returns.mean() * 52 - risk_free_rate
    w = np.linalg.solve(cov_matrix, excess)
    return w / w.sum()

tangency_weights = tangency_portfolio(returns, avg_tbill_rate)
print("\nTangency Portfolio Weights:\n", tangency_weights) 

def tangency_portfolio_performance(returns, weights, risk_free_rate):
    portfolio_return = np.sum(weights * returns.mean()) * 52
    portfolio_volatility = np.sqrt(weights.T @ returns.cov() * 52 @ weights)
    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility
    return portfolio_return, portfolio_volatility, sharpe_ratio

portfolio_return, portfolio_volatility, sharpe_ratio = tangency_portfolio_performance(returns, tangency_weights, avg_tbill_rate)
print("\nTangency Portfolio Performance:\n")
print("Annualized Return:", portfolio_return)
print("Annualized Volatility:", portfolio_volatility)
print("Annualized Variance:", portfolio_volatility ** 2)
print("Sharpe Ratio:", sharpe_ratio)

# Question 6. The frontier with the risk-free asset.
sigma = np.linspace(0, 0.22, 250)
upper = avg_tbill_rate + sharpe_ratio * sigma
lower = avg_tbill_rate - sharpe_ratio * sigma

plt.figure(figsize=(7, 5))
plt.plot(sigma, upper, color="red", label="Efficient frontier")
plt.plot(sigma, lower, color="gray", linestyle="--", label="Inefficient frontier")

# The blue points show combinations of EWL and cash for Question 9.
ewl_share = np.linspace(0, 1, 51)
plt.scatter(ewl_share * annualized_volatility["EWL"],
            avg_tbill_rate + ewl_share * (annualized_returns["EWL"] - avg_tbill_rate),
            s=10, alpha=0.5, label="EWL and cash")
plt.scatter([0, portfolio_volatility, annualized_volatility["EWL"]],
            [avg_tbill_rate, portfolio_return, annualized_returns["EWL"]],
            color="tab:blue", s=32, zorder=3)
plt.annotate("Risk-free asset", (0, avg_tbill_rate), xytext=(-3, 26),
             textcoords="offset points")
plt.annotate("Tangency portfolio", (portfolio_volatility, portfolio_return),
             xytext=(-4, 9), ha="right", textcoords="offset points")
plt.annotate("EWL", (annualized_volatility["EWL"], annualized_returns["EWL"]),
             xytext=(6, -5), textcoords="offset points")
plt.text(0.05, 0.95,
         f"Risk-free rate: {avg_tbill_rate:.4f}\n"
         f"μ (tangency): {portfolio_return:.4f}\n"
         f"σ (tangency): {portfolio_volatility:.4f}\n"
         f"Sharpe ratio: {sharpe_ratio:.4f}",
         transform=plt.gca().transAxes, verticalalignment="top",
         bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
plt.ylim(-0.21, 0.18)
plt.xlabel("Annual standard deviation")
plt.ylabel("Annual expected return")
plt.title("Mean-standard deviation frontier (annual)")
plt.legend(loc="lower right")
plt.savefig("mean_variance_q6.png", dpi=200, bbox_inches="tight")
plt.close()

# Question 7. Mix the tangency portfolio and cash to obtain 15% volatility.
target_volatility = 0.15
y = target_volatility / portfolio_volatility
risky_weights = y * tangency_weights
cash_weight = 1 - y
# Mean-variance utility U = mu - gamma * variance / 2.
gamma = (portfolio_return - avg_tbill_rate) / (y * portfolio_volatility**2)

print(f"\nQ7. Fraction invested in the tangency portfolio = {y:.6%}")
for name, weight in zip(returns.columns, risky_weights):
    print(f"{name:5} {weight:10.6%}")
print(f"Cash  {cash_weight:10.6%}")
if cash_weight > 0:
    print("Lend at the risk-free rate.")
elif cash_weight < 0:
    print("Borrow at the risk-free rate.")
else:
    print("No borrowing or lending.")
print(f"Risk aversion = {gamma:.6f}")

# Question 8. Confirm the achieved volatility directly from the ETF covariance matrix.
optimal_return = y * portfolio_return + cash_weight * avg_tbill_rate
optimal_volatility = np.sqrt(risky_weights @ covariance_matrix.to_numpy() @ risky_weights)
optimal_sharpe = (optimal_return - avg_tbill_rate) / optimal_volatility
assert np.isclose(risky_weights.sum() + cash_weight, 1)
assert np.isclose(optimal_volatility, target_volatility)
assert np.isclose(optimal_sharpe, sharpe_ratio)
print(f"\nQ8. Annualised expected return = {optimal_return:.6%}")
print(f"Annualised volatility = {optimal_volatility:.6%}")
print(f"Annualised Sharpe ratio = {optimal_sharpe:.6f}")

# Question 9. Use the same target volatility for EWL and cash.
ewl_weight = target_volatility / annualized_volatility["EWL"]
swiss_return = ewl_weight * annualized_returns["EWL"] + (1 - ewl_weight) * avg_tbill_rate
swiss_sharpe = (swiss_return - avg_tbill_rate) / target_volatility
print(f"\nQ9. EWL = {ewl_weight:.6%}, cash = {1 - ewl_weight:.6%}")
print(f"Annualised expected return = {swiss_return:.6%}")
print(f"Annualised Sharpe ratio = {swiss_sharpe:.6f}")
print(f"Return difference = {100 * (optimal_return - swiss_return):.4f} percentage points")

# Compare the two equity ETFs with cash alone, without IEF or any short sales.
acwi_weight = target_volatility / annualized_volatility["ACWI"]
global_return = acwi_weight * annualized_returns["ACWI"] + (1 - acwi_weight) * avg_tbill_rate
global_sharpe = (global_return - avg_tbill_rate) / target_volatility
print(f"ACWI = {acwi_weight:.6%}, cash = {1 - acwi_weight:.6%}")
print(f"Annualised expected return = {global_return:.6%}")
print(f"Annualised Sharpe ratio = {global_sharpe:.6f}")
print(f"Equity-only comparison = {100 * (global_return - swiss_return):.4f} percentage points")

