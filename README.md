# AI-Assisted Interactive Dashboard for Portfolio Risk Analysis and Optimization

An interactive portfolio analytics dashboard that combines quantitative finance, portfolio optimization, risk analysis, and Generative AI to help users understand portfolio performance, assess risk, and compare investment strategies.

The application uses Python to calculate portfolio statistics, perform portfolio optimization, and generate risk analytics. A Large Language Model (LLM), powered by the Gemini API, provides natural-language explanations of the calculated results, making quantitative insights easier to interpret.

## Project Overview

Portfolio construction involves balancing expected returns, investment risk, diversification, and capital allocation. Although quantitative methods provide a systematic framework for evaluating portfolios, interpreting multiple financial metrics and optimization results can be challenging.

This project addresses that challenge through an interactive dashboard that allows users to construct portfolios, examine their risk-return characteristics, diagnose portfolio risk, and compare alternative portfolio strategies.

The dashboard combines traditional portfolio analytics with AI-assisted interpretation, maintaining Python-based calculations as the source of quantitative results and using the LLM to explain those results in clear, accessible language.

## Investment Universe and Stock Selection

The project uses a selected universe of 15 large, well-known, publicly traded U.S. companies representing multiple sectors of the U.S. equity market.

The investment universe was chosen to provide a manageable yet diversified set of securities for portfolio construction, risk analysis, and optimization. Including companies from different industries allows the project to examine how differences in asset-level volatility and cross-asset correlations influence overall portfolio risk and diversification.

### Selected Companies

| Sector / Industry Group | Company | Ticker |
|---|---|---|
| Technology | Apple | AAPL |
| Technology | Microsoft | MSFT |
| Technology | NVIDIA | NVDA |
| Communication / Technology | Alphabet | GOOGL |
| Communication / Technology | Meta Platforms | META |
| Consumer | Amazon | AMZN |
| Consumer | Tesla | TSLA |
| Consumer Staples | Coca-Cola | KO |
| Consumer Staples | Walmart | WMT |
| Healthcare | Johnson & Johnson | JNJ |
| Consumer Staples | Procter & Gamble | PG |
| Financial Services | JPMorgan Chase | JPM |
| Financial Services | Visa | V |
| Energy | Exxon Mobil | XOM |
| Consumer Discretionary | McDonald's | MCD |

*Sector and industry group labels are broad analytical groupings used for describing the selected universe.*

## Key Features

### 1. Interactive Portfolio Setup
- Select stocks from the available investment universe.
- Define portfolio allocations through user-adjustable weights.
- Evaluate portfolio metrics based on the selected holdings and allocations.

The key portfolio performance metrics include:

- **Annualized Return:** Annualized portfolio return.
- **Annualized Volatility:** Annualized standard deviation of portfolio returns.
- **Sharpe Ratio:** Risk-adjusted return measure based on portfolio return, volatility, and the implemented risk-free-rate assumption.
- **Maximum Drawdown:** Largest observed peak-to-trough portfolio decline over the evaluation period.

These metrics provide complementary perspectives on portfolio performance.

### 2. Portfolio Risk Diagnosis

The dashboard classifies portfolio risk based on historical annualized volatility. Instead of relying on predefined industry-wide or universal volatility thresholds, the project derives its risk classification boundaries empirically using a simulated distribution of portfolios constructed from the selected 15-stock investment universe.

#### Simulation-Based Risk Classification

The methodology consists of the following steps:

1. **Portfolio Simulation:** Generate 5,000 randomly constructed portfolios using the selected 15 stocks.

2. **Portfolio Constraints:** Each simulated portfolio is long-only, with non-negative asset weights summing to 100%. Portfolios may contain between 1 and 15 holdings.

3. **Volatility Calculation:** Calculate the historical annualized volatility of each simulated portfolio using daily asset volatility and a 252-trading-day annualization factor.

4. **Threshold Estimation:** Construct the distribution of simulated portfolio volatilities and calculate its 25th percentile (Q1) and 75th percentile (Q3).

5. **Risk Classification:** Use these quartile boundaries to classify portfolios into three relative risk categories.

#### Risk Classification Rules

| Classification | Volatility Condition |
|---|---|
| Low Risk | Volatility below the 25th percentile (Q1) |
| Moderate Risk | Volatility between Q1 and Q3 |
| High Risk | Volatility above the 75th percentile (Q3) |

The resulting thresholds are derived from the simulated portfolio volatility distribution rather than being imposed as fixed external values.

#### Risk Contribution Analysis

In addition to risk classification, the dashboard:

- Identifies assets with the largest contributions to portfolio volatility.
- Compares individual asset allocation percentages with their corresponding risk contribution percentages.
- Examines how portfolio composition influences overall volatility.
- Provides a portfolio-level perspective on concentration and diversification.

This allows users to understand not only the overall risk category of a portfolio, but also how individual holdings contribute to its risk profile.

The risk classifications are conditional on the investment universe, historical data period, portfolio constraints, and simulation procedure. They should not be interpreted as universal or regulatory risk ratings.

### 3. Portfolio Optimization
The dashboard implements two portfolio optimization strategies:

**Minimum Variance Portfolio**
- Identifies portfolio allocations designed to minimize estimated portfolio variance under the implemented optimization constraints.
- Provides an alternative allocation for examining lower historical volatility.

**Maximum Sharpe Portfolio**
- Identifies portfolio allocations designed to maximize the estimated Sharpe ratio under the implemented optimization constraints.
- Evaluates the trade-off between estimated return and portfolio volatility.

Both strategies are evaluated using the same underlying analytical framework to facilitate comparison with the current portfolio.

### 4. Efficient Frontier Analysis
- Calculate the efficient frontier for the selected investment universe.
- Visualize the relationship between portfolio risk and expected return estimates.
- Examine the position of the current portfolio and optimized portfolios within the estimated risk-return space.

The efficient frontier provides a visual framework for understanding portfolio construction trade-offs under the model assumptions.

### 5. Portfolio Comparison
Compare the following portfolios:

- Current Portfolio
- Minimum Variance Portfolio
- Maximum Sharpe Portfolio

The comparison includes:
- Annualized return
- Annualized volatility
- Sharpe ratio
- Maximum drawdown
- Portfolio allocations
- Risk contributions

This enables a structured assessment of how alternative portfolio constructions differ in their estimated performance and risk characteristics.

### 6. GenAI Portfolio Risk Analyst
The dashboard integrates the Gemini API to generate natural-language interpretations of calculated portfolio results.

Python performs all financial calculations, statistical analysis, and optimization. The calculated results are passed to the LLM as structured portfolio information, which is used to generate contextual explanations.

The LLM serves as an interpretation layer and does not replace the quantitative calculation engine.

The AI-generated explanations are intended for educational and analytical purposes and are not investment advice.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Interactive Dashboard | Streamlit |
| Data Manipulation | Pandas |
| Numerical Computation | NumPy |
| Data Visualization | Matplotlib |
| Generative AI | Google Gemini API |
| AI SDK | Google GenAI Python SDK |
| Development & Analysis | Jupyter Notebook |
| Version Control | GitHub |
| Deployment | Streamlit Community Cloud |

## Project Structure

```text
AI-Assisted-Interactive-Dashboard-for-
Portfolio-Risk-Analysis-and-Optimization/
│
├── app/
│   ├── app.py
│   ├── style.css
│   └── backend/
│       └── portfolio.py
│
├── Data/
│   └── raw/
│
├── Jupyter_Notebooks/
│   └── DATA624_Project_Portfolio_Analysis_Code.ipynb 
│
├── .streamlit/
│   └── secrets.toml        # Local only
│
├── saved_results/
│   └── default_genai_analysis.md
│
├── .gitignore
├── requirements.txt
└── README.md
```


## Methodology

The project follows a quantitative workflow:

1. **Portfolio Construction:** Select assets and specify portfolio weights.
2. **Data Preparation:** Load and prepare the historical financial data used for portfolio analysis.
3. **Portfolio Metrics:** Calculate portfolio-level performance and risk statistics.
4. **Risk Diagnosis:** Evaluate volatility, classification, concentration, and asset-level risk contributions.
5. **Portfolio Optimization:** Compute Minimum Variance and Maximum Sharpe allocations.
6. **Portfolio Comparison:** Compare the calculated statistics of the three portfolios.
7. **AI Interpretation:** Pass the calculated results to Gemini for natural-language explanation.
8. **Interactive Visualization:** Present quantitative results and AI-generated insights through the Streamlit dashboard.

## Getting Started

### Prerequisites

- Python installed on your system.
- Github.
- A Google Gemini API key for the AI explanation feature.

### 1. Clone the Repository

```bash
git clone https://github.com/MadhurimaM2/AI-Assisted-Interactive-Dashboard-for-Portfolio-Risk-Analysis-and-Optimization.git

cd AI-Assisted-Interactive-Dashboard-for-Portfolio-Risk-Analysis-and-Optimization
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API Key

Create the following file:

`.streamlit/secrets.toml`

Add your API key:

```toml
GEMINI_API_KEY = "your_gemini_api_key"
```

### 5. Run the Application

From the repository root:

```bash
streamlit run app/app.py
```

The application will open in your browser using the local Streamlit server.

## Deployment

The dashboard is deployed using Streamlit Community Cloud.

Deployment requires:
- Access to the project repository.
- The application entry point configured as `app/app.py`.
- Dependencies specified in `requirements.txt`.
- The Gemini API key configured using the deployment platform's secrets management.

The deployed application can be accessed here:

[Portfolio Risk Analysis and Optimization Dashboard](https://portfolio-risk-analysis-and-optimization.streamlit.app/)

Access to the application may depend on its deployment and sharing permissions.

## Limitations and Assumptions

- Portfolio results depend on the historical dataset and evaluation period.
- Historical return and covariance estimates may not represent future market conditions.
- Maximum drawdown is a historical measure and does not represent the maximum possible future loss.
- Risk classifications are specific to the dashboard's classification thresholds.
- AI-generated explanations may contain interpretive errors or misleading wording and should be evaluated against the numerical results.
- AI availability and response times depend on API service availability, rate limits, and quota.
- Transaction costs, taxes, liquidity constraints, market impact, and execution effects are not necessarily captured by the modeled results.

## Future Scope

Potential extensions include:

- **Dynamic Rolling Two-Year Data Window**: Replace the fixed historical evaluation period with a rolling two-year window based on the date on which the user accesses the application. The dashboard would automatically retrieve and analyze the latest available two years of historical market data, keeping portfolio metrics, risk classifications, and optimization results more relevant to current market conditions.

- **RAG-Based Market Event and Risk Explanation**: Extend the GenAI component using Retrieval-Augmented Generation (RAG) to provide contextual explanations for unusually high risk contributions from individual stocks. The system could retrieve relevant historical financial news, company announcements, earnings reports, and significant market events corresponding to the period in which the observed risk occurred. This would allow the AI analyst to explain potential market-related factors behind an asset's contribution to portfolio risk, with references to the retrieved sources.

## Disclaimer

This project is developed for academic, educational, and analytical purposes.

The portfolio statistics, risk classifications, and optimization outputs are based on historical data and model assumptions. They should not be interpreted as guarantees of future performance or as personalized financial advice.

AI-generated explanations are intended to improve the interpretability of quantitative results and should not be treated as an independent source of financial truth.
