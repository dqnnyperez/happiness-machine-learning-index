#test test test
import pandas as pd

df_wage = pd.read_csv("countries_wages.csv",  on_bad_lines="warn")
df_gdp = pd.read_csv("gdp_country_by_year.csv", on_bad_lines="warn")
df_hdi = pd.read_csv("Human_development_info.csv", on_bad_lines="warn", skiprows=5)


df_gdp = df_gdp[["Country Name","Country Code","Indicator Name","Indicator Code", "2025"]]
df_wage2 = df_wage[["country", "fx_year","fx_lcu_per_usd", "gni_per_capita_usd", 
                    "gni_per_capita_ppp", "gni_year", "oecd_avg_annual_wage_local",
                    "oecd_avg_annual_wage_usd_ppp", "oecd_avg_annual_wage_usd_at_fx",
                    "ilo_mean_monthly_earnings_usd", "ilo_mean_monthly_earnings_ppp", 
                    "ilo_year" ]]
df_hdi.columns = [
    "hdi_rank", "country", "hdi",
    "life_expectancy", "life_expectancy_change",
    "expected_years_schooling", "expected_schooling_change",
    "mean_years_schooling", "mean_schooling_change",
    "gni_per_capita", "gni_change",
    "hdi_rank_change", "extra_1", "extra_2", "extra_3"
]
#df_hdi2 = df_hdi[["Country", ]]
print(df_hdi.head())