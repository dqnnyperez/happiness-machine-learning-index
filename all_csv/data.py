#test test test
import pandas as pd

df_wage = pd.read_csv("countries_wages.csv",  on_bad_lines="warn")
df_gdp = pd.read_csv("gdp_country_by_year.csv", on_bad_lines="warn")
df_hdi = pd.read_csv("Human_development_info.csv", on_bad_lines="warn", skiprows=5)


df_gdp = df_gdp[["Country Name","Country Code","Indicator Name","Indicator Code", "2025"]]
print(df_wage.head(50))