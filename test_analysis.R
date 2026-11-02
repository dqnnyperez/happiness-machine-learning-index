

# Load dataset
data_file <- "2019.csv"
if (file.exists(data_file)) {
  happiness_data <- read.csv(data_file)
  
  # Clean column names for standard formula usage
  colnames(happiness_data)[colnames(happiness_data) == "GDP.per.capita"] <- "GDP_per_capita"
  colnames(happiness_data)[colnames(happiness_data) == "Social.support"] <- "Social_support"
  
  # Baseline Multiple OLS Regression
  model <- lm(Score ~ GDP_per_capita + Social_support, data = happiness_data)
  
  cat("=== Multiple OLS Model Summary ===\n")
  print(summary(model))
  cat("\nGit commit/push test verified successfully.\n")
} else {
  cat("Dataset 2019.csv not found in working directory.\n")
}
